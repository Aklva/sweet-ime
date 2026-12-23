//! GGUF v2/v3 loader for GPT-2 (`zenz`) models, supporting F32, F16, BF16,
//! Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K, and IQ4_XS tensors.
//!
//! Only little-endian GGUF files (the format written by llama.cpp on all
//! common platforms) are supported; big-endian files are rejected with an
//! explicit error.

use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::sync::Arc;

use crate::kernels::quantized::RawBytes;
use crate::kernels::{
    IQ4_XS_BLOCK_ELEMS, Iq4XsMatrix, Q8_0_BLOCK_ELEMS, Q8_0Matrix, Q8Matrix, WeightMatrix,
};

use super::weights::{checked_config, f16_to_f32, invalid, layer_from};
use super::{Arch, Config, EmbeddingTable, Model, ModelParts, R, Store};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// A model larger than this is refused before its bytes are allocated.
const MAX_GGUF_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Maximum nesting depth accepted for metadata arrays.
const MAX_META_DEPTH: u32 = 8;
/// GGML supports at most four tensor dimensions.
const MAX_TENSOR_DIMS: usize = 4;
/// Minimum encoded size of a GGUF string (its u64 length prefix).
const MIN_STRING_BYTES: usize = 8;
/// Minimum encoded size of a tensor info record: name, n_dims, type, offset.
const MIN_TENSOR_INFO_BYTES: usize = 8 + 4 + 4 + 8;

// GGML tensor element / quantization types.
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q4_1: u32 = 3;
const GGML_TYPE_Q5_0: u32 = 6;
const GGML_TYPE_Q5_1: u32 = 7;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q4_K: u32 = 12;
const GGML_TYPE_Q5_K: u32 = 13;
const GGML_TYPE_Q6_K: u32 = 14;
const GGML_TYPE_IQ4_XS: u32 = 23;
const GGML_TYPE_BF16: u32 = 30;

// GGUF metadata value types.
const META_U8: u32 = 0;
const META_I8: u32 = 1;
const META_U16: u32 = 2;
const META_I16: u32 = 3;
const META_U32: u32 = 4;
const META_I32: u32 = 5;
const META_F32: u32 = 6;
const META_BOOL: u32 = 7;
const META_STRING: u32 = 8;
const META_ARRAY: u32 = 9;
const META_U64: u32 = 10;
const META_I64: u32 = 11;
const META_F64: u32 = 12;

enum MetaValue {
    Uint(u64),
    Float(f64),
    String(String),
    StringArray(Vec<String>),
    Other,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| invalid("gguf offset overflow"))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| invalid("truncated gguf file"))?;
        self.pos = end;
        Ok(slice)
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    /// Rejects `count` entries that cannot fit in the remaining bytes, then
    /// reserves capacity fallibly.
    fn check_count(&self, count: usize, min_entry_bytes: usize) -> io::Result<()> {
        if count > self.remaining() / min_entry_bytes.max(1) {
            return Err(invalid("gguf declared count exceeds file size"));
        }
        Ok(())
    }

    fn reserve_vec<T>(&self, count: usize, min_entry_bytes: usize) -> io::Result<Vec<T>> {
        self.check_count(count, min_entry_bytes)?;
        let mut v = Vec::new();
        v.try_reserve_exact(count)
            .map_err(|_| invalid("gguf declared count too large"))?;
        Ok(v)
    }

    fn array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        self.take(N)?
            .first_chunk()
            .copied()
            .ok_or_else(|| invalid("truncated gguf file"))
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> io::Result<u16> {
        self.array().map(u16::from_le_bytes)
    }

    fn u32(&mut self) -> io::Result<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> io::Result<u64> {
        self.array().map(u64::from_le_bytes)
    }

    fn f32(&mut self) -> io::Result<f32> {
        self.array().map(f32::from_le_bytes)
    }

    fn f64(&mut self) -> io::Result<f64> {
        self.array().map(f64::from_le_bytes)
    }

    fn string(&mut self) -> io::Result<String> {
        let len = usize::try_from(self.u64()?).map_err(|_| invalid("gguf string too long"))?;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| invalid("invalid utf-8 in gguf"))
    }

    fn skip_value(&mut self, vtype: u32, depth: u32) -> io::Result<()> {
        if depth > MAX_META_DEPTH {
            return Err(invalid("gguf metadata arrays nested too deeply"));
        }
        match vtype {
            META_U8 | META_I8 | META_BOOL => {
                self.take(1)?;
            }
            META_U16 | META_I16 => {
                self.take(2)?;
            }
            META_U32 | META_I32 | META_F32 => {
                self.take(4)?;
            }
            META_U64 | META_I64 | META_F64 => {
                self.take(8)?;
            }
            META_STRING => {
                let len =
                    usize::try_from(self.u64()?).map_err(|_| invalid("gguf string too long"))?;
                self.take(len)?;
            }
            META_ARRAY => {
                let elem_type = self.u32()?;
                let count =
                    usize::try_from(self.u64()?).map_err(|_| invalid("gguf array too long"))?;
                for _ in 0..count {
                    self.skip_value(elem_type, depth + 1)?;
                }
            }
            _ => return Err(invalid(format!("unsupported gguf metadata type {vtype}"))),
        }
        Ok(())
    }

    fn read_value(&mut self, vtype: u32, keep_strings: bool) -> io::Result<MetaValue> {
        match vtype {
            META_U8 => Ok(MetaValue::Uint(u64::from(self.u8()?))),
            META_U16 => Ok(MetaValue::Uint(u64::from(self.u16()?))),
            META_U32 => Ok(MetaValue::Uint(u64::from(self.u32()?))),
            META_U64 => Ok(MetaValue::Uint(self.u64()?)),
            META_I8 | META_I16 | META_I32 | META_I64 | META_BOOL => {
                self.skip_value(vtype, 0)?;
                Ok(MetaValue::Other)
            }
            META_F32 => Ok(MetaValue::Float(f64::from(self.f32()?))),
            META_F64 => Ok(MetaValue::Float(self.f64()?)),
            META_STRING => Ok(MetaValue::String(self.string()?)),
            META_ARRAY => {
                let elem_type = self.u32()?;
                let count =
                    usize::try_from(self.u64()?).map_err(|_| invalid("gguf array too long"))?;
                if keep_strings && elem_type == META_STRING {
                    let mut out = self.reserve_vec(count, MIN_STRING_BYTES)?;
                    for _ in 0..count {
                        out.push(self.string()?);
                    }
                    Ok(MetaValue::StringArray(out))
                } else {
                    for _ in 0..count {
                        self.skip_value(elem_type, 1)?;
                    }
                    Ok(MetaValue::Other)
                }
            }
            _ => Err(invalid(format!("unsupported gguf metadata type {vtype}"))),
        }
    }
}

struct TensorInfo {
    dims: Vec<usize>,
    ggml_type: u32,
    offset: usize,
}

fn ggml_type_layout(ggml_type: u32) -> io::Result<(usize, usize)> {
    // Returns (block_elements, block_bytes).
    match ggml_type {
        GGML_TYPE_F32 => Ok((1, 4)),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => Ok((1, 2)),
        GGML_TYPE_Q4_0 => Ok((32, 18)),
        GGML_TYPE_Q4_1 => Ok((32, 20)),
        GGML_TYPE_Q5_0 => Ok((32, 22)),
        GGML_TYPE_Q5_1 => Ok((32, 24)),
        GGML_TYPE_Q8_0 => Ok((32, 34)),
        GGML_TYPE_Q4_K => Ok((256, 144)),
        GGML_TYPE_Q5_K => Ok((256, 176)),
        GGML_TYPE_Q6_K => Ok((256, 210)),
        GGML_TYPE_IQ4_XS => Ok((256, 136)),
        _ => Err(invalid(format!(
            "unsupported gguf quantization type {ggml_type}"
        ))),
    }
}

fn read_f16(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

fn read_bf16(b: &[u8]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn dequantize(raw: &[u8], ggml_type: u32, n_elems: usize) -> io::Result<Vec<f32>> {
    let (block_elems, block_bytes) = ggml_type_layout(ggml_type)?;
    if !n_elems.is_multiple_of(block_elems) {
        return Err(invalid(format!(
            "tensor element count {n_elems} not divisible by block size {block_elems}"
        )));
    }
    let n_blocks = n_elems / block_elems;
    let need = n_blocks
        .checked_mul(block_bytes)
        .ok_or_else(|| invalid("gguf tensor byte size overflow"))?;
    if raw.len() < need {
        return Err(invalid("truncated gguf tensor data"));
    }
    let raw = &raw[..need];
    let mut out = vec![0.0f32; n_elems];
    match ggml_type {
        GGML_TYPE_F32 => {
            for (dst, &chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(chunk);
            }
        }
        GGML_TYPE_F16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = read_f16(chunk);
            }
        }
        GGML_TYPE_BF16 => {
            for (dst, chunk) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = read_bf16(chunk);
            }
        }
        GGML_TYPE_Q8_0 => {
            for (b, block) in raw.as_chunks::<34>().0.iter().enumerate() {
                let d = read_f16(&block[0..2]);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for (i, &q) in block[2..34].iter().enumerate() {
                    dst[i] = (q as i8) as f32 * d;
                }
            }
        }
        GGML_TYPE_Q4_0 => {
            for (b, block) in raw.as_chunks::<18>().0.iter().enumerate() {
                let d = read_f16(&block[0..2]);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for (j, &byte) in block[2..18].iter().enumerate() {
                    let lo = (byte & 0x0f) as i32 - 8;
                    let hi = (byte >> 4) as i32 - 8;
                    dst[j] = lo as f32 * d;
                    dst[j + 16] = hi as f32 * d;
                }
            }
        }
        GGML_TYPE_Q4_1 => {
            for (b, block) in raw.as_chunks::<20>().0.iter().enumerate() {
                let d = read_f16(&block[0..2]);
                let m = read_f16(&block[2..4]);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for (j, &byte) in block[4..20].iter().enumerate() {
                    let lo = (byte & 0x0f) as f32;
                    let hi = (byte >> 4) as f32;
                    dst[j] = lo * d + m;
                    dst[j + 16] = hi * d + m;
                }
            }
        }
        GGML_TYPE_Q5_0 => {
            for (b, block) in raw.as_chunks::<22>().0.iter().enumerate() {
                let d = read_f16(&block[0..2]);
                let qh = u32::from_le_bytes(block[2..6].try_into().unwrap());
                let dst = &mut out[b * 32..(b + 1) * 32];
                for (j, &byte) in block[6..22].iter().enumerate() {
                    let h0 = ((qh >> j) & 1) << 4;
                    let h1 = ((qh >> (j + 16)) & 1) << 4;
                    let lo = ((byte & 0x0f) as u32 | h0) as i32 - 16;
                    let hi = ((byte >> 4) as u32 | h1) as i32 - 16;
                    dst[j] = lo as f32 * d;
                    dst[j + 16] = hi as f32 * d;
                }
            }
        }
        GGML_TYPE_Q5_1 => {
            for (b, block) in raw.as_chunks::<24>().0.iter().enumerate() {
                let d = read_f16(&block[0..2]);
                let m = read_f16(&block[2..4]);
                let qh = u32::from_le_bytes(block[4..8].try_into().unwrap());
                let dst = &mut out[b * 32..(b + 1) * 32];
                for (j, &byte) in block[8..24].iter().enumerate() {
                    let h0 = ((qh >> j) & 1) << 4;
                    let h1 = ((qh >> (j + 16)) & 1) << 4;
                    let lo = ((byte & 0x0f) as u32 | h0) as f32;
                    let hi = ((byte >> 4) as u32 | h1) as f32;
                    dst[j] = lo * d + m;
                    dst[j + 16] = hi * d + m;
                }
            }
        }
        GGML_TYPE_Q4_K => {
            for (b, block) in raw.as_chunks::<144>().0.iter().enumerate() {
                let d = read_f16(&block[0..2]);
                let dmin = read_f16(&block[2..4]);
                let scales = &block[4..16];
                let qs = &block[16..144];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut is = 0;
                let mut y = 0;
                for chunk in qs.as_chunks::<32>().0 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    for (l, &q) in chunk.iter().enumerate() {
                        dst[y + l] = d1 * (q & 0x0f) as f32 - min1;
                    }
                    for (l, &q) in chunk.iter().enumerate() {
                        dst[y + 32 + l] = d2 * (q >> 4) as f32 - min2;
                    }
                    y += 64;
                    is += 2;
                }
            }
        }
        GGML_TYPE_Q5_K => {
            for (b, block) in raw.as_chunks::<176>().0.iter().enumerate() {
                let d = read_f16(&block[0..2]);
                let dmin = read_f16(&block[2..4]);
                let scales = &block[4..16];
                let qh = &block[16..48];
                let qs = &block[48..176];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let mut is = 0;
                let mut y = 0;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for chunk in qs.as_chunks::<32>().0 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    for l in 0..32 {
                        let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        dst[y + l] = d1 * ((chunk[l] & 0x0f) + h1) as f32 - min1;
                    }
                    for l in 0..32 {
                        let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[y + 32 + l] = d2 * ((chunk[l] >> 4) + h2) as f32 - min2;
                    }
                    y += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GGML_TYPE_Q6_K => {
            for (b, block) in raw.as_chunks::<210>().0.iter().enumerate() {
                let ql = &block[0..128];
                let qh = &block[128..192];
                let scales = &block[192..208];
                let d = read_f16(&block[208..210]);
                let dst = &mut out[b * 256..(b + 1) * 256];
                for n in 0..2 {
                    let ql = &ql[n * 64..(n + 1) * 64];
                    let qh = &qh[n * 32..(n + 1) * 32];
                    let sc = &scales[n * 8..(n + 1) * 8];
                    let y = &mut dst[n * 128..(n + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i8 - 32;
                        let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GGML_TYPE_IQ4_XS => {
            // llama.cpp's block_iq4_xs: f16 d, u16 high scale bits, four
            // low-scale bytes, then 128 packed nibbles for 256 weights.
            const KVALUES_IQ4NL: [i8; 16] = [
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
            ];
            for (b, block) in raw.as_chunks::<136>().0.iter().enumerate() {
                let d = read_f16(&block[0..2]);
                let scales_h = u16::from_le_bytes(block[2..4].try_into().unwrap());
                let scales_l = &block[4..8];
                let qs = &block[8..136];
                let dst = &mut out[b * 256..(b + 1) * 256];
                for ib in 0..8 {
                    let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f)
                        | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
                    let dl = d * (ls - 32) as f32;
                    for j in 0..16 {
                        let q = qs[ib * 16 + j];
                        dst[ib * 32 + j] = dl * f32::from(KVALUES_IQ4NL[usize::from(q & 0x0f)]);
                        dst[ib * 32 + j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

#[allow(dead_code)]
enum GgufSource<'a> {
    Bytes(&'a [u8]),
    Mapped(Arc<memmap2::Mmap>),
}

impl<'a> GgufSource<'a> {
    fn as_slice(&self) -> &[u8] {
        match self {
            GgufSource::Bytes(b) => b,
            GgufSource::Mapped(m) => m,
        }
    }

    fn slice_raw(&self, offset: usize, len: usize) -> io::Result<RawBytes> {
        let bytes = self.as_slice();
        let end = offset
            .checked_add(len)
            .ok_or_else(|| invalid("gguf tensor offset overflow"))?;
        if end > bytes.len() {
            return Err(invalid("truncated gguf tensor data"));
        }
        Ok(match self {
            GgufSource::Bytes(b) => RawBytes::Owned(Arc::from(&b[offset..end])),
            GgufSource::Mapped(map) => RawBytes::Mapped {
                map: Arc::clone(map),
                offset,
                len,
            },
        })
    }
}

impl Model {
    /// Loads a little-endian GPT-2 (`zenz`) GGUF v2/v3 file, returning the
    /// model and its `(vocab.json, merges.txt)` tokenizer strings for packing
    /// into `.swz`. Big-endian GGUF files are rejected.
    ///
    /// `IQ4_XS` and `Q8_0` tensors are memory-mapped and executed natively
    /// without expanding to F32 or building a separate INT8 cache.
    pub fn load_gguf(path: impl AsRef<Path>) -> io::Result<(Self, String, String)> {
        let file = std::fs::File::open(path.as_ref())?;
        let len = file.metadata()?.len();
        if len > MAX_GGUF_BYTES {
            return Err(invalid("GGUF model is too large"));
        }
        // SAFETY: the file is opened read-only and must not change while mapped.
        let map = Arc::new(unsafe { memmap2::Mmap::map(&file)? });
        if map.len() as u64 != len {
            return Err(invalid("GGUF model changed while opening"));
        }
        Self::load_gguf_source(GgufSource::Mapped(map))
    }

    #[cfg(test)]
    fn load_gguf_bytes(bytes: &[u8]) -> io::Result<(Self, String, String)> {
        Self::load_gguf_source(GgufSource::Bytes(bytes))
    }

    fn load_gguf_source(source: GgufSource<'_>) -> io::Result<(Self, String, String)> {
        let bytes = source.as_slice();
        let mut cur = Cursor::new(bytes);
        if cur.take(4)? != GGUF_MAGIC {
            return Err(invalid("not a GGUF file"));
        }
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            if matches!(version.swap_bytes(), 2 | 3) {
                return Err(invalid(
                    "big-endian GGUF files are not supported (use a little-endian GGUF)",
                ));
            }
            return Err(invalid(format!("unsupported GGUF version {version}")));
        }
        let tensor_count =
            usize::try_from(cur.u64()?).map_err(|_| invalid("gguf tensor count overflow"))?;
        let kv_count =
            usize::try_from(cur.u64()?).map_err(|_| invalid("gguf metadata count overflow"))?;

        let mut arch = String::new();
        let mut alignment: usize = 32;
        let mut n_embd = None;
        let mut n_head = None;
        let mut n_kv_head = None;
        let mut n_ff = None;
        let mut n_layer = None;
        let mut n_positions = None;
        let mut eps = 1e-5f32;
        let mut rope_theta = 10_000.0f32;
        let mut rope_dim = None;
        let mut bos_token_id = None;
        let mut eos_token_id = None;
        let mut tokens: Option<Vec<String>> = None;
        let mut merges: Option<Vec<String>> = None;

        for _ in 0..kv_count {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let keep_strings = matches!(
                key.as_str(),
                "tokenizer.ggml.tokens" | "tokenizer.ggml.merges"
            );
            let val = cur.read_value(vtype, keep_strings)?;
            match (key.as_str(), val) {
                ("general.architecture", MetaValue::String(s)) => arch = s,
                ("general.alignment", MetaValue::Uint(v)) => {
                    if v == 0 || v % 8 != 0 {
                        return Err(invalid(format!(
                            "invalid gguf alignment {v} (must be a positive multiple of 8)"
                        )));
                    }
                    alignment =
                        usize::try_from(v).map_err(|_| invalid("gguf alignment overflow"))?;
                }
                ("general.alignment", _) => return Err(invalid("invalid gguf alignment type")),
                ("gpt2.embedding_length" | "llama.embedding_length", MetaValue::Uint(v)) => {
                    n_embd = Some(usize::try_from(v).map_err(|_| invalid("gguf n_embd overflow"))?)
                }
                (
                    "gpt2.attention.head_count" | "llama.attention.head_count",
                    MetaValue::Uint(v),
                ) => {
                    n_head = Some(usize::try_from(v).map_err(|_| invalid("gguf n_head overflow"))?)
                }
                ("llama.attention.head_count_kv", MetaValue::Uint(v)) => {
                    n_kv_head =
                        Some(usize::try_from(v).map_err(|_| invalid("gguf n_kv_head overflow"))?)
                }
                ("gpt2.feed_forward_length" | "llama.feed_forward_length", MetaValue::Uint(v)) => {
                    n_ff = Some(usize::try_from(v).map_err(|_| invalid("gguf n_ff overflow"))?)
                }
                ("gpt2.block_count" | "llama.block_count", MetaValue::Uint(v)) => {
                    n_layer =
                        Some(usize::try_from(v).map_err(|_| invalid("gguf n_layer overflow"))?)
                }
                ("gpt2.context_length" | "llama.context_length", MetaValue::Uint(v)) => {
                    n_positions =
                        Some(usize::try_from(v).map_err(|_| invalid("gguf n_positions overflow"))?)
                }
                (
                    "gpt2.attention.layer_norm_epsilon" | "llama.attention.layer_norm_rms_epsilon",
                    MetaValue::Float(v),
                ) => eps = v as f32,
                ("llama.rope.freq_base", MetaValue::Float(v)) => rope_theta = v as f32,
                ("llama.rope.dimension_count", MetaValue::Uint(v)) => {
                    rope_dim =
                        Some(usize::try_from(v).map_err(|_| invalid("gguf rope_dim overflow"))?)
                }
                ("tokenizer.ggml.bos_token_id", MetaValue::Uint(v)) => {
                    bos_token_id = u32::try_from(v).ok();
                }
                ("tokenizer.ggml.eos_token_id", MetaValue::Uint(v)) => {
                    eos_token_id = u32::try_from(v).ok();
                }
                ("tokenizer.ggml.tokens", MetaValue::StringArray(arr)) => tokens = Some(arr),
                ("tokenizer.ggml.merges", MetaValue::StringArray(arr)) => merges = Some(arr),
                _ => {}
            }
        }

        let arch_kind = match arch.as_str() {
            "gpt2" => Arch::Gpt2,
            "llama" => Arch::Llama,
            _ => {
                return Err(invalid(format!(
                    "unsupported GGUF architecture '{arch}' (only GPT-2 and LLaMA models are supported)"
                )));
            }
        };
        let tokens = tokens.ok_or_else(|| invalid("gguf missing tokenizer.ggml.tokens"))?;
        let merges = merges.ok_or_else(|| invalid("gguf missing tokenizer.ggml.merges"))?;
        let n_embd = n_embd.ok_or_else(|| invalid("gguf missing embedding_length"))?;
        let n_head = n_head.ok_or_else(|| invalid("gguf missing attention.head_count"))?;
        let n_layer = n_layer.ok_or_else(|| invalid("gguf missing block_count"))?;
        let n_positions = n_positions.ok_or_else(|| invalid("gguf missing context_length"))?;
        if n_embd == 0 || n_layer == 0 || n_positions == 0 || tokens.is_empty() {
            return Err(invalid("gguf model dimensions must be positive"));
        }
        if n_head == 0 || n_embd % n_head != 0 {
            return Err(invalid(format!(
                "gguf head count {} must be positive and divide embedding length {}",
                n_head, n_embd
            )));
        }
        let n_kv_head = match arch_kind {
            Arch::Gpt2 => n_head,
            Arch::Llama => n_kv_head.unwrap_or(n_head),
        };
        let n_ff = match arch_kind {
            Arch::Gpt2 => match n_ff {
                Some(n_ff) => n_ff,
                None => n_embd
                    .checked_mul(4)
                    .ok_or_else(|| invalid("gguf feed_forward_length overflow"))?,
            },
            Arch::Llama => n_ff.ok_or_else(|| invalid("gguf missing llama.feed_forward_length"))?,
        };
        let rope_dim = match arch_kind {
            Arch::Gpt2 => 0,
            Arch::Llama => rope_dim.unwrap_or(n_embd / n_head),
        };
        let vocab_size = tokens.len();
        if bos_token_id.is_some_and(|id| id as usize >= vocab_size) {
            return Err(invalid("gguf bos_token_id out of vocab range"));
        }
        if eos_token_id.is_some_and(|id| id as usize >= vocab_size) {
            return Err(invalid("gguf eos_token_id out of vocab range"));
        }
        let mut cfg = Config {
            arch: arch_kind,
            n_embd,
            n_head,
            n_kv_head,
            n_ff,
            n_layer,
            n_positions,
            vocab_size,
            eps,
            rope_theta: if arch_kind == Arch::Llama {
                rope_theta
            } else {
                0.0
            },
            rope_dim,
            bos_token_id,
            eos_token_id,
        };
        checked_config(&cfg)?;

        cur.check_count(tensor_count, MIN_TENSOR_INFO_BYTES)?;
        let mut infos = HashMap::new();
        infos
            .try_reserve(tensor_count)
            .map_err(|_| invalid("gguf tensor count too large"))?;
        for _ in 0..tensor_count {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            if n_dims > MAX_TENSOR_DIMS {
                return Err(invalid(format!(
                    "gguf tensor {name} has too many dimensions"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(usize::try_from(cur.u64()?).map_err(|_| invalid("gguf dim overflow"))?);
            }
            let ggml_type = cur.u32()?;
            let offset =
                usize::try_from(cur.u64()?).map_err(|_| invalid("gguf tensor offset overflow"))?;
            infos.insert(
                name,
                TensorInfo {
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        // Some trimmed checkpoints keep the old `context_length` metadata
        // while the position table itself is shorter. The table's row count
        // is the real limit, so trust it for GPT-2.
        if cfg.arch == Arch::Gpt2
            && let Some(info) = infos.get("position_embd.weight")
            && info.dims.len() == 2
            && info.dims[0] == cfg.n_embd
            && info.dims[1] != cfg.n_positions
        {
            cfg.n_positions = info.dims[1];
            checked_config(&cfg)?;
        }

        let data_start = cur
            .pos
            .div_ceil(alignment)
            .checked_mul(alignment)
            .ok_or_else(|| invalid("gguf tensor section offset overflow"))?;
        if data_start > bytes.len() {
            return Err(invalid("truncated gguf tensor section"));
        }
        let tensor_data = &bytes[data_start..];
        // Overlapping tensors would let a tiny file expand into many gigabytes
        // of decoded weights. Verify all tensor spans before decoding any.
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(infos.len());
        for (name, info) in &infos {
            let n_elems = info.dims.iter().try_fold(1usize, |acc, &d| {
                acc.checked_mul(d)
                    .ok_or_else(|| invalid(format!("gguf tensor {name} shape overflow")))
            })?;
            let (block_elems, block_bytes) = ggml_type_layout(info.ggml_type)?;
            if !n_elems.is_multiple_of(block_elems) {
                return Err(invalid(format!(
                    "tensor element count {n_elems} not divisible by block size {block_elems}"
                )));
            }
            let need = (n_elems / block_elems)
                .checked_mul(block_bytes)
                .ok_or_else(|| invalid("gguf tensor byte size overflow"))?;
            let end = info
                .offset
                .checked_add(need)
                .ok_or_else(|| invalid(format!("gguf tensor {name} offset overflow")))?;
            if end > tensor_data.len() {
                return Err(invalid(format!("truncated gguf tensor {name}")));
            }
            spans.push((info.offset, end));
        }
        spans.sort_unstable();
        if spans.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(invalid("overlapping gguf tensors"));
        }

        let mut flat: Vec<f32> = Vec::new();
        let mut push_aligned = |vals: &[f32]| -> R {
            let start = flat.len();
            flat.extend_from_slice(vals);
            flat.resize(flat.len().div_ceil(16) * 16, 0.0);
            start..start + vals.len()
        };

        // `expected` lists GGUF dims in order `[ne0, ne1, ...]` (ne0 innermost).
        let read_tensor =
            |name: &str, expected: &[usize], transpose: bool| -> io::Result<Vec<f32>> {
                let info = infos
                    .get(name)
                    .ok_or_else(|| invalid(format!("missing gguf tensor {name}")))?;
                if info.dims != expected {
                    return Err(invalid(format!(
                        "gguf tensor {name} has shape {:?}, expected {expected:?}",
                        info.dims
                    )));
                }
                let n_elems = info.dims.iter().try_fold(1usize, |acc, &d| {
                    acc.checked_mul(d)
                        .ok_or_else(|| invalid("gguf tensor shape overflow"))
                })?;
                let raw = tensor_data
                    .get(info.offset..)
                    .ok_or_else(|| invalid(format!("gguf tensor {name} offset out of range")))?;
                let vals = dequantize(raw, info.ggml_type, n_elems)?;
                if transpose {
                    if info.dims.len() != 2 {
                        return Err(invalid(format!("expected 2D gguf tensor {name}")));
                    }
                    // GGUF dims are [ne0, ne1] where ne0 is the contiguous inner
                    // dimension, so memory layout is row-major [ne1, ne0].
                    Ok(transpose_2d(&vals, info.dims[1], info.dims[0]))
                } else {
                    Ok(vals)
                }
            };

        let try_native_weight =
            |name: &str, k: usize, n: usize| -> io::Result<Option<WeightMatrix>> {
                let info = infos
                    .get(name)
                    .ok_or_else(|| invalid(format!("missing gguf tensor {name}")))?;
                if info.dims != [k, n] {
                    return Err(invalid(format!(
                        "gguf tensor {name} has shape {:?}, expected [{k}, {n}]",
                        info.dims
                    )));
                }
                let abs_off = data_start
                    .checked_add(info.offset)
                    .ok_or_else(|| invalid(format!("gguf tensor {name} offset overflow")))?;
                if info.ggml_type == GGML_TYPE_IQ4_XS && k.is_multiple_of(IQ4_XS_BLOCK_ELEMS) {
                    let len = Iq4XsMatrix::expected_bytes(k, n)
                        .ok_or_else(|| invalid(format!("gguf tensor {name} size overflow")))?;
                    let raw = source.slice_raw(abs_off, len)?;
                    let mat = Iq4XsMatrix::from_raw(k, n, raw)
                        .ok_or_else(|| invalid(format!("invalid IQ4_XS tensor {name}")))?;
                    return Ok(Some(WeightMatrix::Iq4Xs(mat)));
                }
                if info.ggml_type == GGML_TYPE_Q8_0 && k.is_multiple_of(Q8_0_BLOCK_ELEMS) {
                    let len = Q8_0Matrix::expected_bytes(k, n)
                        .ok_or_else(|| invalid(format!("gguf tensor {name} size overflow")))?;
                    let raw = source.slice_raw(abs_off, len)?;
                    let mat = Q8_0Matrix::from_raw(k, n, raw)
                        .ok_or_else(|| invalid(format!("invalid Q8_0 tensor {name}")))?;
                    return Ok(Some(WeightMatrix::Q8_0(mat)));
                }
                Ok(None)
            };

        let try_native_concat =
            |parts: &[(&str, usize, usize)]| -> io::Result<Option<WeightMatrix>> {
                let Some(&(_, k, _)) = parts.first() else {
                    return Ok(None);
                };
                let mut gtype = None;
                let mut total_n = 0usize;
                let mut spans = Vec::with_capacity(parts.len());
                for &(name, pk, pn) in parts {
                    if pk != k {
                        return Ok(None);
                    }
                    let info = infos
                        .get(name)
                        .ok_or_else(|| invalid(format!("missing gguf tensor {name}")))?;
                    if info.dims != [pk, pn] {
                        return Err(invalid(format!(
                            "gguf tensor {name} has shape {:?}, expected [{pk}, {pn}]",
                            info.dims
                        )));
                    }
                    let t = info.ggml_type;
                    if let Some(prev) = gtype {
                        if prev != t {
                            return Ok(None);
                        }
                    } else {
                        gtype = Some(t);
                    }
                    let len = match t {
                        GGML_TYPE_IQ4_XS if k.is_multiple_of(IQ4_XS_BLOCK_ELEMS) => {
                            Iq4XsMatrix::expected_bytes(k, pn)
                        }
                        GGML_TYPE_Q8_0 if k.is_multiple_of(Q8_0_BLOCK_ELEMS) => {
                            Q8_0Matrix::expected_bytes(k, pn)
                        }
                        _ => return Ok(None),
                    }
                    .ok_or_else(|| invalid(format!("gguf tensor {name} size overflow")))?;
                    let abs_off = data_start
                        .checked_add(info.offset)
                        .ok_or_else(|| invalid(format!("gguf tensor {name} offset overflow")))?;
                    let end = abs_off
                        .checked_add(len)
                        .ok_or_else(|| invalid(format!("gguf tensor {name} offset overflow")))?;
                    if end > bytes.len() {
                        return Err(invalid(format!("truncated gguf tensor {name}")));
                    }
                    spans.push((abs_off, end));
                    total_n = total_n
                        .checked_add(pn)
                        .ok_or_else(|| invalid("gguf concatenated tensor size overflow"))?;
                }
                let total_bytes: usize = spans.iter().map(|(s, e)| e - s).sum();
                let mut merged = Vec::new();
                merged
                    .try_reserve_exact(total_bytes)
                    .map_err(|_| invalid("gguf concatenated tensor too large"))?;
                for (s, e) in spans {
                    merged.extend_from_slice(&bytes[s..e]);
                }
                let raw = RawBytes::Owned(Arc::from(merged));
                match gtype {
                    Some(GGML_TYPE_IQ4_XS) => Iq4XsMatrix::from_raw(k, total_n, raw)
                        .map(|m| Some(WeightMatrix::Iq4Xs(m)))
                        .ok_or_else(|| invalid("invalid concatenated IQ4_XS tensor")),
                    Some(GGML_TYPE_Q8_0) => Q8_0Matrix::from_raw(k, total_n, raw)
                        .map(|m| Some(WeightMatrix::Q8_0(m)))
                        .ok_or_else(|| invalid("invalid concatenated Q8_0 tensor")),
                    _ => Ok(None),
                }
            };

        let (v, e) = (cfg.vocab_size, cfg.n_embd);
        let mut wte_f32_vals: Option<Vec<f32>> = None;
        let wte_info = infos
            .get("token_embd.weight")
            .ok_or_else(|| invalid("missing gguf tensor token_embd.weight"))?;
        let wte = if wte_info.dims == [e, v]
            && wte_info.ggml_type == GGML_TYPE_Q8_0
            && e.is_multiple_of(Q8_0_BLOCK_ELEMS)
        {
            let abs_off = data_start
                .checked_add(wte_info.offset)
                .ok_or_else(|| invalid("gguf tensor token_embd.weight offset overflow"))?;
            let len = Q8_0Matrix::expected_bytes(e, v)
                .ok_or_else(|| invalid("gguf tensor token_embd.weight size overflow"))?;
            let raw = source.slice_raw(abs_off, len)?;
            let mat = Q8_0Matrix::from_raw(e, v, raw)
                .ok_or_else(|| invalid("invalid Q8_0 tensor token_embd.weight"))?;
            EmbeddingTable::Q8_0(mat)
        } else {
            let vals = read_tensor("token_embd.weight", &[e, v], false)?;
            let r = push_aligned(&vals);
            wte_f32_vals = Some(vals);
            EmbeddingTable::F32(r)
        };
        let wpe = if cfg.arch == Arch::Gpt2 {
            let wpe_vals = read_tensor("position_embd.weight", &[e, cfg.n_positions], false)?;
            push_aligned(&wpe_vals)
        } else {
            0..0
        };

        let tensors_per_layer = if cfg.arch == Arch::Llama { 9 } else { 12 };
        let max_layers = infos.len() / tensors_per_layer;
        if cfg.n_layer > max_layers {
            return Err(invalid(format!(
                "gguf block_count {} exceeds available tensors ({})",
                cfg.n_layer,
                infos.len()
            )));
        }
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(cfg.n_layer)
            .map_err(|_| invalid("gguf block_count too large"))?;
        let mut layer_weights: Vec<WeightMatrix> = Vec::with_capacity(cfg.n_layer * 4);
        let (lnf_w, lnf_b) = match cfg.arch {
            Arch::Gpt2 => {
                let n_ff = cfg.n_ff;
                for i in 0..cfg.n_layer {
                    let ln1_w = push_aligned(&read_tensor(
                        &format!("blk.{i}.attn_norm.weight"),
                        &[e],
                        false,
                    )?);
                    let ln1_b = push_aligned(&read_tensor(
                        &format!("blk.{i}.attn_norm.bias"),
                        &[e],
                        false,
                    )?);
                    let load_2d = |name: String,
                                   k: usize,
                                   n: usize,
                                   push: &mut dyn FnMut(&[f32]) -> R,
                                   out: &mut Vec<WeightMatrix>|
                     -> io::Result<R> {
                        if let Some(mat) = try_native_weight(&name, k, n)? {
                            out.push(mat);
                            Ok(0..0)
                        } else {
                            let vals = read_tensor(&name, &[k, n], true)?;
                            let r = push(&vals);
                            out.push(WeightMatrix::Q8(Q8Matrix::from_f32(&vals, k, n)));
                            Ok(r)
                        }
                    };
                    let attn_w = load_2d(
                        format!("blk.{i}.attn_qkv.weight"),
                        e,
                        3 * e,
                        &mut push_aligned,
                        &mut layer_weights,
                    )?;
                    let attn_b = push_aligned(&read_tensor(
                        &format!("blk.{i}.attn_qkv.bias"),
                        &[3 * e],
                        false,
                    )?);
                    let proj_w = load_2d(
                        format!("blk.{i}.attn_output.weight"),
                        e,
                        e,
                        &mut push_aligned,
                        &mut layer_weights,
                    )?;
                    let proj_b = push_aligned(&read_tensor(
                        &format!("blk.{i}.attn_output.bias"),
                        &[e],
                        false,
                    )?);
                    let ln2_w = push_aligned(&read_tensor(
                        &format!("blk.{i}.ffn_norm.weight"),
                        &[e],
                        false,
                    )?);
                    let ln2_b = push_aligned(&read_tensor(
                        &format!("blk.{i}.ffn_norm.bias"),
                        &[e],
                        false,
                    )?);
                    let fc_w = load_2d(
                        format!("blk.{i}.ffn_up.weight"),
                        e,
                        n_ff,
                        &mut push_aligned,
                        &mut layer_weights,
                    )?;
                    let fc_b = push_aligned(&read_tensor(
                        &format!("blk.{i}.ffn_up.bias"),
                        &[n_ff],
                        false,
                    )?);
                    let fc2_w = load_2d(
                        format!("blk.{i}.ffn_down.weight"),
                        n_ff,
                        e,
                        &mut push_aligned,
                        &mut layer_weights,
                    )?;
                    let fc2_b = push_aligned(&read_tensor(
                        &format!("blk.{i}.ffn_down.bias"),
                        &[e],
                        false,
                    )?);
                    let ranges = [
                        ln1_w, ln1_b, attn_w, attn_b, proj_w, proj_b, ln2_w, ln2_b, fc_w, fc_b,
                        fc2_w, fc2_b,
                    ];
                    layers.push(layer_from(&ranges));
                }
                let lnf_w = push_aligned(&read_tensor("output_norm.weight", &[e], false)?);
                let lnf_b = push_aligned(&read_tensor("output_norm.bias", &[e], false)?);
                (lnf_w, lnf_b)
            }
            Arch::Llama => {
                let kv_dim = cfg.kv_dim();
                let qkv_dim = cfg.qkv_dim();
                let n_ff = cfg.n_ff;
                for i in 0..cfg.n_layer {
                    let ln1_w = push_aligned(&read_tensor(
                        &format!("blk.{i}.attn_norm.weight"),
                        &[e],
                        false,
                    )?);
                    let q_name = format!("blk.{i}.attn_q.weight");
                    let k_name = format!("blk.{i}.attn_k.weight");
                    let v_name = format!("blk.{i}.attn_v.weight");
                    let attn_w = if let Some(mat) = try_native_concat(&[
                        (&q_name, e, e),
                        (&k_name, e, kv_dim),
                        (&v_name, e, kv_dim),
                    ])? {
                        layer_weights.push(mat);
                        0..0
                    } else {
                        let q = read_tensor(&q_name, &[e, e], true)?;
                        let k = read_tensor(&k_name, &[e, kv_dim], true)?;
                        let v_t = read_tensor(&v_name, &[e, kv_dim], true)?;
                        let mut qkv = Vec::with_capacity(e * qkv_dim);
                        for r in 0..e {
                            qkv.extend_from_slice(&q[r * e..(r + 1) * e]);
                            qkv.extend_from_slice(&k[r * kv_dim..(r + 1) * kv_dim]);
                            qkv.extend_from_slice(&v_t[r * kv_dim..(r + 1) * kv_dim]);
                        }
                        let r = push_aligned(&qkv);
                        layer_weights.push(WeightMatrix::Q8(Q8Matrix::from_f32(&qkv, e, qkv_dim)));
                        r
                    };
                    let proj_name = format!("blk.{i}.attn_output.weight");
                    let proj_w = if let Some(mat) = try_native_weight(&proj_name, e, e)? {
                        layer_weights.push(mat);
                        0..0
                    } else {
                        let proj_vals = read_tensor(&proj_name, &[e, e], true)?;
                        let r = push_aligned(&proj_vals);
                        layer_weights.push(WeightMatrix::Q8(Q8Matrix::from_f32(&proj_vals, e, e)));
                        r
                    };
                    let ln2_w = push_aligned(&read_tensor(
                        &format!("blk.{i}.ffn_norm.weight"),
                        &[e],
                        false,
                    )?);
                    let gate_name = format!("blk.{i}.ffn_gate.weight");
                    let up_name = format!("blk.{i}.ffn_up.weight");
                    let fc_w = if let Some(mat) =
                        try_native_concat(&[(&gate_name, e, n_ff), (&up_name, e, n_ff)])?
                    {
                        layer_weights.push(mat);
                        0..0
                    } else {
                        let gate = read_tensor(&gate_name, &[e, n_ff], true)?;
                        let up = read_tensor(&up_name, &[e, n_ff], true)?;
                        let mut gate_up = Vec::with_capacity(e * 2 * n_ff);
                        for r in 0..e {
                            gate_up.extend_from_slice(&gate[r * n_ff..(r + 1) * n_ff]);
                            gate_up.extend_from_slice(&up[r * n_ff..(r + 1) * n_ff]);
                        }
                        let r = push_aligned(&gate_up);
                        layer_weights.push(WeightMatrix::Q8(Q8Matrix::from_f32(
                            &gate_up,
                            e,
                            2 * n_ff,
                        )));
                        r
                    };
                    let fc2_name = format!("blk.{i}.ffn_down.weight");
                    let fc2_w = if let Some(mat) = try_native_weight(&fc2_name, n_ff, e)? {
                        layer_weights.push(mat);
                        0..0
                    } else {
                        let fc2_vals = read_tensor(&fc2_name, &[n_ff, e], true)?;
                        let r = push_aligned(&fc2_vals);
                        layer_weights
                            .push(WeightMatrix::Q8(Q8Matrix::from_f32(&fc2_vals, n_ff, e)));
                        r
                    };
                    let ranges = [
                        ln1_w,
                        0..0,
                        attn_w,
                        0..0,
                        proj_w,
                        0..0,
                        ln2_w,
                        0..0,
                        fc_w,
                        0..0,
                        fc2_w,
                        0..0,
                    ];
                    layers.push(layer_from(&ranges));
                }
                let lnf_w = push_aligned(&read_tensor("output_norm.weight", &[e], false)?);
                (lnf_w, 0..0)
            }
        };

        if infos.contains_key("output.bias") {
            return Err(invalid(
                "gguf models with output.bias are not supported by the SWZ format",
            ));
        }
        // Untied models carry a separate LM head with the same `{n_embd,
        // n_vocab}` layout as the token embedding; tied models omit it.
        let (wte_t, wte_t_w) = if infos.contains_key("output.weight") {
            if let Some(mat) = try_native_weight("output.weight", e, v)? {
                (0..0, mat)
            } else {
                let vals = read_tensor("output.weight", &[e, v], true)?;
                let r = push_aligned(&vals);
                (r, WeightMatrix::Q8(Q8Matrix::from_f32(&vals, e, v)))
            }
        } else {
            match (&wte, wte_f32_vals.as_deref()) {
                (EmbeddingTable::Q8_0(mat), _) => (0..0, WeightMatrix::Q8_0(mat.clone())),
                (EmbeddingTable::F32(_), Some(wte_vals)) => {
                    let vals = transpose_2d(wte_vals, v, e);
                    let r = push_aligned(&vals);
                    (r, WeightMatrix::Q8(Q8Matrix::from_f32(&vals, e, v)))
                }
                (EmbeddingTable::F32(_), None) => {
                    return Err(invalid("gguf token embedding values are missing"));
                }
            }
        };

        let mut weights = Vec::with_capacity(1 + layer_weights.len());
        weights.push(wte_t_w);
        weights.extend(layer_weights);

        let mut vocab_map = serde_json::Map::with_capacity(tokens.len());
        for (idx, tok) in tokens.into_iter().enumerate() {
            vocab_map.insert(tok, serde_json::Value::from(idx));
        }
        let vocab_json = serde_json::to_string(&serde_json::Value::Object(vocab_map))
            .map_err(|e| invalid(e.to_string()))?;
        let mut merges_txt = String::from("#version: 0.2\n");
        for line in merges {
            merges_txt.push_str(&line);
            merges_txt.push('\n');
        }

        let model = Self::build_weights(
            ModelParts {
                cfg,
                store: Store::Owned(flat),
                wte,
                wte_t,
                wpe,
                layers,
                lnf_w,
                lnf_b,
            },
            weights,
        );
        Ok((model, vocab_json, merges_txt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_str(buf, k);
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        push_str(buf, v);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_str(buf, k);
        buf.extend_from_slice(&META_U32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_kv_str_arr(buf: &mut Vec<u8>, k: &str, items: &[&str]) {
        push_str(buf, k);
        buf.extend_from_slice(&META_ARRAY.to_le_bytes());
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
            push_str(buf, s);
        }
    }

    const E: usize = 4;
    const H: usize = 2;
    const L: usize = 1;
    const P: usize = 8;
    const V: usize = 4;

    fn base_tensors() -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
        let (e, p, v) = (E, P, V);
        vec![
            ("token_embd.weight", vec![e, v], vec![0.1; v * e]),
            ("position_embd.weight", vec![e, p], vec![0.05; p * e]),
            ("blk.0.attn_norm.weight", vec![e], vec![1.0; e]),
            ("blk.0.attn_norm.bias", vec![e], vec![0.0; e]),
            (
                "blk.0.attn_qkv.weight",
                vec![e, 3 * e],
                vec![0.02; 3 * e * e],
            ),
            ("blk.0.attn_qkv.bias", vec![3 * e], vec![0.0; 3 * e]),
            ("blk.0.attn_output.weight", vec![e, e], vec![0.02; e * e]),
            ("blk.0.attn_output.bias", vec![e], vec![0.0; e]),
            ("blk.0.ffn_norm.weight", vec![e], vec![1.0; e]),
            ("blk.0.ffn_norm.bias", vec![e], vec![0.0; e]),
            ("blk.0.ffn_up.weight", vec![e, 4 * e], vec![0.02; 4 * e * e]),
            ("blk.0.ffn_up.bias", vec![4 * e], vec![0.0; 4 * e]),
            (
                "blk.0.ffn_down.weight",
                vec![4 * e, e],
                vec![0.02; e * 4 * e],
            ),
            ("blk.0.ffn_down.bias", vec![e], vec![0.0; e]),
            ("output_norm.weight", vec![e], vec![1.0; e]),
            ("output_norm.bias", vec![e], vec![0.0; e]),
        ]
    }

    fn build_gguf(tensor_specs: &[(&str, Vec<usize>, Vec<f32>)], head_count: u32) -> Vec<u8> {
        build_gguf_full(tensor_specs, head_count, None, P)
    }

    fn build_gguf_full(
        tensor_specs: &[(&str, Vec<usize>, Vec<f32>)],
        head_count: u32,
        n_ff: Option<usize>,
        context_length: usize,
    ) -> Vec<u8> {
        let (e, l) = (E, L);
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&(tensor_specs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(7 + u64::from(n_ff.is_some())).to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", "gpt2");
        push_kv_u32(&mut buf, "gpt2.embedding_length", e as u32);
        push_kv_u32(&mut buf, "gpt2.attention.head_count", head_count);
        push_kv_u32(&mut buf, "gpt2.block_count", l as u32);
        push_kv_u32(&mut buf, "gpt2.context_length", context_length as u32);
        if let Some(n_ff) = n_ff {
            push_kv_u32(&mut buf, "gpt2.feed_forward_length", n_ff as u32);
        }
        push_kv_str_arr(&mut buf, "tokenizer.ggml.tokens", &["a", "b", "ab", "</s>"]);
        push_kv_str_arr(&mut buf, "tokenizer.ggml.merges", &["a b"]);

        let mut data_section = Vec::new();
        for (name, dims, vals) in tensor_specs {
            let offset = data_section.len();
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
            buf.extend_from_slice(&(offset as u64).to_le_bytes());
            for &f in vals {
                data_section.extend_from_slice(&f.to_le_bytes());
            }
            data_section.resize(data_section.len().div_ceil(32) * 32, 0);
        }
        buf.resize(buf.len().div_ceil(32) * 32, 0);
        buf.extend_from_slice(&data_section);
        buf
    }

    #[test]
    fn loads_minimal_gpt2_gguf_and_packs_to_swz() {
        let buf = build_gguf(&base_tensors(), H as u32);
        let (model, vocab, merges) = Model::load_gguf_bytes(&buf).unwrap();
        assert_eq!(model.cfg.n_embd, E);
        assert_eq!(model.cfg.n_head, H);
        assert_eq!(model.cfg.n_layer, L);
        assert_eq!(model.cfg.vocab_size, V);
        // Tied model: the LM head is the transposed token embedding.
        let d = model.store.data();
        assert!(
            d[model.wte_t.clone()]
                .iter()
                .all(|&x| (x - 0.1).abs() < 1e-6)
        );
        assert!(vocab.contains("\"ab\":2"));
        assert!(merges.contains("a b"));

        // Verify Q8_0 dequantization helper too.
        let mut q8_block = [0u8; 34];
        q8_block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // f16 1.0
        for i in 0..32 {
            q8_block[2 + i] = (i as i8 - 16) as u8;
        }
        let deq = dequantize(&q8_block, GGML_TYPE_Q8_0, 32).unwrap();
        assert!((deq[0] - (-16.0)).abs() < 1e-4);
        assert!((deq[16] - 0.0).abs() < 1e-4);
        assert!((deq[31] - 15.0).abs() < 1e-4);
    }

    #[test]
    fn dequantizes_iq4_xs_blocks() {
        const LEVELS: [i8; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let mut block = [0u8; 136];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // f16 1.0
        block[2..4].copy_from_slice(&2u16.to_le_bytes()); // ib0 scale high bits = 2
        block[4] = 0x21; // ib0 low = 1, ib1 low = 2
        for i in 0..128 {
            let j = (i % 16) as u8;
            block[8 + i] = j | ((15 - j) << 4);
        }
        let deq = dequantize(&block, GGML_TYPE_IQ4_XS, 256).unwrap();
        // ib0: ls = 1 | (2 << 4) = 33, dl = 1.
        for j in 0..16 {
            assert_eq!(deq[j], f32::from(LEVELS[j]));
            assert_eq!(deq[j + 16], f32::from(LEVELS[15 - j]));
        }
        // ib1: ls = 2, dl = -30; ib2: ls = 0, dl = -32.
        assert_eq!(deq[32], -30.0 * f32::from(LEVELS[0]));
        assert_eq!(deq[64], -32.0 * f32::from(LEVELS[0]));
    }

    #[test]
    fn loads_gpt2_with_pruned_ffn_and_trimmed_positions() {
        let n_ff = 2 * E;
        let specs = vec![
            ("token_embd.weight", vec![E, V], vec![0.1; V * E]),
            ("position_embd.weight", vec![E, P], vec![0.05; P * E]),
            ("blk.0.attn_norm.weight", vec![E], vec![1.0; E]),
            ("blk.0.attn_norm.bias", vec![E], vec![0.0; E]),
            (
                "blk.0.attn_qkv.weight",
                vec![E, 3 * E],
                vec![0.02; 3 * E * E],
            ),
            ("blk.0.attn_qkv.bias", vec![3 * E], vec![0.0; 3 * E]),
            ("blk.0.attn_output.weight", vec![E, E], vec![0.02; E * E]),
            ("blk.0.attn_output.bias", vec![E], vec![0.0; E]),
            ("blk.0.ffn_norm.weight", vec![E], vec![1.0; E]),
            ("blk.0.ffn_norm.bias", vec![E], vec![0.0; E]),
            ("blk.0.ffn_up.weight", vec![E, n_ff], vec![0.02; E * n_ff]),
            ("blk.0.ffn_up.bias", vec![n_ff], vec![0.0; n_ff]),
            ("blk.0.ffn_down.weight", vec![n_ff, E], vec![0.02; n_ff * E]),
            ("blk.0.ffn_down.bias", vec![E], vec![0.0; E]),
            ("output_norm.weight", vec![E], vec![1.0; E]),
            ("output_norm.bias", vec![E], vec![0.0; E]),
        ];
        // The metadata still advertises twice the real position table.
        let buf = build_gguf_full(&specs, H as u32, Some(n_ff), 2 * P);
        let (model, vocab, merges) = Model::load_gguf_bytes(&buf).unwrap();
        assert_eq!(model.cfg.n_ff, n_ff);
        assert_eq!(model.cfg.n_positions, P);
        let mut cache = model.new_cache();
        let logits = model.forward(&[0, 1, 2], &mut cache, false);
        assert_eq!(logits.len(), V);
        assert!(logits.iter().all(|x| x.is_finite()));

        let swz_path =
            std::env::temp_dir().join(format!("sweet-zenz-ffn-test-{}.swz", std::process::id()));
        model
            .pack(&vocab, &merges, &swz_path)
            .expect("pack ffn swz");
        let (packed, _, _) = Model::load_packed(&swz_path, None).expect("load ffn swz");
        let _ = std::fs::remove_file(&swz_path);
        assert_eq!(packed.cfg.n_ff, n_ff);
        assert_eq!(packed.cfg.n_positions, P);
        let mut packed_cache = packed.new_cache();
        assert_eq!(packed.forward(&[0, 1, 2], &mut packed_cache, false), logits);
    }

    #[test]
    fn loads_native_iq4_xs_and_q8_0_gguf_and_packs_to_compact_swzenz02() {
        // E=256 (one IQ4_XS super-block, 8 Q8_0 blocks), n_ff=256, V=4, P=4, H=4, L=1.
        const QE: usize = 256;
        const QFF: usize = 256;
        const QV: usize = 4;
        const QP: usize = 4;
        const QH: u32 = 4;

        let make_q8_0 = |k: usize, n: usize, seed: u8| -> Vec<u8> {
            let blocks = (k / 32) * n;
            let mut out = vec![0u8; blocks * 34];
            for b in 0..blocks {
                let off = b * 34;
                // f16 0.015625 (2^-6) = 0x2400
                out[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes());
                for t in 0..32 {
                    out[off + 2 + t] = (((b + t + usize::from(seed)) % 15) as i8 - 7) as u8;
                }
            }
            out
        };
        let make_iq4_xs = |k: usize, n: usize, seed: u8| -> Vec<u8> {
            let blocks = (k / 256) * n;
            let mut out = vec![0u8; blocks * 136];
            for b in 0..blocks {
                let off = b * 136;
                // f16 0.0009765625 (2^-10) = 0x1400
                out[off..off + 2].copy_from_slice(&0x1400u16.to_le_bytes());
                out[off + 2..off + 4].copy_from_slice(&0x5555u16.to_le_bytes());
                out[off + 4..off + 8].copy_from_slice(&[0x33, 0x33, 0x33, 0x33]);
                for t in 0..128 {
                    let lo = ((b + t + usize::from(seed)) & 0x0f) as u8;
                    let hi = ((b * 3 + t + usize::from(seed)) & 0x0f) as u8;
                    out[off + 8 + t] = lo | (hi << 4);
                }
            }
            out
        };
        let f32_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

        let raw_specs: Vec<(&str, Vec<usize>, u32, Vec<u8>)> = vec![
            (
                "token_embd.weight",
                vec![QE, QV],
                GGML_TYPE_Q8_0,
                make_q8_0(QE, QV, 1),
            ),
            (
                "position_embd.weight",
                vec![QE, QP],
                GGML_TYPE_F32,
                f32_bytes(&vec![0.02; QP * QE]),
            ),
            (
                "blk.0.attn_norm.weight",
                vec![QE],
                GGML_TYPE_F32,
                f32_bytes(&vec![1.0; QE]),
            ),
            (
                "blk.0.attn_norm.bias",
                vec![QE],
                GGML_TYPE_F32,
                f32_bytes(&vec![0.0; QE]),
            ),
            (
                "blk.0.attn_qkv.weight",
                vec![QE, 3 * QE],
                GGML_TYPE_IQ4_XS,
                make_iq4_xs(QE, 3 * QE, 2),
            ),
            (
                "blk.0.attn_qkv.bias",
                vec![3 * QE],
                GGML_TYPE_F32,
                f32_bytes(&vec![0.0; 3 * QE]),
            ),
            (
                "blk.0.attn_output.weight",
                vec![QE, QE],
                GGML_TYPE_IQ4_XS,
                make_iq4_xs(QE, QE, 3),
            ),
            (
                "blk.0.attn_output.bias",
                vec![QE],
                GGML_TYPE_F32,
                f32_bytes(&vec![0.0; QE]),
            ),
            (
                "blk.0.ffn_norm.weight",
                vec![QE],
                GGML_TYPE_F32,
                f32_bytes(&vec![1.0; QE]),
            ),
            (
                "blk.0.ffn_norm.bias",
                vec![QE],
                GGML_TYPE_F32,
                f32_bytes(&vec![0.0; QE]),
            ),
            (
                "blk.0.ffn_up.weight",
                vec![QE, QFF],
                GGML_TYPE_IQ4_XS,
                make_iq4_xs(QE, QFF, 4),
            ),
            (
                "blk.0.ffn_up.bias",
                vec![QFF],
                GGML_TYPE_F32,
                f32_bytes(&vec![0.0; QFF]),
            ),
            (
                "blk.0.ffn_down.weight",
                vec![QFF, QE],
                GGML_TYPE_IQ4_XS,
                make_iq4_xs(QFF, QE, 5),
            ),
            (
                "blk.0.ffn_down.bias",
                vec![QE],
                GGML_TYPE_F32,
                f32_bytes(&vec![0.0; QE]),
            ),
            (
                "output_norm.weight",
                vec![QE],
                GGML_TYPE_F32,
                f32_bytes(&vec![1.0; QE]),
            ),
            (
                "output_norm.bias",
                vec![QE],
                GGML_TYPE_F32,
                f32_bytes(&vec![0.0; QE]),
            ),
        ];

        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(raw_specs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        push_str(&mut buf, "gpt2");
        for (k, v) in [
            ("gpt2.embedding_length", QE as u32),
            ("gpt2.attention.head_count", QH),
            ("gpt2.feed_forward_length", QFF as u32),
            ("gpt2.block_count", 1u32),
            ("gpt2.context_length", QP as u32),
        ] {
            push_str(&mut buf, k);
            buf.extend_from_slice(&META_U32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&META_ARRAY.to_le_bytes());
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        buf.extend_from_slice(&(QV as u64).to_le_bytes());
        for tok in ["a", "b", "ab", "</s>"] {
            push_str(&mut buf, tok);
        }
        push_str(&mut buf, "tokenizer.ggml.merges");
        buf.extend_from_slice(&META_ARRAY.to_le_bytes());
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut buf, "a b");

        let mut data_section = Vec::new();
        for (name, dims, gtype, raw) in &raw_specs {
            let off = data_section.len();
            data_section.extend_from_slice(raw);
            let pad = (32 - data_section.len() % 32) % 32;
            data_section.resize(data_section.len() + pad, 0);
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&gtype.to_le_bytes());
            buf.extend_from_slice(&(off as u64).to_le_bytes());
        }
        let pad = (32 - buf.len() % 32) % 32;
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&data_section);

        let (model, vocab, merges) = Model::load_gguf_bytes(&buf).expect("load native iq4_xs gguf");
        assert!(matches!(model.wte, EmbeddingTable::Q8_0(_)));
        assert!(matches!(model.wte_t_w, WeightMatrix::Q8_0(_)));
        assert!(matches!(
            model.weight_layers[0].attn_w,
            WeightMatrix::Iq4Xs(_)
        ));
        assert!(matches!(
            model.weight_layers[0].fc2_w,
            WeightMatrix::Iq4Xs(_)
        ));

        let mut cache = model.new_cache();
        let logits = model.forward(&[0, 1, 2], &mut cache, false);
        assert_eq!(logits.len(), QV);
        assert!(logits.iter().all(|x| x.is_finite()));

        let swz_path =
            std::env::temp_dir().join(format!("sweet-zenz-iq4xs-v2-{}.swz", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("sweet-zenz-iq4xs-v2-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);
        model
            .pack(&vocab, &merges, &swz_path)
            .expect("pack swzenz02");
        let swz_bytes = std::fs::read(&swz_path).unwrap();
        assert_eq!(&swz_bytes[..8], b"SWZENZ02");
        // Compact: must be well below the F32 equivalent (~1.6 MiB for 6 * 256*256 * 4).
        assert!(
            swz_bytes.len() < 300_000,
            "unexpectedly large SWZENZ02: {}",
            swz_bytes.len()
        );

        let (packed, _, _) =
            Model::load_packed(&swz_path, Some(&cache_dir)).expect("load swzenz02");
        // SWZENZ02 must not create a Q8 cache directory/file.
        assert!(!cache_dir.exists());
        let mut packed_cache = packed.new_cache();
        assert_eq!(packed.forward(&[0, 1, 2], &mut packed_cache, false), logits);
        let _ = std::fs::remove_file(&swz_path);
    }

    #[test]
    fn loads_native_q8_0_llama_gguf_and_packs_to_compact_swzenz02() {
        const LE: usize = 64;
        const LH: usize = 4;
        const LKVH: usize = 2;
        const LKV: usize = LKVH * (LE / LH); // 32
        const LFF: usize = 96;
        const LV: usize = 4;
        const LP: usize = 8;

        let make_q8_0 = |k: usize, n: usize, seed: u8| -> Vec<u8> {
            let blocks = (k / 32) * n;
            let mut out = vec![0u8; blocks * 34];
            for b in 0..blocks {
                let off = b * 34;
                out[off..off + 2].copy_from_slice(&0x2400u16.to_le_bytes()); // 2^-6
                for t in 0..32 {
                    out[off + 2 + t] = (((b * 3 + t + usize::from(seed)) % 15) as i8 - 7) as u8;
                }
            }
            out
        };
        let f32_bytes =
            |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

        let raw_specs: Vec<(&str, Vec<usize>, u32, Vec<u8>)> = vec![
            (
                "token_embd.weight",
                vec![LE, LV],
                GGML_TYPE_Q8_0,
                make_q8_0(LE, LV, 1),
            ),
            (
                "blk.0.attn_norm.weight",
                vec![LE],
                GGML_TYPE_F32,
                f32_bytes(&vec![1.0; LE]),
            ),
            (
                "blk.0.attn_q.weight",
                vec![LE, LE],
                GGML_TYPE_Q8_0,
                make_q8_0(LE, LE, 2),
            ),
            (
                "blk.0.attn_k.weight",
                vec![LE, LKV],
                GGML_TYPE_Q8_0,
                make_q8_0(LE, LKV, 3),
            ),
            (
                "blk.0.attn_v.weight",
                vec![LE, LKV],
                GGML_TYPE_Q8_0,
                make_q8_0(LE, LKV, 4),
            ),
            (
                "blk.0.attn_output.weight",
                vec![LE, LE],
                GGML_TYPE_Q8_0,
                make_q8_0(LE, LE, 5),
            ),
            (
                "blk.0.ffn_norm.weight",
                vec![LE],
                GGML_TYPE_F32,
                f32_bytes(&vec![1.0; LE]),
            ),
            (
                "blk.0.ffn_gate.weight",
                vec![LE, LFF],
                GGML_TYPE_Q8_0,
                make_q8_0(LE, LFF, 6),
            ),
            (
                "blk.0.ffn_up.weight",
                vec![LE, LFF],
                GGML_TYPE_Q8_0,
                make_q8_0(LE, LFF, 7),
            ),
            (
                "blk.0.ffn_down.weight",
                vec![LFF, LE],
                GGML_TYPE_Q8_0,
                make_q8_0(LFF, LE, 8),
            ),
            (
                "output_norm.weight",
                vec![LE],
                GGML_TYPE_F32,
                f32_bytes(&vec![1.0; LE]),
            ),
        ];

        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(raw_specs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&9u64.to_le_bytes());
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        push_str(&mut buf, "llama");
        for (k, v) in [
            ("llama.embedding_length", LE as u32),
            ("llama.attention.head_count", LH as u32),
            ("llama.attention.head_count_kv", LKVH as u32),
            ("llama.feed_forward_length", LFF as u32),
            ("llama.block_count", 1u32),
            ("llama.context_length", LP as u32),
        ] {
            push_str(&mut buf, k);
            buf.extend_from_slice(&META_U32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&META_ARRAY.to_le_bytes());
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        buf.extend_from_slice(&(LV as u64).to_le_bytes());
        for tok in ["a", "b", "ab", "</s>"] {
            push_str(&mut buf, tok);
        }
        push_str(&mut buf, "tokenizer.ggml.merges");
        buf.extend_from_slice(&META_ARRAY.to_le_bytes());
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut buf, "a b");

        let mut data_section = Vec::new();
        for (name, dims, gtype, raw) in &raw_specs {
            let off = data_section.len();
            data_section.extend_from_slice(raw);
            let pad = (32 - data_section.len() % 32) % 32;
            data_section.resize(data_section.len() + pad, 0);
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&gtype.to_le_bytes());
            buf.extend_from_slice(&(off as u64).to_le_bytes());
        }
        let pad = (32 - buf.len() % 32) % 32;
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&data_section);

        let (model, vocab, merges) = Model::load_gguf_bytes(&buf).expect("load native llama q8_0");
        assert!(matches!(model.wte, EmbeddingTable::Q8_0(_)));
        assert!(matches!(model.wte_t_w, WeightMatrix::Q8_0(_)));
        assert!(matches!(
            model.weight_layers[0].attn_w,
            WeightMatrix::Q8_0(_)
        ));
        assert!(matches!(
            model.weight_layers[0].proj_w,
            WeightMatrix::Q8_0(_)
        ));
        assert!(matches!(model.weight_layers[0].fc_w, WeightMatrix::Q8_0(_)));
        assert!(matches!(
            model.weight_layers[0].fc2_w,
            WeightMatrix::Q8_0(_)
        ));

        let mut cache = model.new_cache();
        let logits = model.forward(&[0, 1, 2], &mut cache, false);
        assert_eq!(logits.len(), LV);
        assert!(logits.iter().all(|x| x.is_finite()));

        let swz_path =
            std::env::temp_dir().join(format!("sweet-zenz-llama-q8-v2-{}.swz", std::process::id()));
        model
            .pack(&vocab, &merges, &swz_path)
            .expect("pack llama q8_0");
        let (packed, _, _) = Model::load_packed(&swz_path, None).expect("load llama q8_0 swz");
        let _ = std::fs::remove_file(&swz_path);
        let mut pcache = packed.new_cache();
        assert_eq!(packed.forward(&[0, 1, 2], &mut pcache, false), logits);
    }

    #[test]
    fn pack_q8_0_quantizes_f32_model_to_compact_swzenz02() {
        const QE: usize = 32;
        const QFF: usize = 64;
        const QV: usize = 4;
        const QP: usize = 4;
        const QH: u32 = 4;

        let f32_vals = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 7 + seed) % 23) as f32 - 11.0) * 0.02)
                .collect()
        };
        let specs: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("token_embd.weight", vec![QE, QV], f32_vals(QV * QE, 1)),
            ("position_embd.weight", vec![QE, QP], f32_vals(QP * QE, 2)),
            ("blk.0.attn_norm.weight", vec![QE], vec![1.0; QE]),
            ("blk.0.attn_norm.bias", vec![QE], vec![0.0; QE]),
            (
                "blk.0.attn_qkv.weight",
                vec![QE, 3 * QE],
                f32_vals(3 * QE * QE, 3),
            ),
            ("blk.0.attn_qkv.bias", vec![3 * QE], vec![0.0; 3 * QE]),
            (
                "blk.0.attn_output.weight",
                vec![QE, QE],
                f32_vals(QE * QE, 4),
            ),
            ("blk.0.attn_output.bias", vec![QE], vec![0.0; QE]),
            ("blk.0.ffn_norm.weight", vec![QE], vec![1.0; QE]),
            ("blk.0.ffn_norm.bias", vec![QE], vec![0.0; QE]),
            ("blk.0.ffn_up.weight", vec![QE, QFF], f32_vals(QE * QFF, 5)),
            ("blk.0.ffn_up.bias", vec![QFF], vec![0.0; QFF]),
            (
                "blk.0.ffn_down.weight",
                vec![QFF, QE],
                f32_vals(QFF * QE, 6),
            ),
            ("blk.0.ffn_down.bias", vec![QE], vec![0.0; QE]),
            ("output_norm.weight", vec![QE], vec![1.0; QE]),
            ("output_norm.bias", vec![QE], vec![0.0; QE]),
        ];
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(specs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        push_str(&mut buf, "gpt2");
        for (k, v) in [
            ("gpt2.embedding_length", QE as u32),
            ("gpt2.attention.head_count", QH),
            ("gpt2.feed_forward_length", QFF as u32),
            ("gpt2.block_count", 1u32),
            ("gpt2.context_length", QP as u32),
        ] {
            push_str(&mut buf, k);
            buf.extend_from_slice(&META_U32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&META_ARRAY.to_le_bytes());
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        buf.extend_from_slice(&(QV as u64).to_le_bytes());
        for tok in ["a", "b", "ab", "</s>"] {
            push_str(&mut buf, tok);
        }
        push_str(&mut buf, "tokenizer.ggml.merges");
        buf.extend_from_slice(&META_ARRAY.to_le_bytes());
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut buf, "a b");
        let mut data_section = Vec::new();
        for (name, dims, vals) in &specs {
            let off = data_section.len();
            for &v in vals {
                data_section.extend_from_slice(&v.to_le_bytes());
            }
            let pad = (32 - data_section.len() % 32) % 32;
            data_section.resize(data_section.len() + pad, 0);
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
            buf.extend_from_slice(&(off as u64).to_le_bytes());
        }
        let pad = (32 - buf.len() % 32) % 32;
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&data_section);

        let (model, vocab, merges) = Model::load_gguf_bytes(&buf).unwrap();
        let mut ref_cache = model.new_cache();
        let ref_logits = model.forward(&[0, 1, 2], &mut ref_cache, false);

        let swz_path = std::env::temp_dir().join(format!(
            "sweet-zenz-pack-q8-test-{}.swz",
            std::process::id()
        ));
        model
            .pack_q8_0(&vocab, &merges, &swz_path)
            .expect("pack_q8_0");
        let bytes = std::fs::read(&swz_path).unwrap();
        assert_eq!(&bytes[..8], b"SWZENZ02");
        let (packed, _, _) = Model::load_packed(&swz_path, None).expect("load packed q8_0");
        let _ = std::fs::remove_file(&swz_path);
        assert!(matches!(packed.wte, EmbeddingTable::Q8_0(_)));
        assert!(matches!(packed.wte_t_w, WeightMatrix::Q8_0(_)));
        assert!(matches!(
            packed.weight_layers[0].attn_w,
            WeightMatrix::Q8_0(_)
        ));
        let mut pcache = packed.new_cache();
        let q_logits = packed.forward(&[0, 1, 2], &mut pcache, false);
        for (a, b) in ref_logits.iter().zip(&q_logits) {
            assert!(
                (a - b).abs() < 0.05,
                "pack_q8_0 logits mismatch: {a} vs {b}"
            );
        }
    }

    #[test]
    fn q8_0_forward_matches_across_batch_sizes_and_kv_prefix() {
        const QE: usize = 32;
        const QFF: usize = 64;
        const QV: usize = 8;
        const QP: usize = 16;
        const QH: u32 = 4;

        let f32_vals = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 7 + seed) % 23) as f32 - 11.0) * 0.02)
                .collect()
        };
        let specs: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("token_embd.weight", vec![QE, QV], f32_vals(QV * QE, 1)),
            ("position_embd.weight", vec![QE, QP], f32_vals(QP * QE, 2)),
            ("blk.0.attn_norm.weight", vec![QE], vec![1.0; QE]),
            ("blk.0.attn_norm.bias", vec![QE], vec![0.0; QE]),
            (
                "blk.0.attn_qkv.weight",
                vec![QE, 3 * QE],
                f32_vals(3 * QE * QE, 3),
            ),
            ("blk.0.attn_qkv.bias", vec![3 * QE], vec![0.0; 3 * QE]),
            (
                "blk.0.attn_output.weight",
                vec![QE, QE],
                f32_vals(QE * QE, 4),
            ),
            ("blk.0.attn_output.bias", vec![QE], vec![0.0; QE]),
            ("blk.0.ffn_norm.weight", vec![QE], vec![1.0; QE]),
            ("blk.0.ffn_norm.bias", vec![QE], vec![0.0; QE]),
            ("blk.0.ffn_up.weight", vec![QE, QFF], f32_vals(QE * QFF, 5)),
            ("blk.0.ffn_up.bias", vec![QFF], vec![0.0; QFF]),
            (
                "blk.0.ffn_down.weight",
                vec![QFF, QE],
                f32_vals(QFF * QE, 6),
            ),
            ("blk.0.ffn_down.bias", vec![QE], vec![0.0; QE]),
            ("output_norm.weight", vec![QE], vec![1.0; QE]),
            ("output_norm.bias", vec![QE], vec![0.0; QE]),
        ];
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(specs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes());
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        push_str(&mut buf, "gpt2");
        for (k, v) in [
            ("gpt2.embedding_length", QE as u32),
            ("gpt2.attention.head_count", QH),
            ("gpt2.feed_forward_length", QFF as u32),
            ("gpt2.block_count", 1u32),
            ("gpt2.context_length", QP as u32),
        ] {
            push_str(&mut buf, k);
            buf.extend_from_slice(&META_U32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&META_ARRAY.to_le_bytes());
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        buf.extend_from_slice(&(QV as u64).to_le_bytes());
        for tok in ["a", "b", "c", "d", "e", "f", "g", "</s>"] {
            push_str(&mut buf, tok);
        }
        push_str(&mut buf, "tokenizer.ggml.merges");
        buf.extend_from_slice(&META_ARRAY.to_le_bytes());
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut buf, "a b");
        let mut data_section = Vec::new();
        for (name, dims, vals) in &specs {
            let off = data_section.len();
            for &v in vals {
                data_section.extend_from_slice(&v.to_le_bytes());
            }
            let pad = (32 - data_section.len() % 32) % 32;
            data_section.resize(data_section.len() + pad, 0);
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
            buf.extend_from_slice(&(off as u64).to_le_bytes());
        }
        let pad = (32 - buf.len() % 32) % 32;
        buf.resize(buf.len() + pad, 0);
        buf.extend_from_slice(&data_section);

        let (model, vocab, merges) = Model::load_gguf_bytes(&buf).unwrap();
        let swz_path = std::env::temp_dir().join(format!(
            "sweet-zenz-q8-parity-test-{}.swz",
            std::process::id()
        ));
        model.pack_q8_0(&vocab, &merges, &swz_path).unwrap();
        let (packed, _, _) = Model::load_packed(&swz_path, None).unwrap();
        let _ = std::fs::remove_file(&swz_path);

        for t in [1usize, 2, 3, 5, 6, 7, 15] {
            let tokens: Vec<u32> = (0..t).map(|i| (i % QV) as u32).collect();
            let mut ref_cache = model.new_cache();
            let ref_logits = model.forward(&tokens, &mut ref_cache, false);
            let mut q_cache = packed.new_cache();
            let q_logits = packed.forward(&tokens, &mut q_cache, false);
            for (a, b) in ref_logits.iter().zip(&q_logits) {
                assert!(
                    (a - b).abs() < 0.05,
                    "q8_0 forward mismatch (t={t}): {a} vs {b}"
                );
            }
            let mut all_cache = packed.new_cache();
            let all_logits = packed.forward(&tokens, &mut all_cache, true);
            for (a, b) in all_logits[(t - 1) * QV..].iter().zip(&q_logits) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "q8_0 want_all vs want_last mismatch (t={t}): {a} vs {b}"
                );
            }
            if t >= 3 {
                let mut split_cache = packed.new_cache();
                let _ = packed.forward(&tokens[..2], &mut split_cache, false);
                let tail_logits = packed.forward(&tokens[2..], &mut split_cache, false);
                for (a, b) in tail_logits.iter().zip(&q_logits) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "q8_0 kv-prefix mismatch (t={t}): {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn uses_untied_output_weight_for_lm_head() {
        let mut specs = base_tensors();
        let out: Vec<f32> = (0..V * E).map(|i| i as f32).collect();
        specs.push(("output.weight", vec![E, V], out.clone()));
        let buf = build_gguf(&specs, H as u32);
        let (model, _, _) = Model::load_gguf_bytes(&buf).unwrap();
        let d = model.store.data();
        let head = &d[model.wte_t.clone()];
        // output.weight is row-major [V, E]; the LM head is stored as [E, V].
        for r in 0..V {
            for c in 0..E {
                assert_eq!(head[c * V + r], out[r * E + c]);
            }
        }
    }

    #[test]
    fn rejects_invalid_head_count_and_misshaped_tensor() {
        assert!(Model::load_gguf_bytes(&build_gguf(&base_tensors(), 0)).is_err());
        assert!(Model::load_gguf_bytes(&build_gguf(&base_tensors(), 3)).is_err());
        let mut specs = base_tensors();
        // Same element count as [E, 3E] but wrong orientation.
        specs[4].1 = vec![3 * E, E];
        assert!(Model::load_gguf_bytes(&build_gguf(&specs, H as u32)).is_err());
    }

    #[test]
    fn rejects_oversized_counts_and_deep_nesting() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&u64::MAX.to_le_bytes()); // tensor count
        buf.extend_from_slice(&1u64.to_le_bytes()); // kv count
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&META_ARRAY.to_le_bytes());
        buf.extend_from_slice(&META_STRING.to_le_bytes());
        buf.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
        assert!(Model::load_gguf_bytes(&buf).is_err());

        let mut cur_bytes = Vec::new();
        for _ in 0..(MAX_META_DEPTH + 2) {
            cur_bytes.extend_from_slice(&META_ARRAY.to_le_bytes());
            cur_bytes.extend_from_slice(&1u64.to_le_bytes());
        }
        let mut cur = Cursor::new(&cur_bytes);
        assert!(cur.skip_value(META_ARRAY, 0).is_err());
    }

    #[test]
    fn reports_big_endian_files() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_be_bytes());
        let err = Model::load_gguf_bytes(&buf).err().unwrap();
        assert!(err.to_string().contains("big-endian"));
    }

    #[test]
    fn rejects_output_bias_and_excessive_block_count() {
        let mut specs = base_tensors();
        specs.push(("output.bias", vec![V], vec![0.0; V]));
        let buf = build_gguf(&specs, H as u32);
        let err = Model::load_gguf_bytes(&buf).err().unwrap();
        assert!(err.to_string().contains("output.bias"));

        // Overwrite block_count with a huge value that exceeds available tensors.
        let mut huge = build_gguf(&base_tensors(), H as u32);
        let needle = b"gpt2.block_count";
        let pos = huge
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap()
            + needle.len()
            + 4; // skip META_U32
        huge[pos..pos + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Model::load_gguf_bytes(&huge).is_err());
    }

    #[test]
    fn loads_minimal_llama_gqa_gguf_and_packs_to_swz() {
        let (e, nh, nkv, n_ff, l, p, v) =
            (8usize, 4usize, 2usize, 12usize, 1usize, 16usize, 4usize);
        let kv_dim = nkv * (e / nh);
        let specs: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            (
                "token_embd.weight",
                vec![e, v],
                (0..v * e).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect(),
            ),
            ("blk.0.attn_norm.weight", vec![e], vec![1.0; e]),
            ("blk.0.attn_q.weight", vec![e, e], vec![0.05; e * e]),
            (
                "blk.0.attn_k.weight",
                vec![e, kv_dim],
                vec![0.04; e * kv_dim],
            ),
            (
                "blk.0.attn_v.weight",
                vec![e, kv_dim],
                vec![0.03; e * kv_dim],
            ),
            ("blk.0.attn_output.weight", vec![e, e], vec![0.02; e * e]),
            ("blk.0.ffn_norm.weight", vec![e], vec![1.0; e]),
            ("blk.0.ffn_gate.weight", vec![e, n_ff], vec![0.03; e * n_ff]),
            ("blk.0.ffn_up.weight", vec![e, n_ff], vec![0.02; e * n_ff]),
            ("blk.0.ffn_down.weight", vec![n_ff, e], vec![0.04; n_ff * e]),
            ("output_norm.weight", vec![e], vec![1.0; e]),
        ];
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(specs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&11u64.to_le_bytes());
        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_u32(&mut buf, "llama.embedding_length", e as u32);
        push_kv_u32(&mut buf, "llama.attention.head_count", nh as u32);
        push_kv_u32(&mut buf, "llama.attention.head_count_kv", nkv as u32);
        push_kv_u32(&mut buf, "llama.feed_forward_length", n_ff as u32);
        push_kv_u32(&mut buf, "llama.block_count", l as u32);
        push_kv_u32(&mut buf, "llama.context_length", p as u32);
        push_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 0);
        push_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 3);
        push_kv_str_arr(
            &mut buf,
            "tokenizer.ggml.tokens",
            &["<bos>", "a", "b", "<eos>"],
        );
        push_kv_str_arr(&mut buf, "tokenizer.ggml.merges", &["a b"]);

        let mut data_section = Vec::new();
        for (name, dims, vals) in &specs {
            let offset = data_section.len();
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
            buf.extend_from_slice(&(offset as u64).to_le_bytes());
            for &x in vals {
                data_section.extend_from_slice(&x.to_le_bytes());
            }
            data_section.resize(data_section.len().div_ceil(32) * 32, 0);
        }
        buf.resize(buf.len().div_ceil(32) * 32, 0);
        buf.extend_from_slice(&data_section);

        let (model, vocab, merges) = Model::load_gguf_bytes(&buf).expect("load llama gguf");
        assert_eq!(model.cfg.arch, Arch::Llama);
        assert_eq!(model.cfg.n_kv_head, nkv);
        assert_eq!(model.cfg.n_ff, n_ff);
        assert_eq!(model.cfg.bos_token_id, Some(0));
        assert_eq!(model.cfg.eos_token_id, Some(3));
        let mut cache = model.new_cache();
        let logits_gguf = model.forward(&[0, 1, 2], &mut cache, false);
        assert_eq!(logits_gguf.len(), v);
        assert!(logits_gguf.iter().all(|x| x.is_finite()));

        let swz_path =
            std::env::temp_dir().join(format!("sweet-zenz-llama-test-{}.swz", std::process::id()));
        model
            .pack(&vocab, &merges, &swz_path)
            .expect("pack llama swz");
        let (packed, _, _) = Model::load_packed(&swz_path, None).expect("load llama swz");
        let _ = std::fs::remove_file(&swz_path);
        assert_eq!(packed.cfg.arch, Arch::Llama);
        assert_eq!(packed.cfg.n_kv_head, nkv);
        assert_eq!(packed.cfg.bos_token_id, Some(0));
        assert_eq!(packed.cfg.eos_token_id, Some(3));
        let mut packed_cache = packed.new_cache();
        let logits_swz = packed.forward(&[0, 1, 2], &mut packed_cache, false);
        assert_eq!(logits_gguf, logits_swz);
    }

    #[test]
    fn rejects_overlapping_gguf_tensors() {
        let mut specs = base_tensors();
        let buf = build_gguf(&specs, H as u32);
        assert!(Model::load_gguf_bytes(&buf).is_ok());

        // Craft a GGUF where every tensor reuses offset 0.
        let (e, l) = (E, L);
        let mut bad = Vec::new();
        bad.extend_from_slice(GGUF_MAGIC);
        bad.extend_from_slice(&3u32.to_le_bytes());
        bad.extend_from_slice(&(specs.len() as u64).to_le_bytes());
        bad.extend_from_slice(&7u64.to_le_bytes());
        push_kv_str(&mut bad, "general.architecture", "gpt2");
        push_kv_u32(&mut bad, "gpt2.embedding_length", e as u32);
        push_kv_u32(&mut bad, "gpt2.attention.head_count", H as u32);
        push_kv_u32(&mut bad, "gpt2.block_count", l as u32);
        push_kv_u32(&mut bad, "gpt2.context_length", P as u32);
        push_kv_str_arr(&mut bad, "tokenizer.ggml.tokens", &["a", "b", "ab", "</s>"]);
        push_kv_str_arr(&mut bad, "tokenizer.ggml.merges", &["a b"]);
        let mut max_bytes = 0usize;
        for (name, dims, vals) in &mut specs {
            max_bytes = max_bytes.max(vals.len() * 4);
            push_str(&mut bad, name);
            bad.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims.iter() {
                bad.extend_from_slice(&(d as u64).to_le_bytes());
            }
            bad.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
            bad.extend_from_slice(&0u64.to_le_bytes());
        }
        bad.resize(bad.len().div_ceil(32) * 32, 0);
        bad.resize(bad.len() + max_bytes, 0);
        assert!(
            matches!(Model::load_gguf_bytes(&bad), Err(e) if e.kind() == io::ErrorKind::InvalidData)
        );
    }
}
