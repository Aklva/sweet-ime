//! Hugging Face safetensors and the packed SWZ model format.

use std::collections::HashMap;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use crate::kernels::{Iq4XsMatrix, Q8_0Matrix, Q8Matrix, WeightMatrix};

use super::{Arch, Config, EmbeddingTable, Layer, Model, ModelParts, R, Store, q8cache};

pub(super) fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

const LAYER_TENSORS: [&str; 12] = [
    "ln_1.weight",
    "ln_1.bias",
    "attn.c_attn.weight",
    "attn.c_attn.bias",
    "attn.c_proj.weight",
    "attn.c_proj.bias",
    "ln_2.weight",
    "ln_2.bias",
    "mlp.c_fc.weight",
    "mlp.c_fc.bias",
    "mlp.c_proj.weight",
    "mlp.c_proj.bias",
];

const SWZ_MAGIC: &[u8; 8] = b"SWZENZ01";
const SWZ_MAGIC_V2: &[u8; 8] = b"SWZENZ02";

fn section(data: &[u8], start: usize, len: usize) -> io::Result<&[u8]> {
    start
        .checked_add(len)
        .and_then(|end| data.get(start..end))
        .ok_or_else(|| invalid("truncated model section"))
}

fn model_size(value: u64) -> io::Result<usize> {
    usize::try_from(value).map_err(|_| invalid("model size out of range"))
}

/// The little-endian 64-bit size stored at `start`.
fn size_at(data: &[u8], start: usize) -> io::Result<usize> {
    let bytes = data
        .get(start..)
        .and_then(<[u8]>::first_chunk)
        .ok_or_else(|| invalid("truncated model section"))?;
    model_size(u64::from_le_bytes(*bytes))
}

fn product(a: usize, b: usize) -> io::Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("model dimensions overflow"))
}

fn layer_sizes(cfg: &Config) -> io::Result<[usize; 12]> {
    let e = cfg.n_embd;
    if e == 0
        || cfg.n_head == 0
        || cfg.n_kv_head == 0
        || !e.is_multiple_of(cfg.n_head)
        || !cfg.n_head.is_multiple_of(cfg.n_kv_head)
        || cfg.n_ff == 0
        || cfg.n_positions == 0
        || cfg.vocab_size == 0
    {
        return Err(invalid("invalid model dimensions"));
    }
    let qkv_dim = cfg.qkv_dim();
    let fc_out = cfg.fc_out_dim();
    match cfg.arch {
        Arch::Gpt2 => Ok([
            e,
            e,
            product(e, qkv_dim)?,
            qkv_dim,
            product(e, e)?,
            e,
            e,
            e,
            product(e, fc_out)?,
            fc_out,
            product(cfg.n_ff, e)?,
            e,
        ]),
        Arch::Llama => Ok([
            e,
            0,
            product(e, qkv_dim)?,
            0,
            product(e, e)?,
            0,
            e,
            0,
            product(e, fc_out)?,
            0,
            product(cfg.n_ff, e)?,
            0,
        ]),
    }
}

/// Upper bounds for a packed or Hugging Face model. A tiny file must not be
/// able to make a process allocate gigabytes from its header alone.
const MAX_EMBED: usize = 4096;
const MAX_LAYERS: usize = 64;
const MAX_POSITIONS: usize = 8192;
const MAX_VOCAB: usize = 200_000;
/// `wte` and `wte_t` plus every layer tensor, in f32 elements (1 GiB).
const MAX_TOTAL_ELEMENTS: usize = 256 * 1024 * 1024;

pub(super) fn checked_config(cfg: &Config) -> io::Result<()> {
    if cfg.n_embd == 0
        || cfg.n_embd > MAX_EMBED
        || cfg.n_layer == 0
        || cfg.n_layer > MAX_LAYERS
        || cfg.n_positions == 0
        || cfg.n_positions > MAX_POSITIONS
        || cfg.vocab_size == 0
        || cfg.vocab_size > MAX_VOCAB
        || cfg.n_head == 0
        || cfg.n_kv_head == 0
        || !cfg.n_embd.is_multiple_of(cfg.n_head)
        || !cfg.n_head.is_multiple_of(cfg.n_kv_head)
        || cfg.n_ff == 0
        || !cfg.eps.is_finite()
        || cfg.eps <= 0.0
    {
        return Err(invalid("model dimensions out of range"));
    }
    let fc_out = cfg
        .checked_fc_out_dim()
        .ok_or_else(|| invalid("model dimensions out of range"))?;
    let e = cfg.n_embd;
    let hd = e / cfg.n_head;
    if cfg.arch == Arch::Llama
        && (cfg.rope_dim == 0
            || cfg.rope_dim > hd
            || !cfg.rope_dim.is_multiple_of(2)
            || !cfg.rope_theta.is_finite()
            || cfg.rope_theta <= 0.0)
    {
        return Err(invalid("invalid llama rope dimensions"));
    }
    let embed = product(cfg.vocab_size, e)?;
    let layer = product(e, cfg.qkv_dim())?
        .checked_add(product(e, e)?)
        .and_then(|n| n.checked_add(product(e, fc_out).ok()?))
        .and_then(|n| n.checked_add(product(cfg.n_ff, e).ok()?))
        .ok_or_else(|| invalid("model size out of range"))?;
    let layers = product(cfg.n_layer, layer)?;
    let positions = if cfg.arch == Arch::Gpt2 {
        product(cfg.n_positions, e)?
    } else {
        0
    };
    let total = embed
        .checked_mul(2)
        .and_then(|n| n.checked_add(layers))
        .and_then(|n| n.checked_add(positions))
        .ok_or_else(|| invalid("model size out of range"))?;
    if total > MAX_TOTAL_ELEMENTS {
        return Err(invalid("model is too large"));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Dtype {
    F32,
    F16,
    BF16,
}

struct TensorReader {
    file: std::fs::File,
    tensors: HashMap<String, (Dtype, R, usize)>,
    buffer: Vec<u8>,
}

fn matrix_shape(cfg: &Config, idx: usize) -> Option<(usize, usize)> {
    let e = cfg.n_embd;
    match idx {
        2 => Some((e, cfg.qkv_dim())),
        4 => Some((e, e)),
        8 => Some((e, cfg.fc_out_dim())),
        10 => Some((cfg.n_ff, e)),
        _ => None,
    }
}

fn tensor_range(value: &serde_json::Value) -> Option<R> {
    let [start, end] = value.as_array()?.as_slice() else {
        return None;
    };
    let start = usize::try_from(start.as_u64()?).ok()?;
    let end = usize::try_from(end.as_u64()?).ok()?;
    // A reversed range has len() == 0, which would pass a zero-sized tensor
    // check and then panic when the range is sliced.
    (start <= end).then_some(start..end)
}

impl TensorReader {
    fn open(path: &Path) -> io::Result<Self> {
        let mut file = std::fs::File::open(path)?;
        let len = model_size(file.metadata()?.len())?;
        let mut prefix = [0u8; 8];
        file.read_exact(&mut prefix)?;
        let n = size_at(&prefix, 0)?;
        let body = n
            .checked_add(8)
            .filter(|&offset| offset <= len)
            .ok_or_else(|| invalid("truncated safetensors header"))?;
        let mut header_bytes = Vec::new();
        file.by_ref()
            .take(n as u64)
            .read_to_end(&mut header_bytes)?;
        if header_bytes.len() != n {
            return Err(invalid("truncated safetensors header"));
        }
        let header: serde_json::Value =
            serde_json::from_slice(&header_bytes).map_err(|e| invalid(e.to_string()))?;
        let mut tensors = Vec::new();
        for (name, info) in header.as_object().ok_or_else(|| invalid("bad header"))? {
            if name == "__metadata__" {
                continue;
            }
            let dtype = info["dtype"].as_str().unwrap_or("");
            let (dtype, elem_size) = match dtype {
                "F32" => (Dtype::F32, 4usize),
                "BF16" => (Dtype::BF16, 2usize),
                "F16" => (Dtype::F16, 2usize),
                other => return Err(invalid(format!("unsupported dtype {other}"))),
            };
            let shape_arr = info["shape"]
                .as_array()
                .ok_or_else(|| invalid("bad shape"))?;
            let mut expected_elems = 1usize;
            for v in shape_arr {
                let dim = v
                    .as_u64()
                    .and_then(|d| usize::try_from(d).ok())
                    .ok_or_else(|| invalid("bad shape"))?;
                expected_elems = expected_elems
                    .checked_mul(dim)
                    .ok_or_else(|| invalid("shape overflow"))?;
            }
            let range =
                tensor_range(&info["data_offsets"]).ok_or_else(|| invalid("bad offsets"))?;
            if range.end > len - body {
                return Err(invalid("tensor out of range"));
            }
            let expected_bytes = product(expected_elems, elem_size)?;
            if range.len() != expected_bytes {
                return Err(invalid(format!("tensor {name} byte size mismatch")));
            }
            tensors.push((
                name,
                dtype,
                expected_elems,
                body + range.start..body + range.end,
            ));
        }
        // Overlapping tensors would let a small file expand into many copies.
        // Check every range before decoding any of them.
        let mut ranges: Vec<(usize, usize)> = tensors
            .iter()
            .map(|(_, _, _, r)| (r.start, r.end))
            .collect();
        ranges.sort_unstable();
        if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(invalid("overlapping tensors"));
        }
        let tensors = tensors
            .into_iter()
            .map(|(name, dtype, count, range)| (name.clone(), (dtype, range, count)))
            .collect();
        Ok(Self {
            file,
            tensors,
            buffer: vec![0; 64 * 1024],
        })
    }

    fn append(&mut self, name: &str, size: usize, data: &mut Vec<f32>) -> io::Result<R> {
        let (dtype, range, count) = self
            .tensors
            .remove(&format!("transformer.{name}"))
            .or_else(|| self.tensors.remove(name))
            .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
        if count != size {
            return Err(invalid(format!("invalid tensor {name} size")));
        }
        self.file.seek(SeekFrom::Start(range.start as u64))?;
        let start = data.len();
        data.try_reserve(size)
            .map_err(|_| invalid("tensor allocation failed"))?;
        let mut remaining = range.len();
        while remaining > 0 {
            let take = remaining.min(self.buffer.len());
            let raw = &mut self.buffer[..take];
            self.file.read_exact(raw)?;
            match dtype {
                Dtype::F32 => data.extend(
                    raw.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b)),
                ),
                Dtype::BF16 => data.extend(
                    raw.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)),
                ),
                Dtype::F16 => data.extend(
                    raw.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f16_to_f32(u16::from_le_bytes(b))),
                ),
            }
            remaining -= take;
        }
        Ok(start..data.len())
    }
}

pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal
            let mut e = 0i32;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (((e + 127 - 14) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | (((e - 15 + 127) as u32) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

pub(super) fn layer_from(r: &[R]) -> Layer {
    Layer {
        ln1_w: r[0].clone(),
        ln1_b: r[1].clone(),
        attn_w: r[2].clone(),
        attn_b: r[3].clone(),
        proj_w: r[4].clone(),
        proj_b: r[5].clone(),
        ln2_w: r[6].clone(),
        ln2_b: r[7].clone(),
        fc_w: r[8].clone(),
        fc_b: r[9].clone(),
        fc2_w: r[10].clone(),
        fc2_b: r[11].clone(),
    }
}

impl Model {
    pub fn load(dir: impl AsRef<Path>) -> io::Result<Self> {
        Self::load_directory(dir.as_ref(), true)
    }

    pub(crate) fn load_for_inference(dir: &Path) -> io::Result<Self> {
        Self::load_directory(dir, false)
    }

    fn load_directory(dir: &Path, keep_f32: bool) -> io::Result<Self> {
        let cfg_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)
                .map_err(|e| invalid(e.to_string()))?;
        let get = |k: &str| {
            cfg_json[k]
                .as_u64()
                .ok_or_else(|| invalid(format!("config {k}")))
                .and_then(model_size)
        };
        let n_embd = get("n_embd")?;
        let n_head = get("n_head")?;
        let cfg = Config {
            arch: Arch::Gpt2,
            n_embd,
            n_head,
            n_kv_head: n_head,
            n_ff: product(4, n_embd)?,
            n_layer: get("n_layer")?,
            n_positions: get("n_positions")?,
            vocab_size: get("vocab_size")?,
            eps: cfg_json["layer_norm_epsilon"].as_f64().unwrap_or(1e-5) as f32,
            rope_theta: 0.0,
            rope_dim: 0,
            bos_token_id: None,
            eos_token_id: None,
        };
        checked_config(&cfg)?;
        let layer_sizes = layer_sizes(&cfg)?;
        let (v, e) = (cfg.vocab_size, cfg.n_embd);
        let embed = product(v, e)?;
        let mut tensors = TensorReader::open(&dir.join("model.safetensors"))?;
        let mut data = Vec::new();
        // Only the packer needs the original matrices. At inference, reuse
        // one temporary allocation for the transpose and each layer matrix.
        let mut temp = Vec::new();
        let mut quantized = Vec::new();
        let mut take = |name: &str, size: usize, shape: Option<(usize, usize)>| -> io::Result<R> {
            if !keep_f32 && let Some((k, n)) = shape {
                temp.clear();
                tensors.append(name, size, &mut temp)?;
                quantized.push(Q8Matrix::from_f32(&temp, k, n));
                return Ok(0..0);
            }
            let range = tensors.append(name, size, &mut data)?;
            if keep_f32 {
                data.resize(data.len().next_multiple_of(16), 0.0);
            }
            Ok(range)
        };
        let wte = take("wte.weight", embed, None)?;
        let wpe = take("wpe.weight", product(cfg.n_positions, e)?, None)?;
        let mut layers = Vec::new();
        for i in 0..cfg.n_layer {
            let mut r: Vec<R> = Vec::new();
            for (idx, (n, size)) in LAYER_TENSORS.into_iter().zip(layer_sizes).enumerate() {
                r.push(take(&format!("h.{i}.{n}"), size, matrix_shape(&cfg, idx))?);
            }
            layers.push(layer_from(&r));
        }
        let lnf_w = take("ln_f.weight", e, None)?;
        let lnf_b = take("ln_f.bias", e, None)?;
        let (source, dest) = if keep_f32 {
            let start = data.len();
            data.resize(start + embed, 0.0);
            data.split_at_mut(start)
        } else {
            temp.resize(embed, 0.0);
            (data.as_mut_slice(), temp.as_mut_slice())
        };
        for r in 0..v {
            for c in 0..e {
                dest[c * v + r] = source[wte.start + r * e + c];
            }
        }
        let (wte_t, q8) = if keep_f32 {
            (data.len() - embed..data.len(), None)
        } else {
            quantized.insert(0, Q8Matrix::from_f32(&temp, e, v));
            data.shrink_to_fit();
            (0..0, Some(quantized))
        };
        Ok(Self::build_q8(
            ModelParts {
                cfg,
                store: Store::Owned(data),
                wte,
                wte_t,
                wpe,
                layers,
                lnf_w,
                lnf_b,
            },
            q8,
        ))
    }

    fn has_native_quantized(&self) -> bool {
        matches!(self.wte, EmbeddingTable::Q8_0(_))
            || !matches!(self.wte_t_w, WeightMatrix::Q8(_))
            || self.weight_layers.iter().any(|l| {
                !matches!(l.attn_w, WeightMatrix::Q8(_))
                    || !matches!(l.proj_w, WeightMatrix::Q8(_))
                    || !matches!(l.fc_w, WeightMatrix::Q8(_))
                    || !matches!(l.fc2_w, WeightMatrix::Q8(_))
            })
    }

    fn ranges(&self) -> Vec<(String, R)> {
        let wte_r = match &self.wte {
            EmbeddingTable::F32(r) => r.clone(),
            EmbeddingTable::Q8_0(_) => 0..0,
        };
        let mut v = vec![
            ("wte".to_string(), wte_r),
            ("wte_t".to_string(), self.wte_t.clone()),
            ("wpe".to_string(), self.wpe.clone()),
            ("lnf_w".to_string(), self.lnf_w.clone()),
            ("lnf_b".to_string(), self.lnf_b.clone()),
        ];
        for (i, l) in self.layers.iter().enumerate() {
            let rs = [
                &l.ln1_w, &l.ln1_b, &l.attn_w, &l.attn_b, &l.proj_w, &l.proj_b, &l.ln2_w, &l.ln2_b,
                &l.fc_w, &l.fc_b, &l.fc2_w, &l.fc2_b,
            ];
            for (n, r) in LAYER_TENSORS.iter().zip(rs) {
                v.push((format!("h.{i}.{n}"), r.clone()));
            }
        }
        v
    }

    /// Quantizes any remaining F32 weight matrices (and F32 `wte`) into native
    /// `Q8_0` blocks and writes a compact `SWZENZ02` file (no `.q8` cache
    /// needed at runtime). Models whose dimensions are not multiples of 32 keep
    /// those matrices as F32.
    pub fn pack_q8_0(&self, vocab_json: &str, merges_txt: &str, out: &Path) -> io::Result<()> {
        let d = self.store.data();
        let e = self.cfg.n_embd;
        let v = self.cfg.vocab_size;
        let qkv_dim = self.cfg.qkv_dim();
        let fc_out = self.cfg.fc_out_dim();
        let n_ff = self.cfg.n_ff;

        let mut f32_buf: Vec<f32> = Vec::new();
        fn copy_f32(dst: &mut Vec<f32>, d: &[f32], r: &R) -> R {
            if r.is_empty() {
                return 0..0;
            }
            let start = dst.len();
            dst.extend_from_slice(&d[r.clone()]);
            dst.resize(dst.len().div_ceil(16) * 16, 0.0);
            start..start + r.len()
        }

        let wte_was_tied = match (&self.wte, &self.wte_t_w) {
            (EmbeddingTable::F32(r), WeightMatrix::Q8(_)) => {
                !r.is_empty()
                    && !self.wte_t.is_empty()
                    && r.len() == self.wte_t.len()
                    && (0..v.min(4)).all(|row| {
                        (0..e.min(4)).all(|col| {
                            d[r.start + row * e + col] == d[self.wte_t.start + col * v + row]
                        })
                    })
            }
            (EmbeddingTable::Q8_0(a), WeightMatrix::Q8_0(b)) => {
                a.bytes().as_ptr() == b.bytes().as_ptr() && a.bytes().len() == b.bytes().len()
            }
            _ => false,
        };

        let wte = match &self.wte {
            EmbeddingTable::Q8_0(m) => EmbeddingTable::Q8_0(m.clone()),
            EmbeddingTable::F32(r) => {
                if let Some(q) = Q8_0Matrix::from_f32_rows(&d[r.clone()], e, v) {
                    EmbeddingTable::Q8_0(q)
                } else {
                    EmbeddingTable::F32(copy_f32(&mut f32_buf, d, r))
                }
            }
        };

        let (wte_t, wte_t_w) = match &self.wte_t_w {
            WeightMatrix::Iq4Xs(m) => (0..0, WeightMatrix::Iq4Xs(m.clone())),
            WeightMatrix::Q8_0(m) => (0..0, WeightMatrix::Q8_0(m.clone())),
            WeightMatrix::Q8(_) => {
                if wte_was_tied && let EmbeddingTable::Q8_0(m) = &wte {
                    (0..0, WeightMatrix::Q8_0(m.clone()))
                } else if let Some(q) = Q8_0Matrix::from_f32_row_major(&d[self.wte_t.clone()], e, v)
                {
                    (0..0, WeightMatrix::Q8_0(q))
                } else {
                    let r = copy_f32(&mut f32_buf, d, &self.wte_t);
                    (
                        r.clone(),
                        WeightMatrix::Q8(Q8Matrix::from_f32(&d[self.wte_t.clone()], e, v)),
                    )
                }
            }
        };

        let wpe = copy_f32(&mut f32_buf, d, &self.wpe);
        let lnf_w = copy_f32(&mut f32_buf, d, &self.lnf_w);
        let lnf_b = copy_f32(&mut f32_buf, d, &self.lnf_b);

        let mut layers = Vec::with_capacity(self.layers.len());
        let mut weights = Vec::with_capacity(1 + self.layers.len() * 4);
        weights.push(wte_t_w);
        for (l, wl) in self.layers.iter().zip(&self.weight_layers) {
            let conv = |dst: &mut Vec<f32>,
                        out: &mut Vec<WeightMatrix>,
                        r: &R,
                        mat: &WeightMatrix,
                        k: usize,
                        n: usize|
             -> R {
                match mat {
                    WeightMatrix::Iq4Xs(m) => {
                        out.push(WeightMatrix::Iq4Xs(m.clone()));
                        0..0
                    }
                    WeightMatrix::Q8_0(m) => {
                        out.push(WeightMatrix::Q8_0(m.clone()));
                        0..0
                    }
                    WeightMatrix::Q8(_) => {
                        if let Some(q) = Q8_0Matrix::from_f32_row_major(&d[r.clone()], k, n) {
                            out.push(WeightMatrix::Q8_0(q));
                            0..0
                        } else {
                            let cr = copy_f32(dst, d, r);
                            out.push(WeightMatrix::Q8(Q8Matrix::from_f32(&d[r.clone()], k, n)));
                            cr
                        }
                    }
                }
            };
            let ln1_w = copy_f32(&mut f32_buf, d, &l.ln1_w);
            let ln1_b = copy_f32(&mut f32_buf, d, &l.ln1_b);
            let attn_w = conv(
                &mut f32_buf,
                &mut weights,
                &l.attn_w,
                &wl.attn_w,
                e,
                qkv_dim,
            );
            let attn_b = copy_f32(&mut f32_buf, d, &l.attn_b);
            let proj_w = conv(&mut f32_buf, &mut weights, &l.proj_w, &wl.proj_w, e, e);
            let proj_b = copy_f32(&mut f32_buf, d, &l.proj_b);
            let ln2_w = copy_f32(&mut f32_buf, d, &l.ln2_w);
            let ln2_b = copy_f32(&mut f32_buf, d, &l.ln2_b);
            let fc_w = conv(&mut f32_buf, &mut weights, &l.fc_w, &wl.fc_w, e, fc_out);
            let fc_b = copy_f32(&mut f32_buf, d, &l.fc_b);
            let fc2_w = conv(&mut f32_buf, &mut weights, &l.fc2_w, &wl.fc2_w, n_ff, e);
            let fc2_b = copy_f32(&mut f32_buf, d, &l.fc2_b);
            layers.push(layer_from(&[
                ln1_w, ln1_b, attn_w, attn_b, proj_w, proj_b, ln2_w, ln2_b, fc_w, fc_b, fc2_w,
                fc2_b,
            ]));
        }
        let qmodel = Self::build_weights(
            ModelParts {
                cfg: self.cfg,
                store: Store::Owned(f32_buf),
                wte,
                wte_t,
                wpe,
                layers,
                lnf_w,
                lnf_b,
            },
            weights,
        );
        qmodel.pack(vocab_json, merges_txt, out)
    }

    /// Writes a packed, mmap-able model file including the tokenizer files.
    ///
    /// Models with native `IQ4_XS` / `Q8_0` weights are written in the compact
    /// `SWZENZ02` format so they stay quantized on disk and in memory. Pure F32
    /// models continue to use `SWZENZ01`.
    pub fn pack(&self, vocab_json: &str, merges_txt: &str, out: &Path) -> io::Result<()> {
        let c = &self.cfg;
        let is_v2 = self.has_native_quantized();
        let tensors: serde_json::Map<String, serde_json::Value> = self
            .ranges()
            .into_iter()
            .map(|(n, r)| (n, serde_json::json!([r.start, r.end])))
            .collect();
        let mut header: serde_json::Map<String, serde_json::Value> = [
            ("n_embd", serde_json::json!(c.n_embd)),
            ("n_head", serde_json::json!(c.n_head)),
            ("n_layer", serde_json::json!(c.n_layer)),
            ("n_positions", serde_json::json!(c.n_positions)),
            ("vocab_size", serde_json::json!(c.vocab_size)),
            ("eps", serde_json::json!(c.eps)),
            ("n_ff", serde_json::json!(c.n_ff)),
            ("tensors", serde_json::Value::Object(tensors)),
            ("vocab", serde_json::json!(vocab_json)),
            ("merges", serde_json::json!(merges_txt)),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect();
        if c.arch == Arch::Llama {
            header.insert("arch".to_string(), serde_json::json!("llama"));
            header.insert("n_kv_head".to_string(), serde_json::json!(c.n_kv_head));
            header.insert("rope_theta".to_string(), serde_json::json!(c.rope_theta));
            header.insert("rope_dim".to_string(), serde_json::json!(c.rope_dim));
        }
        if let Some(bos) = c.bos_token_id {
            header.insert("bos_token_id".to_string(), serde_json::json!(bos));
        }
        if let Some(eos) = c.eos_token_id {
            header.insert("eos_token_id".to_string(), serde_json::json!(eos));
        }

        let mut raw_bytes: Vec<u8> = Vec::new();
        if is_v2 {
            let mut qmap = serde_json::Map::new();
            let mut push_raw = |qmap: &mut serde_json::Map<String, serde_json::Value>,
                                name: String,
                                qtype: &str,
                                k: usize,
                                n: usize,
                                bytes: &[u8]|
             -> (usize, usize) {
                raw_bytes.resize(raw_bytes.len().div_ceil(64) * 64, 0);
                let start = raw_bytes.len();
                raw_bytes.extend_from_slice(bytes);
                let end = raw_bytes.len();
                qmap.insert(
                    name,
                    serde_json::json!({
                        "type": qtype,
                        "k": k,
                        "n": n,
                        "range": [start, end],
                    }),
                );
                (start, end)
            };
            let mut wte_q8_0_span: Option<(*const u8, usize, usize, usize)> = None;
            if let EmbeddingTable::Q8_0(m) = &self.wte {
                let bytes = m.bytes();
                let (s, e) = push_raw(&mut qmap, "wte".into(), "q8_0", m.k(), m.n(), bytes);
                wte_q8_0_span = Some((bytes.as_ptr(), bytes.len(), s, e));
            }
            match &self.wte_t_w {
                WeightMatrix::Q8(_) => {}
                WeightMatrix::Iq4Xs(m) => {
                    push_raw(&mut qmap, "wte_t".into(), "iq4_xs", m.k(), m.n(), m.bytes());
                }
                WeightMatrix::Q8_0(m) => {
                    let bytes = m.bytes();
                    if let Some((ptr, len, s, e)) = wte_q8_0_span
                        && ptr == bytes.as_ptr()
                        && len == bytes.len()
                    {
                        // Share the tied token embedding bytes on disk too.
                        qmap.insert(
                            "wte_t".into(),
                            serde_json::json!({
                                "type": "q8_0",
                                "k": m.k(),
                                "n": m.n(),
                                "range": [s, e],
                            }),
                        );
                    } else {
                        push_raw(&mut qmap, "wte_t".into(), "q8_0", m.k(), m.n(), bytes);
                    }
                }
            }
            for (i, wl) in self.weight_layers.iter().enumerate() {
                let entries = [
                    ("attn.c_attn.weight", &wl.attn_w),
                    ("attn.c_proj.weight", &wl.proj_w),
                    ("mlp.c_fc.weight", &wl.fc_w),
                    ("mlp.c_proj.weight", &wl.fc2_w),
                ];
                for (suffix, mat) in entries {
                    match mat {
                        WeightMatrix::Q8(_) => {}
                        WeightMatrix::Iq4Xs(m) => {
                            push_raw(
                                &mut qmap,
                                format!("h.{i}.{suffix}"),
                                "iq4_xs",
                                m.k(),
                                m.n(),
                                m.bytes(),
                            );
                        }
                        WeightMatrix::Q8_0(m) => {
                            push_raw(
                                &mut qmap,
                                format!("h.{i}.{suffix}"),
                                "q8_0",
                                m.k(),
                                m.n(),
                                m.bytes(),
                            );
                        }
                    }
                }
            }
            header.insert(
                "quantized_tensors".to_string(),
                serde_json::Value::Object(qmap),
            );
        }

        let hb = serde_json::to_vec(&header).map_err(|e| invalid(e.to_string()))?;
        let mut buf = Vec::new();
        buf.extend_from_slice(if is_v2 { SWZ_MAGIC_V2 } else { SWZ_MAGIC });
        buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        buf.extend_from_slice(&hb);
        buf.resize(buf.len().div_ceil(64) * 64, 0);
        let data = self.store.data();
        buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        buf.resize(buf.len().div_ceil(64) * 64, 0);
        for f in data {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        if is_v2 {
            buf.resize(buf.len().div_ceil(64) * 64, 0);
            buf.extend_from_slice(&(raw_bytes.len() as u64).to_le_bytes());
            buf.resize(buf.len().div_ceil(64) * 64, 0);
            buf.extend_from_slice(&raw_bytes);
        }
        std::fs::write(out, buf)
    }

    /// Loads a packed `.swz` file (`SWZENZ01` or `SWZENZ02`). Returns the model
    /// and `(vocab.json, merges.txt)`. With `cache`, the quantized weights of a
    /// `SWZENZ01` model are mapped from a cache file in that directory, written
    /// on first use. `SWZENZ02` files already store quantized weights directly.
    pub fn load_packed(path: &Path, cache: Option<&Path>) -> io::Result<(Self, String, String)> {
        let file = std::fs::File::open(path)?;
        // SAFETY: the file is opened read-only and must not change while mapped.
        let map = Arc::new(unsafe { memmap2::Mmap::map(&file)? });
        if map.len() as u64 != file.metadata()?.len() {
            return Err(invalid("model changed while opening"));
        }
        if map.len() < 16 {
            return Err(invalid("not a .swz model"));
        }
        let is_v2 = match &map[..8] {
            m if m == SWZ_MAGIC => false,
            m if m == SWZ_MAGIC_V2 => true,
            _ => return Err(invalid("not a .swz model")),
        };
        let align = |offset: usize| {
            offset
                .div_ceil(64)
                .checked_mul(64)
                .ok_or_else(|| invalid("model offset out of range"))
        };
        let hl = size_at(&map, 8)?;
        let hdr: serde_json::Value =
            serde_json::from_slice(section(&map, 16, hl)?).map_err(|e| invalid(e.to_string()))?;
        let length_offset = align(16 + hl)?;
        let n = size_at(&map, length_offset)?;
        let off = align(length_offset + 8)?;
        let f32_bytes = product(n, 4)?;
        section(&map, off, f32_bytes)?;
        let (raw_off, raw_len) = if is_v2 {
            let raw_len_off = align(off + f32_bytes)?;
            let raw_len = size_at(&map, raw_len_off)?;
            let raw_off = align(raw_len_off + 8)?;
            section(&map, raw_off, raw_len)?;
            (raw_off, raw_len)
        } else {
            (0, 0)
        };
        let g = |k: &str| {
            hdr[k]
                .as_u64()
                .ok_or_else(|| invalid(format!("header {k}")))
                .and_then(model_size)
        };
        let arch = match hdr["arch"].as_str() {
            None | Some("gpt2") => Arch::Gpt2,
            Some("llama") => Arch::Llama,
            Some(other) => return Err(invalid(format!("unsupported .swz architecture {other}"))),
        };
        let n_embd = g("n_embd")?;
        let n_head = g("n_head")?;
        let n_kv_head = match hdr["n_kv_head"].as_u64() {
            Some(v) => model_size(v)?,
            None => n_head,
        };
        let n_ff = match hdr["n_ff"].as_u64() {
            Some(v) => model_size(v)?,
            None => product(4, n_embd)?,
        };
        let rope_dim = match hdr["rope_dim"].as_u64() {
            Some(v) => model_size(v)?,
            None if arch == Arch::Llama && n_head > 0 => n_embd / n_head,
            None => 0,
        };
        let vocab_size = g("vocab_size")?;
        let bos_token_id = hdr["bos_token_id"]
            .as_u64()
            .map(|id| {
                u32::try_from(id)
                    .ok()
                    .filter(|&v| (v as usize) < vocab_size)
                    .ok_or_else(|| invalid("bos_token_id out of vocab range"))
            })
            .transpose()?;
        let eos_token_id = hdr["eos_token_id"]
            .as_u64()
            .map(|id| {
                u32::try_from(id)
                    .ok()
                    .filter(|&v| (v as usize) < vocab_size)
                    .ok_or_else(|| invalid("eos_token_id out of vocab range"))
            })
            .transpose()?;
        let cfg = Config {
            arch,
            n_embd,
            n_head,
            n_kv_head,
            n_ff,
            n_layer: g("n_layer")?,
            n_positions: g("n_positions")?,
            vocab_size,
            eps: hdr["eps"].as_f64().unwrap_or(1e-5) as f32,
            rope_theta: hdr["rope_theta"].as_f64().unwrap_or(10_000.0) as f32,
            rope_dim,
            bos_token_id,
            eos_token_id,
        };
        checked_config(&cfg)?;
        let e = cfg.n_embd;
        let layer_sizes = layer_sizes(&cfg)?;
        let r = |name: &str, size: usize| -> io::Result<R> {
            let range = tensor_range(&hdr["tensors"][name])
                .ok_or_else(|| invalid(format!("tensor {name}")))?;
            if range.end > n || range.len() != size {
                return Err(invalid(format!("invalid tensor {name} range or size")));
            }
            Ok(range)
        };
        let vocab = hdr["vocab"].as_str().unwrap_or("").to_string();
        let merges = hdr["merges"].as_str().unwrap_or("").to_string();
        let embed = product(e, cfg.vocab_size)?;

        if !is_v2 {
            let wte = r("wte", embed)?;
            let wte_t = r("wte_t", embed)?;
            let wpe = r(
                "wpe",
                if arch == Arch::Gpt2 {
                    product(e, cfg.n_positions)?
                } else {
                    0
                },
            )?;
            let lnf_w = r("lnf_w", e)?;
            let lnf_b = r("lnf_b", if arch == Arch::Gpt2 { e } else { 0 })?;
            let mut layers = Vec::new();
            for i in 0..cfg.n_layer {
                let rs: Vec<R> = LAYER_TENSORS
                    .iter()
                    .zip(layer_sizes)
                    .map(|(t, size)| r(&format!("h.{i}.{t}"), size))
                    .collect::<io::Result<_>>()?;
                layers.push(layer_from(&rs));
            }
            let key = cache.map(|_| q8cache::key(&file, &map, 16 + hl));
            let store = Store::Mapped {
                map,
                offset: off,
                len: n,
            };
            let shapes = Self::q8_shapes(&cfg);
            let ranges: Vec<_> = Self::matrix_ranges(&wte_t, &layers).collect();
            let quantize = |index: usize| {
                let range = ranges[index];
                let (k, cols) = shapes[index];
                // Touch the F32 pages through a short-lived view so they leave
                // the working set as soon as this matrix has been packed.
                let mut view = memmap2::MmapOptions::new();
                view.offset((off + range.start * 4) as u64)
                    .len(range.len() * 4);
                // SAFETY: read-only file as above. The tensor and F32 section
                // bounds were validated before building the list of ranges.
                if let Ok(mapped) = unsafe { view.map(&file) } {
                    // SAFETY: the offset is a multiple of four and the mapping
                    // covers exactly range.len() aligned F32 elements.
                    let data =
                        unsafe { std::slice::from_raw_parts(mapped.as_ptr().cast(), range.len()) };
                    Q8Matrix::from_f32(data, k, cols)
                } else {
                    Q8Matrix::from_f32(&store.data()[range.clone()], k, cols)
                }
            };
            let q8 = match cache.zip(key) {
                Some((dir, key)) => q8cache::load_or_build(dir, path, key, &shapes, quantize),
                None => (0..shapes.len()).map(quantize).collect(),
            };
            let model = Self::build_q8(
                ModelParts {
                    cfg,
                    store,
                    wte,
                    wte_t,
                    wpe,
                    layers,
                    lnf_w,
                    lnf_b,
                },
                Some(q8),
            );
            return Ok((model, vocab, merges));
        }

        // SWZENZ02: F32 scalars/biases + native mapped IQ4_XS / Q8_0 matrices.
        let qt = hdr["quantized_tensors"]
            .as_object()
            .ok_or_else(|| invalid("missing quantized_tensors in SWZENZ02 header"))?;
        let parse_q = |name: &str, k: usize, out_n: usize| -> io::Result<Option<WeightMatrix>> {
            let Some(entry) = qt.get(name) else {
                return Ok(None);
            };
            let qtype = entry["type"]
                .as_str()
                .ok_or_else(|| invalid(format!("quantized tensor {name} missing type")))?;
            let ek = entry["k"]
                .as_u64()
                .ok_or_else(|| invalid(format!("quantized tensor {name} missing k")))
                .and_then(model_size)?;
            let en = entry["n"]
                .as_u64()
                .ok_or_else(|| invalid(format!("quantized tensor {name} missing n")))
                .and_then(model_size)?;
            if ek != k || en != out_n {
                return Err(invalid(format!(
                    "quantized tensor {name} has shape [{ek}, {en}], expected [{k}, {out_n}]"
                )));
            }
            let range = tensor_range(&entry["range"])
                .ok_or_else(|| invalid(format!("quantized tensor {name} bad range")))?;
            if range.end > raw_len {
                return Err(invalid(format!("quantized tensor {name} out of range")));
            }
            let abs_off = raw_off
                .checked_add(range.start)
                .ok_or_else(|| invalid("quantized tensor offset overflow"))?;
            let len = range.len();
            match qtype {
                "iq4_xs" => {
                    let mat = Iq4XsMatrix::from_mapped(k, out_n, &map, abs_off, len)
                        .ok_or_else(|| invalid(format!("invalid IQ4_XS tensor {name}")))?;
                    Ok(Some(WeightMatrix::Iq4Xs(mat)))
                }
                "q8_0" => {
                    let mat = Q8_0Matrix::from_mapped(k, out_n, &map, abs_off, len)
                        .ok_or_else(|| invalid(format!("invalid Q8_0 tensor {name}")))?;
                    Ok(Some(WeightMatrix::Q8_0(mat)))
                }
                other => Err(invalid(format!(
                    "unsupported quantized tensor type {other} for {name}"
                ))),
            }
        };

        let store = Store::Mapped {
            map: Arc::clone(&map),
            offset: off,
            len: n,
        };
        let f32_data = store.data();

        let wte = if let Some(mat) = parse_q("wte", e, cfg.vocab_size)? {
            let WeightMatrix::Q8_0(q80) = mat else {
                return Err(invalid("wte quantized tensor must be q8_0"));
            };
            EmbeddingTable::Q8_0(q80)
        } else {
            EmbeddingTable::F32(r("wte", embed)?)
        };
        let (wte_t, wte_t_w) = if let Some(mat) = parse_q("wte_t", e, cfg.vocab_size)? {
            (0..0, mat)
        } else {
            let range = r("wte_t", embed)?;
            let mat = WeightMatrix::Q8(Q8Matrix::from_f32(
                &f32_data[range.clone()],
                e,
                cfg.vocab_size,
            ));
            (range, mat)
        };
        let wpe = r(
            "wpe",
            if arch == Arch::Gpt2 {
                product(e, cfg.n_positions)?
            } else {
                0
            },
        )?;
        let lnf_w = r("lnf_w", e)?;
        let lnf_b = r("lnf_b", if arch == Arch::Gpt2 { e } else { 0 })?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut weights = Vec::with_capacity(1 + cfg.n_layer * 4);
        weights.push(wte_t_w);
        for i in 0..cfg.n_layer {
            let mut rs: Vec<R> = Vec::with_capacity(12);
            for (idx, (t, size)) in LAYER_TENSORS.iter().zip(layer_sizes).enumerate() {
                let name = format!("h.{i}.{t}");
                let shape_2d = matrix_shape(&cfg, idx);
                if let Some((k, out_n)) = shape_2d {
                    if let Some(mat) = parse_q(&name, k, out_n)? {
                        weights.push(mat);
                        rs.push(0..0);
                    } else {
                        let range = r(&name, size)?;
                        weights.push(WeightMatrix::Q8(Q8Matrix::from_f32(
                            &f32_data[range.clone()],
                            k,
                            out_n,
                        )));
                        rs.push(range);
                    }
                } else {
                    rs.push(r(&name, size)?);
                }
            }
            layers.push(layer_from(&rs));
        }
        let model = Self::build_weights(
            ModelParts {
                cfg,
                store,
                wte,
                wte_t,
                wpe,
                layers,
                lnf_w,
                lnf_b,
            },
            weights,
        );
        Ok((model, vocab, merges))
    }
}

#[cfg(test)]
mod tests {
    use super::{Model, SWZ_MAGIC, f16_to_f32};

    #[test]
    fn streamed_directory_matches_full_weights_and_rejects_overlap() {
        use std::fs;
        let dir = std::env::temp_dir().join(format!("sweet-zenz-stream-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let config = dir.join("config.json");
        let file = dir.join("model.safetensors");
        let cfg = serde_json::json!({
            "n_embd": 64, "n_head": 2, "n_layer": 1, "n_positions": 32, "vocab_size": 259
        });
        fs::write(&config, cfg.to_string()).unwrap();
        let mut header = serde_json::json!({});
        let mut body = Vec::new();
        // Deliberately use a different file order from the model, and cross
        // a 64 KiB read boundary in the token embeddings.
        let mut add = |name: &str, count: usize, dtype: &str| {
            let start = body.len();
            for i in 0..count {
                let value = (i % 17) as f32 / 16.0;
                match dtype {
                    "F32" => body.extend(value.to_le_bytes()),
                    "BF16" => body.extend(((value.to_bits() >> 16) as u16).to_le_bytes()),
                    "F16" => body.extend((0x3400u16 + (i % 17) as u16).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            header[name] = serde_json::json!({
                "shape": [count], "dtype": dtype, "data_offsets": [start, body.len()]
            });
        };
        add("ln_f.bias", 64, "F16");
        add("ln_f.weight", 64, "BF16");
        add("wpe.weight", 32 * 64, "BF16");
        add("transformer.wte.weight", 259 * 64, "F32");
        let sizes = [
            64,
            64,
            64 * 192,
            192,
            64 * 64,
            64,
            64,
            64,
            64 * 256,
            256,
            256 * 64,
            64,
        ];
        for (name, count) in super::LAYER_TENSORS.into_iter().zip(sizes) {
            add(&format!("h.0.{name}"), count, "F32");
        }
        let write = |header: &serde_json::Value| {
            let json = header.to_string();
            let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
            bytes.extend(json.as_bytes());
            bytes.extend(&body);
            fs::write(&file, bytes).unwrap();
        };
        write(&header);
        let full = Model::load(&dir).unwrap();
        let streamed = Model::load_for_inference(&dir).unwrap();
        assert!(streamed.store.data().len() < full.store.data().len());
        assert_eq!(streamed.store.data()[streamed.lnf_b.start], 0.25);
        assert_eq!(streamed.store.data()[streamed.lnf_w.start + 1], 0.0625);
        let run = |m: &Model| m.forward(&[1, 258, 42], &mut m.new_cache(), true);
        assert_eq!(run(&full), run(&streamed));
        header["extra"] = header["wpe.weight"].clone();
        write(&header);
        assert!(Model::load_for_inference(&dir).is_err());
        fs::remove_file(file).unwrap();
        fs::remove_file(config).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn rejects_a_zero_layer_config() {
        let cfg = crate::model::Config {
            arch: crate::model::Arch::Gpt2,
            n_embd: 4,
            n_head: 2,
            n_kv_head: 2,
            n_ff: 16,
            n_layer: 0,
            n_positions: 2,
            vocab_size: 2,
            eps: 1e-5,
            rope_theta: 0.0,
            rope_dim: 0,
            bos_token_id: None,
            eos_token_id: None,
        };
        assert!(super::checked_config(&cfg).is_err());
    }

    #[test]
    fn rejects_reversed_tensor_ranges() {
        assert!(super::tensor_range(&serde_json::json!([100, 50])).is_none());
        assert_eq!(
            super::tensor_range(&serde_json::json!([0, 10])),
            Some(0..10)
        );
    }

    #[test]
    fn rejects_truncated_packed_models_and_incomplete_tensor_ranges() {
        let path = std::env::temp_dir().join(format!(
            "sweet-zenz-incomplete-model-{}.swz",
            std::process::id()
        ));
        let header = serde_json::json!({
            "n_embd": 1, "n_head": 1, "n_layer": 0,
            "n_positions": 1, "vocab_size": 1,
            "tensors": { "wte": [0] }
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = SWZ_MAGIC.to_vec();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        assert!(
            matches!(Model::load_packed(&path, None), Err(e) if e.kind() == std::io::ErrorKind::InvalidData)
        );

        bytes.extend(&header);
        bytes.resize(bytes.len().next_multiple_of(64), 0);
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(64), 0);
        bytes.extend_from_slice(&0f32.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        assert!(
            matches!(Model::load_packed(&path, None), Err(e) if e.kind() == std::io::ErrorKind::InvalidData)
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn checked_config_rejects_overflow_n_ff_and_invalid_scalars() {
        let mut cfg = crate::model::Config {
            arch: crate::model::Arch::Llama,
            n_embd: 4,
            n_head: 2,
            n_kv_head: 2,
            n_ff: usize::MAX / 2 + 1,
            n_layer: 1,
            n_positions: 2,
            vocab_size: 2,
            eps: 1e-5,
            rope_theta: 10_000.0,
            rope_dim: 2,
            bos_token_id: None,
            eos_token_id: None,
        };
        assert!(super::checked_config(&cfg).is_err());
        cfg.n_ff = 8;
        cfg.eps = f32::NAN;
        assert!(super::checked_config(&cfg).is_err());
        cfg.eps = -1e-5;
        assert!(super::checked_config(&cfg).is_err());
        cfg.eps = 1e-5;
        cfg.rope_theta = 0.0;
        assert!(super::checked_config(&cfg).is_err());
        cfg.rope_theta = f32::INFINITY;
        assert!(super::checked_config(&cfg).is_err());
        cfg.rope_theta = 10_000.0;
        assert!(super::checked_config(&cfg).is_ok());
    }

    #[test]
    fn decodes_f16_subnormal_and_minimum_normal() {
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x8001), -(2f32.powi(-24)));
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x0400), 2f32.powi(-14));
        assert_eq!(f16_to_f32(0x3c00), 1.0);
    }
}
