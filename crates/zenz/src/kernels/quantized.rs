//! Native quantized weight matrices (`IQ4_XS` and `Q8_0`) and SIMD matmul
//! kernels that operate directly on GGUF / SWZENZ02 block layouts without
//! expanding weights to F32 or re-quantizing to `Q8Matrix`.

use std::sync::Arc;

#[cfg(target_arch = "x86_64")]
use super::has_avx512vnni;
use super::{GROUP, Product, Q8Matrix, QuantizedRows, SendPtr, parallel_run, pool};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::{has_avx2_fma, has_avxvnni};
use crate::model::f16_to_f32;
use std::ops::Range;

/// Number of weights per GGML `IQ4_XS` super-block.
pub const IQ4_XS_BLOCK_ELEMS: usize = 256;
/// Encoded byte size of one GGML `IQ4_XS` super-block (`f16 d`, `u16 scales_h`,
/// `[u8; 4] scales_l`, `[u8; 128] qs`).
pub const IQ4_XS_BLOCK_BYTES: usize = 136;

/// Number of weights per GGML `Q8_0` block.
pub const Q8_0_BLOCK_ELEMS: usize = 32;
/// Encoded byte size of one GGML `Q8_0` block (`f16 d`, `[i8; 32] qs`).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Non-linear 4-bit lookup table from llama.cpp (`kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Backing storage for raw quantized weight bytes: either an owned shared slice
/// or a byte range inside a memory-mapped model file.
#[derive(Clone)]
pub(crate) enum RawBytes {
    Owned(Arc<[u8]>),
    Mapped {
        map: Arc<memmap2::Mmap>,
        offset: usize,
        len: usize,
    },
}

impl RawBytes {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            RawBytes::Owned(b) => b,
            RawBytes::Mapped { map, offset, len } => &map[*offset..*offset + *len],
        }
    }
}

/// Native GGML `IQ4_XS` weight matrix `[k, n]`, stored in GGUF row-major
/// `[n, k]` order (each output column `j in 0..n` is `k / 256` contiguous
/// 136-byte super-blocks).
#[derive(Clone)]
pub struct Iq4XsMatrix {
    k: usize,
    n: usize,
    row_bytes: usize,
    data: RawBytes,
}

impl Iq4XsMatrix {
    pub fn k(&self) -> usize {
        self.k
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn bytes(&self) -> &[u8] {
        self.data.as_slice()
    }

    pub fn expected_bytes(k: usize, n: usize) -> Option<usize> {
        if k == 0 || !k.is_multiple_of(IQ4_XS_BLOCK_ELEMS) {
            return None;
        }
        (k / IQ4_XS_BLOCK_ELEMS)
            .checked_mul(IQ4_XS_BLOCK_BYTES)?
            .checked_mul(n)
    }

    pub(crate) fn from_raw(k: usize, n: usize, data: RawBytes) -> Option<Self> {
        let need = Self::expected_bytes(k, n)?;
        if data.as_slice().len() != need {
            return None;
        }
        let row_bytes = (k / IQ4_XS_BLOCK_ELEMS) * IQ4_XS_BLOCK_BYTES;
        Some(Self {
            k,
            n,
            row_bytes,
            data,
        })
    }

    pub fn from_owned(k: usize, n: usize, bytes: Arc<[u8]>) -> Option<Self> {
        Self::from_raw(k, n, RawBytes::Owned(bytes))
    }

    pub fn from_mapped(
        k: usize,
        n: usize,
        map: &Arc<memmap2::Mmap>,
        offset: usize,
        len: usize,
    ) -> Option<Self> {
        let need = Self::expected_bytes(k, n)?;
        if len != need || offset.checked_add(len).is_none_or(|end| end > map.len()) {
            return None;
        }
        Self::from_raw(
            k,
            n,
            RawBytes::Mapped {
                map: Arc::clone(map),
                offset,
                len,
            },
        )
    }
}

/// Native GGML `Q8_0` weight matrix `[k, n]`, stored in GGUF row-major `[n, k]`
/// order (each output column `j in 0..n` is `k / 32` contiguous 34-byte
/// blocks). Can also be used directly as a token embedding table `[V, E]`
/// where `k = E`, `n = V`.
#[derive(Clone)]
pub struct Q8_0Matrix {
    k: usize,
    n: usize,
    row_bytes: usize,
    data: RawBytes,
}

impl Q8_0Matrix {
    pub fn k(&self) -> usize {
        self.k
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn bytes(&self) -> &[u8] {
        self.data.as_slice()
    }

    pub fn expected_bytes(k: usize, n: usize) -> Option<usize> {
        if k == 0 || !k.is_multiple_of(Q8_0_BLOCK_ELEMS) {
            return None;
        }
        (k / Q8_0_BLOCK_ELEMS)
            .checked_mul(Q8_0_BLOCK_BYTES)?
            .checked_mul(n)
    }

    pub(crate) fn from_raw(k: usize, n: usize, data: RawBytes) -> Option<Self> {
        let need = Self::expected_bytes(k, n)?;
        if data.as_slice().len() != need {
            return None;
        }
        let row_bytes = (k / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
        Some(Self {
            k,
            n,
            row_bytes,
            data,
        })
    }

    pub fn from_owned(k: usize, n: usize, bytes: Arc<[u8]>) -> Option<Self> {
        Self::from_raw(k, n, RawBytes::Owned(bytes))
    }

    pub fn from_mapped(
        k: usize,
        n: usize,
        map: &Arc<memmap2::Mmap>,
        offset: usize,
        len: usize,
    ) -> Option<Self> {
        let need = Self::expected_bytes(k, n)?;
        if len != need || offset.checked_add(len).is_none_or(|end| end > map.len()) {
            return None;
        }
        Self::from_raw(
            k,
            n,
            RawBytes::Mapped {
                map: Arc::clone(map),
                offset,
                len,
            },
        )
    }

    /// Quantizes a `[k, n]` row-major `f32` matrix into GGUF `Q8_0` format
    /// (`n` contiguous columns of `k / 32` blocks). Returns `None` if `k` is
    /// not a positive multiple of 32.
    pub fn from_f32_row_major(w: &[f32], k: usize, n: usize) -> Option<Self> {
        let total = Self::expected_bytes(k, n)?;
        if w.len() < k.checked_mul(n)? {
            return None;
        }
        let groups = k / Q8_0_BLOCK_ELEMS;
        let row_bytes = groups * Q8_0_BLOCK_BYTES;
        let mut raw = vec![0u8; total];
        for j in 0..n {
            for g in 0..groups {
                let mut amax = 0.0f32;
                let mut vals = [0.0f32; 32];
                for t in 0..32 {
                    let v = w[(g * 32 + t) * n + j];
                    vals[t] = v;
                    amax = amax.max(v.abs());
                }
                let off = j * row_bytes + g * Q8_0_BLOCK_BYTES;
                if amax > 0.0 && amax.is_finite() {
                    let d = amax / 127.0;
                    let d_f16 = f32_to_f16(d);
                    let d_dec = f16_to_f32(d_f16);
                    let inv = if d_dec > 0.0 { 1.0 / d_dec } else { 0.0 };
                    raw[off..off + 2].copy_from_slice(&d_f16.to_le_bytes());
                    for t in 0..32 {
                        raw[off + 2 + t] = (vals[t] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                    }
                }
            }
        }
        Self::from_owned(k, n, Arc::from(raw))
    }

    /// Quantizes a `[n, k]` row-major `f32` embedding table (`n` rows of length
    /// `k`) directly into GGUF `Q8_0` format.
    pub fn from_f32_rows(w: &[f32], k: usize, n: usize) -> Option<Self> {
        let total = Self::expected_bytes(k, n)?;
        if w.len() < k.checked_mul(n)? {
            return None;
        }
        let groups = k / Q8_0_BLOCK_ELEMS;
        let row_bytes = groups * Q8_0_BLOCK_BYTES;
        let mut raw = vec![0u8; total];
        for j in 0..n {
            let src = &w[j * k..(j + 1) * k];
            for g in 0..groups {
                let slice = &src[g * 32..(g + 1) * 32];
                let mut amax = 0.0f32;
                for &v in slice {
                    amax = amax.max(v.abs());
                }
                let off = j * row_bytes + g * Q8_0_BLOCK_BYTES;
                if amax > 0.0 && amax.is_finite() {
                    let d = amax / 127.0;
                    let d_f16 = f32_to_f16(d);
                    let d_dec = f16_to_f32(d_f16);
                    let inv = if d_dec > 0.0 { 1.0 / d_dec } else { 0.0 };
                    raw[off..off + 2].copy_from_slice(&d_f16.to_le_bytes());
                    for t in 0..32 {
                        raw[off + 2 + t] =
                            (slice[t] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                    }
                }
            }
        }
        Self::from_owned(k, n, Arc::from(raw))
    }

    /// Dequantizes row `row` (of length `k`) into `dst`.
    pub fn dequantize_row(&self, row: usize, dst: &mut [f32]) {
        assert!(row < self.n && dst.len() >= self.k);
        let raw = &self.bytes()[row * self.row_bytes..(row + 1) * self.row_bytes];
        for (b, block) in raw.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let out = &mut dst[b * 32..(b + 1) * 32];
            for (o, &q) in out.iter_mut().zip(&block[2..34]) {
                *o = d * f32::from(q as i8);
            }
        }
    }

    /// Dequantizes row `row` and adds `add[..k]` into `dst[..k]` (used for
    /// fused `wte[tok] + wpe[pos]` lookup).
    pub fn dequantize_row_add(&self, row: usize, add: &[f32], dst: &mut [f32]) {
        assert!(row < self.n && add.len() >= self.k && dst.len() >= self.k);
        let raw = &self.bytes()[row * self.row_bytes..(row + 1) * self.row_bytes];
        for (b, block) in raw.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let out = &mut dst[b * 32..(b + 1) * 32];
            let pe = &add[b * 32..(b + 1) * 32];
            for ((o, &p), &q) in out.iter_mut().zip(pe).zip(&block[2..34]) {
                *o = d * f32::from(q as i8) + p;
            }
        }
    }
}

/// IEEE 754 binary32 -> binary16 round-to-nearest-even encoder.
pub(crate) fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e);
        let round = (m >> 12) & 1;
        return sign | ((m >> 13) + round) as u16;
    }
    let half_mant = mant >> 13;
    let rem = mant & 0x1fff;
    let mut res = sign | ((e as u16) << 10) | (half_mant as u16);
    if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) {
        res = res.wrapping_add(1);
    }
    res
}

/// A quantized weight matrix used during inference: either the pre-packed
/// INT8 `Q8Matrix`, native GGML `IQ4_XS`, or native GGML `Q8_0`.
pub enum WeightMatrix {
    Q8(Q8Matrix),
    Iq4Xs(Iq4XsMatrix),
    Q8_0(Q8_0Matrix),
}

impl WeightMatrix {
    pub fn k(&self) -> usize {
        match self {
            WeightMatrix::Q8(m) => m.k(),
            WeightMatrix::Iq4Xs(m) => m.k(),
            WeightMatrix::Q8_0(m) => m.k(),
        }
    }

    pub fn n(&self) -> usize {
        match self {
            WeightMatrix::Q8(m) => m.n(),
            WeightMatrix::Iq4Xs(m) => m.n(),
            WeightMatrix::Q8_0(m) => m.n(),
        }
    }
}

/// `y[m,n] (+)= act[m,k] @ w[k,n] (+ bias[n])` for any [`WeightMatrix`].
pub fn matmul_weight_prequantized(
    act: &QuantizedRows,
    w: &WeightMatrix,
    bias: Option<&[f32]>,
    y: &mut [f32],
    m: usize,
    accumulate: bool,
) {
    let p = Product {
        act,
        w,
        bias,
        rows: m,
        accumulate,
    };
    match w {
        WeightMatrix::Q8(q8) => super::matmul_q8_prequantized_blocks(p.with(q8), y, 0..q8.n_blocks),
        WeightMatrix::Iq4Xs(iq4) => matmul_iq4xs_cols(p.with(iq4), y, 0..iq4.n),
        WeightMatrix::Q8_0(q80) => matmul_q8_0_cols(p.with(q80), y, 0..q80.n),
    }
}

/// Like [`matmul_weight_prequantized`], participating inside an active
/// [`super::run_team`] worker team without spawning a new fork-join barrier.
pub(crate) unsafe fn matmul_weight_team_blocks(
    p: Product<WeightMatrix>,
    y: *mut f32,
    blocks: Range<usize>,
    threads: usize,
    next_counter: &std::sync::atomic::AtomicUsize,
) {
    let Product {
        act, w, rows: m, ..
    } = p;
    let Range {
        start: b_start,
        end: b_end,
    } = blocks;
    match w {
        WeightMatrix::Q8(q8) => unsafe {
            super::matmul_q8_team_blocks(p.with(q8), y, blocks, threads, next_counter);
        },
        WeightMatrix::Iq4Xs(iq4) => {
            let c_start = (b_start * 16).min(iq4.n);
            let c_end = (b_end * 16).min(iq4.n);
            if c_start >= c_end || m == 0 {
                return;
            }
            let active_cols = c_end - c_start;
            let step = if threads <= 1 {
                active_cols
            } else {
                ((active_cols / (threads * 3)).clamp(16, 128) + 7) & !7
            };
            with_scales_t(act, m, |scales_t, m_pad| {
                loop {
                    let off = next_counter.fetch_add(step, std::sync::atomic::Ordering::Relaxed);
                    let c0 = c_start + off;
                    if c0 >= c_end {
                        break;
                    }
                    let c1 = (c0 + step).min(c_end);
                    unsafe {
                        matmul_iq4xs_dispatch(&p.with(iq4), scales_t, m_pad, y, c0..c1);
                    }
                }
            });
        }
        WeightMatrix::Q8_0(q80) => {
            let c_start = (b_start * 16).min(q80.n);
            let c_end = (b_end * 16).min(q80.n);
            if c_start >= c_end || m == 0 {
                return;
            }
            let active_cols = c_end - c_start;
            let step = if threads <= 1 {
                active_cols
            } else {
                ((active_cols / (threads * 3)).clamp(16, 128) + 7) & !7
            };
            with_scales_t(act, m, |scales_t, m_pad| {
                loop {
                    let off = next_counter.fetch_add(step, std::sync::atomic::Ordering::Relaxed);
                    let c0 = c_start + off;
                    if c0 >= c_end {
                        break;
                    }
                    let c1 = (c0 + step).min(c_end);
                    unsafe {
                        matmul_q8_0_dispatch(&p.with(q80), scales_t, m_pad, y, c0..c1);
                    }
                }
            });
        }
    }
}

/// Transposes `act.scales` `[m, groups]` into `[groups, m_pad]` (padded to a
/// multiple of 8 rows) so 8-row / 4-row SIMD tiles load all row scales for a
/// group in one contiguous vector load. Uses a stack buffer when small to avoid
/// per-matmul heap allocations.
const SCALES_T_STACK: usize = 4096;

fn fill_scales_t(act: &QuantizedRows, m: usize, out: &mut [f32], m_pad: usize) {
    let groups = act.groups;
    for i in 0..m {
        let (_, xs) = act.row(i);
        for g in 0..groups {
            out[g * m_pad + i] = xs[g];
        }
    }
}

pub(super) fn with_scales_t<R>(
    act: &QuantizedRows,
    m: usize,
    f: impl FnOnce(&[f32], usize) -> R,
) -> R {
    let bulk = m & !3;
    if bulk == 0 {
        return f(&[], 0);
    }
    let m_pad = bulk.div_ceil(8) * 8;
    let groups = act.groups;
    let len = groups * m_pad;
    if len <= SCALES_T_STACK {
        let mut stack = [std::mem::MaybeUninit::<f32>::uninit(); SCALES_T_STACK];
        for g in 0..groups {
            let base = g * m_pad;
            for i in 0..bulk {
                stack[base + i].write(act.scales[i * groups + g]);
            }
            for i in bulk..m_pad {
                stack[base + i].write(0.0);
            }
        }
        // SAFETY: every element in `0..len` was initialized above.
        let slice = unsafe { std::slice::from_raw_parts(stack.as_ptr().cast::<f32>(), len) };
        f(slice, m_pad)
    } else {
        let mut heap = vec![0.0f32; len];
        fill_scales_t(act, bulk, &mut heap, m_pad);
        f(&heap, m_pad)
    }
}

pub(super) unsafe fn matmul_iq4xs_cols_single(
    p: &Product<Iq4XsMatrix>,
    scales_t: &[f32],
    m_pad: usize,
    y: *mut f32,
    cols: Range<usize>,
) {
    unsafe { matmul_iq4xs_dispatch(p, scales_t, m_pad, y, cols) };
}

pub(super) unsafe fn matmul_q8_0_cols_single(
    p: &Product<Q8_0Matrix>,
    scales_t: &[f32],
    m_pad: usize,
    y: *mut f32,
    cols: Range<usize>,
) {
    unsafe { matmul_q8_0_dispatch(p, scales_t, m_pad, y, cols) };
}

/// Runs `run_chunk` over the columns `cols` of `p`'s output (`k` x `n`
/// weights), split across threads when the product is large enough.
fn dispatch_cols<W>(
    p: &Product<W>,
    (k, n): (usize, usize),
    cols: Range<usize>,
    y: &mut [f32],
    run_chunk: &(impl Fn(usize, usize, SendPtr) + Sync),
) {
    let (m, bias) = (p.rows, p.bias);
    let Range {
        start: c_start,
        end: c_end,
    } = cols;
    let c_end = c_end.min(n);
    if c_start >= c_end || m == 0 {
        return;
    }
    assert!(m.checked_mul(n).is_some_and(|len| y.len() >= len));
    if let Some(b) = bias {
        assert!(b.len() >= n);
    }
    let active_cols = c_end - c_start;
    let load = sweet_engine::system_load::state();
    let work = m.saturating_mul(k).saturating_mul(active_cols);
    let mut threads = if work < 1 << 18 {
        1
    } else {
        let max_t = if m == 1 {
            pool().current_num_threads().min(4)
        } else if m <= 8 {
            pool().current_num_threads().min(6)
        } else {
            pool().current_num_threads()
        };
        max_t
            .min((active_cols / 32).max(1))
            .min(work.div_ceil(1 << 17))
    };
    if load.high_memory {
        threads = 1;
    } else if load.high_cpu {
        threads = threads.min(2);
    }
    let yp = SendPtr(y.as_mut_ptr());
    if threads == 1 {
        run_chunk(c_start, c_end, yp);
    } else {
        // Align chunk step to 8 columns so 8-column SIMD tiles stay aligned.
        let step = ((active_cols / (threads * 4)).clamp(16, 128) + 7) & !7;
        let next = std::sync::atomic::AtomicUsize::new(c_start);
        let worker = || {
            loop {
                let c0 = next.fetch_add(step, std::sync::atomic::Ordering::Relaxed);
                if c0 >= c_end {
                    break;
                }
                run_chunk(c0, (c0 + step).min(c_end), yp);
            }
        };
        if pool().current_thread_index().is_some() {
            parallel_run(threads, &worker);
        } else {
            pool().install(|| parallel_run(threads, &worker));
        }
    }
}

pub(crate) fn matmul_iq4xs_cols(p: Product<Iq4XsMatrix>, y: &mut [f32], cols: Range<usize>) {
    let Product {
        act, w, rows: m, ..
    } = p;
    assert_eq!(
        act.k_pad, w.k,
        "activation width does not match IQ4_XS weights"
    );
    assert!(
        m <= act.rows,
        "{m} rows requested from {} quantized rows",
        act.rows
    );
    with_scales_t(act, m, |scales_t, m_pad| {
        dispatch_cols(&p, (w.k, w.n), cols, y, &|c0, c1, yp| {
            // SAFETY: each task writes a disjoint column range [c0, c1) of y.
            unsafe { matmul_iq4xs_dispatch(&p, scales_t, m_pad, yp.0, c0..c1) };
        });
    });
}

pub(crate) fn matmul_q8_0_cols(p: Product<Q8_0Matrix>, y: &mut [f32], cols: Range<usize>) {
    let Product {
        act, w, rows: m, ..
    } = p;
    assert_eq!(
        act.k_pad, w.k,
        "activation width does not match Q8_0 weights"
    );
    assert!(
        m <= act.rows,
        "{m} rows requested from {} quantized rows",
        act.rows
    );
    with_scales_t(act, m, |scales_t, m_pad| {
        dispatch_cols(&p, (w.k, w.n), cols, y, &|c0, c1, yp| {
            // SAFETY: each task writes a disjoint column range [c0, c1) of y.
            unsafe { matmul_q8_0_dispatch(&p, scales_t, m_pad, yp.0, c0..c1) };
        });
    });
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512vnni_f16c() -> bool {
    has_avx512vnni() && std::arch::is_x86_feature_detected!("f16c")
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn has_avxvnni_f16c() -> bool {
    has_avxvnni() && std::arch::is_x86_feature_detected!("f16c")
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn has_avx2_fma_f16c() -> bool {
    has_avx2_fma() && std::arch::is_x86_feature_detected!("f16c")
}

unsafe fn matmul_iq4xs_dispatch(
    p: &Product<Iq4XsMatrix>,
    scales_t: &[f32],
    m_pad: usize,
    y: *mut f32,
    cols: Range<usize>,
) {
    let _ = (scales_t, m_pad);
    #[cfg(target_arch = "x86_64")]
    if has_avx512vnni_f16c() {
        unsafe { matmul_iq4xs_avx512vnni(p, scales_t, m_pad, y, cols) };
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avxvnni_f16c() {
        unsafe { matmul_iq4xs_avxvnni(p, scales_t, m_pad, y, cols) };
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma_f16c() {
        if p.act.qmax <= 63 {
            unsafe { matmul_iq4xs_avx2::<true>(p, scales_t, m_pad, y, cols) };
        } else {
            unsafe { matmul_iq4xs_avx2::<false>(p, scales_t, m_pad, y, cols) };
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { matmul_iq4xs_dotprod(p, y, cols) };
            return;
        }
    }
    #[allow(unreachable_code)]
    unsafe {
        matmul_iq4xs_generic(p, y, cols);
    }
}

unsafe fn matmul_q8_0_dispatch(
    p: &Product<Q8_0Matrix>,
    scales_t: &[f32],
    m_pad: usize,
    y: *mut f32,
    cols: Range<usize>,
) {
    let _ = (scales_t, m_pad);
    #[cfg(target_arch = "x86_64")]
    if has_avx512vnni_f16c() {
        unsafe { matmul_q8_0_avx512vnni(p, scales_t, m_pad, y, cols) };
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avxvnni_f16c() {
        unsafe { matmul_q8_0_avxvnni(p, scales_t, m_pad, y, cols) };
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma_f16c() {
        if p.act.qmax <= 63 {
            unsafe { matmul_q8_0_avx2::<true>(p, scales_t, m_pad, y, cols) };
        } else {
            unsafe { matmul_q8_0_avx2::<false>(p, scales_t, m_pad, y, cols) };
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { matmul_q8_0_dotprod(p, y, cols) };
            return;
        }
    }
    #[allow(unreachable_code)]
    unsafe {
        matmul_q8_0_generic(p, y, cols);
    }
}

#[inline(always)]
unsafe fn write_out(y: *mut f32, idx: usize, val: f32, b: f32, accumulate: bool) {
    unsafe {
        let p = y.add(idx);
        if accumulate {
            *p += val + b;
        } else {
            *p = val + b;
        }
    }
}

/// Portable scalar IQ4_XS matmul with exact `GROUP = 32` integer dot products.
unsafe fn matmul_iq4xs_generic(p: &Product<Iq4XsMatrix>, y: *mut f32, cols: Range<usize>) {
    let (a, w, bp, m, accumulate) = p.parts();
    let Range { start: c0, end: c1 } = cols;
    const _: () = assert!(GROUP == 32);
    let raw = w.bytes();
    let row_bytes = w.row_bytes;
    let n = w.n;
    for j in c0..c1 {
        let col_raw = &raw[j * row_bytes..(j + 1) * row_bytes];
        let bval = if bp.is_null() {
            0.0
        } else {
            unsafe { *bp.add(j) }
        };
        for i in 0..m {
            let (xq, xs) = a.row(i);
            let mut sum = 0.0f32;
            for (b, block) in col_raw
                .as_chunks::<IQ4_XS_BLOCK_BYTES>()
                .0
                .iter()
                .enumerate()
            {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let scales_h = u16::from_le_bytes([block[2], block[3]]);
                let scales_l = &block[4..8];
                let qs = &block[8..136];
                for ib in 0..8 {
                    let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f)
                        | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
                    let g = b * 8 + ib;
                    let dl = d * (ls - 32) as f32 * xs[g];
                    let x_sub = &xq[g * 32..g * 32 + 32];
                    let q_sub = &qs[ib * 16..ib * 16 + 16];
                    let mut acc = 0i32;
                    for t in 0..16 {
                        let q = q_sub[t];
                        acc +=
                            i32::from(x_sub[t]) * i32::from(KVALUES_IQ4NL[usize::from(q & 0x0f)]);
                        acc += i32::from(x_sub[t + 16])
                            * i32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
                    }
                    sum += (acc as f32) * dl;
                }
            }
            unsafe { write_out(y, i * n + j, sum, bval, accumulate) };
        }
    }
}

/// Portable scalar Q8_0 matmul with exact `GROUP = 32` integer dot products.
unsafe fn matmul_q8_0_generic(p: &Product<Q8_0Matrix>, y: *mut f32, cols: Range<usize>) {
    let (a, w, bp, m, accumulate) = p.parts();
    let Range { start: c0, end: c1 } = cols;
    const _: () = assert!(GROUP == 32);
    let raw = w.bytes();
    let row_bytes = w.row_bytes;
    let n = w.n;
    for j in c0..c1 {
        let col_raw = &raw[j * row_bytes..(j + 1) * row_bytes];
        let bval = if bp.is_null() {
            0.0
        } else {
            unsafe { *bp.add(j) }
        };
        for i in 0..m {
            let (xq, xs) = a.row(i);
            let mut sum = 0.0f32;
            for (g, block) in col_raw.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let x_sub = &xq[g * 32..g * 32 + 32];
                let w_sub = &block[2..34];
                let mut acc = 0i32;
                for t in 0..32 {
                    acc += i32::from(x_sub[t]) * i32::from(w_sub[t] as i8);
                }
                sum += (acc as f32) * (d * xs[g]);
            }
            unsafe { write_out(y, i * n + j, sum, bval, accumulate) };
        }
    }
}

// ============================================================================
// x86 / x86_64 SIMD kernels (AVX2+FMA+F16C, AVX-VNNI, AVX-512 VNNI)
// ============================================================================

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unsafe_op_in_unsafe_fn)]
mod x86_simd {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::super::hsum256_ps;
    use super::{
        GROUP, IQ4_XS_BLOCK_BYTES, IQ4_XS_BLOCK_ELEMS, Iq4XsMatrix, KVALUES_IQ4NL, Product,
        Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, Q8_0Matrix, Range, write_out,
    };

    #[target_feature(enable = "avx2,f16c")]
    #[inline]
    unsafe fn f16_scalar(ptr: *const u8) -> f32 {
        let h = unsafe { (ptr as *const u16).read_unaligned() };
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(h))))
    }

    #[target_feature(enable = "avx2,f16c")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn f16_x8(
        p0: *const u8,
        p1: *const u8,
        p2: *const u8,
        p3: *const u8,
        p4: *const u8,
        p5: *const u8,
        p6: *const u8,
        p7: *const u8,
    ) -> __m256 {
        let h0 = unsafe { (p0 as *const i16).read_unaligned() };
        let h1 = unsafe { (p1 as *const i16).read_unaligned() };
        let h2 = unsafe { (p2 as *const i16).read_unaligned() };
        let h3 = unsafe { (p3 as *const i16).read_unaligned() };
        let h4 = unsafe { (p4 as *const i16).read_unaligned() };
        let h5 = unsafe { (p5 as *const i16).read_unaligned() };
        let h6 = unsafe { (p6 as *const i16).read_unaligned() };
        let h7 = unsafe { (p7 as *const i16).read_unaligned() };
        let hv = _mm_setr_epi16(h0, h1, h2, h3, h4, h5, h6, h7);
        _mm256_cvtph_ps(hv)
    }

    /// Reduces four `16 × i16` vectors into `[r0_lo, r1_lo, r2_lo, r3_lo |
    /// r0_hi, r1_hi, r2_hi, r3_hi]` (`8 × i32` whose 128-bit halves sum to the
    /// four scalar dot products).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn reduce4_p16_half<const QMAX63: bool>(
        p0: __m256i,
        p1: __m256i,
        p2: __m256i,
        p3: __m256i,
        ones16: __m256i,
    ) -> __m256i {
        if QMAX63 {
            let s01 =
                _mm256_add_epi16(_mm256_unpacklo_epi32(p0, p1), _mm256_unpackhi_epi32(p0, p1));
            let s23 =
                _mm256_add_epi16(_mm256_unpacklo_epi32(p2, p3), _mm256_unpackhi_epi32(p2, p3));
            let q01 = _mm256_madd_epi16(s01, ones16);
            let q23 = _mm256_madd_epi16(s23, ones16);
            _mm256_add_epi32(
                _mm256_unpacklo_epi64(q01, q23),
                _mm256_unpackhi_epi64(q01, q23),
            )
        } else {
            let q0 = _mm256_madd_epi16(p0, ones16);
            let q1 = _mm256_madd_epi16(p1, ones16);
            let q2 = _mm256_madd_epi16(p2, ones16);
            let q3 = _mm256_madd_epi16(p3, ones16);
            reduce4_i32_half(q0, q1, q2, q3)
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn reduce4_p16<const QMAX63: bool>(
        p0: __m256i,
        p1: __m256i,
        p2: __m256i,
        p3: __m256i,
        ones16: __m256i,
    ) -> __m128i {
        let sum256 = reduce4_p16_half::<QMAX63>(p0, p1, p2, p3, ones16);
        _mm_add_epi32(
            _mm256_castsi256_si128(sum256),
            _mm256_extracti128_si256(sum256, 1),
        )
    }

    /// Combines two `reduce4_*_half` results into one `8 × i32` vector
    /// `[dot0..dot7]` with `vperm2i128` + `vpaddd`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn combine8_halves(a: __m256i, b: __m256i) -> __m256i {
        let lo = _mm256_permute2x128_si256::<0x20>(a, b);
        let hi = _mm256_permute2x128_si256::<0x31>(a, b);
        _mm256_add_epi32(lo, hi)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn reduce4_i32_half(q0: __m256i, q1: __m256i, q2: __m256i, q3: __m256i) -> __m256i {
        let s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(q0, q1), _mm256_unpackhi_epi32(q0, q1));
        let s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(q2, q3), _mm256_unpackhi_epi32(q2, q3));
        _mm256_add_epi32(
            _mm256_unpacklo_epi64(s01, s23),
            _mm256_unpackhi_epi64(s01, s23),
        )
    }

    /// Reduces four `8 × i32` vectors (`q0..q3`) to `[sum(q0), sum(q1),
    /// sum(q2), sum(q3)]` using single-uop unpack + add instructions (no
    /// microcoded `vphaddd`).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn reduce4_i32(q0: __m256i, q1: __m256i, q2: __m256i, q3: __m256i) -> __m128i {
        let sum256 = reduce4_i32_half(q0, q1, q2, q3);
        _mm_add_epi32(
            _mm256_castsi256_si128(sum256),
            _mm256_extracti128_si256(sum256, 1),
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn unpack_iq4xs_subblock(qs_ptr: *const u8, lut: __m128i, mask_0f: __m128i) -> __m256i {
        let q_raw = unsafe { _mm_loadu_si128(qs_ptr as *const __m128i) };
        let w_lo = _mm_shuffle_epi8(lut, _mm_and_si128(q_raw, mask_0f));
        let w_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q_raw, 4), mask_0f));
        _mm256_set_m128i(w_hi, w_lo)
    }

    #[inline(always)]
    unsafe fn store_8_rows(
        acc: __m256,
        y: *mut f32,
        i: usize,
        j: usize,
        n: usize,
        bval: f32,
        accumulate: bool,
    ) {
        let mut tmp = [0.0f32; 8];
        unsafe {
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
            for (r, &val) in tmp.iter().enumerate() {
                write_out(y, (i + r) * n + j, val, bval, accumulate);
            }
        }
    }

    #[inline(always)]
    unsafe fn store_4_rows(
        acc: __m128,
        y: *mut f32,
        i: usize,
        j: usize,
        n: usize,
        bval: f32,
        accumulate: bool,
    ) {
        let mut tmp = [0.0f32; 4];
        unsafe {
            _mm_storeu_ps(tmp.as_mut_ptr(), acc);
            for (r, &val) in tmp.iter().enumerate() {
                write_out(y, (i + r) * n + j, val, bval, accumulate);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn store_8_cols(
        mut acc: __m256,
        bp: *const f32,
        y: *mut f32,
        i: usize,
        j: usize,
        n: usize,
        accumulate: bool,
    ) {
        unsafe {
            if !bp.is_null() {
                acc = _mm256_add_ps(acc, _mm256_loadu_ps(bp.add(j)));
            }
            let yp = y.add(i * n + j);
            if accumulate {
                acc = _mm256_add_ps(_mm256_loadu_ps(yp), acc);
            }
            _mm256_storeu_ps(yp, acc);
        }
    }

    /// AVX2 + FMA + F16C `IQ4_XS` matmul kernel.
    ///
    /// - For 8-row and 4-row blocks (`m >= 4`), packs 8 (or 4) scalar row dot
    ///   products into one SIMD vector before `vcvtdq2ps` / `vmulps` /
    ///   `vfmadd231ps`, and halves `vpmaddwd` when `QMAX63` holds.
    /// - For single-row decode (`m == 1`) and tail rows (`1..3`), processes 8
    ///   columns at once using the same transpose-reduce + F16C 8-wide scale
    ///   conversion + 8-float vector store.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn matmul_iq4xs_avx2<const QMAX63: bool>(
        p: &Product<Iq4XsMatrix>,
        scales_t: &[f32],
        m_pad: usize,
        y: *mut f32,
        cols: Range<usize>,
    ) {
        let (a, w, bp, m, accumulate) = p.parts();
        let Range { start: c0, end: c1 } = cols;
        const _: () = assert!(GROUP == 32);
        let raw = w.bytes();
        let row_bytes = w.row_bytes;
        let n = w.n;
        let k_blocks = w.k / IQ4_XS_BLOCK_ELEMS;
        let lut = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i) };
        let mask_0f = _mm_set1_epi8(0x0f);
        let ones16 = _mm256_set1_epi16(1);
        let st_ptr = scales_t.as_ptr();

        // Process 8-row and 4-row tiles across every column j in [c0, c1).
        let bulk_rows = m & !3;
        if bulk_rows > 0 {
            for j in c0..c1 {
                let col_ptr = unsafe { raw.as_ptr().add(j * row_bytes) };
                let bval = if bp.is_null() {
                    0.0
                } else {
                    unsafe { *bp.add(j) }
                };

                let mut i = 0;
                while i + 16 <= bulk_rows {
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let xq_base = a.q.as_ptr().add(i * a.k_pad);
                    let stride = a.k_pad;

                    for b in 0..k_blocks {
                        let blk = col_ptr.add(b * IQ4_XS_BLOCK_BYTES);
                        let d = f16_scalar(blk);
                        let sh = (blk.add(2) as *const u16).read_unaligned();
                        for ib in 0..8 {
                            let sl_byte = *blk.add(4 + ib / 2);
                            let ls = i32::from((sl_byte >> (4 * (ib % 2))) & 0x0f)
                                | (i32::from((sh >> (2 * ib)) & 3) << 4);
                            let dl = _mm256_set1_ps(d * (ls - 32) as f32);
                            let g = b * 8 + ib;
                            let wv = unpack_iq4xs_subblock(blk.add(8 + ib * 16), lut, mask_0f);
                            let w_abs = _mm256_abs_epi8(wv);
                            let off = g * 32;

                            macro_rules! row_p16 {
                                ($r:expr) => {
                                    _mm256_maddubs_epi16(
                                        w_abs,
                                        _mm256_sign_epi8(
                                            _mm256_loadu_si256(
                                                xq_base.add($r * stride + off) as *const __m256i
                                            ),
                                            wv,
                                        ),
                                    )
                                };
                            }
                            let h03 = reduce4_p16_half::<QMAX63>(
                                row_p16!(0),
                                row_p16!(1),
                                row_p16!(2),
                                row_p16!(3),
                                ones16,
                            );
                            let h47 = reduce4_p16_half::<QMAX63>(
                                row_p16!(4),
                                row_p16!(5),
                                row_p16!(6),
                                row_p16!(7),
                                ones16,
                            );
                            let dots0 = _mm256_cvtepi32_ps(combine8_halves(h03, h47));
                            let xs0 = _mm256_loadu_ps(st_ptr.add(g * m_pad + i));
                            acc0 = _mm256_fmadd_ps(dots0, _mm256_mul_ps(xs0, dl), acc0);

                            let h8b = reduce4_p16_half::<QMAX63>(
                                row_p16!(8),
                                row_p16!(9),
                                row_p16!(10),
                                row_p16!(11),
                                ones16,
                            );
                            let hcf = reduce4_p16_half::<QMAX63>(
                                row_p16!(12),
                                row_p16!(13),
                                row_p16!(14),
                                row_p16!(15),
                                ones16,
                            );
                            let dots1 = _mm256_cvtepi32_ps(combine8_halves(h8b, hcf));
                            let xs1 = _mm256_loadu_ps(st_ptr.add(g * m_pad + i + 8));
                            acc1 = _mm256_fmadd_ps(dots1, _mm256_mul_ps(xs1, dl), acc1);
                        }
                    }
                    store_8_rows(acc0, y, i, j, n, bval, accumulate);
                    store_8_rows(acc1, y, i + 8, j, n, bval, accumulate);
                    i += 16;
                }

                while i + 8 <= bulk_rows {
                    let xq0 = a.row(i).0.as_ptr();
                    let xq1 = a.row(i + 1).0.as_ptr();
                    let xq2 = a.row(i + 2).0.as_ptr();
                    let xq3 = a.row(i + 3).0.as_ptr();
                    let xq4 = a.row(i + 4).0.as_ptr();
                    let xq5 = a.row(i + 5).0.as_ptr();
                    let xq6 = a.row(i + 6).0.as_ptr();
                    let xq7 = a.row(i + 7).0.as_ptr();
                    let mut acc = _mm256_setzero_ps();

                    for b in 0..k_blocks {
                        let blk = unsafe { col_ptr.add(b * IQ4_XS_BLOCK_BYTES) };
                        let d = f16_scalar(blk);
                        let sh = unsafe { (blk.add(2) as *const u16).read_unaligned() };
                        for ib in 0..8 {
                            let sl_byte = unsafe { *blk.add(4 + ib / 2) };
                            let ls = i32::from((sl_byte >> (4 * (ib % 2))) & 0x0f)
                                | (i32::from((sh >> (2 * ib)) & 3) << 4);
                            let dl = _mm256_set1_ps(d * (ls - 32) as f32);
                            let g = b * 8 + ib;
                            let wv = unpack_iq4xs_subblock(
                                unsafe { blk.add(8 + ib * 16) },
                                lut,
                                mask_0f,
                            );
                            let w_abs = _mm256_abs_epi8(wv);
                            let off = g * 32;

                            let p0 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq0.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let p1 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq1.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let p2 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq2.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let p3 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq3.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let h03 = reduce4_p16_half::<QMAX63>(p0, p1, p2, p3, ones16);

                            let p4 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq4.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let p5 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq5.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let p6 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq6.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let p7 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq7.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let h47 = reduce4_p16_half::<QMAX63>(p4, p5, p6, p7, ones16);

                            let dots = _mm256_cvtepi32_ps(combine8_halves(h03, h47));
                            let xs8 = unsafe { _mm256_loadu_ps(st_ptr.add(g * m_pad + i)) };
                            acc = _mm256_fmadd_ps(dots, _mm256_mul_ps(xs8, dl), acc);
                        }
                    }
                    unsafe { store_8_rows(acc, y, i, j, n, bval, accumulate) };
                    i += 8;
                }

                if i + 4 <= bulk_rows {
                    let xq0 = a.row(i).0.as_ptr();
                    let xq1 = a.row(i + 1).0.as_ptr();
                    let xq2 = a.row(i + 2).0.as_ptr();
                    let xq3 = a.row(i + 3).0.as_ptr();
                    let mut acc = _mm_setzero_ps();

                    for b in 0..k_blocks {
                        let blk = unsafe { col_ptr.add(b * IQ4_XS_BLOCK_BYTES) };
                        let d = f16_scalar(blk);
                        let sh = unsafe { (blk.add(2) as *const u16).read_unaligned() };
                        for ib in 0..8 {
                            let sl_byte = unsafe { *blk.add(4 + ib / 2) };
                            let ls = i32::from((sl_byte >> (4 * (ib % 2))) & 0x0f)
                                | (i32::from((sh >> (2 * ib)) & 3) << 4);
                            let dl = _mm_set1_ps(d * (ls - 32) as f32);
                            let g = b * 8 + ib;
                            let wv = unpack_iq4xs_subblock(
                                unsafe { blk.add(8 + ib * 16) },
                                lut,
                                mask_0f,
                            );
                            let w_abs = _mm256_abs_epi8(wv);
                            let off = g * 32;

                            let p0 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq0.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let p1 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq1.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let p2 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq2.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let p3 = _mm256_maddubs_epi16(
                                w_abs,
                                _mm256_sign_epi8(
                                    unsafe { _mm256_loadu_si256(xq3.add(off) as *const __m256i) },
                                    wv,
                                ),
                            );
                            let s03 = reduce4_p16::<QMAX63>(p0, p1, p2, p3, ones16);
                            let xs4 = unsafe { _mm_loadu_ps(st_ptr.add(g * m_pad + i)) };
                            acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s03), _mm_mul_ps(xs4, dl), acc);
                        }
                    }
                    unsafe { store_4_rows(acc, y, i, j, n, bval, accumulate) };
                }
            }
        }

        // Tail rows (1..3, including m == 1): single-pass 8-column vectorized
        // kernel sharing `d8`, `ls`, and L1d-hot weight blocks across all tail rows.
        let rem = m - bulk_rows;
        if rem > 0 {
            let mut j = c0;
            while j + 8 <= c1 {
                let cp0 = unsafe { raw.as_ptr().add(j * row_bytes) };
                let cp1 = unsafe { cp0.add(row_bytes) };
                let cp2 = unsafe { cp1.add(row_bytes) };
                let cp3 = unsafe { cp2.add(row_bytes) };
                let cp4 = unsafe { cp3.add(row_bytes) };
                let cp5 = unsafe { cp4.add(row_bytes) };
                let cp6 = unsafe { cp5.add(row_bytes) };
                let cp7 = unsafe { cp6.add(row_bytes) };
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let (xq0, xs0) = a.row(bulk_rows);
                let (xq1, xs1) = if rem >= 2 {
                    a.row(bulk_rows + 1)
                } else {
                    (xq0, xs0)
                };
                let (xq2, xs2) = if rem >= 3 {
                    a.row(bulk_rows + 2)
                } else {
                    (xq0, xs0)
                };

                for b in 0..k_blocks {
                    let boff = b * IQ4_XS_BLOCK_BYTES;
                    let b0 = unsafe { cp0.add(boff) };
                    let b1 = unsafe { cp1.add(boff) };
                    let b2 = unsafe { cp2.add(boff) };
                    let b3 = unsafe { cp3.add(boff) };
                    let b4 = unsafe { cp4.add(boff) };
                    let b5 = unsafe { cp5.add(boff) };
                    let b6 = unsafe { cp6.add(boff) };
                    let b7 = unsafe { cp7.add(boff) };
                    let d8 = f16_x8(b0, b1, b2, b3, b4, b5, b6, b7);
                    let sh0 = unsafe { (b0.add(2) as *const u16).read_unaligned() };
                    let sh1 = unsafe { (b1.add(2) as *const u16).read_unaligned() };
                    let sh2 = unsafe { (b2.add(2) as *const u16).read_unaligned() };
                    let sh3 = unsafe { (b3.add(2) as *const u16).read_unaligned() };
                    let sh4 = unsafe { (b4.add(2) as *const u16).read_unaligned() };
                    let sh5 = unsafe { (b5.add(2) as *const u16).read_unaligned() };
                    let sh6 = unsafe { (b6.add(2) as *const u16).read_unaligned() };
                    let sh7 = unsafe { (b7.add(2) as *const u16).read_unaligned() };

                    for ib in 0..8 {
                        let g = b * 8 + ib;
                        let sl_off = 4 + ib / 2;
                        let sl_sh = 4 * (ib % 2);
                        let sh_sh = 2 * ib;
                        let qoff = 8 + ib * 16;

                        macro_rules! col_ls {
                            ($blk:expr, $sh:expr) => {
                                (i32::from((unsafe { *$blk.add(sl_off) } >> sl_sh) & 0x0f)
                                    | (i32::from(($sh >> sh_sh) & 3) << 4))
                                    - 32
                            };
                        }
                        let ls8 = _mm256_setr_epi32(
                            col_ls!(b0, sh0),
                            col_ls!(b1, sh1),
                            col_ls!(b2, sh2),
                            col_ls!(b3, sh3),
                            col_ls!(b4, sh4),
                            col_ls!(b5, sh5),
                            col_ls!(b6, sh6),
                            col_ls!(b7, sh7),
                        );

                        macro_rules! accum_row {
                            ($acc:expr, $xq:expr, $xs:expr) => {{
                                let xv = unsafe {
                                    _mm256_loadu_si256($xq.as_ptr().add(g * 32) as *const __m256i)
                                };
                                macro_rules! col_p16 {
                                    ($blk:expr) => {{
                                        let wv = unpack_iq4xs_subblock(
                                            unsafe { $blk.add(qoff) },
                                            lut,
                                            mask_0f,
                                        );
                                        _mm256_maddubs_epi16(
                                            _mm256_abs_epi8(wv),
                                            _mm256_sign_epi8(xv, wv),
                                        )
                                    }};
                                }
                                let h03 = reduce4_p16_half::<QMAX63>(
                                    col_p16!(b0),
                                    col_p16!(b1),
                                    col_p16!(b2),
                                    col_p16!(b3),
                                    ones16,
                                );
                                let h47 = reduce4_p16_half::<QMAX63>(
                                    col_p16!(b4),
                                    col_p16!(b5),
                                    col_p16!(b6),
                                    col_p16!(b7),
                                    ones16,
                                );
                                let dots = _mm256_cvtepi32_ps(_mm256_mullo_epi32(
                                    combine8_halves(h03, h47),
                                    ls8,
                                ));
                                $acc = _mm256_fmadd_ps(
                                    dots,
                                    _mm256_mul_ps(d8, _mm256_set1_ps($xs[g])),
                                    $acc,
                                );
                            }};
                        }
                        if rem == 1 {
                            accum_row!(acc0, xq0, xs0);
                        } else if rem == 2 {
                            accum_row!(acc0, xq0, xs0);
                            accum_row!(acc1, xq1, xs1);
                        } else {
                            accum_row!(acc0, xq0, xs0);
                            accum_row!(acc1, xq1, xs1);
                            accum_row!(acc2, xq2, xs2);
                        }
                    }
                }
                store_8_cols(acc0, bp, y, bulk_rows, j, n, accumulate);
                if rem >= 2 {
                    store_8_cols(acc1, bp, y, bulk_rows + 1, j, n, accumulate);
                }
                if rem >= 3 {
                    store_8_cols(acc2, bp, y, bulk_rows + 2, j, n, accumulate);
                }
                j += 8;
            }
            while j < c1 {
                let col_ptr = unsafe { raw.as_ptr().add(j * row_bytes) };
                let bval = if bp.is_null() {
                    0.0
                } else {
                    unsafe { *bp.add(j) }
                };
                let (xq0, xs0) = a.row(bulk_rows);
                let (xq1, xs1) = if rem >= 2 {
                    a.row(bulk_rows + 1)
                } else {
                    (xq0, xs0)
                };
                let (xq2, xs2) = if rem >= 3 {
                    a.row(bulk_rows + 2)
                } else {
                    (xq0, xs0)
                };
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                for b in 0..k_blocks {
                    let blk = unsafe { col_ptr.add(b * IQ4_XS_BLOCK_BYTES) };
                    let d = f16_scalar(blk);
                    let sh = unsafe { (blk.add(2) as *const u16).read_unaligned() };
                    for ib in 0..8 {
                        let sl_byte = unsafe { *blk.add(4 + ib / 2) };
                        let ls = i32::from((sl_byte >> (4 * (ib % 2))) & 0x0f)
                            | (i32::from((sh >> (2 * ib)) & 3) << 4);
                        let dl = d * (ls - 32) as f32;
                        let g = b * 8 + ib;
                        let wv =
                            unpack_iq4xs_subblock(unsafe { blk.add(8 + ib * 16) }, lut, mask_0f);
                        let wa = _mm256_abs_epi8(wv);
                        macro_rules! accum_s {
                            ($acc:expr, $xq:expr, $xs:expr) => {{
                                let xv = unsafe {
                                    _mm256_loadu_si256($xq.as_ptr().add(g * 32) as *const __m256i)
                                };
                                let p = _mm256_madd_epi16(
                                    _mm256_maddubs_epi16(wa, _mm256_sign_epi8(xv, wv)),
                                    ones16,
                                );
                                $acc = _mm256_fmadd_ps(
                                    _mm256_cvtepi32_ps(p),
                                    _mm256_set1_ps(dl * $xs[g]),
                                    $acc,
                                );
                            }};
                        }
                        accum_s!(acc0, xq0, xs0);
                        if rem >= 2 {
                            accum_s!(acc1, xq1, xs1);
                        }
                        if rem >= 3 {
                            accum_s!(acc2, xq2, xs2);
                        }
                    }
                }
                unsafe {
                    write_out(y, bulk_rows * n + j, hsum256_ps(acc0), bval, accumulate);
                    if rem >= 2 {
                        write_out(
                            y,
                            (bulk_rows + 1) * n + j,
                            hsum256_ps(acc1),
                            bval,
                            accumulate,
                        );
                    }
                    if rem >= 3 {
                        write_out(
                            y,
                            (bulk_rows + 2) * n + j,
                            hsum256_ps(acc2),
                            bval,
                            accumulate,
                        );
                    }
                }
                j += 1;
            }
        }
    }

    /// AVX2 + FMA + F16C `Q8_0` matmul kernel.
    ///
    /// Exact for all `w in [-128, 127]` and `x in [-127, 127]` (or `[-63, 63]`
    /// when `QMAX63` is true): `vpabsb(-128) = 128u8`, `vpsignb(x, -128) = -x`,
    /// and with `QMAX63`, `2 * 2 * 128 * 63 = 32,256 <= 32,767`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn matmul_q8_0_avx2<const QMAX63: bool>(
        p: &Product<Q8_0Matrix>,
        scales_t: &[f32],
        m_pad: usize,
        y: *mut f32,
        cols: Range<usize>,
    ) {
        let (a, w, bp, m, accumulate) = p.parts();
        let Range { start: c0, end: c1 } = cols;
        const _: () = assert!(GROUP == 32);
        let raw = w.bytes();
        let row_bytes = w.row_bytes;
        let n = w.n;
        let k_groups = w.k / Q8_0_BLOCK_ELEMS;
        let ones16 = _mm256_set1_epi16(1);
        let st_ptr = scales_t.as_ptr();

        let bulk_rows = m & !3;
        if bulk_rows > 0 {
            for j in c0..c1 {
                let col_ptr = unsafe { raw.as_ptr().add(j * row_bytes) };
                let bval = if bp.is_null() {
                    0.0
                } else {
                    unsafe { *bp.add(j) }
                };

                let mut i = 0;
                while i + 16 <= bulk_rows {
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let xq_base = a.q.as_ptr().add(i * a.k_pad);
                    let stride = a.k_pad;

                    for g in 0..k_groups {
                        let blk = col_ptr.add(g * Q8_0_BLOCK_BYTES);
                        let d = _mm256_set1_ps(f16_scalar(blk));
                        let wv = _mm256_loadu_si256(blk.add(2) as *const __m256i);
                        let w_abs = _mm256_abs_epi8(wv);
                        let off = g * 32;

                        macro_rules! row_p16 {
                            ($r:expr) => {
                                _mm256_maddubs_epi16(
                                    w_abs,
                                    _mm256_sign_epi8(
                                        _mm256_loadu_si256(
                                            xq_base.add($r * stride + off) as *const __m256i
                                        ),
                                        wv,
                                    ),
                                )
                            };
                        }
                        let h03 = reduce4_p16_half::<QMAX63>(
                            row_p16!(0),
                            row_p16!(1),
                            row_p16!(2),
                            row_p16!(3),
                            ones16,
                        );
                        let h47 = reduce4_p16_half::<QMAX63>(
                            row_p16!(4),
                            row_p16!(5),
                            row_p16!(6),
                            row_p16!(7),
                            ones16,
                        );
                        let dots0 = _mm256_cvtepi32_ps(combine8_halves(h03, h47));
                        let xs0 = _mm256_loadu_ps(st_ptr.add(g * m_pad + i));
                        acc0 = _mm256_fmadd_ps(dots0, _mm256_mul_ps(xs0, d), acc0);

                        let h8b = reduce4_p16_half::<QMAX63>(
                            row_p16!(8),
                            row_p16!(9),
                            row_p16!(10),
                            row_p16!(11),
                            ones16,
                        );
                        let hcf = reduce4_p16_half::<QMAX63>(
                            row_p16!(12),
                            row_p16!(13),
                            row_p16!(14),
                            row_p16!(15),
                            ones16,
                        );
                        let dots1 = _mm256_cvtepi32_ps(combine8_halves(h8b, hcf));
                        let xs1 = _mm256_loadu_ps(st_ptr.add(g * m_pad + i + 8));
                        acc1 = _mm256_fmadd_ps(dots1, _mm256_mul_ps(xs1, d), acc1);
                    }
                    store_8_rows(acc0, y, i, j, n, bval, accumulate);
                    store_8_rows(acc1, y, i + 8, j, n, bval, accumulate);
                    i += 16;
                }

                while i + 8 <= bulk_rows {
                    let xq0 = a.row(i).0.as_ptr();
                    let xq1 = a.row(i + 1).0.as_ptr();
                    let xq2 = a.row(i + 2).0.as_ptr();
                    let xq3 = a.row(i + 3).0.as_ptr();
                    let xq4 = a.row(i + 4).0.as_ptr();
                    let xq5 = a.row(i + 5).0.as_ptr();
                    let xq6 = a.row(i + 6).0.as_ptr();
                    let xq7 = a.row(i + 7).0.as_ptr();
                    let mut acc = _mm256_setzero_ps();

                    for g in 0..k_groups {
                        let blk = unsafe { col_ptr.add(g * Q8_0_BLOCK_BYTES) };
                        let d = _mm256_set1_ps(f16_scalar(blk));
                        let wv = unsafe { _mm256_loadu_si256(blk.add(2) as *const __m256i) };
                        let w_abs = _mm256_abs_epi8(wv);
                        let off = g * 32;

                        let p0 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq0.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let p1 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq1.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let p2 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq2.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let p3 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq3.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let h03 = reduce4_p16_half::<QMAX63>(p0, p1, p2, p3, ones16);

                        let p4 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq4.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let p5 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq5.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let p6 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq6.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let p7 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq7.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let h47 = reduce4_p16_half::<QMAX63>(p4, p5, p6, p7, ones16);

                        let dots = _mm256_cvtepi32_ps(combine8_halves(h03, h47));
                        let xs8 = unsafe { _mm256_loadu_ps(st_ptr.add(g * m_pad + i)) };
                        acc = _mm256_fmadd_ps(dots, _mm256_mul_ps(xs8, d), acc);
                    }
                    unsafe { store_8_rows(acc, y, i, j, n, bval, accumulate) };
                    i += 8;
                }

                if i + 4 <= bulk_rows {
                    let xq0 = a.row(i).0.as_ptr();
                    let xq1 = a.row(i + 1).0.as_ptr();
                    let xq2 = a.row(i + 2).0.as_ptr();
                    let xq3 = a.row(i + 3).0.as_ptr();
                    let mut acc = _mm_setzero_ps();

                    for g in 0..k_groups {
                        let blk = unsafe { col_ptr.add(g * Q8_0_BLOCK_BYTES) };
                        let d = _mm_set1_ps(f16_scalar(blk));
                        let wv = unsafe { _mm256_loadu_si256(blk.add(2) as *const __m256i) };
                        let w_abs = _mm256_abs_epi8(wv);
                        let off = g * 32;

                        let p0 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq0.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let p1 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq1.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let p2 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq2.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let p3 = _mm256_maddubs_epi16(
                            w_abs,
                            _mm256_sign_epi8(
                                unsafe { _mm256_loadu_si256(xq3.add(off) as *const __m256i) },
                                wv,
                            ),
                        );
                        let s03 = reduce4_p16::<QMAX63>(p0, p1, p2, p3, ones16);
                        let xs4 = unsafe { _mm_loadu_ps(st_ptr.add(g * m_pad + i)) };
                        acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s03), _mm_mul_ps(xs4, d), acc);
                    }
                    unsafe { store_4_rows(acc, y, i, j, n, bval, accumulate) };
                }
            }
        }

        // Tail rows (1..3, including m == 1): single-pass 8-column vectorized
        // kernel sharing `d8` and L1d-hot weight blocks across all tail rows.
        let rem = m - bulk_rows;
        if rem > 0 {
            let mut j = c0;
            while j + 8 <= c1 {
                let cp0 = unsafe { raw.as_ptr().add(j * row_bytes) };
                let cp1 = unsafe { cp0.add(row_bytes) };
                let cp2 = unsafe { cp1.add(row_bytes) };
                let cp3 = unsafe { cp2.add(row_bytes) };
                let cp4 = unsafe { cp3.add(row_bytes) };
                let cp5 = unsafe { cp4.add(row_bytes) };
                let cp6 = unsafe { cp5.add(row_bytes) };
                let cp7 = unsafe { cp6.add(row_bytes) };
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let (xq0, xs0) = a.row(bulk_rows);
                let (xq1, xs1) = if rem >= 2 {
                    a.row(bulk_rows + 1)
                } else {
                    (xq0, xs0)
                };
                let (xq2, xs2) = if rem >= 3 {
                    a.row(bulk_rows + 2)
                } else {
                    (xq0, xs0)
                };

                for g in 0..k_groups {
                    let boff = g * Q8_0_BLOCK_BYTES;
                    let b0 = unsafe { cp0.add(boff) };
                    let b1 = unsafe { cp1.add(boff) };
                    let b2 = unsafe { cp2.add(boff) };
                    let b3 = unsafe { cp3.add(boff) };
                    let b4 = unsafe { cp4.add(boff) };
                    let b5 = unsafe { cp5.add(boff) };
                    let b6 = unsafe { cp6.add(boff) };
                    let b7 = unsafe { cp7.add(boff) };
                    let d8 = f16_x8(b0, b1, b2, b3, b4, b5, b6, b7);

                    macro_rules! accum_row {
                        ($acc:expr, $xq:expr, $xs:expr) => {{
                            let xv = unsafe {
                                _mm256_loadu_si256($xq.as_ptr().add(g * 32) as *const __m256i)
                            };
                            macro_rules! col_p16 {
                                ($blk:expr) => {{
                                    let wv = unsafe {
                                        _mm256_loadu_si256($blk.add(2) as *const __m256i)
                                    };
                                    _mm256_maddubs_epi16(
                                        _mm256_abs_epi8(wv),
                                        _mm256_sign_epi8(xv, wv),
                                    )
                                }};
                            }
                            let h03 = reduce4_p16_half::<QMAX63>(
                                col_p16!(b0),
                                col_p16!(b1),
                                col_p16!(b2),
                                col_p16!(b3),
                                ones16,
                            );
                            let h47 = reduce4_p16_half::<QMAX63>(
                                col_p16!(b4),
                                col_p16!(b5),
                                col_p16!(b6),
                                col_p16!(b7),
                                ones16,
                            );
                            let dots = _mm256_cvtepi32_ps(combine8_halves(h03, h47));
                            $acc = _mm256_fmadd_ps(
                                dots,
                                _mm256_mul_ps(d8, _mm256_set1_ps($xs[g])),
                                $acc,
                            );
                        }};
                    }
                    if rem == 1 {
                        accum_row!(acc0, xq0, xs0);
                    } else if rem == 2 {
                        accum_row!(acc0, xq0, xs0);
                        accum_row!(acc1, xq1, xs1);
                    } else {
                        accum_row!(acc0, xq0, xs0);
                        accum_row!(acc1, xq1, xs1);
                        accum_row!(acc2, xq2, xs2);
                    }
                }
                store_8_cols(acc0, bp, y, bulk_rows, j, n, accumulate);
                if rem >= 2 {
                    store_8_cols(acc1, bp, y, bulk_rows + 1, j, n, accumulate);
                }
                if rem >= 3 {
                    store_8_cols(acc2, bp, y, bulk_rows + 2, j, n, accumulate);
                }
                j += 8;
            }
            while j < c1 {
                let col_ptr = unsafe { raw.as_ptr().add(j * row_bytes) };
                let bval = if bp.is_null() {
                    0.0
                } else {
                    unsafe { *bp.add(j) }
                };
                let (xq0, xs0) = a.row(bulk_rows);
                let (xq1, xs1) = if rem >= 2 {
                    a.row(bulk_rows + 1)
                } else {
                    (xq0, xs0)
                };
                let (xq2, xs2) = if rem >= 3 {
                    a.row(bulk_rows + 2)
                } else {
                    (xq0, xs0)
                };
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                for g in 0..k_groups {
                    let blk = unsafe { col_ptr.add(g * Q8_0_BLOCK_BYTES) };
                    let d = f16_scalar(blk);
                    let wv = unsafe { _mm256_loadu_si256(blk.add(2) as *const __m256i) };
                    let wa = _mm256_abs_epi8(wv);
                    macro_rules! accum_s {
                        ($acc:expr, $xq:expr, $xs:expr) => {{
                            let xv = unsafe {
                                _mm256_loadu_si256($xq.as_ptr().add(g * 32) as *const __m256i)
                            };
                            let p = _mm256_madd_epi16(
                                _mm256_maddubs_epi16(wa, _mm256_sign_epi8(xv, wv)),
                                ones16,
                            );
                            $acc = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(p),
                                _mm256_set1_ps(d * $xs[g]),
                                $acc,
                            );
                        }};
                    }
                    accum_s!(acc0, xq0, xs0);
                    if rem >= 2 {
                        accum_s!(acc1, xq1, xs1);
                    }
                    if rem >= 3 {
                        accum_s!(acc2, xq2, xs2);
                    }
                }
                unsafe {
                    write_out(y, bulk_rows * n + j, hsum256_ps(acc0), bval, accumulate);
                    if rem >= 2 {
                        write_out(
                            y,
                            (bulk_rows + 1) * n + j,
                            hsum256_ps(acc1),
                            bval,
                            accumulate,
                        );
                    }
                    if rem >= 3 {
                        write_out(
                            y,
                            (bulk_rows + 2) * n + j,
                            hsum256_ps(acc2),
                            bval,
                            accumulate,
                        );
                    }
                }
                j += 1;
            }
        }
    }

    /// Generates AVX-VNNI and AVX-512 VNNI kernels (using `vpdpbusd` to fuse
    /// `vpmaddubsw + vpmaddwd` into one instruction at full `qmax = 127`).
    /// `$dpbusd` must be `_mm256_dpbusd_avx_epi32` (VEX) for AVX-VNNI and
    /// `_mm256_dpbusd_epi32` (EVEX) for AVX-512 VNNI; using the EVEX intrinsic
    /// in an AVX-VNNI-only function emits an AVX-512 instruction that faults
    /// with `STATUS_ILLEGAL_INSTRUCTION` on CPUs without AVX-512 (e.g. Intel
    /// 12th–14th gen).
    macro_rules! define_vnni_kernels {
        ($iq4_fn:ident, $q8_fn:ident, $dpbusd:ident, $features:literal) => {
            #[target_feature(enable = $features)]
            pub(super) unsafe fn $iq4_fn(
                p: &Product<Iq4XsMatrix>,
                scales_t: &[f32],
                m_pad: usize,
                y: *mut f32,
                cols: Range<usize>,
            ) {
                let (a, w, bp, m, accumulate) = p.parts();
                let Range { start: c0, end: c1 } = cols;
                const _: () = assert!(GROUP == 32);
                let raw = w.bytes();
                let row_bytes = w.row_bytes;
                let n = w.n;
                let k_blocks = w.k / IQ4_XS_BLOCK_ELEMS;
                let lut = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i) };
                let mask_0f = _mm_set1_epi8(0x0f);
                let zero = _mm256_setzero_si256();
                let st_ptr = scales_t.as_ptr();

                let bulk_rows = m & !3;
                if bulk_rows > 0 {
                    for j in c0..c1 {
                        let col_ptr = unsafe { raw.as_ptr().add(j * row_bytes) };
                        let bval = if bp.is_null() {
                            0.0
                        } else {
                            unsafe { *bp.add(j) }
                        };
                        let mut i = 0;
                        while i + 8 <= bulk_rows {
                            let xq0 = a.row(i).0.as_ptr();
                            let xq1 = a.row(i + 1).0.as_ptr();
                            let xq2 = a.row(i + 2).0.as_ptr();
                            let xq3 = a.row(i + 3).0.as_ptr();
                            let xq4 = a.row(i + 4).0.as_ptr();
                            let xq5 = a.row(i + 5).0.as_ptr();
                            let xq6 = a.row(i + 6).0.as_ptr();
                            let xq7 = a.row(i + 7).0.as_ptr();
                            let mut acc = _mm256_setzero_ps();

                            for b in 0..k_blocks {
                                let blk = unsafe { col_ptr.add(b * IQ4_XS_BLOCK_BYTES) };
                                let d = f16_scalar(blk);
                                let sh = unsafe { (blk.add(2) as *const u16).read_unaligned() };
                                for ib in 0..8 {
                                    let sl_byte = unsafe { *blk.add(4 + ib / 2) };
                                    let ls = i32::from((sl_byte >> (4 * (ib % 2))) & 0x0f)
                                        | (i32::from((sh >> (2 * ib)) & 3) << 4);
                                    let dl = _mm256_set1_ps(d * (ls - 32) as f32);
                                    let g = b * 8 + ib;
                                    let wv = unpack_iq4xs_subblock(
                                        unsafe { blk.add(8 + ib * 16) },
                                        lut,
                                        mask_0f,
                                    );
                                    let w_abs = _mm256_abs_epi8(wv);
                                    let off = g * 32;

                                    macro_rules! dp {
                                        ($xq:expr) => {
                                            $dpbusd(
                                                zero,
                                                w_abs,
                                                _mm256_sign_epi8(
                                                    unsafe {
                                                        _mm256_loadu_si256(
                                                            $xq.add(off) as *const __m256i
                                                        )
                                                    },
                                                    wv,
                                                ),
                                            )
                                        };
                                    }
                                    let s03 = reduce4_i32(dp!(xq0), dp!(xq1), dp!(xq2), dp!(xq3));
                                    let s47 = reduce4_i32(dp!(xq4), dp!(xq5), dp!(xq6), dp!(xq7));
                                    let dots = _mm256_cvtepi32_ps(_mm256_set_m128i(s47, s03));
                                    let xs8 = unsafe { _mm256_loadu_ps(st_ptr.add(g * m_pad + i)) };
                                    acc = _mm256_fmadd_ps(dots, _mm256_mul_ps(xs8, dl), acc);
                                }
                            }
                            unsafe { store_8_rows(acc, y, i, j, n, bval, accumulate) };
                            i += 8;
                        }
                        if i + 4 <= bulk_rows {
                            let xq0 = a.row(i).0.as_ptr();
                            let xq1 = a.row(i + 1).0.as_ptr();
                            let xq2 = a.row(i + 2).0.as_ptr();
                            let xq3 = a.row(i + 3).0.as_ptr();
                            let mut acc = _mm_setzero_ps();
                            for b in 0..k_blocks {
                                let blk = unsafe { col_ptr.add(b * IQ4_XS_BLOCK_BYTES) };
                                let d = f16_scalar(blk);
                                let sh = unsafe { (blk.add(2) as *const u16).read_unaligned() };
                                for ib in 0..8 {
                                    let sl_byte = unsafe { *blk.add(4 + ib / 2) };
                                    let ls = i32::from((sl_byte >> (4 * (ib % 2))) & 0x0f)
                                        | (i32::from((sh >> (2 * ib)) & 3) << 4);
                                    let dl = _mm_set1_ps(d * (ls - 32) as f32);
                                    let g = b * 8 + ib;
                                    let wv = unpack_iq4xs_subblock(
                                        unsafe { blk.add(8 + ib * 16) },
                                        lut,
                                        mask_0f,
                                    );
                                    let w_abs = _mm256_abs_epi8(wv);
                                    let off = g * 32;
                                    macro_rules! dp {
                                        ($xq:expr) => {
                                            $dpbusd(
                                                zero,
                                                w_abs,
                                                _mm256_sign_epi8(
                                                    unsafe {
                                                        _mm256_loadu_si256(
                                                            $xq.add(off) as *const __m256i
                                                        )
                                                    },
                                                    wv,
                                                ),
                                            )
                                        };
                                    }
                                    let s03 = reduce4_i32(dp!(xq0), dp!(xq1), dp!(xq2), dp!(xq3));
                                    let xs4 = unsafe { _mm_loadu_ps(st_ptr.add(g * m_pad + i)) };
                                    acc = _mm_fmadd_ps(
                                        _mm_cvtepi32_ps(s03),
                                        _mm_mul_ps(xs4, dl),
                                        acc,
                                    );
                                }
                            }
                            unsafe { store_4_rows(acc, y, i, j, n, bval, accumulate) };
                        }
                    }
                }

                let rem = m - bulk_rows;
                if rem > 0 {
                    let mut j = c0;
                    while j + 8 <= c1 {
                        let cp0 = unsafe { raw.as_ptr().add(j * row_bytes) };
                        let cp1 = unsafe { cp0.add(row_bytes) };
                        let cp2 = unsafe { cp1.add(row_bytes) };
                        let cp3 = unsafe { cp2.add(row_bytes) };
                        let cp4 = unsafe { cp3.add(row_bytes) };
                        let cp5 = unsafe { cp4.add(row_bytes) };
                        let cp6 = unsafe { cp5.add(row_bytes) };
                        let cp7 = unsafe { cp6.add(row_bytes) };
                        let mut acc0 = _mm256_setzero_ps();
                        let mut acc1 = _mm256_setzero_ps();
                        let mut acc2 = _mm256_setzero_ps();
                        let (xq0, xs0) = a.row(bulk_rows);
                        let (xq1, xs1) = if rem >= 2 {
                            a.row(bulk_rows + 1)
                        } else {
                            (xq0, xs0)
                        };
                        let (xq2, xs2) = if rem >= 3 {
                            a.row(bulk_rows + 2)
                        } else {
                            (xq0, xs0)
                        };
                        for b in 0..k_blocks {
                            let boff = b * IQ4_XS_BLOCK_BYTES;
                            let b0 = unsafe { cp0.add(boff) };
                            let b1 = unsafe { cp1.add(boff) };
                            let b2 = unsafe { cp2.add(boff) };
                            let b3 = unsafe { cp3.add(boff) };
                            let b4 = unsafe { cp4.add(boff) };
                            let b5 = unsafe { cp5.add(boff) };
                            let b6 = unsafe { cp6.add(boff) };
                            let b7 = unsafe { cp7.add(boff) };
                            let d8 = f16_x8(b0, b1, b2, b3, b4, b5, b6, b7);
                            let sh0 = unsafe { (b0.add(2) as *const u16).read_unaligned() };
                            let sh1 = unsafe { (b1.add(2) as *const u16).read_unaligned() };
                            let sh2 = unsafe { (b2.add(2) as *const u16).read_unaligned() };
                            let sh3 = unsafe { (b3.add(2) as *const u16).read_unaligned() };
                            let sh4 = unsafe { (b4.add(2) as *const u16).read_unaligned() };
                            let sh5 = unsafe { (b5.add(2) as *const u16).read_unaligned() };
                            let sh6 = unsafe { (b6.add(2) as *const u16).read_unaligned() };
                            let sh7 = unsafe { (b7.add(2) as *const u16).read_unaligned() };
                            for ib in 0..8 {
                                let g = b * 8 + ib;
                                let sl_off = 4 + ib / 2;
                                let sl_sh = 4 * (ib % 2);
                                let sh_sh = 2 * ib;
                                let qoff = 8 + ib * 16;
                                macro_rules! col_ls {
                                    ($blk:expr, $sh:expr) => {
                                        (i32::from((unsafe { *$blk.add(sl_off) } >> sl_sh) & 0x0f)
                                            | (i32::from(($sh >> sh_sh) & 3) << 4))
                                            - 32
                                    };
                                }
                                let ls8 = _mm256_setr_epi32(
                                    col_ls!(b0, sh0),
                                    col_ls!(b1, sh1),
                                    col_ls!(b2, sh2),
                                    col_ls!(b3, sh3),
                                    col_ls!(b4, sh4),
                                    col_ls!(b5, sh5),
                                    col_ls!(b6, sh6),
                                    col_ls!(b7, sh7),
                                );
                                macro_rules! accum_row {
                                    ($acc:expr, $xq:expr, $xs:expr) => {{
                                        let xv = unsafe {
                                            _mm256_loadu_si256(
                                                $xq.as_ptr().add(g * 32) as *const __m256i
                                            )
                                        };
                                        macro_rules! col_dp {
                                            ($blk:expr) => {{
                                                let wv = unpack_iq4xs_subblock(
                                                    unsafe { $blk.add(qoff) },
                                                    lut,
                                                    mask_0f,
                                                );
                                                $dpbusd(
                                                    zero,
                                                    _mm256_abs_epi8(wv),
                                                    _mm256_sign_epi8(xv, wv),
                                                )
                                            }};
                                        }
                                        let s03 = reduce4_i32(
                                            col_dp!(b0),
                                            col_dp!(b1),
                                            col_dp!(b2),
                                            col_dp!(b3),
                                        );
                                        let s47 = reduce4_i32(
                                            col_dp!(b4),
                                            col_dp!(b5),
                                            col_dp!(b6),
                                            col_dp!(b7),
                                        );
                                        let dots = _mm256_cvtepi32_ps(_mm256_mullo_epi32(
                                            _mm256_set_m128i(s47, s03),
                                            ls8,
                                        ));
                                        $acc = _mm256_fmadd_ps(
                                            dots,
                                            _mm256_mul_ps(d8, _mm256_set1_ps($xs[g])),
                                            $acc,
                                        );
                                    }};
                                }
                                if rem == 1 {
                                    accum_row!(acc0, xq0, xs0);
                                } else if rem == 2 {
                                    accum_row!(acc0, xq0, xs0);
                                    accum_row!(acc1, xq1, xs1);
                                } else {
                                    accum_row!(acc0, xq0, xs0);
                                    accum_row!(acc1, xq1, xs1);
                                    accum_row!(acc2, xq2, xs2);
                                }
                            }
                        }
                        store_8_cols(acc0, bp, y, bulk_rows, j, n, accumulate);
                        if rem >= 2 {
                            store_8_cols(acc1, bp, y, bulk_rows + 1, j, n, accumulate);
                        }
                        if rem >= 3 {
                            store_8_cols(acc2, bp, y, bulk_rows + 2, j, n, accumulate);
                        }
                        j += 8;
                    }
                    while j < c1 {
                        let col_ptr = unsafe { raw.as_ptr().add(j * row_bytes) };
                        let bval = if bp.is_null() {
                            0.0
                        } else {
                            unsafe { *bp.add(j) }
                        };
                        let (xq0, xs0) = a.row(bulk_rows);
                        let (xq1, xs1) = if rem >= 2 {
                            a.row(bulk_rows + 1)
                        } else {
                            (xq0, xs0)
                        };
                        let (xq2, xs2) = if rem >= 3 {
                            a.row(bulk_rows + 2)
                        } else {
                            (xq0, xs0)
                        };
                        let mut acc0 = _mm256_setzero_ps();
                        let mut acc1 = _mm256_setzero_ps();
                        let mut acc2 = _mm256_setzero_ps();
                        for b in 0..k_blocks {
                            let blk = unsafe { col_ptr.add(b * IQ4_XS_BLOCK_BYTES) };
                            let d = f16_scalar(blk);
                            let sh = unsafe { (blk.add(2) as *const u16).read_unaligned() };
                            for ib in 0..8 {
                                let sl_byte = unsafe { *blk.add(4 + ib / 2) };
                                let ls = i32::from((sl_byte >> (4 * (ib % 2))) & 0x0f)
                                    | (i32::from((sh >> (2 * ib)) & 3) << 4);
                                let dl = d * (ls - 32) as f32;
                                let g = b * 8 + ib;
                                let wv = unpack_iq4xs_subblock(
                                    unsafe { blk.add(8 + ib * 16) },
                                    lut,
                                    mask_0f,
                                );
                                let wa = _mm256_abs_epi8(wv);
                                macro_rules! accum_s {
                                    ($acc:expr, $xq:expr, $xs:expr) => {{
                                        let xv = unsafe {
                                            _mm256_loadu_si256(
                                                $xq.as_ptr().add(g * 32) as *const __m256i
                                            )
                                        };
                                        let p = $dpbusd(zero, wa, _mm256_sign_epi8(xv, wv));
                                        $acc = _mm256_fmadd_ps(
                                            _mm256_cvtepi32_ps(p),
                                            _mm256_set1_ps(dl * $xs[g]),
                                            $acc,
                                        );
                                    }};
                                }
                                accum_s!(acc0, xq0, xs0);
                                if rem >= 2 {
                                    accum_s!(acc1, xq1, xs1);
                                }
                                if rem >= 3 {
                                    accum_s!(acc2, xq2, xs2);
                                }
                            }
                        }
                        unsafe {
                            write_out(y, bulk_rows * n + j, hsum256_ps(acc0), bval, accumulate);
                            if rem >= 2 {
                                write_out(
                                    y,
                                    (bulk_rows + 1) * n + j,
                                    hsum256_ps(acc1),
                                    bval,
                                    accumulate,
                                );
                            }
                            if rem >= 3 {
                                write_out(
                                    y,
                                    (bulk_rows + 2) * n + j,
                                    hsum256_ps(acc2),
                                    bval,
                                    accumulate,
                                );
                            }
                        }
                        j += 1;
                    }
                }
            }

            #[target_feature(enable = $features)]
            pub(super) unsafe fn $q8_fn(
                p: &Product<Q8_0Matrix>,
                scales_t: &[f32],
                m_pad: usize,
                y: *mut f32,
                cols: Range<usize>,
            ) {
                let (a, w, bp, m, accumulate) = p.parts();
                let Range { start: c0, end: c1 } = cols;
                const _: () = assert!(GROUP == 32);
                let raw = w.bytes();
                let row_bytes = w.row_bytes;
                let n = w.n;
                let k_groups = w.k / Q8_0_BLOCK_ELEMS;
                let zero = _mm256_setzero_si256();
                let st_ptr = scales_t.as_ptr();

                let bulk_rows = m & !3;
                if bulk_rows > 0 {
                    for j in c0..c1 {
                        let col_ptr = unsafe { raw.as_ptr().add(j * row_bytes) };
                        let bval = if bp.is_null() {
                            0.0
                        } else {
                            unsafe { *bp.add(j) }
                        };
                        let mut i = 0;
                        while i + 8 <= bulk_rows {
                            let xq0 = a.row(i).0.as_ptr();
                            let xq1 = a.row(i + 1).0.as_ptr();
                            let xq2 = a.row(i + 2).0.as_ptr();
                            let xq3 = a.row(i + 3).0.as_ptr();
                            let xq4 = a.row(i + 4).0.as_ptr();
                            let xq5 = a.row(i + 5).0.as_ptr();
                            let xq6 = a.row(i + 6).0.as_ptr();
                            let xq7 = a.row(i + 7).0.as_ptr();
                            let mut acc = _mm256_setzero_ps();
                            for g in 0..k_groups {
                                let blk = unsafe { col_ptr.add(g * Q8_0_BLOCK_BYTES) };
                                let d = _mm256_set1_ps(f16_scalar(blk));
                                let wv =
                                    unsafe { _mm256_loadu_si256(blk.add(2) as *const __m256i) };
                                let w_abs = _mm256_abs_epi8(wv);
                                let off = g * 32;
                                macro_rules! dp {
                                    ($xq:expr) => {
                                        $dpbusd(
                                            zero,
                                            w_abs,
                                            _mm256_sign_epi8(
                                                unsafe {
                                                    _mm256_loadu_si256(
                                                        $xq.add(off) as *const __m256i
                                                    )
                                                },
                                                wv,
                                            ),
                                        )
                                    };
                                }
                                let s03 = reduce4_i32(dp!(xq0), dp!(xq1), dp!(xq2), dp!(xq3));
                                let s47 = reduce4_i32(dp!(xq4), dp!(xq5), dp!(xq6), dp!(xq7));
                                let dots = _mm256_cvtepi32_ps(_mm256_set_m128i(s47, s03));
                                let xs8 = unsafe { _mm256_loadu_ps(st_ptr.add(g * m_pad + i)) };
                                acc = _mm256_fmadd_ps(dots, _mm256_mul_ps(xs8, d), acc);
                            }
                            unsafe { store_8_rows(acc, y, i, j, n, bval, accumulate) };
                            i += 8;
                        }
                        if i + 4 <= bulk_rows {
                            let xq0 = a.row(i).0.as_ptr();
                            let xq1 = a.row(i + 1).0.as_ptr();
                            let xq2 = a.row(i + 2).0.as_ptr();
                            let xq3 = a.row(i + 3).0.as_ptr();
                            let mut acc = _mm_setzero_ps();
                            for g in 0..k_groups {
                                let blk = unsafe { col_ptr.add(g * Q8_0_BLOCK_BYTES) };
                                let d = _mm_set1_ps(f16_scalar(blk));
                                let wv =
                                    unsafe { _mm256_loadu_si256(blk.add(2) as *const __m256i) };
                                let w_abs = _mm256_abs_epi8(wv);
                                let off = g * 32;
                                macro_rules! dp {
                                    ($xq:expr) => {
                                        $dpbusd(
                                            zero,
                                            w_abs,
                                            _mm256_sign_epi8(
                                                unsafe {
                                                    _mm256_loadu_si256(
                                                        $xq.add(off) as *const __m256i
                                                    )
                                                },
                                                wv,
                                            ),
                                        )
                                    };
                                }
                                let s03 = reduce4_i32(dp!(xq0), dp!(xq1), dp!(xq2), dp!(xq3));
                                let xs4 = unsafe { _mm_loadu_ps(st_ptr.add(g * m_pad + i)) };
                                acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s03), _mm_mul_ps(xs4, d), acc);
                            }
                            unsafe { store_4_rows(acc, y, i, j, n, bval, accumulate) };
                        }
                    }
                }

                let rem = m - bulk_rows;
                if rem > 0 {
                    let mut j = c0;
                    while j + 8 <= c1 {
                        let cp0 = unsafe { raw.as_ptr().add(j * row_bytes) };
                        let cp1 = unsafe { cp0.add(row_bytes) };
                        let cp2 = unsafe { cp1.add(row_bytes) };
                        let cp3 = unsafe { cp2.add(row_bytes) };
                        let cp4 = unsafe { cp3.add(row_bytes) };
                        let cp5 = unsafe { cp4.add(row_bytes) };
                        let cp6 = unsafe { cp5.add(row_bytes) };
                        let cp7 = unsafe { cp6.add(row_bytes) };
                        let mut acc0 = _mm256_setzero_ps();
                        let mut acc1 = _mm256_setzero_ps();
                        let mut acc2 = _mm256_setzero_ps();
                        let (xq0, xs0) = a.row(bulk_rows);
                        let (xq1, xs1) = if rem >= 2 {
                            a.row(bulk_rows + 1)
                        } else {
                            (xq0, xs0)
                        };
                        let (xq2, xs2) = if rem >= 3 {
                            a.row(bulk_rows + 2)
                        } else {
                            (xq0, xs0)
                        };
                        for g in 0..k_groups {
                            let boff = g * Q8_0_BLOCK_BYTES;
                            let b0 = unsafe { cp0.add(boff) };
                            let b1 = unsafe { cp1.add(boff) };
                            let b2 = unsafe { cp2.add(boff) };
                            let b3 = unsafe { cp3.add(boff) };
                            let b4 = unsafe { cp4.add(boff) };
                            let b5 = unsafe { cp5.add(boff) };
                            let b6 = unsafe { cp6.add(boff) };
                            let b7 = unsafe { cp7.add(boff) };
                            let d8 = f16_x8(b0, b1, b2, b3, b4, b5, b6, b7);
                            macro_rules! accum_row {
                                ($acc:expr, $xq:expr, $xs:expr) => {{
                                    let xv = unsafe {
                                        _mm256_loadu_si256(
                                            $xq.as_ptr().add(g * 32) as *const __m256i
                                        )
                                    };
                                    macro_rules! col_dp {
                                        ($blk:expr) => {{
                                            let wv = unsafe {
                                                _mm256_loadu_si256($blk.add(2) as *const __m256i)
                                            };
                                            $dpbusd(
                                                zero,
                                                _mm256_abs_epi8(wv),
                                                _mm256_sign_epi8(xv, wv),
                                            )
                                        }};
                                    }
                                    let s03 = reduce4_i32(
                                        col_dp!(b0),
                                        col_dp!(b1),
                                        col_dp!(b2),
                                        col_dp!(b3),
                                    );
                                    let s47 = reduce4_i32(
                                        col_dp!(b4),
                                        col_dp!(b5),
                                        col_dp!(b6),
                                        col_dp!(b7),
                                    );
                                    let dots = _mm256_cvtepi32_ps(_mm256_set_m128i(s47, s03));
                                    $acc = _mm256_fmadd_ps(
                                        dots,
                                        _mm256_mul_ps(d8, _mm256_set1_ps($xs[g])),
                                        $acc,
                                    );
                                }};
                            }
                            if rem == 1 {
                                accum_row!(acc0, xq0, xs0);
                            } else if rem == 2 {
                                accum_row!(acc0, xq0, xs0);
                                accum_row!(acc1, xq1, xs1);
                            } else {
                                accum_row!(acc0, xq0, xs0);
                                accum_row!(acc1, xq1, xs1);
                                accum_row!(acc2, xq2, xs2);
                            }
                        }
                        store_8_cols(acc0, bp, y, bulk_rows, j, n, accumulate);
                        if rem >= 2 {
                            store_8_cols(acc1, bp, y, bulk_rows + 1, j, n, accumulate);
                        }
                        if rem >= 3 {
                            store_8_cols(acc2, bp, y, bulk_rows + 2, j, n, accumulate);
                        }
                        j += 8;
                    }
                    while j < c1 {
                        let col_ptr = unsafe { raw.as_ptr().add(j * row_bytes) };
                        let bval = if bp.is_null() {
                            0.0
                        } else {
                            unsafe { *bp.add(j) }
                        };
                        let (xq0, xs0) = a.row(bulk_rows);
                        let (xq1, xs1) = if rem >= 2 {
                            a.row(bulk_rows + 1)
                        } else {
                            (xq0, xs0)
                        };
                        let (xq2, xs2) = if rem >= 3 {
                            a.row(bulk_rows + 2)
                        } else {
                            (xq0, xs0)
                        };
                        let mut acc0 = _mm256_setzero_ps();
                        let mut acc1 = _mm256_setzero_ps();
                        let mut acc2 = _mm256_setzero_ps();
                        for g in 0..k_groups {
                            let blk = unsafe { col_ptr.add(g * Q8_0_BLOCK_BYTES) };
                            let d = f16_scalar(blk);
                            let wv = unsafe { _mm256_loadu_si256(blk.add(2) as *const __m256i) };
                            let wa = _mm256_abs_epi8(wv);
                            macro_rules! accum_s {
                                ($acc:expr, $xq:expr, $xs:expr) => {{
                                    let xv = unsafe {
                                        _mm256_loadu_si256(
                                            $xq.as_ptr().add(g * 32) as *const __m256i
                                        )
                                    };
                                    let p = $dpbusd(zero, wa, _mm256_sign_epi8(xv, wv));
                                    $acc = _mm256_fmadd_ps(
                                        _mm256_cvtepi32_ps(p),
                                        _mm256_set1_ps(d * $xs[g]),
                                        $acc,
                                    );
                                }};
                            }
                            accum_s!(acc0, xq0, xs0);
                            if rem >= 2 {
                                accum_s!(acc1, xq1, xs1);
                            }
                            if rem >= 3 {
                                accum_s!(acc2, xq2, xs2);
                            }
                        }
                        unsafe {
                            write_out(y, bulk_rows * n + j, hsum256_ps(acc0), bval, accumulate);
                            if rem >= 2 {
                                write_out(
                                    y,
                                    (bulk_rows + 1) * n + j,
                                    hsum256_ps(acc1),
                                    bval,
                                    accumulate,
                                );
                            }
                            if rem >= 3 {
                                write_out(
                                    y,
                                    (bulk_rows + 2) * n + j,
                                    hsum256_ps(acc2),
                                    bval,
                                    accumulate,
                                );
                            }
                        }
                        j += 1;
                    }
                }
            }
        };
    }

    define_vnni_kernels!(
        matmul_iq4xs_avxvnni,
        matmul_q8_0_avxvnni,
        _mm256_dpbusd_avx_epi32,
        "avx2,fma,f16c,avxvnni"
    );

    #[cfg(target_arch = "x86_64")]
    define_vnni_kernels!(
        matmul_iq4xs_avx512vnni,
        matmul_q8_0_avx512vnni,
        _mm256_dpbusd_epi32,
        "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni"
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use x86_simd::{matmul_iq4xs_avx2, matmul_iq4xs_avxvnni, matmul_q8_0_avx2, matmul_q8_0_avxvnni};
#[cfg(target_arch = "x86_64")]
use x86_simd::{matmul_iq4xs_avx512vnni, matmul_q8_0_avx512vnni};

/// ARM64 NEON + dotprod `IQ4_XS` matmul kernel.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn matmul_iq4xs_dotprod(p: &Product<Iq4XsMatrix>, y: *mut f32, cols: Range<usize>) {
    let (a, w, bp, m, accumulate) = p.parts();
    let Range { start: c0, end: c1 } = cols;
    use std::arch::aarch64::*;
    const _: () = assert!(GROUP == 32);
    let raw = w.bytes();
    let row_bytes = w.row_bytes;
    let n = w.n;
    let lut = unsafe { vld1q_s8(KVALUES_IQ4NL.as_ptr()) };
    let mask_0f = vdupq_n_u8(0x0f);
    let zero_i32 = vdupq_n_s32(0);

    for j in c0..c1 {
        let col_raw = &raw[j * row_bytes..(j + 1) * row_bytes];
        let bval = if bp.is_null() {
            0.0
        } else {
            unsafe { *bp.add(j) }
        };
        let mut i = 0;
        while i + 4 <= m {
            let (xq0, xs0) = a.row(i);
            let (xq1, xs1) = a.row(i + 1);
            let (xq2, xs2) = a.row(i + 2);
            let (xq3, xs3) = a.row(i + 3);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            for (b, block) in col_raw
                .as_chunks::<IQ4_XS_BLOCK_BYTES>()
                .0
                .iter()
                .enumerate()
            {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let scales_h = u16::from_le_bytes([block[2], block[3]]);
                let scales_l = &block[4..8];
                let qs = &block[8..136];
                for ib in 0..8 {
                    let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f)
                        | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
                    let g = b * 8 + ib;
                    let dl = d * (ls - 32) as f32;
                    let q_raw = unsafe { vld1q_u8(qs.as_ptr().add(ib * 16)) };
                    let w_lo = vqtbl1q_s8(lut, vandq_u8(q_raw, mask_0f));
                    let w_hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(q_raw));
                    macro_rules! acc_row {
                        ($acc:expr, $xq:expr, $xs:expr) => {{
                            let x_lo = unsafe { vld1q_s8($xq.as_ptr().add(g * 32)) };
                            let x_hi = unsafe { vld1q_s8($xq.as_ptr().add(g * 32 + 16)) };
                            let dot = vdotq_s32(vdotq_s32(zero_i32, x_lo, w_lo), x_hi, w_hi);
                            $acc = vfmaq_f32($acc, vcvtq_f32_s32(dot), vdupq_n_f32(dl * $xs[g]));
                        }};
                    }
                    acc_row!(acc0, xq0, xs0);
                    acc_row!(acc1, xq1, xs1);
                    acc_row!(acc2, xq2, xs2);
                    acc_row!(acc3, xq3, xs3);
                }
            }
            unsafe {
                write_out(y, i * n + j, vaddvq_f32(acc0), bval, accumulate);
                write_out(y, (i + 1) * n + j, vaddvq_f32(acc1), bval, accumulate);
                write_out(y, (i + 2) * n + j, vaddvq_f32(acc2), bval, accumulate);
                write_out(y, (i + 3) * n + j, vaddvq_f32(acc3), bval, accumulate);
            }
            i += 4;
        }
        while i + 2 <= m {
            let (xq0, xs0) = a.row(i);
            let (xq1, xs1) = a.row(i + 1);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            for (b, block) in col_raw
                .as_chunks::<IQ4_XS_BLOCK_BYTES>()
                .0
                .iter()
                .enumerate()
            {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let scales_h = u16::from_le_bytes([block[2], block[3]]);
                let scales_l = &block[4..8];
                let qs = &block[8..136];
                for ib in 0..8 {
                    let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f)
                        | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
                    let g = b * 8 + ib;
                    let dl = d * (ls - 32) as f32;
                    let q_raw = unsafe { vld1q_u8(qs.as_ptr().add(ib * 16)) };
                    let w_lo = vqtbl1q_s8(lut, vandq_u8(q_raw, mask_0f));
                    let w_hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(q_raw));
                    macro_rules! acc_row {
                        ($acc:expr, $xq:expr, $xs:expr) => {{
                            let x_lo = unsafe { vld1q_s8($xq.as_ptr().add(g * 32)) };
                            let x_hi = unsafe { vld1q_s8($xq.as_ptr().add(g * 32 + 16)) };
                            let dot = vdotq_s32(vdotq_s32(zero_i32, x_lo, w_lo), x_hi, w_hi);
                            $acc = vfmaq_f32($acc, vcvtq_f32_s32(dot), vdupq_n_f32(dl * $xs[g]));
                        }};
                    }
                    acc_row!(acc0, xq0, xs0);
                    acc_row!(acc1, xq1, xs1);
                }
            }
            unsafe {
                write_out(y, i * n + j, vaddvq_f32(acc0), bval, accumulate);
                write_out(y, (i + 1) * n + j, vaddvq_f32(acc1), bval, accumulate);
            }
            i += 2;
        }
        if i < m {
            let (xq, xs) = a.row(i);
            let mut acc = vdupq_n_f32(0.0);
            for (b, block) in col_raw
                .as_chunks::<IQ4_XS_BLOCK_BYTES>()
                .0
                .iter()
                .enumerate()
            {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let scales_h = u16::from_le_bytes([block[2], block[3]]);
                let scales_l = &block[4..8];
                let qs = &block[8..136];
                for ib in 0..8 {
                    let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f)
                        | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
                    let g = b * 8 + ib;
                    let scale = vdupq_n_f32(d * (ls - 32) as f32 * xs[g]);
                    let q_raw = unsafe { vld1q_u8(qs.as_ptr().add(ib * 16)) };
                    let w_lo = vqtbl1q_s8(lut, vandq_u8(q_raw, mask_0f));
                    let w_hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(q_raw));
                    let x_lo = unsafe { vld1q_s8(xq.as_ptr().add(g * 32)) };
                    let x_hi = unsafe { vld1q_s8(xq.as_ptr().add(g * 32 + 16)) };
                    let dot = vdotq_s32(vdotq_s32(zero_i32, x_lo, w_lo), x_hi, w_hi);
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(dot), scale);
                }
            }
            unsafe { write_out(y, i * n + j, vaddvq_f32(acc), bval, accumulate) };
        }
    }
}

/// ARM64 NEON + dotprod `Q8_0` matmul kernel.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn matmul_q8_0_dotprod(p: &Product<Q8_0Matrix>, y: *mut f32, cols: Range<usize>) {
    let (a, w, bp, m, accumulate) = p.parts();
    let Range { start: c0, end: c1 } = cols;
    use std::arch::aarch64::*;
    const _: () = assert!(GROUP == 32);
    let raw = w.bytes();
    let row_bytes = w.row_bytes;
    let n = w.n;
    let zero_i32 = vdupq_n_s32(0);

    for j in c0..c1 {
        let col_raw = &raw[j * row_bytes..(j + 1) * row_bytes];
        let bval = if bp.is_null() {
            0.0
        } else {
            unsafe { *bp.add(j) }
        };
        let mut i = 0;
        while i + 4 <= m {
            let (xq0, xs0) = a.row(i);
            let (xq1, xs1) = a.row(i + 1);
            let (xq2, xs2) = a.row(i + 2);
            let (xq3, xs3) = a.row(i + 3);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut acc2 = vdupq_n_f32(0.0);
            let mut acc3 = vdupq_n_f32(0.0);
            for (g, block) in col_raw.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let w_lo = unsafe { vld1q_s8(block.as_ptr().add(2) as *const i8) };
                let w_hi = unsafe { vld1q_s8(block.as_ptr().add(18) as *const i8) };
                macro_rules! acc_row {
                    ($acc:expr, $xq:expr, $xs:expr) => {{
                        let x_lo = unsafe { vld1q_s8($xq.as_ptr().add(g * 32)) };
                        let x_hi = unsafe { vld1q_s8($xq.as_ptr().add(g * 32 + 16)) };
                        let dot = vdotq_s32(vdotq_s32(zero_i32, x_lo, w_lo), x_hi, w_hi);
                        $acc = vfmaq_f32($acc, vcvtq_f32_s32(dot), vdupq_n_f32(d * $xs[g]));
                    }};
                }
                acc_row!(acc0, xq0, xs0);
                acc_row!(acc1, xq1, xs1);
                acc_row!(acc2, xq2, xs2);
                acc_row!(acc3, xq3, xs3);
            }
            unsafe {
                write_out(y, i * n + j, vaddvq_f32(acc0), bval, accumulate);
                write_out(y, (i + 1) * n + j, vaddvq_f32(acc1), bval, accumulate);
                write_out(y, (i + 2) * n + j, vaddvq_f32(acc2), bval, accumulate);
                write_out(y, (i + 3) * n + j, vaddvq_f32(acc3), bval, accumulate);
            }
            i += 4;
        }
        while i + 2 <= m {
            let (xq0, xs0) = a.row(i);
            let (xq1, xs1) = a.row(i + 1);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            for (g, block) in col_raw.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let w_lo = unsafe { vld1q_s8(block.as_ptr().add(2) as *const i8) };
                let w_hi = unsafe { vld1q_s8(block.as_ptr().add(18) as *const i8) };
                macro_rules! acc_row {
                    ($acc:expr, $xq:expr, $xs:expr) => {{
                        let x_lo = unsafe { vld1q_s8($xq.as_ptr().add(g * 32)) };
                        let x_hi = unsafe { vld1q_s8($xq.as_ptr().add(g * 32 + 16)) };
                        let dot = vdotq_s32(vdotq_s32(zero_i32, x_lo, w_lo), x_hi, w_hi);
                        $acc = vfmaq_f32($acc, vcvtq_f32_s32(dot), vdupq_n_f32(d * $xs[g]));
                    }};
                }
                acc_row!(acc0, xq0, xs0);
                acc_row!(acc1, xq1, xs1);
            }
            unsafe {
                write_out(y, i * n + j, vaddvq_f32(acc0), bval, accumulate);
                write_out(y, (i + 1) * n + j, vaddvq_f32(acc1), bval, accumulate);
            }
            i += 2;
        }
        if i < m {
            let (xq, xs) = a.row(i);
            let mut acc = vdupq_n_f32(0.0);
            for (g, block) in col_raw.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let scale = vdupq_n_f32(d * xs[g]);
                let w_lo = unsafe { vld1q_s8(block.as_ptr().add(2) as *const i8) };
                let w_hi = unsafe { vld1q_s8(block.as_ptr().add(18) as *const i8) };
                let x_lo = unsafe { vld1q_s8(xq.as_ptr().add(g * 32)) };
                let x_hi = unsafe { vld1q_s8(xq.as_ptr().add(g * 32 + 16)) };
                let dot = vdotq_s32(vdotq_s32(zero_i32, x_lo, w_lo), x_hi, w_hi);
                acc = vfmaq_f32(acc, vcvtq_f32_s32(dot), scale);
            }
            unsafe { write_out(y, i * n + j, vaddvq_f32(acc), bval, accumulate) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq4xs_kernel_matches_scalar_and_f32_reference() {
        let k = 512;
        let n = 35;
        let blocks_per_col = k / IQ4_XS_BLOCK_ELEMS;
        let mut raw = vec![0u8; n * blocks_per_col * IQ4_XS_BLOCK_BYTES];
        let mut w_f32 = vec![0f32; k * n];
        for j in 0..n {
            for b in 0..blocks_per_col {
                let off = (j * blocks_per_col + b) * IQ4_XS_BLOCK_BYTES;
                let d_f16 = f32_to_f16(0.015 * (1.0 + ((j + b) % 5) as f32 * 0.2));
                let d = f16_to_f32(d_f16);
                raw[off..off + 2].copy_from_slice(&d_f16.to_le_bytes());
                let mut scales_h = 0u16;
                let mut scales_l = [0u8; 4];
                for ib in 0..8 {
                    let ls = ((j * 7 + b * 3 + ib * 5) % 63) as u8;
                    scales_l[ib / 2] |= (ls & 0x0f) << (4 * (ib % 2));
                    scales_h |= u16::from((ls >> 4) & 3) << (2 * ib);
                    let dl = d * (i32::from(ls) - 32) as f32;
                    for t in 0..16 {
                        let lo = ((j + b + ib + t) * 3) & 0x0f;
                        let hi = ((j * 5 + ib + t * 7) + 1) & 0x0f;
                        raw[off + 8 + ib * 16 + t] = (lo | (hi << 4)) as u8;
                        w_f32[(b * 256 + ib * 32 + t) * n + j] = dl * f32::from(KVALUES_IQ4NL[lo]);
                        w_f32[(b * 256 + ib * 32 + t + 16) * n + j] =
                            dl * f32::from(KVALUES_IQ4NL[hi]);
                    }
                }
                raw[off + 2..off + 4].copy_from_slice(&scales_h.to_le_bytes());
                raw[off + 4..off + 8].copy_from_slice(&scales_l);
            }
        }
        let mat = Iq4XsMatrix::from_owned(k, n, Arc::from(raw)).unwrap();
        let bias: Vec<f32> = (0..n).map(|j| (j as f32 - 17.0) * 0.05).collect();
        for m in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 25] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| {
                    if i % 7 == 0 {
                        10.0
                    } else if i % 7 == 1 {
                        -10.0
                    } else {
                        (((i * 13 % 29) as f32) - 14.0) * 0.1
                    }
                })
                .collect();
            let mut act = QuantizedRows::default();
            act.quantize(&x, m, k);

            let mut y_simd = vec![0f32; m * n];
            matmul_iq4xs_cols(
                Product {
                    act: &act,
                    w: &mat,
                    bias: Some(&bias),
                    rows: m,
                    accumulate: false,
                },
                &mut y_simd,
                0..n,
            );

            let mut y_generic = vec![0f32; m * n];
            unsafe {
                matmul_iq4xs_generic(
                    &Product {
                        act: &act,
                        w: &mat,
                        bias: Some(&bias),
                        rows: m,
                        accumulate: false,
                    },
                    y_generic.as_mut_ptr(),
                    0..n,
                );
            }

            for idx in 0..m * n {
                let tol = 1e-3 + 1e-5 * y_generic[idx].abs();
                assert!(
                    (y_simd[idx] - y_generic[idx]).abs() < tol,
                    "iq4xs simd vs generic (m={m}) at {idx}: {} vs {}",
                    y_simd[idx],
                    y_generic[idx]
                );
            }
            // Also verify non-zero column block offset [16, n).
            let mut y_part_simd = vec![-3.0f32; m * n];
            let mut y_part_gen = vec![-3.0f32; m * n];
            matmul_iq4xs_cols(
                Product {
                    act: &act,
                    w: &mat,
                    bias: Some(&bias),
                    rows: m,
                    accumulate: false,
                },
                &mut y_part_simd,
                16..n,
            );
            unsafe {
                matmul_iq4xs_generic(
                    &Product {
                        act: &act,
                        w: &mat,
                        bias: Some(&bias),
                        rows: m,
                        accumulate: false,
                    },
                    y_part_gen.as_mut_ptr(),
                    16..n,
                );
            }
            for idx in 0..m * n {
                let tol = 1e-3 + 1e-5 * y_part_gen[idx].abs();
                assert!(
                    (y_part_simd[idx] - y_part_gen[idx]).abs() < tol,
                    "iq4xs partial cols (m={m}) at {idx}: {} vs {}",
                    y_part_simd[idx],
                    y_part_gen[idx]
                );
            }
            for i in 0..m {
                let row = &x[i * k..(i + 1) * k];
                let norm: f32 = row.iter().map(|v| v.abs()).sum();
                for j in 0..n {
                    let exact = bias[j] + (0..k).map(|kk| row[kk] * w_f32[kk * n + j]).sum::<f32>();
                    assert!(
                        (y_simd[i * n + j] - exact).abs() < 0.05 * norm,
                        "iq4xs vs f32 (m={m}) at ({i},{j}): {} vs {exact}",
                        y_simd[i * n + j]
                    );
                }
            }
        }
    }

    #[test]
    fn q8_0_kernel_handles_min_i8_and_matches_scalar() {
        let k = 64;
        let n = 19;
        let blocks_per_col = k / Q8_0_BLOCK_ELEMS;
        let mut raw = vec![0u8; n * blocks_per_col * Q8_0_BLOCK_BYTES];
        for j in 0..n {
            for b in 0..blocks_per_col {
                let off = (j * blocks_per_col + b) * Q8_0_BLOCK_BYTES;
                let d_f16 = f32_to_f16(0.02 * (1.0 + (j % 4) as f32 * 0.25));
                raw[off..off + 2].copy_from_slice(&d_f16.to_le_bytes());
                for t in 0..32 {
                    // Explicitly exercise -128 as well as normal i8 values.
                    let q: i8 = if (j + b + t) % 11 == 0 {
                        -128
                    } else {
                        (((j * 7 + b * 13 + t * 5) % 255) as i32 - 127) as i8
                    };
                    raw[off + 2 + t] = q as u8;
                }
            }
        }
        let mat = Q8_0Matrix::from_owned(k, n, Arc::from(raw)).unwrap();
        for m in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 25] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 % 31) as f32) - 15.0) * 0.2)
                .collect();
            let mut act = QuantizedRows::default();
            act.quantize(&x, m, k);

            let mut y_simd = vec![1.5f32; m * n];
            matmul_q8_0_cols(
                Product {
                    act: &act,
                    w: &mat,
                    bias: None,
                    rows: m,
                    accumulate: true,
                },
                &mut y_simd,
                0..n,
            );

            let mut y_generic = vec![1.5f32; m * n];
            unsafe {
                matmul_q8_0_generic(
                    &Product {
                        act: &act,
                        w: &mat,
                        bias: None,
                        rows: m,
                        accumulate: true,
                    },
                    y_generic.as_mut_ptr(),
                    0..n,
                );
            }

            for idx in 0..m * n {
                assert!(
                    (y_simd[idx] - y_generic[idx]).abs() < 1e-3,
                    "q8_0 simd vs generic (m={m}) at {idx}: {} vs {}",
                    y_simd[idx],
                    y_generic[idx]
                );
            }
        }

        // Also test dequantize_row_add and from_f32_row_major round-trip.
        let mut row_out = vec![0f32; k];
        let add: Vec<f32> = (0..k).map(|i| i as f32 * 0.1).collect();
        mat.dequantize_row(3, &mut row_out);
        let mut row_add = vec![0f32; k];
        mat.dequantize_row_add(3, &add, &mut row_add);
        for t in 0..k {
            assert!((row_add[t] - (row_out[t] + add[t])).abs() < 1e-6);
        }

        let wf: Vec<f32> = (0..k * n)
            .map(|i| (((i * 11 % 23) as f32) - 11.0) * 0.05)
            .collect();
        let qm = Q8_0Matrix::from_f32_row_major(&wf, k, n).unwrap();
        let mut col0 = vec![0f32; k];
        qm.dequantize_row(0, &mut col0);
        for kk in 0..k {
            assert!((col0[kk] - wf[kk * n]).abs() < 0.01);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn avxvnni_quantized_kernels_match_scalar_when_supported() {
        if !has_avxvnni_f16c() {
            return;
        }
        let k = 256;
        let n = 19;
        let blocks_q8 = k / Q8_0_BLOCK_ELEMS;
        let mut raw_q8 = vec![0u8; n * blocks_q8 * Q8_0_BLOCK_BYTES];
        for j in 0..n {
            for b in 0..blocks_q8 {
                let off = (j * blocks_q8 + b) * Q8_0_BLOCK_BYTES;
                raw_q8[off..off + 2].copy_from_slice(&f32_to_f16(0.025).to_le_bytes());
                for t in 0..32 {
                    let q = (((j * 7 + b * 13 + t * 5) % 255) as i32 - 127) as i8;
                    raw_q8[off + 2 + t] = q as u8;
                }
            }
        }
        let mat_q8 = Q8_0Matrix::from_owned(k, n, Arc::from(raw_q8)).unwrap();

        let mut raw_iq4 = vec![0u8; n * IQ4_XS_BLOCK_BYTES];
        for j in 0..n {
            let off = j * IQ4_XS_BLOCK_BYTES;
            raw_iq4[off..off + 2].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
            for ib in 0..8 {
                let ls = ((j * 7 + ib * 5) % 63) as u8;
                raw_iq4[off + 4 + ib / 2] |= (ls & 0x0f) << (4 * (ib % 2));
                let sh = u16::from_le_bytes([raw_iq4[off + 2], raw_iq4[off + 3]])
                    | (u16::from((ls >> 4) & 3) << (2 * ib));
                raw_iq4[off + 2..off + 4].copy_from_slice(&sh.to_le_bytes());
                for t in 0..16 {
                    let lo = ((j + ib + t) * 3) & 0x0f;
                    let hi = ((j * 5 + ib + t * 7) + 1) & 0x0f;
                    raw_iq4[off + 8 + ib * 16 + t] = (lo | (hi << 4)) as u8;
                }
            }
        }
        let mat_iq4 = Iq4XsMatrix::from_owned(k, n, Arc::from(raw_iq4)).unwrap();

        for m in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 25] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 % 31) as f32) - 15.0) * 0.15)
                .collect();
            let mut act = QuantizedRows::default();
            act.quantize(&x, m, k);

            with_scales_t(&act, m, |scales_t, m_pad| {
                let mut y_vnni = vec![0f32; m * n];
                let mut y_gen = vec![0f32; m * n];
                let p_q8 = Product {
                    act: &act,
                    w: &mat_q8,
                    bias: None,
                    rows: m,
                    accumulate: false,
                };
                unsafe {
                    matmul_q8_0_avxvnni(&p_q8, scales_t, m_pad, y_vnni.as_mut_ptr(), 0..n);
                    matmul_q8_0_generic(&p_q8, y_gen.as_mut_ptr(), 0..n);
                }
                for idx in 0..m * n {
                    assert!(
                        (y_vnni[idx] - y_gen[idx]).abs() < 1e-3,
                        "q8_0 avxvnni vs generic (m={m}) at {idx}: {} vs {}",
                        y_vnni[idx],
                        y_gen[idx]
                    );
                }

                let mut y_vnni = vec![0f32; m * n];
                let mut y_gen = vec![0f32; m * n];
                let p_iq4 = Product {
                    act: &act,
                    w: &mat_iq4,
                    bias: None,
                    rows: m,
                    accumulate: false,
                };
                unsafe {
                    matmul_iq4xs_avxvnni(&p_iq4, scales_t, m_pad, y_vnni.as_mut_ptr(), 0..n);
                    matmul_iq4xs_generic(&p_iq4, y_gen.as_mut_ptr(), 0..n);
                }
                for idx in 0..m * n {
                    assert!(
                        (y_vnni[idx] - y_gen[idx]).abs() < 1e-3,
                        "iq4xs avxvnni vs generic (m={m}) at {idx}: {} vs {}",
                        y_vnni[idx],
                        y_gen[idx]
                    );
                }
            });
        }
    }
}
