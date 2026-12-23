//! Small-batch matmul / dot kernels tuned for IME-sized inputs (a handful of
//! rows): the weight matrix is streamed exactly once, never packed, and
//! column blocks are spread over a small dedicated thread pool.

use std::sync::Arc;
#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

pub(crate) mod quantized;
#[cfg(target_arch = "x86_64")]
mod sse;
pub use quantized::{
    IQ4_XS_BLOCK_BYTES, IQ4_XS_BLOCK_ELEMS, Iq4XsMatrix, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS,
    Q8_0Matrix, WeightMatrix, matmul_weight_prequantized,
};

mod attention;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
mod math;
#[cfg(target_arch = "aarch64")]
mod neon;
mod simd;
mod team;
#[cfg(test)]
mod tests;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod vnni;

pub(crate) use attention::{Attention, apply_rope_interleaved_f32};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use avx2::*;
pub(crate) use math::*;
#[cfg(target_arch = "aarch64")]
use neon::*;
pub(crate) use simd::*;
pub(crate) use team::{pool, run_team, team_threads};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use vnni::*;

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[derive(Clone, Copy)]
struct SendI8Ptr(*mut i8);
unsafe impl Send for SendI8Ptr {}
unsafe impl Sync for SendI8Ptr {}

pub(crate) struct SendMutPtr<T>(pub *mut T);
impl<T> Clone for SendMutPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendMutPtr<T> {}
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}

/// Activations share one int8 scale per row and group of this many k.
/// Smaller groups follow the outlier features of GPT-2 activations more closely.
pub const GROUP: usize = 32;

/// Per-column symmetric INT8 quantized weight matrix `[k, n]`, pre-packed into
/// contiguous 16-column strips. Within a strip, each run of 4 consecutive k
/// is stored per column (`[n_blocks, k_pad / 4, 16, 4]`), the order in which
/// integer dot product instructions (`SDOT`, `vpmaddubsw`) consume it. `k` is
/// zero-padded to a multiple of [`GROUP`].
pub struct Q8Matrix {
    #[cfg(target_arch = "x86_64")]
    pairable: OnceLock<Vec<OnceLock<u32>>>,
    k: usize,
    n: usize,
    n_blocks: usize,
    k_pad: usize,
    data: Q8Data,
}

/// Pre-packed int8 weights of length `n_blocks * k_pad * 16`, per-column
/// dequantization scales of length `n_blocks * 16`, and per-(block, group, col)
/// weight sums `sum_{k in g} w[k, c]` (`i16`) for Offset-128 VNNI kernels.
enum Q8Data {
    Owned {
        q: Vec<i8>,
        scales: Vec<f32>,
        w_sum: Vec<i16>,
    },
    /// Byte offsets into a mapped cache file, which every process and every
    /// loaded copy of the library can share.
    Mapped {
        map: Arc<memmap2::Mmap>,
        q: usize,
        scales: usize,
        w_sum: usize,
    },
}

fn padded_k(k: usize) -> usize {
    k.checked_next_multiple_of(GROUP)
        .expect("padded_k overflow")
}

/// Index of weight `(kk, c)` within a packed strip.
fn packed_index(kk: usize, c: usize) -> usize {
    kk / 4 * 64 + c * 4 + kk % 4
}

impl Q8Matrix {
    pub fn k(&self) -> usize {
        self.k
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn q_len(&self) -> usize {
        self.n_blocks * self.k_pad * 16
    }

    pub fn scales_len(&self) -> usize {
        self.n_blocks * 16
    }

    pub fn w_sum_len(&self) -> usize {
        self.n_blocks * (self.k_pad / GROUP) * 16
    }

    pub fn q(&self) -> &[i8] {
        match &self.data {
            Q8Data::Owned { q, .. } => q,
            Q8Data::Mapped { map, q, .. } => {
                let bytes = &map[*q..*q + self.q_len()];
                // SAFETY: i8 has the size and alignment of u8.
                unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i8, bytes.len()) }
            }
        }
    }

    pub fn scales(&self) -> &[f32] {
        match &self.data {
            Q8Data::Owned { scales, .. } => scales,
            Q8Data::Mapped { map, scales, .. } => {
                let bytes = &map[*scales..*scales + self.scales_len() * 4];
                // SAFETY: `mapped` checked that the offset keeps f32 alignment
                // within the page-aligned mapping.
                unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const f32, self.scales_len())
                }
            }
        }
    }

    pub fn w_sum(&self) -> &[i16] {
        match &self.data {
            Q8Data::Owned { w_sum, .. } => w_sum,
            Q8Data::Mapped { map, w_sum, .. } => {
                let bytes = &map[*w_sum..*w_sum + self.w_sum_len() * 2];
                // SAFETY: `mapped` checked that the offset keeps i16 alignment
                // within the page-aligned mapping.
                unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const i16, self.w_sum_len())
                }
            }
        }
    }

    /// The quantized weight at `(kk, j)`, without its column scale.
    pub fn weight(&self, kk: usize, j: usize) -> i8 {
        assert!(kk < self.k && j < self.n);
        self.q()[j / 16 * self.k_pad * 16 + packed_index(kk, j % 16)]
    }

    /// Byte counts for the three sections of a packed matrix.
    pub(crate) fn packed_bytes(k: usize, n: usize) -> Option<(usize, usize, usize)> {
        let blocks = n.div_ceil(16);
        let k_pad = padded_k(k);
        Some((
            blocks.checked_mul(k_pad)?.checked_mul(16)?,
            blocks.checked_mul(16 * 4)?,
            blocks.checked_mul(k_pad / GROUP)?.checked_mul(16 * 2)?,
        ))
    }

    /// A matrix stored in `map` at the given byte offsets, or `None` if it
    /// does not fit.
    pub fn mapped(
        map: &Arc<memmap2::Mmap>,
        k: usize,
        n: usize,
        q: usize,
        scales: usize,
        w_sum: usize,
    ) -> Option<Self> {
        let n_blocks = n.div_ceil(16);
        let k_pad = padded_k(k);
        let (q_len, s_len, ws_len) = Self::packed_bytes(k, n)?;
        let fits =
            |off: usize, len: usize| off.checked_add(len).is_some_and(|end| end <= map.len());
        (fits(q, q_len)
            && fits(scales, s_len)
            && fits(w_sum, ws_len)
            && (map.as_ptr() as usize + scales).is_multiple_of(std::mem::align_of::<f32>())
            && (map.as_ptr() as usize + w_sum).is_multiple_of(std::mem::align_of::<i16>()))
        .then(|| Self {
            k,
            n,
            n_blocks,
            k_pad,
            #[cfg(target_arch = "x86_64")]
            pairable: OnceLock::new(),
            data: Q8Data::Mapped {
                map: Arc::clone(map),
                q,
                scales,
                w_sum,
            },
        })
    }

    pub fn from_f32(w: &[f32], k: usize, n: usize) -> Self {
        let total_w = k.checked_mul(n).expect("matrix dimension overflow");
        assert!(w.len() >= total_w);
        let n_blocks = n.div_ceil(16);
        let n_pad = n_blocks.checked_mul(16).expect("n_pad overflow");
        let k_pad = padded_k(k);
        let groups = k_pad / GROUP;
        let q_len = n_blocks
            .checked_mul(k_pad)
            .and_then(|v| v.checked_mul(16))
            .expect("q_len overflow");
        let ws_len = n_blocks
            .checked_mul(groups)
            .and_then(|v| v.checked_mul(16))
            .expect("w_sum overflow");
        let mut scales = vec![0f32; n_pad];
        let mut q = vec![0i8; q_len];
        let mut w_sum = vec![0i16; ws_len];

        let quantize_block =
            |jb: usize, q_strip: &mut [i8], sc_strip: &mut [f32], ws_strip: &mut [i16]| {
                let j_base = jb * 16;
                let cols = (n - j_base).min(16);
                let mut max_abs = [0f32; 16];
                for kk in 0..k {
                    let row = &w[kk * n + j_base..kk * n + j_base + cols];
                    for c in 0..cols {
                        let a = row[c].abs();
                        if a > max_abs[c] {
                            max_abs[c] = a;
                        }
                    }
                }
                let mut inv = [0f32; 16];
                for c in 0..cols {
                    if max_abs[c] > 0.0 {
                        sc_strip[c] = max_abs[c] / 127.0;
                        inv[c] = 127.0 / max_abs[c];
                    }
                }
                for kk in 0..k {
                    let row = &w[kk * n + j_base..kk * n + j_base + cols];
                    let g = kk / GROUP;
                    let ws_row = &mut ws_strip[g * 16..(g + 1) * 16];
                    for c in 0..cols {
                        let qv = (row[c] * inv[c]).round().clamp(-127.0, 127.0) as i8;
                        q_strip[packed_index(kk, c)] = qv;
                        ws_row[c] += i16::from(qv);
                    }
                }
            };

        if n_blocks >= 8 && k * n >= 65_536 {
            use rayon::prelude::*;
            pool().install(|| {
                q.par_chunks_exact_mut(k_pad * 16)
                    .zip(scales.par_chunks_exact_mut(16))
                    .zip(w_sum.par_chunks_exact_mut(groups * 16))
                    .enumerate()
                    .for_each(|(jb, ((q_strip, sc_strip), ws_strip))| {
                        quantize_block(jb, q_strip, sc_strip, ws_strip)
                    });
            });
        } else {
            for jb in 0..n_blocks {
                let q_strip = &mut q[jb * k_pad * 16..(jb + 1) * k_pad * 16];
                let sc_strip = &mut scales[jb * 16..(jb + 1) * 16];
                let ws_strip = &mut w_sum[jb * groups * 16..(jb + 1) * groups * 16];
                quantize_block(jb, q_strip, sc_strip, ws_strip);
            }
        }

        Self {
            k,
            n,
            n_blocks,
            k_pad,
            #[cfg(target_arch = "x86_64")]
            pairable: OnceLock::new(),
            data: Q8Data::Owned { q, scales, w_sum },
        }
    }
}

/// Activation rows quantized to int8 with one scale per row and [`GROUP`]:
/// `q` is `[m, k_pad]` (zero-padded) and `scales` is `[m, k_pad / GROUP]`.
#[derive(Default)]
pub struct QuantizedRows {
    q: Vec<i8>,
    scales: Vec<f32>,
    k_pad: usize,
    groups: usize,
    /// Rows written by the last quantization. The buffers can hold more.
    rows: usize,
    /// Maximum magnitude (`63` or `127`) used when quantizing `q`.
    qmax: u8,
    /// AVX2 team rows already include the +64 activation bias.
    shifted: bool,
}

impl QuantizedRows {
    /// Drops the first `start` quantized rows in place so callers can run a
    /// narrower projection on the tail rows without re-running normalization
    /// and quantization.
    pub fn drop_prefix_rows(&mut self, start: usize) {
        if start == 0 {
            return;
        }
        assert!(
            start <= self.rows,
            "cannot drop {start} rows from {}",
            self.rows
        );
        let remain = self.rows - start;
        if remain > 0 {
            self.q
                .copy_within(start * self.k_pad..self.rows * self.k_pad, 0);
            self.scales
                .copy_within(start * self.groups..self.rows * self.groups, 0);
        }
        self.rows = remain;
    }

    pub fn quantize(&mut self, x: &[f32], m: usize, k: usize) {
        assert!(m.checked_mul(k).is_some_and(|len| x.len() >= len));
        let (q, scales, k_pad, groups) = self.prepare(m, k, false);
        if m >= 16 && m * k >= 32_768 && !sweet_engine::system_load::state().high_memory {
            use rayon::prelude::*;
            let rows_per_chunk = (m / pool().current_num_threads().max(1)).max(4);
            let mut work = || {
                q.par_chunks_mut(rows_per_chunk * k_pad)
                    .zip(scales.par_chunks_mut(rows_per_chunk * groups))
                    .enumerate()
                    .for_each(|(ci, (qc, sc))| {
                        let r0 = ci * rows_per_chunk;
                        let rm = qc.len() / k_pad;
                        quantize_dispatch(&x[r0 * k..(r0 + rm) * k], rm, k, k_pad, qc, sc);
                    });
            };
            if pool().current_thread_index().is_some() {
                work();
            } else {
                pool().install(work);
            }
        } else {
            quantize_dispatch(x, m, k, k_pad, q, scales);
        }
    }

    /// Fused LayerNorm + int8 activation quantization: normalizes each row
    /// into a small L1-resident buffer and quantizes immediately, avoiding
    /// a full `[m, e]` float round-trip and parallelizing across rows.
    pub fn quantize_layer_norm(
        &mut self,
        x: &[f32],
        w: &[f32],
        b: &[f32],
        eps: f32,
        m: usize,
        e: usize,
    ) {
        assert!(m.checked_mul(e).is_some_and(|len| x.len() >= len));
        assert!(w.len() >= e && b.len() >= e);
        let (q, scales, k_pad, groups) = self.prepare(m, e, false);
        let w = &w[..e];
        let b = &b[..e];
        let run_chunk = |r0: usize, rm: usize, qc: &mut [i8], sc: &mut [f32]| {
            quantize_layer_norm_rows(
                &x[r0 * e..(r0 + rm) * e],
                w,
                b,
                eps,
                k_pad,
                qc,
                sc,
                rm,
                false,
            );
        };
        if m >= 16 && !sweet_engine::system_load::state().high_memory {
            let threads = pool().current_num_threads().clamp(1, m / 4);
            if threads > 1 {
                let qp = SendI8Ptr(q.as_mut_ptr());
                let sp = SendPtr(scales.as_mut_ptr());
                let next = std::sync::atomic::AtomicUsize::new(0);
                let step = (m / threads).clamp(2, 8);
                let worker = || {
                    let (qp, sp) = (qp, sp);
                    loop {
                        let r0 = next.fetch_add(step, std::sync::atomic::Ordering::Relaxed);
                        if r0 >= m {
                            break;
                        }
                        let rm = (m - r0).min(step);
                        // SAFETY: each worker claims disjoint row slices `[r0, r0 + rm)`.
                        let (qc, sc) = unsafe {
                            (
                                std::slice::from_raw_parts_mut(qp.0.add(r0 * k_pad), rm * k_pad),
                                std::slice::from_raw_parts_mut(sp.0.add(r0 * groups), rm * groups),
                            )
                        };
                        run_chunk(r0, rm, qc, sc);
                    }
                };
                if pool().current_thread_index().is_some() {
                    parallel_run(threads, &worker);
                } else {
                    pool().install(|| parallel_run(threads, &worker));
                }
            } else {
                run_chunk(0, m, q, scales);
            }
        } else {
            run_chunk(0, m, q, scales);
        }
    }

    /// Fused GELU + int8 activation quantization in a single pass per row
    /// chunk, eliminating an extra Rayon barrier and keeping `ff` in L1/L2.
    pub fn quantize_gelu(&mut self, ff: &mut [f32], m: usize, k: usize) {
        assert!(m.checked_mul(k).is_some_and(|len| ff.len() >= len));
        let (q, scales, k_pad, groups) = self.prepare(m, k, false);
        let ff = &mut ff[..m * k];
        let run_chunk = |fc: &mut [f32], qc: &mut [i8], sc: &mut [f32]| {
            quantize_gelu_rows(fc, k, k_pad, qc, sc, qc.len() / k_pad, false);
        };
        if m >= 12 && m * k >= 32_768 && !sweet_engine::system_load::state().high_memory {
            let threads = pool().current_num_threads().clamp(1, m / 2);
            if threads > 1 {
                let fp = SendPtr(ff.as_mut_ptr());
                let qp = SendI8Ptr(q.as_mut_ptr());
                let sp = SendPtr(scales.as_mut_ptr());
                let next = std::sync::atomic::AtomicUsize::new(0);
                let step = (m / threads).clamp(2, 8);
                let worker = || {
                    let (fp, qp, sp) = (fp, qp, sp);
                    loop {
                        let r0 = next.fetch_add(step, std::sync::atomic::Ordering::Relaxed);
                        if r0 >= m {
                            break;
                        }
                        let rm = (m - r0).min(step);
                        // SAFETY: each worker claims disjoint row slices `[r0, r0 + rm)`.
                        let (fc, qc, sc) = unsafe {
                            (
                                std::slice::from_raw_parts_mut(fp.0.add(r0 * k), rm * k),
                                std::slice::from_raw_parts_mut(qp.0.add(r0 * k_pad), rm * k_pad),
                                std::slice::from_raw_parts_mut(sp.0.add(r0 * groups), rm * groups),
                            )
                        };
                        run_chunk(fc, qc, sc);
                    }
                };
                if pool().current_thread_index().is_some() {
                    parallel_run(threads, &worker);
                } else {
                    pool().install(|| parallel_run(threads, &worker));
                }
            } else {
                run_chunk(ff, q, scales);
            }
        } else {
            run_chunk(ff, q, scales);
        }
    }

    /// Fused RMSNorm + int8 activation quantization for LLaMA blocks.
    pub fn quantize_rms_norm(&mut self, x: &[f32], w: &[f32], eps: f32, m: usize, e: usize) {
        assert!(m.checked_mul(e).is_some_and(|len| x.len() >= len));
        assert!(w.len() >= e);
        let (q, scales, k_pad, groups) = self.prepare(m, e, false);
        let w = &w[..e];
        let run_row = |xr: &[f32], qr: &mut [i8], sr: &mut [f32], tmp: &mut [f32]| {
            rms_norm_dispatch(xr, w, eps, tmp);
            quantize_dispatch(tmp, 1, e, k_pad, qr, sr);
        };
        if m >= 64 && !sweet_engine::system_load::state().high_memory {
            use rayon::prelude::*;
            let rows_per_chunk = (m / pool().current_num_threads().max(1)).max(4);
            pool().install(|| {
                q.par_chunks_mut(rows_per_chunk * k_pad)
                    .zip(scales.par_chunks_mut(rows_per_chunk * groups))
                    .enumerate()
                    .for_each(|(ci, (qc, sc))| {
                        let r0 = ci * rows_per_chunk;
                        let rm = qc.len() / k_pad;
                        let mut stack_buf = [0.0f32; 1024];
                        let mut heap_buf = Vec::new();
                        let tmp: &mut [f32] = if e <= stack_buf.len() {
                            &mut stack_buf[..e]
                        } else {
                            heap_buf.resize(e, 0.0);
                            &mut heap_buf
                        };
                        for r in 0..rm {
                            run_row(
                                &x[(r0 + r) * e..(r0 + r + 1) * e],
                                &mut qc[r * k_pad..(r + 1) * k_pad],
                                &mut sc[r * groups..(r + 1) * groups],
                                tmp,
                            );
                        }
                    });
            });
        } else {
            let mut stack_buf = [0.0f32; 1024];
            let mut heap_buf = Vec::new();
            let tmp: &mut [f32] = if e <= stack_buf.len() {
                &mut stack_buf[..e]
            } else {
                heap_buf.resize(e, 0.0);
                &mut heap_buf
            };
            for r in 0..m {
                run_row(
                    &x[r * e..(r + 1) * e],
                    &mut q[r * k_pad..(r + 1) * k_pad],
                    &mut scales[r * groups..(r + 1) * groups],
                    tmp,
                );
            }
        }
    }

    /// Fused SwiGLU (`silu(gate) * up`) + int8 activation quantization for LLaMA
    /// blocks. `gate_up` has layout `[m, 2 * n_ff]` where each row holds `gate`
    /// in `0..n_ff` and `up` in `n_ff..2*n_ff`.
    pub fn quantize_swiglu(&mut self, gate_up: &mut [f32], m: usize, n_ff: usize) {
        let stride = 2 * n_ff;
        assert!(
            m.checked_mul(stride)
                .is_some_and(|len| gate_up.len() >= len)
        );
        let (q, scales, k_pad, groups) = self.prepare(m, n_ff, false);
        let gate_up = &mut gate_up[..m * stride];
        if m >= 24 && m * n_ff >= 65_536 && !sweet_engine::system_load::state().high_memory {
            use rayon::prelude::*;
            let rows_per_chunk = (m / pool().current_num_threads().max(1)).max(2);
            pool().install(|| {
                gate_up
                    .par_chunks_mut(rows_per_chunk * stride)
                    .zip(q.par_chunks_mut(rows_per_chunk * k_pad))
                    .zip(scales.par_chunks_mut(rows_per_chunk * groups))
                    .for_each(|((fc, qc), sc)| {
                        let rm = qc.len() / k_pad;
                        for r in 0..rm {
                            let row = &mut fc[r * stride..(r + 1) * stride];
                            let (gate, up) = row.split_at_mut(n_ff);
                            swiglu_row_f32(gate, up);
                            quantize_dispatch(
                                gate,
                                1,
                                n_ff,
                                k_pad,
                                &mut qc[r * k_pad..(r + 1) * k_pad],
                                &mut sc[r * groups..(r + 1) * groups],
                            );
                        }
                    });
            });
        } else {
            for r in 0..m {
                let row = &mut gate_up[r * stride..(r + 1) * stride];
                let (gate, up) = row.split_at_mut(n_ff);
                swiglu_row_f32(gate, up);
                quantize_dispatch(
                    gate,
                    1,
                    n_ff,
                    k_pad,
                    &mut q[r * k_pad..(r + 1) * k_pad],
                    &mut scales[r * groups..(r + 1) * groups],
                );
            }
        }
    }

    pub(crate) fn trim(&mut self, max_q: usize, max_s: usize) {
        if self.q.capacity() > max_q {
            self.q.clear();
            self.q.shrink_to(max_q);
        }
        if self.scales.capacity() > max_s {
            self.scales.clear();
            self.scales.shrink_to(max_s);
        }
    }

    /// Quantized row `i` and its group scales.
    pub fn row(&self, i: usize) -> (&[i8], &[f32]) {
        assert!(i < self.rows, "row {i} of {} quantized rows", self.rows);
        (
            &self.q[i * self.k_pad..(i + 1) * self.k_pad],
            &self.scales[i * self.groups..(i + 1) * self.groups],
        )
    }

    pub(crate) fn prepare_for_team(
        &mut self,
        rows: usize,
        k: usize,
        shifted: bool,
    ) -> (*mut i8, *mut f32, usize, usize) {
        let (q, scales, k_pad, groups) = self.prepare(rows, k, shifted);
        (q.as_mut_ptr(), scales.as_mut_ptr(), k_pad, groups)
    }

    fn prepare(
        &mut self,
        rows: usize,
        k: usize,
        shifted: bool,
    ) -> (&mut [i8], &mut [f32], usize, usize) {
        let k_pad = padded_k(k);
        let groups = k_pad / GROUP;
        let (Some(q_len), Some(s_len)) = (rows.checked_mul(k_pad), rows.checked_mul(groups)) else {
            panic!("activation buffer is too large");
        };
        self.k_pad = k_pad;
        self.groups = groups;
        self.rows = rows;
        self.qmax = activation_qmax();
        self.shifted = shifted;
        if self.q.len() < q_len {
            self.q.resize(q_len, 0);
        }
        if self.scales.len() < s_len {
            self.scales.resize(s_len, 0.0);
        }
        (
            &mut self.q[..q_len],
            &mut self.scales[..s_len],
            k_pad,
            groups,
        )
    }
}

#[inline]
fn shift_i8_slice(slice: &mut [i8]) {
    for x in slice {
        *x = x.wrapping_add(64);
    }
}

/// Quantizes one row `x` (`[1, k]`) into pre-sized destination slot `row_idx`
/// inside `(qp, sp)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quantize_one_row_team(
    xr: &[f32],
    k: usize,
    k_pad: usize,
    groups: usize,
    qp: *mut i8,
    sp: *mut f32,
    row_idx: usize,
    shift: bool,
) {
    let (qc, sc) = unsafe {
        (
            std::slice::from_raw_parts_mut(qp.add(row_idx * k_pad), k_pad),
            std::slice::from_raw_parts_mut(sp.add(row_idx * groups), groups),
        )
    };
    quantize_dispatch_maybe_shift(xr, 1, k, k_pad, qc, sc, shift);
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quantize_layer_norm_team(
    xp: *const f32,
    w: &[f32],
    b: &[f32],
    eps: f32,
    e: usize,
    k_pad: usize,
    groups: usize,
    qp: *mut i8,
    sp: *mut f32,
    r0: usize,
    r1: usize,
    shift: bool,
) {
    if r0 >= r1 {
        return;
    }
    let rm = r1 - r0;
    let w = &w[..e];
    let b = &b[..e];
    let (qc, sc) = unsafe {
        (
            std::slice::from_raw_parts_mut(qp.add(r0 * k_pad), rm * k_pad),
            std::slice::from_raw_parts_mut(sp.add(r0 * groups), rm * groups),
        )
    };
    // SAFETY: this worker owns the input interval and both output slices.
    let x = unsafe { std::slice::from_raw_parts(xp.add(r0 * e), rm * e) };
    quantize_layer_norm_rows(x, w, b, eps, k_pad, qc, sc, rm, shift);
}

#[allow(clippy::too_many_arguments)]
fn quantize_layer_norm_rows(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    eps: f32,
    k_pad: usize,
    qc: &mut [i8],
    sc: &mut [f32],
    rm: usize,
    shift: bool,
) {
    let e = w.len();
    assert_eq!(b.len(), e);
    assert_eq!(k_pad, padded_k(e));
    let groups = k_pad / GROUP;
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        for r in 0..rm {
            unsafe {
                let xr = &x[r * e..(r + 1) * e];
                quantize_layer_norm_row_avx2(
                    xr,
                    w,
                    b,
                    eps,
                    k_pad,
                    &mut qc[r * k_pad..(r + 1) * k_pad],
                    &mut sc[r * groups..(r + 1) * groups],
                    shift,
                );
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        for r in 0..rm {
            unsafe {
                let xr = &x[r * e..(r + 1) * e];
                quantize_layer_norm_row_neon(
                    xr,
                    w,
                    b,
                    eps,
                    k_pad,
                    &mut qc[r * k_pad..(r + 1) * k_pad],
                    &mut sc[r * groups..(r + 1) * groups],
                );
            }
        }
        if shift {
            shift_i8_slice(qc);
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        let mut stack_buf = [0.0f32; 1024];
        let mut heap_buf = Vec::new();
        let tmp: &mut [f32] = if e <= stack_buf.len() {
            &mut stack_buf[..e]
        } else {
            heap_buf.resize(e, 0.0);
            &mut heap_buf
        };
        for r in 0..rm {
            let xr = &x[r * e..(r + 1) * e];
            layer_norm_dispatch(xr, w, b, eps, tmp);
            quantize_dispatch_maybe_shift(
                tmp,
                1,
                e,
                k_pad,
                &mut qc[r * k_pad..(r + 1) * k_pad],
                &mut sc[r * groups..(r + 1) * groups],
                shift,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quantize_rms_norm_team(
    xp: *const f32,
    w: &[f32],
    eps: f32,
    e: usize,
    k_pad: usize,
    groups: usize,
    qp: *mut i8,
    sp: *mut f32,
    r0: usize,
    r1: usize,
    shift: bool,
) {
    if r0 >= r1 {
        return;
    }
    let rm = r1 - r0;
    let w = &w[..e];
    let (qc, sc) = unsafe {
        (
            std::slice::from_raw_parts_mut(qp.add(r0 * k_pad), rm * k_pad),
            std::slice::from_raw_parts_mut(sp.add(r0 * groups), rm * groups),
        )
    };
    let mut stack_buf = [0.0f32; 1024];
    let mut heap_buf = Vec::new();
    let tmp: &mut [f32] = if e <= stack_buf.len() {
        &mut stack_buf[..e]
    } else {
        heap_buf.resize(e, 0.0);
        &mut heap_buf
    };
    for r in 0..rm {
        let xr = unsafe { std::slice::from_raw_parts(xp.add((r0 + r) * e), e) };
        rms_norm_dispatch(xr, w, eps, tmp);
        quantize_dispatch_maybe_shift(
            tmp,
            1,
            e,
            k_pad,
            &mut qc[r * k_pad..(r + 1) * k_pad],
            &mut sc[r * groups..(r + 1) * groups],
            shift,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quantize_gelu_team(
    fp: *mut f32,
    k: usize,
    k_pad: usize,
    groups: usize,
    qp: *mut i8,
    sp: *mut f32,
    r0: usize,
    r1: usize,
    shift: bool,
) {
    if r0 >= r1 {
        return;
    }
    let rm = r1 - r0;
    let (fc, qc, sc) = unsafe {
        (
            std::slice::from_raw_parts_mut(fp.add(r0 * k), rm * k),
            std::slice::from_raw_parts_mut(qp.add(r0 * k_pad), rm * k_pad),
            std::slice::from_raw_parts_mut(sp.add(r0 * groups), rm * groups),
        )
    };
    quantize_gelu_rows(fc, k, k_pad, qc, sc, rm, shift);
}

fn quantize_gelu_rows(
    fc: &mut [f32],
    k: usize,
    k_pad: usize,
    qc: &mut [i8],
    sc: &mut [f32],
    rm: usize,
    shift: bool,
) {
    assert_eq!(k_pad, padded_k(k));
    let groups = k_pad / GROUP;
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        for r in 0..rm {
            unsafe {
                quantize_gelu_row_avx2(
                    &fc[r * k..(r + 1) * k],
                    k_pad,
                    &mut qc[r * k_pad..(r + 1) * k_pad],
                    &mut sc[r * groups..(r + 1) * groups],
                    shift,
                );
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        for r in 0..rm {
            unsafe {
                quantize_gelu_row_neon(
                    &fc[r * k..(r + 1) * k],
                    k_pad,
                    &mut qc[r * k_pad..(r + 1) * k_pad],
                    &mut sc[r * groups..(r + 1) * groups],
                );
            }
        }
        if shift {
            shift_i8_slice(qc);
        }
        return;
    }
    #[allow(unreachable_code)]
    for r in 0..rm {
        let row = &mut fc[r * k..(r + 1) * k];
        gelu_f32(row);
        quantize_dispatch_maybe_shift(
            row,
            1,
            k,
            k_pad,
            &mut qc[r * k_pad..(r + 1) * k_pad],
            &mut sc[r * groups..(r + 1) * groups],
            shift,
        );
    }
}

/// Claim complete Q8 output groups and consume each tile before moving on.
/// The caller provides disjoint output storage and waits for all workers
/// before the down projection. Returns false if the split path is needed.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn project_gelu_tiles(
    p: Product<WeightMatrix>,
    fp: *mut f32,
    qp: *mut i8,
    sp: *mut f32,
    shift: bool,
    counter: &std::sync::atomic::AtomicUsize,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if !has_avx2_fma() {
        return false;
    }
    let n = p.w.n();
    if !n.is_multiple_of(GROUP) || p.act.k_pad != p.w.k() || p.rows > p.act.rows {
        return false;
    }
    let groups = n / GROUP;
    // Larger batches amortize a claim with a single group. Keeping both
    // strips on one worker avoids a team barrier before GELU at every layer.
    let step = if p.rows > 3 { 1 } else { 2 };
    match p.w {
        WeightMatrix::Q8(w) => {
            let product = p.with(w);
            loop {
                let first = counter.fetch_add(step, Relaxed);
                if first >= groups {
                    break;
                }
                let end = (first + step).min(groups);
                let len = (end - first) * GROUP;
                // Two 16-column blocks per quantization group. Each claim owns
                // these columns for every row of all three buffers.
                unsafe {
                    matmul_q8_blocks(&product, fp, first * 2..end * 2);
                    for row in 0..p.rows {
                        let g = row * groups + first;
                        let src = std::slice::from_raw_parts(fp.add(g * GROUP), len);
                        let dst = std::slice::from_raw_parts_mut(qp.add(g * GROUP), len);
                        let scales = std::slice::from_raw_parts_mut(sp.add(g), end - first);
                        quantize_gelu_group_range_avx2(
                            src,
                            len,
                            dst,
                            scales,
                            0,
                            end - first,
                            shift,
                        );
                    }
                }
            }
            true
        }
        WeightMatrix::Q8_0(w) => {
            let product = p.with(w);
            let q_step = 4;
            quantized::with_scales_t(p.act, p.rows, |scales_t, m_pad| {
                loop {
                    let first = counter.fetch_add(q_step, Relaxed);
                    if first >= groups {
                        break;
                    }
                    let end = (first + q_step).min(groups);
                    let len = (end - first) * GROUP;
                    unsafe {
                        quantized::matmul_q8_0_cols_single(
                            &product,
                            scales_t,
                            m_pad,
                            fp,
                            first * GROUP..end * GROUP,
                        );
                        for row in 0..p.rows {
                            let g = row * groups + first;
                            let src = std::slice::from_raw_parts(fp.add(g * GROUP), len);
                            let dst = std::slice::from_raw_parts_mut(qp.add(g * GROUP), len);
                            let scales = std::slice::from_raw_parts_mut(sp.add(g), end - first);
                            quantize_gelu_group_range_avx2(
                                src,
                                len,
                                dst,
                                scales,
                                0,
                                end - first,
                                shift,
                            );
                        }
                    }
                }
            });
            true
        }
        WeightMatrix::Iq4Xs(w) => {
            let product = p.with(w);
            let q_step = 4;
            quantized::with_scales_t(p.act, p.rows, |scales_t, m_pad| {
                loop {
                    let first = counter.fetch_add(q_step, Relaxed);
                    if first >= groups {
                        break;
                    }
                    let end = (first + q_step).min(groups);
                    let len = (end - first) * GROUP;
                    unsafe {
                        quantized::matmul_iq4xs_cols_single(
                            &product,
                            scales_t,
                            m_pad,
                            fp,
                            first * GROUP..end * GROUP,
                        );
                        for row in 0..p.rows {
                            let g = row * groups + first;
                            let src = std::slice::from_raw_parts(fp.add(g * GROUP), len);
                            let dst = std::slice::from_raw_parts_mut(qp.add(g * GROUP), len);
                            let scales = std::slice::from_raw_parts_mut(sp.add(g), end - first);
                            quantize_gelu_group_range_avx2(
                                src,
                                len,
                                dst,
                                scales,
                                0,
                                end - first,
                                shift,
                            );
                        }
                    }
                }
            });
            true
        }
    }
}

/// Fused GELU + per-group INT8 quantization parallelized across `(row, group)`
/// tiles so every worker gets equal work regardless of batch size `active`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quantize_gelu_groups_team(
    fp: *mut f32,
    k: usize,
    k_pad: usize,
    groups: usize,
    qp: *mut i8,
    sp: *mut f32,
    active: usize,
    shift: bool,
    tid: usize,
    threads: usize,
) {
    if active == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() && k == k_pad && k == groups * GROUP {
        // With no row padding the entire worker interval is contiguous.
        // Even a single row can be shared between the workers.
        let total = active * groups;
        let first = tid * total / threads;
        let count = (tid + 1) * total / threads - first;
        if count == 0 {
            return;
        }
        // SAFETY: intervals are disjoint and start on group boundaries.
        unsafe {
            let len = count * GROUP;
            let src = std::slice::from_raw_parts(fp.add(first * GROUP), len);
            let qc = std::slice::from_raw_parts_mut(qp.add(first * GROUP), len);
            let sc = std::slice::from_raw_parts_mut(sp.add(first), count);
            if has_avx2_fma() {
                quantize_gelu_group_range_avx2(src, len, qc, sc, 0, count, shift);
            } else {
                sse::quantize_rows::<true>(src, 1, len, len, qc, sc, shift);
            }
        }
        return;
    }
    let r0 = tid * active / threads;
    let r1 = (tid + 1) * active / threads;
    unsafe { quantize_gelu_team(fp, k, k_pad, groups, qp, sp, r0, r1, shift) };
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quantize_swiglu_team(
    fp: *mut f32,
    n_ff: usize,
    k_pad: usize,
    groups: usize,
    qp: *mut i8,
    sp: *mut f32,
    r0: usize,
    r1: usize,
    shift: bool,
) {
    if r0 >= r1 {
        return;
    }
    let stride = 2 * n_ff;
    let rm = r1 - r0;
    let (fc, qc, sc) = unsafe {
        (
            std::slice::from_raw_parts_mut(fp.add(r0 * stride), rm * stride),
            std::slice::from_raw_parts_mut(qp.add(r0 * k_pad), rm * k_pad),
            std::slice::from_raw_parts_mut(sp.add(r0 * groups), rm * groups),
        )
    };
    for r in 0..rm {
        let row = &mut fc[r * stride..(r + 1) * stride];
        let (gate, up) = row.split_at_mut(n_ff);
        swiglu_row_f32(gate, up);
        quantize_dispatch_maybe_shift(
            gate,
            1,
            n_ff,
            k_pad,
            &mut qc[r * k_pad..(r + 1) * k_pad],
            &mut sc[r * groups..(r + 1) * groups],
            shift,
        );
    }
}

#[inline]
fn quantize_dispatch(
    x: &[f32],
    m: usize,
    k: usize,
    k_pad: usize,
    q: &mut [i8],
    scales: &mut [f32],
) {
    quantize_dispatch_maybe_shift(x, m, k, k_pad, q, scales, false);
}

#[inline]
fn quantize_dispatch_maybe_shift(
    x: &[f32],
    m: usize,
    k: usize,
    k_pad: usize,
    q: &mut [i8],
    scales: &mut [f32],
    shift: bool,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        // SAFETY: AVX2 is available.
        unsafe { quantize_rows_avx2(x, m, k, k_pad, q, scales, shift) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE2 is available.
        unsafe { sse::quantize_rows::<false>(x, m, k, k_pad, q, scales, shift) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { quantize_rows_neon(x, m, k, k_pad, q, scales) };
        if shift {
            shift_i8_slice(&mut q[..m * k_pad]);
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        quantize_rows(x, m, k, k_pad, q, scales);
        if shift {
            shift_i8_slice(&mut q[..m * k_pad]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_rows_neon(
    x: &[f32],
    m: usize,
    k: usize,
    k_pad: usize,
    q: &mut [i8],
    scales: &mut [f32],
) {
    use std::arch::aarch64::*;
    let groups = k_pad / GROUP;
    let pos_127 = vdupq_n_f32(127.0);
    let neg_127 = vdupq_n_f32(-127.0);
    let zero_i8 = vdupq_n_s8(0);
    for i in 0..m {
        for g in 0..groups {
            let lo = g * GROUP;
            if lo >= k {
                break;
            }
            let hi = (lo + GROUP).min(k);
            if hi - lo == GROUP {
                unsafe {
                    let sp = x.as_ptr().add(i * k + lo);
                    let v0 = vld1q_f32(sp);
                    let v1 = vld1q_f32(sp.add(4));
                    let v2 = vld1q_f32(sp.add(8));
                    let v3 = vld1q_f32(sp.add(12));
                    let v4 = vld1q_f32(sp.add(16));
                    let v5 = vld1q_f32(sp.add(20));
                    let v6 = vld1q_f32(sp.add(24));
                    let v7 = vld1q_f32(sp.add(28));
                    let m01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
                    let m23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
                    let m45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
                    let m67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
                    let mv = vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67));
                    let max_abs = vmaxvq_f32(mv);
                    let dp = q.as_mut_ptr().add(i * k_pad + lo);
                    if !(max_abs > 0.0 && max_abs.is_finite()) {
                        scales[i * groups + g] = 0.0;
                        vst1q_s8(dp, zero_i8);
                        vst1q_s8(dp.add(16), zero_i8);
                        continue;
                    }
                    scales[i * groups + g] = max_abs / 127.0;
                    let vinv = vdupq_n_f32(127.0 / max_abs);
                    let cvt = |v: float32x4_t| {
                        let s = vminq_f32(vmaxq_f32(vmulq_f32(v, vinv), neg_127), pos_127);
                        vqmovn_s32(vcvtnq_s32_f32(s))
                    };
                    let s01 = vcombine_s16(cvt(v0), cvt(v1));
                    let s23 = vcombine_s16(cvt(v2), cvt(v3));
                    let s45 = vcombine_s16(cvt(v4), cvt(v5));
                    let s67 = vcombine_s16(cvt(v6), cvt(v7));
                    vst1q_s8(dp, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
                    vst1q_s8(dp.add(16), vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
                }
                continue;
            }
            let src = &x[i * k + lo..i * k + hi];
            let mut max_abs = 0f32;
            for &v in src {
                max_abs = max_abs.max(v.abs());
            }
            let dst_full = &mut q[i * k_pad + lo..i * k_pad + lo + GROUP];
            if !(max_abs > 0.0 && max_abs.is_finite()) {
                scales[i * groups + g] = 0.0;
                dst_full.fill(0);
                continue;
            }
            scales[i * groups + g] = max_abs / 127.0;
            let inv = 127.0 / max_abs;
            for (d, &v) in dst_full[..hi - lo].iter_mut().zip(src) {
                *d = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
            dst_full[hi - lo..].fill(0);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn store_quantized_group_avx2(
    v0: M256Avx,
    v1: M256Avx,
    v2: M256Avx,
    v3: M256Avx,
    qmax: f32,
    abs_mask: M256Avx,
    pos_qmax: M256Avx,
    neg_qmax: M256Avx,
    bias_vec: M256iAvx,
    scale_slot: *mut f32,
    qp: *mut i8,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    unsafe {
        let m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        let m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        let mv = _mm256_max_ps(m01, m23);
        let hi128 = _mm256_extractf128_ps(mv, 1);
        let lo128 = _mm256_castps256_ps128(mv);
        let m128 = _mm_max_ps(lo128, hi128);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        let max_abs = _mm_cvtss_f32(m32);
        if !(max_abs > 0.0 && max_abs.is_finite()) {
            *scale_slot = 0.0;
            _mm256_storeu_si256(qp as *mut __m256i, bias_vec);
            return;
        }
        *scale_slot = max_abs / qmax;
        let vinv = _mm256_set1_ps(qmax / max_abs);
        let cvt = |v: __m256| {
            let s = _mm256_mul_ps(v, vinv);
            _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(s, pos_qmax), neg_qmax))
        };
        let i0 = cvt(v0);
        let i1 = cvt(v1);
        let i2 = cvt(v2);
        let i3 = cvt(v3);
        let s01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i0, i1));
        let s23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i2, i3));
        let b0123 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(s01, s23));
        _mm256_storeu_si256(qp as *mut __m256i, _mm256_add_epi8(b0123, bias_vec));
    }
}

#[cfg(target_arch = "x86")]
type M256Avx = std::arch::x86::__m256;
#[cfg(target_arch = "x86_64")]
type M256Avx = std::arch::x86_64::__m256;
#[cfg(target_arch = "x86")]
type M256iAvx = std::arch::x86::__m256i;
#[cfg(target_arch = "x86_64")]
type M256iAvx = std::arch::x86_64::__m256i;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn store_quantized_tail(
    vals: &[f32],
    max_abs: f32,
    qmax: f32,
    shift: bool,
    scale_slot: &mut f32,
    dst_full: &mut [i8],
) {
    let bias: i8 = if shift { 64 } else { 0 };
    if !(max_abs > 0.0 && max_abs.is_finite()) {
        *scale_slot = 0.0;
        dst_full.fill(bias);
        return;
    }
    *scale_slot = max_abs / qmax;
    let inv = qmax / max_abs;
    for (d, &v) in dst_full[..vals.len()].iter_mut().zip(vals) {
        *d = ((v * inv).round_ties_even().clamp(-qmax, qmax) as i8).wrapping_add(bias);
    }
    dst_full[vals.len()..].fill(bias);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn quantize_rows_avx2(
    x: &[f32],
    m: usize,
    k: usize,
    k_pad: usize,
    q: &mut [i8],
    scales: &mut [f32],
    shift: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let groups = k_pad / GROUP;
    let qmax = f32::from(activation_qmax());
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let pos_qmax = _mm256_set1_ps(qmax);
    let neg_qmax = _mm256_set1_ps(-qmax);
    let bias_vec = _mm256_set1_epi8(if shift { 64 } else { 0 });
    for i in 0..m {
        for g in 0..groups {
            let lo = g * GROUP;
            if lo >= k {
                break;
            }
            let hi = (lo + GROUP).min(k);
            if hi - lo == GROUP {
                unsafe {
                    let sp = x.as_ptr().add(i * k + lo);
                    let v0 = _mm256_loadu_ps(sp);
                    let v1 = _mm256_loadu_ps(sp.add(8));
                    let v2 = _mm256_loadu_ps(sp.add(16));
                    let v3 = _mm256_loadu_ps(sp.add(24));
                    store_quantized_group_avx2(
                        v0,
                        v1,
                        v2,
                        v3,
                        qmax,
                        abs_mask,
                        pos_qmax,
                        neg_qmax,
                        bias_vec,
                        scales.as_mut_ptr().add(i * groups + g),
                        q.as_mut_ptr().add(i * k_pad + lo),
                    );
                }
                continue;
            }
            let src = &x[i * k + lo..i * k + hi];
            let mut max_abs = 0f32;
            for &v in src {
                max_abs = max_abs.max(v.abs());
            }
            store_quantized_tail(
                src,
                max_abs,
                qmax,
                shift,
                &mut scales[i * groups + g],
                &mut q[i * k_pad + lo..i * k_pad + lo + GROUP],
            );
        }
    }
}

/// Written so that the compiler vectorizes it for the enabled features.
#[inline(always)]
fn quantize_rows(x: &[f32], m: usize, k: usize, k_pad: usize, q: &mut [i8], scales: &mut [f32]) {
    let groups = k_pad / GROUP;
    let qmax = f32::from(activation_qmax());
    for i in 0..m {
        for g in 0..groups {
            let lo = g * GROUP;
            if lo >= k {
                break;
            }
            let hi = (lo + GROUP).min(k);
            let src = &x[i * k + lo..i * k + hi];
            let mut lanes = [0f32; 8];
            let (chunks, rest) = src.as_chunks::<8>();
            for chunk in chunks {
                for l in 0..8 {
                    lanes[l] = lanes[l].max(chunk[l].abs());
                }
            }
            let mut max_abs = lanes.iter().fold(0f32, |a, &b| a.max(b));
            for v in rest {
                max_abs = max_abs.max(v.abs());
            }
            let dst_full = &mut q[i * k_pad + lo..i * k_pad + lo + GROUP];
            if !(max_abs > 0.0 && max_abs.is_finite()) {
                scales[i * groups + g] = 0.0;
                dst_full.fill(0);
                continue;
            }
            scales[i * groups + g] = max_abs / qmax;
            let inv = qmax / max_abs;
            for (d, &v) in dst_full[..hi - lo].iter_mut().zip(src) {
                *d = (v * inv).round_ties_even().clamp(-qmax, qmax) as i8;
            }
            dst_full[hi - lo..].fill(0);
        }
    }
}

static ACTIVATIONS: std::sync::Mutex<Option<QuantizedRows>> = std::sync::Mutex::new(None);

/// Runs `f` across `threads` concurrent workers using stack-allocated `rayon::join`
/// calls (zero heap allocations per dispatch).
fn parallel_run(threads: usize, f: &(impl Fn() + Sync)) {
    if threads <= 1 {
        f();
        return;
    }
    let left = threads / 2;
    let right = threads - left;
    rayon::join(|| parallel_run(left, f), || parallel_run(right, f));
}

/// One matrix product `y (+)= act @ w (+ bias)` over the first `rows`
/// quantized activation rows, which the kernels compute in column ranges.
pub(crate) struct Product<'a, W> {
    pub act: &'a QuantizedRows,
    pub w: &'a W,
    pub bias: Option<&'a [f32]>,
    pub rows: usize,
    /// Add to `y` instead of overwriting it.
    pub accumulate: bool,
}

impl<W> Clone for Product<'_, W> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<W> Copy for Product<'_, W> {}

impl<'a, W> Product<'a, W> {
    /// The fields as the kernels use them, with the bias as a pointer
    /// (null without one).
    #[inline(always)]
    pub fn parts(&self) -> (&'a QuantizedRows, &'a W, *const f32, usize, bool) {
        let bias = self.bias.map_or(std::ptr::null(), <[f32]>::as_ptr);
        (self.act, self.w, bias, self.rows, self.accumulate)
    }

    /// The same product with other weights (one variant of an enum).
    pub fn with<V>(&self, w: &'a V) -> Product<'a, V> {
        Product {
            act: self.act,
            w,
            bias: self.bias,
            rows: self.rows,
            accumulate: self.accumulate,
        }
    }
}

/// `y[m,n] (+)= act[m,k] @ w_q8[k,n] (+ bias[n])` using pre-quantized activations.
pub fn matmul_q8_prequantized(
    act: &QuantizedRows,
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    y: &mut [f32],
    m: usize,
    accumulate: bool,
) {
    let product = Product {
        act,
        w,
        bias,
        rows: m,
        accumulate,
    };
    matmul_q8_prequantized_blocks(product, y, 0..w.n_blocks);
}

/// Like [`matmul_q8_prequantized`], computing only column blocks `[b_start, b_end)`.
/// Each row of `y` still has stride `w.n`; columns outside `[b_start*16, b_end*16)`
/// are untouched.
pub(crate) fn matmul_q8_prequantized_blocks(
    p: Product<Q8Matrix>,
    y: &mut [f32],
    blocks: std::ops::Range<usize>,
) {
    let Product {
        act,
        w,
        bias,
        rows: m,
        ..
    } = p;
    let std::ops::Range {
        start: b_start,
        end: b_end,
    } = blocks;
    let (k, n, n_blocks) = (w.k, w.n, w.n_blocks);
    let b_end = b_end.min(n_blocks);
    if b_start >= b_end || m == 0 {
        return;
    }
    assert!(m.checked_mul(n).is_some_and(|len| y.len() >= len));
    if let Some(b) = bias {
        assert!(b.len() >= n);
    }
    // The kernels read `m` activation rows of the weights' padded width.
    assert_eq!(
        act.k_pad, w.k_pad,
        "activation width does not match the weights"
    );
    assert!(
        m <= act.rows,
        "{m} rows requested from {} quantized rows",
        act.rows
    );
    let active_blocks = b_end - b_start;
    let load = sweet_engine::system_load::state();
    let work = m.saturating_mul(k).saturating_mul(active_blocks * 16);
    let mut threads = if work < 1 << 18 {
        1
    } else {
        // Small single-token projections are memory-bandwidth bound and do not
        // benefit from extra threads; larger batches scale across all workers.
        let max_t = if m == 1 {
            pool().current_num_threads().min(4)
        } else if m <= 8 {
            pool().current_num_threads().min(6)
        } else {
            pool().current_num_threads()
        };
        max_t
            .min((active_blocks / 2).max(1))
            .min(work.div_ceil(1 << 17))
    };
    if load.high_memory {
        threads = 1;
    } else if load.high_cpu {
        threads = threads.min(2);
    }
    let yp = SendPtr(y.as_mut_ptr());
    let run = |b0: usize, b1: usize| {
        let out = yp;
        // SAFETY: each task writes a disjoint column range [b0*16, min(b1*16, n)) of y.
        unsafe { matmul_q8_blocks(&p, out.0, b0..b1) };
    };
    if threads == 1 {
        run(b_start, b_end);
    } else {
        // Dynamic lock-free strip claiming using stack-allocated rayon::join tasks.
        // Keep step even at m == 1 so 1x32 two-strip microkernels stay aligned;
        // for m > 1 use finer 1..4 block chunks to eliminate tail imbalance on
        // narrow matrices (proj_w / fc2_w have only 48 blocks).
        let step = if m == 1 {
            ((active_blocks / (threads * 4)).clamp(1, 8) + 1) & !1
        } else {
            (active_blocks / (threads * 4)).clamp(1, 4)
        };
        let next = std::sync::atomic::AtomicUsize::new(b_start);
        let worker = || loop {
            let b0 = next.fetch_add(step, std::sync::atomic::Ordering::Relaxed);
            if b0 >= b_end {
                break;
            }
            run(b0, (b0 + step).min(b_end));
        };
        if pool().current_thread_index().is_some() {
            parallel_run(threads, &worker);
        } else {
            pool().install(|| parallel_run(threads, &worker));
        }
    }
}

/// Team-participating Q8 matmul over blocks `[b_start, b_end)`.
pub(crate) unsafe fn matmul_q8_team_blocks(
    p: Product<Q8Matrix>,
    y: *mut f32,
    blocks: std::ops::Range<usize>,
    threads: usize,
    next_counter: &std::sync::atomic::AtomicUsize,
) {
    let Product {
        act, w, rows: m, ..
    } = p;
    let std::ops::Range {
        start: b_start,
        end: b_end,
    } = blocks;
    let b_end = b_end.min(w.n_blocks);
    if b_start >= b_end || m == 0 {
        return;
    }
    debug_assert_eq!(act.k_pad, w.k_pad);
    debug_assert!(m <= act.rows);
    let active_blocks = b_end - b_start;
    if threads <= 1 {
        unsafe { matmul_q8_blocks(&p, y, b_start..b_end) };
        return;
    }
    // Amortize the shared counter on wide QKV and vocabulary projections.
    // Keep fine-grained claims when there are few strips per worker.
    let step = if m == 1 || active_blocks > threads * 12 {
        2
    } else {
        1
    };
    loop {
        let off = next_counter.fetch_add(step, std::sync::atomic::Ordering::Relaxed);
        let b0 = b_start + off;
        if b0 >= b_end {
            break;
        }
        let b1 = (b0 + step).min(b_end);
        unsafe { matmul_q8_blocks(&p, y, b0..b1) };
    }
}

/// `y[m,n] (+)= x[m,k] @ w_q8[k,n] (+ bias[n])`, with `x` quantized to int8
/// per row and [`GROUP`] and accumulated in integers.
pub fn matmul_q8_bias(
    x: &[f32],
    w: &Q8Matrix,
    bias: Option<&[f32]>,
    y: &mut [f32],
    m: usize,
    accumulate: bool,
) {
    let k = w.k;
    assert!(m.checked_mul(k).is_some_and(|len| x.len() >= len));
    let mut act = ACTIVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default();
    act.quantize(x, m, k);
    matmul_q8_prequantized(&act, w, bias, y, m, accumulate);
    if sweet_engine::system_load::state().high_memory {
        act.trim(0, 0);
    } else {
        act.trim(64 * 3072, 64 * (3072 / GROUP));
    }
    let mut slot = ACTIVATIONS.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        *slot = Some(act);
    }
}

/// Which integer kernel [`matmul_q8_bias`] uses on this CPU.
pub fn q8_kernel() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    if has_avx512vnni() {
        return "avx512-vnni";
    }
    #[cfg(target_arch = "x86_64")]
    if simd_level() == SimdLevel::Avx512Bw {
        return "avx512-bw";
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avxvnni() {
        return "avx-vnni";
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        return "avx2";
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx() {
        return "avx";
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse41() {
        return "sse4.1";
    }
    #[cfg(target_arch = "x86_64")]
    if simd_level() == SimdLevel::Ssse3 {
        return "ssse3";
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        return "sse2";
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return "neon-dotprod";
        }
        return "neon";
    }
    #[allow(unreachable_code)]
    "generic"
}

unsafe fn matmul_q8_blocks(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512vnni() {
        unsafe { matmul_q8_avx512vnni(p, y, blocks) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    // Keep the AVX2 split-K reduction order for very wide matrices.
    if simd_level() == SimdLevel::Avx512Bw && p.act.shifted && p.rows >= 4 && p.act.groups <= 128 {
        unsafe { matmul_q8_avx512bw(p, y, blocks) };
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avxvnni() {
        unsafe { matmul_q8_avxvnni(p, y, blocks) };
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        unsafe { matmul_q8_avx2(p, y, blocks) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        unsafe { sse::matmul_q8(p, y, blocks) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { matmul_q8_dotprod(p, y, blocks) };
        } else {
            unsafe { matmul_q8_neon(p, y, blocks) };
        }
        return;
    }
    #[allow(unreachable_code)]
    unsafe {
        matmul_q8_generic(p, y, blocks);
    }
}

/// Scales one tile of `R x 16` float accumulators by the column scales, adds
/// the bias, and stores (or accumulates) the columns that exist into `y`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_tile(
    tile: &[[f32; 16]],
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
) {
    let cols = (n - j).min(16);
    for (r, row) in tile.iter().enumerate() {
        unsafe {
            let yp = y.add((i + r) * n + j);
            for (c, &rv) in row[..cols].iter().enumerate() {
                let b = if bp.is_null() { 0.0 } else { *bp.add(j + c) };
                let v = rv * *scales.add(j + c) + b;
                if accumulate {
                    *yp.add(c) += v;
                } else {
                    *yp.add(c) = v;
                }
            }
        }
    }
}

/// Portable fallback with the same integer arithmetic as the SIMD kernels.
unsafe fn matmul_q8_generic(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    let (a, w, bp, m, accumulate) = p.parts();
    let std::ops::Range { start: b0, end: b1 } = blocks;
    let k_pad = w.k_pad;
    let q = w.q();
    let scales = w.scales().as_ptr();
    for jb in b0..b1 {
        let strip = &q[jb * k_pad * 16..(jb + 1) * k_pad * 16];
        for i in 0..m {
            let (xq, xs) = a.row(i);
            let mut tile = [[0f32; 16]; 1];
            for (g, &sx) in xs.iter().enumerate() {
                let mut acc = [0i32; 16];
                for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                    let xb = &xq[kk4 * 4..kk4 * 4 + 4];
                    let wb = &strip[kk4 * 64..kk4 * 64 + 64];
                    for c in 0..16 {
                        for t in 0..4 {
                            acc[c] += i32::from(xb[t]) * i32::from(wb[c * 4 + t]);
                        }
                    }
                }
                for c in 0..16 {
                    tile[0][c] += acc[c] as f32 * sx;
                }
            }
            unsafe { store_tile(&tile, scales, bp, y, i, jb * 16, w.n, accumulate) };
        }
    }
}
