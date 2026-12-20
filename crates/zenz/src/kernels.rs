//! Small-batch matmul / dot kernels tuned for IME-sized inputs (a handful of
//! rows): the weight matrix is streamed exactly once, never packed, and
//! column blocks are spread over a small dedicated thread pool.

use std::sync::{Arc, OnceLock};

pub(crate) mod quantized;
#[cfg(target_arch = "x86_64")]
mod sse;
pub use quantized::{
    IQ4_XS_BLOCK_BYTES, IQ4_XS_BLOCK_ELEMS, Iq4XsMatrix, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS,
    Q8_0Matrix, WeightMatrix, matmul_weight_prequantized,
};

pub(crate) fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let avail = std::thread::available_parallelism().map_or(1, |n| n.get());
        // Leave headroom for OS/UI threads while allowing multi-row batches to
        // use enough hardware prefetch streams to saturate L3/DRAM bandwidth.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let n = if avail > 8 {
            (avail * 2 / 3).clamp(6, 8)
        } else {
            avail.clamp(1, 8)
        };
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let n = if avail > 8 {
            (avail - 2).clamp(6, 10)
        } else {
            avail.clamp(1, 8)
        };
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("sweet-zenz-{i}"))
            .build()
            .expect("thread pool")
    })
}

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

// Keep the frequently written arrival count off the cache line polled by
// waiting peers. The last arrival publishes the completed phase just once.
#[repr(align(64))]
struct Arrivals(std::sync::atomic::AtomicUsize);

/// Sense-reversing spin barrier with a parking fallback on preemption.
pub(crate) struct TeamBarrier {
    threads: usize,
    state: Arrivals,
    released: std::sync::atomic::AtomicUsize,
    aborted: std::sync::atomic::AtomicBool,
    park_mu: std::sync::Mutex<()>,
    park_cv: std::sync::Condvar,
}

impl TeamBarrier {
    const COUNT_MASK: usize = 0x7f;
    const PARKED_BIT: usize = 0x80;

    pub(crate) fn new(threads: usize) -> Self {
        debug_assert!(threads <= Self::COUNT_MASK);
        Self {
            threads,
            state: Arrivals(std::sync::atomic::AtomicUsize::new(0)),
            released: std::sync::atomic::AtomicUsize::new(0),
            aborted: std::sync::atomic::AtomicBool::new(false),
            park_mu: std::sync::Mutex::new(()),
            park_cv: std::sync::Condvar::new(),
        }
    }

    /// Wakes every peer waiting on this barrier if a worker unwinds on panic.
    #[cold]
    pub(crate) fn abort(&self) {
        use std::sync::atomic::Ordering::Release;
        let guard = self.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.aborted.store(true, Release);
        drop(guard);
        self.park_cv.notify_all();
    }

    #[inline]
    pub(crate) fn wait(&self) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        if self.threads <= 1 || self.aborted.load(Acquire) {
            return;
        }
        let prev = self.state.0.fetch_add(1, AcqRel);
        let epoch = prev >> 8;
        let next_state = epoch.wrapping_add(1) << 8;
        let arrived = (prev & Self::COUNT_MASK) + 1;
        if arrived == self.threads {
            let guard = (prev & Self::PARKED_BIT != 0)
                .then(|| self.park_mu.lock().unwrap_or_else(|e| e.into_inner()));
            self.state.0.store(next_state, Release);
            self.released.store(next_state, Release);
            if let Some(guard) = guard {
                drop(guard);
                self.park_cv.notify_all();
            }
            return;
        }
        for _ in 0..8192 {
            // A slow waiter can observe the state reset just before publication.
            // Match the exact target so it cannot mistake a stale phase for release.
            if self.released.load(Acquire) == next_state || self.aborted.load(Acquire) {
                return;
            }
            std::hint::spin_loop();
        }
        self.wait_slow(epoch);
    }

    #[cold]
    fn wait_slow(&self, epoch: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        loop {
            let mut guard = self.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            let mut all_arrived = false;
            loop {
                if self.aborted.load(Acquire) {
                    return;
                }
                let cur = self.state.0.load(Acquire);
                if (cur >> 8) != epoch {
                    return;
                }
                if (cur & Self::COUNT_MASK) == self.threads {
                    all_arrived = true;
                    break;
                }
                if (cur & Self::PARKED_BIT) != 0
                    || self
                        .state
                        .0
                        .compare_exchange_weak(cur, cur | Self::PARKED_BIT, AcqRel, Acquire)
                        .is_ok()
                {
                    break;
                }
            }
            if all_arrived {
                drop(guard);
                std::thread::yield_now();
                if (self.state.0.load(Acquire) >> 8) != epoch || self.aborted.load(Acquire) {
                    return;
                }
                continue;
            }
            while (self.state.0.load(Acquire) >> 8) == epoch && !self.aborted.load(Acquire) {
                guard = self.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            return;
        }
    }

    #[inline]
    pub(crate) fn sync_with(&self, tid: usize, setup: impl FnOnce()) {
        self.wait();
        if tid == 0 {
            setup();
        }
        self.wait();
    }
}

static TEAM_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct TeamActiveGuard;
impl Drop for TeamActiveGuard {
    fn drop(&mut self) {
        TEAM_ACTIVE.store(false, std::sync::atomic::Ordering::Release);
    }
}

struct BarrierAbortGuard<'a> {
    barrier: &'a TeamBarrier,
    armed: bool,
}

impl Drop for BarrierAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.barrier.abort();
        }
    }
}

pub(crate) fn team_threads(t: usize, e: usize) -> usize {
    if t == 0 || t.saturating_mul(e).saturating_mul(e) < (1 << 18) {
        return 1;
    }
    team_limit(
        t,
        pool().current_num_threads(),
        sweet_engine::system_load::state(),
    )
}

fn team_limit(t: usize, n: usize, load: sweet_engine::system_load::LoadState) -> usize {
    // The forward pass already runs in this pool. Workers split the same
    // weights and scratch buffers, so memory pressure alone doesn't require
    // serializing every projection. Still back off when CPU is busy too.
    if load.high_memory {
        return if load.high_cpu { 1 } else { n.min(4) };
    }
    let cap = if t == 1 { n.min(6) } else { n };
    if load.high_cpu { cap.min(2) } else { cap }
}

pub(crate) fn run_team(max_threads: usize, f: impl Fn(usize, usize, &TeamBarrier) + Sync) {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    let n = max_threads.min(pool().current_num_threads());
    if n <= 1
        || TEAM_ACTIVE
            .compare_exchange(false, true, Acquire, Relaxed)
            .is_err()
    {
        let b = TeamBarrier::new(1);
        f(0, 1, &b);
        return;
    }
    let _guard = TeamActiveGuard;
    let b = TeamBarrier::new(n);
    // `broadcast` guarantees every pool worker runs concurrently, so `n`
    // participants always reach the barrier without depending on work stealing.
    pool().broadcast(|ctx| {
        let tid = ctx.index();
        if tid < n {
            let mut abort_guard = BarrierAbortGuard {
                barrier: &b,
                armed: true,
            };
            f(tid, n, &b);
            abort_guard.armed = false;
        }
    });
}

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

/// Preference order for x86 kernels. AVX-VNNI and AVX-512 are independent
/// features, so a requested cap must also be checked against CPUID.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SimdLevel {
    /// Portable Rust only. x86-64 CPUs all have SSE2, so only
    /// `SWEET_ZENZ_SIMD=generic` picks this there.
    Generic,
    /// SSE2, which every x86-64 CPU has (x86-64-v1).
    Sse2,
    /// SSSE3 without SSE4.1. Keep SSE2's full signed activation range.
    Ssse3,
    /// SSSE3 and SSE4.1, for CPUs without AVX such as Nehalem.
    Sse41,
    /// The SSE4.1 kernels in VEX encoding, with 256-bit float steps, for
    /// CPUs with AVX but not AVX2 such as Sandy Bridge and Ivy Bridge.
    Avx,
    Avx2Fma,
    Avx512Bw,
    AvxVnni,
    Avx512Vnni,
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl SimdLevel {
    fn detect() -> Self {
        use std::arch::is_x86_feature_detected as has;
        let avx2_fma = has!("avx2") && has!("fma");
        #[cfg(target_arch = "x86_64")]
        if avx2_fma && has!("avx512f") && has!("avx512bw") && has!("avx512vl") && has!("avx512vnni")
        {
            return Self::Avx512Vnni;
        }
        if avx2_fma && has!("avxvnni") {
            Self::AvxVnni
        } else if cfg!(target_arch = "x86_64") && avx2_fma && has!("avx512f") && has!("avx512bw") {
            Self::Avx512Bw
        } else if avx2_fma {
            Self::Avx2Fma
        } else if has!("ssse3") && has!("sse4.1") && has!("avx") {
            Self::Avx
        } else if has!("ssse3") && has!("sse4.1") {
            Self::Sse41
        } else if cfg!(target_arch = "x86_64") && has!("ssse3") {
            Self::Ssse3
        } else if has!("sse2") {
            Self::Sse2
        } else {
            Self::Generic
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "generic" | "scalar" => Self::Generic,
            "sse2" => Self::Sse2,
            "ssse3" => Self::Ssse3,
            "sse" | "sse4.1" | "sse41" => Self::Sse41,
            "avx" => Self::Avx,
            "avx2" => Self::Avx2Fma,
            "avx512bw" | "avx512-bw" => Self::Avx512Bw,
            "avxvnni" | "avx-vnni" => Self::AvxVnni,
            "avx512" | "avx512vnni" | "avx512-vnni" => Self::Avx512Vnni,
            _ => return None,
        })
    }
}

/// The newest instruction set this CPU has. `SWEET_ZENZ_SIMD` (`generic`,
/// `sse2`, `ssse3`, `sse`, `avx`, `avx2`, `avx512bw`, `avxvnni`, `avx512`) can lower it to test the
/// kernels older CPUs use; it never raises it above what the CPU has.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn simd_level() -> SimdLevel {
    static LEVEL: OnceLock<SimdLevel> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let detected = SimdLevel::detect();
        std::env::var("SWEET_ZENZ_SIMD")
            .ok()
            .and_then(|name| SimdLevel::from_name(&name))
            .map_or(detected, |cap| match cap.min(detected) {
                SimdLevel::AvxVnni if !std::arch::is_x86_feature_detected!("avxvnni") => {
                    SimdLevel::Avx2Fma
                }
                SimdLevel::Avx512Bw
                    if !cfg!(target_arch = "x86_64")
                        || !std::arch::is_x86_feature_detected!("avx512f")
                        || !std::arch::is_x86_feature_detected!("avx512bw") =>
                {
                    SimdLevel::Avx2Fma
                }
                level => level,
            })
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx512vnni() -> bool {
    simd_level() >= SimdLevel::Avx512Vnni
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn has_avxvnni() -> bool {
    simd_level() >= SimdLevel::AvxVnni && std::arch::is_x86_feature_detected!("avxvnni")
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    simd_level() >= SimdLevel::Avx2Fma
}

/// SSE2 without AVX2: the 128-bit float helpers and the `pmaddwd` matmul
/// (x86-64 only).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_sse2() -> bool {
    simd_level() >= SimdLevel::Sse2
}

/// SSSE3 and SSE4.1 without AVX2: the `pmaddubsw` matmul (x86-64 only).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_sse41() -> bool {
    simd_level() >= SimdLevel::Sse41
}

/// AVX without AVX2: the 128-bit kernels in VEX encoding (x86-64 only).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx() -> bool {
    simd_level() >= SimdLevel::Avx
}

/// Activation quantization range: on AVX2+FMA CPUs without VNNI, using
/// `[-63, 63]` guarantees two `vpmaddubsw` products (`<= 2 * 2 * 63 * 127 = 32,004`)
/// fit in signed 16-bit without saturating, halving `vpmaddwd` and `vpaddd`
/// instructions in the matmul inner loop. The SSE4.1 kernels use the same
/// range to add 64 and multiply the activations as unsigned bytes.
#[inline]
pub(crate) fn activation_qmax() -> u8 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        static QMAX: OnceLock<u8> = OnceLock::new();
        *QMAX.get_or_init(|| {
            #[cfg(target_arch = "x86_64")]
            let narrow = has_sse41() && !has_avx512vnni() && !has_avxvnni();
            #[cfg(target_arch = "x86")]
            let narrow = has_avx2_fma() && !has_avxvnni();
            if narrow { 63 } else { 127 }
        })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        127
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
        let k_pad = padded_k(k);
        let groups = k_pad / GROUP;
        let (Some(q_len), Some(s_len)) = (m.checked_mul(k_pad), m.checked_mul(groups)) else {
            panic!("activation buffer is too large");
        };
        self.k_pad = k_pad;
        self.groups = groups;
        self.rows = m;
        self.qmax = activation_qmax();
        self.shifted = false;
        if self.q.len() < q_len {
            self.q.resize(q_len, 0);
        }
        if self.scales.len() < s_len {
            self.scales.resize(s_len, 0.0);
        }
        let q = &mut self.q[..q_len];
        let scales = &mut self.scales[..s_len];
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
        let k_pad = padded_k(e);
        let groups = k_pad / GROUP;
        let (Some(q_len), Some(s_len)) = (m.checked_mul(k_pad), m.checked_mul(groups)) else {
            panic!("activation buffer is too large");
        };
        self.k_pad = k_pad;
        self.groups = groups;
        self.rows = m;
        self.qmax = activation_qmax();
        self.shifted = false;
        if self.q.len() < q_len {
            self.q.resize(q_len, 0);
        }
        if self.scales.len() < s_len {
            self.scales.resize(s_len, 0.0);
        }
        let q = &mut self.q[..q_len];
        let scales = &mut self.scales[..s_len];
        let w = &w[..e];
        let b = &b[..e];
        let run_chunk = |r0: usize, rm: usize, qc: &mut [i8], sc: &mut [f32]| {
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                for r in 0..rm {
                    // SAFETY: AVX2+FMA is available and slice bounds are validated above.
                    unsafe {
                        quantize_layer_norm_row_avx2(
                            &x[(r0 + r) * e..(r0 + r + 1) * e],
                            w,
                            b,
                            eps,
                            k_pad,
                            &mut qc[r * k_pad..(r + 1) * k_pad],
                            &mut sc[r * groups..(r + 1) * groups],
                            false,
                        );
                    }
                }
                return;
            }
            #[cfg(target_arch = "aarch64")]
            {
                for r in 0..rm {
                    // SAFETY: NEON is always available on aarch64.
                    unsafe {
                        quantize_layer_norm_row_neon(
                            &x[(r0 + r) * e..(r0 + r + 1) * e],
                            w,
                            b,
                            eps,
                            k_pad,
                            &mut qc[r * k_pad..(r + 1) * k_pad],
                            &mut sc[r * groups..(r + 1) * groups],
                        );
                    }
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
                    layer_norm_dispatch(&x[(r0 + r) * e..(r0 + r + 1) * e], w, b, eps, tmp);
                    quantize_dispatch(
                        tmp,
                        1,
                        e,
                        k_pad,
                        &mut qc[r * k_pad..(r + 1) * k_pad],
                        &mut sc[r * groups..(r + 1) * groups],
                    );
                }
            }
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
        let k_pad = padded_k(k);
        let groups = k_pad / GROUP;
        let (Some(q_len), Some(s_len)) = (m.checked_mul(k_pad), m.checked_mul(groups)) else {
            panic!("activation buffer is too large");
        };
        self.k_pad = k_pad;
        self.groups = groups;
        self.rows = m;
        self.qmax = activation_qmax();
        self.shifted = false;
        if self.q.len() < q_len {
            self.q.resize(q_len, 0);
        }
        if self.scales.len() < s_len {
            self.scales.resize(s_len, 0.0);
        }
        let q = &mut self.q[..q_len];
        let scales = &mut self.scales[..s_len];
        let ff = &mut ff[..m * k];
        let run_chunk = |fc: &mut [f32], qc: &mut [i8], sc: &mut [f32]| {
            let rm = qc.len() / k_pad;
            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                for r in 0..rm {
                    // SAFETY: AVX2+FMA is available and slice bounds are validated above.
                    unsafe {
                        quantize_gelu_row_avx2(
                            &fc[r * k..(r + 1) * k],
                            k_pad,
                            &mut qc[r * k_pad..(r + 1) * k_pad],
                            &mut sc[r * groups..(r + 1) * groups],
                            false,
                        );
                    }
                }
                return;
            }
            #[cfg(target_arch = "aarch64")]
            {
                for r in 0..rm {
                    // SAFETY: NEON is always available on aarch64.
                    unsafe {
                        quantize_gelu_row_neon(
                            &fc[r * k..(r + 1) * k],
                            k_pad,
                            &mut qc[r * k_pad..(r + 1) * k_pad],
                            &mut sc[r * groups..(r + 1) * groups],
                        );
                    }
                }
                return;
            }
            #[allow(unreachable_code)]
            for r in 0..rm {
                let row = &mut fc[r * k..(r + 1) * k];
                gelu_f32(row);
                quantize_dispatch(
                    row,
                    1,
                    k,
                    k_pad,
                    &mut qc[r * k_pad..(r + 1) * k_pad],
                    &mut sc[r * groups..(r + 1) * groups],
                );
            }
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
        let k_pad = padded_k(e);
        let groups = k_pad / GROUP;
        let (Some(q_len), Some(s_len)) = (m.checked_mul(k_pad), m.checked_mul(groups)) else {
            panic!("activation buffer is too large");
        };
        self.k_pad = k_pad;
        self.groups = groups;
        self.rows = m;
        self.qmax = activation_qmax();
        self.shifted = false;
        if self.q.len() < q_len {
            self.q.resize(q_len, 0);
        }
        if self.scales.len() < s_len {
            self.scales.resize(s_len, 0.0);
        }
        let q = &mut self.q[..q_len];
        let scales = &mut self.scales[..s_len];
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
        let k_pad = padded_k(n_ff);
        let groups = k_pad / GROUP;
        let (Some(q_len), Some(s_len)) = (m.checked_mul(k_pad), m.checked_mul(groups)) else {
            panic!("activation buffer is too large");
        };
        self.k_pad = k_pad;
        self.groups = groups;
        self.rows = m;
        self.qmax = activation_qmax();
        self.shifted = false;
        if self.q.len() < q_len {
            self.q.resize(q_len, 0);
        }
        if self.scales.len() < s_len {
            self.scales.resize(s_len, 0.0);
        }
        let q = &mut self.q[..q_len];
        let scales = &mut self.scales[..s_len];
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
        (self.q.as_mut_ptr(), self.scales.as_mut_ptr(), k_pad, groups)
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
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        for r in 0..rm {
            unsafe {
                let xr = std::slice::from_raw_parts(xp.add((r0 + r) * e), e);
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
                let xr = std::slice::from_raw_parts(xp.add((r0 + r) * e), e);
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
            let xr = unsafe { std::slice::from_raw_parts(xp.add((r0 + r) * e), e) };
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
    let WeightMatrix::Q8(w) = p.w else {
        return false;
    };
    if !has_avx2_fma() || !w.n.is_multiple_of(GROUP) {
        return false;
    }
    let groups = w.n / GROUP;
    let product = p.with(w);
    // Larger batches amortize a claim with a single group. Keeping both
    // strips on one worker avoids a team barrier before GELU at every layer.
    let step = if p.rows > 3 { 1 } else { 2 };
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
                quantize_gelu_group_range_avx2(src, len, dst, scales, 0, end - first, shift);
            }
        }
    }
    true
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

/// Skylake-X has AVX-512BW but no VNNI. Shifted seven-bit activations
/// bound each maddubs pair to i16, exactly as in the AVX2 kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
unsafe fn matmul_q8_avx512bw(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    debug_assert!(p.act.shifted && p.act.qmax <= 63);
    unsafe { wide_batch::<false>(p, y, blocks) };
}

// Inlined into the corresponding target-feature wrapper. A packed chunk
// spans exactly one ZMM register. Eight rows share each 64-byte load.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn wide_batch<const VNNI: bool>(
    p: &Product<Q8Matrix>,
    y: *mut f32,
    blocks: std::ops::Range<usize>,
) {
    for jb in blocks {
        let mut i = 0;
        while i < p.rows {
            macro_rules! tile {
                ($rows:literal) => {{
                    unsafe {
                        wide_tile::<$rows, VNNI>(p, y, i, jb);
                    }
                    i += $rows;
                }};
            }
            match p.rows - i {
                1 => tile!(1),
                2 => tile!(2),
                3 => tile!(3),
                4 => tile!(4),
                5 => tile!(5),
                6 => tile!(6),
                7 => tile!(7),
                _ => tile!(8),
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn wide_tile<const R: usize, const VNNI: bool>(
    p: &Product<Q8Matrix>,
    y: *mut f32,
    i: usize,
    jb: usize,
) {
    use std::arch::x86_64::*;
    let (a, w, bp, _, accumulate) = p.parts();
    let j = jb * 16;
    unsafe {
        let strip = w.q().as_ptr().add(j * w.k_pad);
        let sums = w.w_sum().as_ptr().add(j * a.groups);
        let mut floats = [_mm512_setzero_ps(); R];
        for g in 0..a.groups {
            let ws = _mm512_cvtepi16_epi32(_mm256_loadu_si256(sums.add(g * 16).cast()));
            let offset = if VNNI {
                _mm512_slli_epi32::<7>(ws)
            } else {
                _mm512_slli_epi32::<6>(ws)
            };
            let mut acc = [_mm512_sub_epi32(_mm512_setzero_si512(), offset); R];
            for k in (g * GROUP..(g + 1) * GROUP).step_by(4) {
                let weights = _mm512_loadu_si512(strip.add(16 * k).cast());
                for (r, lane) in acc.iter_mut().enumerate() {
                    let word =
                        a.q.as_ptr()
                            .add((i + r) * a.k_pad + k)
                            .cast::<i32>()
                            .read_unaligned();
                    if VNNI {
                        let x = _mm512_set1_epi32(word ^ (0x80808080u32 as i32));
                        *lane = _mm512_dpbusd_epi32(*lane, x, weights);
                    } else {
                        let pairs = _mm512_maddubs_epi16(_mm512_set1_epi32(word), weights);
                        *lane =
                            _mm512_add_epi32(*lane, _mm512_madd_epi16(pairs, _mm512_set1_epi16(1)));
                    }
                }
            }
            for r in 0..R {
                let sx = _mm512_set1_ps(*a.scales.get_unchecked((i + r) * a.groups + g));
                floats[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[r]), sx, floats[r]);
            }
        }
        if j + 16 <= w.n {
            let scale = _mm512_loadu_ps(w.scales().as_ptr().add(j));
            let bias = if bp.is_null() {
                _mm512_setzero_ps()
            } else {
                _mm512_loadu_ps(bp.add(j))
            };
            for (r, f) in floats.into_iter().enumerate() {
                let out = y.add((i + r) * w.n + j);
                let mut result = _mm512_fmadd_ps(f, scale, bias);
                if accumulate {
                    result = _mm512_add_ps(_mm512_loadu_ps(out), result);
                }
                _mm512_storeu_ps(out, result);
            }
        } else {
            // Preserve the existing separate multiply/add for the short strip.
            let mut tile = [[0f32; 16]; R];
            for (r, f) in floats.into_iter().enumerate() {
                _mm512_storeu_ps(tile[r].as_mut_ptr(), f);
            }
            store_tile(&tile, w.scales().as_ptr(), bp, y, i, j, w.n, accumulate);
        }
    }
}

/// Keep the two-strip 256-bit path for short, bandwidth-bound requests.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn matmul_q8_avx512vnni(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    if p.rows >= 4 {
        return unsafe { wide_batch::<true>(p, y, blocks) };
    }
    let (a, w, bp, m, accumulate) = p.parts();
    let std::ops::Range { start: b0, end: b1 } = blocks;
    let qp = w.q().as_ptr();
    let sp = w.scales().as_ptr();
    let wsp = w.w_sum().as_ptr();
    let w_groups = w.k_pad / GROUP;
    if m == 1 {
        let mut jb = b0;
        while jb + 2 <= b1 && (jb + 2) * 16 <= w.n {
            let strip0 = unsafe { qp.add(jb * w.k_pad * 16) };
            let strip1 = unsafe { qp.add((jb + 1) * w.k_pad * 16) };
            let ws0 = unsafe { wsp.add(jb * w_groups * 16) };
            let ws1 = unsafe { wsp.add((jb + 1) * w_groups * 16) };
            unsafe {
                micro_q8_vnni_1x32(a, strip0, strip1, ws0, ws1, sp, bp, y, jb * 16, accumulate)
            };
            jb += 2;
        }
        while jb < b1 {
            let strip = unsafe { qp.add(jb * w.k_pad * 16) };
            let ws = unsafe { wsp.add(jb * w_groups * 16) };
            unsafe { micro_q8_vnni::<1>(a, strip, ws, sp, bp, y, 0, jb * 16, w.n, accumulate) };
            jb += 1;
        }
        return;
    }
    for jb in b0..b1 {
        let strip = unsafe { qp.add(jb * w.k_pad * 16) };
        let ws = unsafe { wsp.add(jb * w_groups * 16) };
        let j = jb * 16;
        // The one-row and wide batches have already returned.
        unsafe {
            match m {
                2 => micro_q8_vnni::<2>(a, strip, ws, sp, bp, y, 0, j, w.n, accumulate),
                3 => micro_q8_vnni::<3>(a, strip, ws, sp, bp, y, 0, j, w.n, accumulate),
                _ => {}
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_vnni_1x32(
    a: &QuantizedRows,
    strip0: *const i8,
    strip1: *const i8,
    wsum0: *const i16,
    wsum1: *const i16,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    j: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut f0 = _mm256_setzero_ps();
        let mut f1 = _mm256_setzero_ps();
        let mut f2 = _mm256_setzero_ps();
        let mut f3 = _mm256_setzero_ps();
        let xq = a.q.as_ptr();
        let xs = a.scales.as_ptr();
        for g in 0..a.groups {
            let mut i0 = _mm256_setzero_si256();
            let mut i1 = _mm256_setzero_si256();
            let mut i2 = _mm256_setzero_si256();
            let mut i3 = _mm256_setzero_si256();
            for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                let x4 = (xq.add(kk4 * 4) as *const i32).read_unaligned() ^ (0x8080_8080u32 as i32);
                let xv = _mm256_set1_epi32(x4);
                let wp0 = strip0.add(kk4 * 64);
                let wp1 = strip1.add(kk4 * 64);
                let w0 = _mm256_loadu_si256(wp0 as *const __m256i);
                let w1 = _mm256_loadu_si256(wp0.add(32) as *const __m256i);
                let w2 = _mm256_loadu_si256(wp1 as *const __m256i);
                let w3 = _mm256_loadu_si256(wp1.add(32) as *const __m256i);
                i0 = _mm256_dpbusd_epi32(i0, xv, w0);
                i1 = _mm256_dpbusd_epi32(i1, xv, w1);
                i2 = _mm256_dpbusd_epi32(i2, xv, w2);
                i3 = _mm256_dpbusd_epi32(i3, xv, w3);
            }
            let ws0 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum0.add(g * 16) as *const __m128i)),
                7,
            );
            let ws1 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum0.add(g * 16 + 8) as *const __m128i)),
                7,
            );
            let ws2 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum1.add(g * 16) as *const __m128i)),
                7,
            );
            let ws3 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum1.add(g * 16 + 8) as *const __m128i)),
                7,
            );
            let sx = _mm256_set1_ps(*xs.add(g));
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i0, ws0)), sx, f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i1, ws1)), sx, f1);
            f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i2, ws2)), sx, f2);
            f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i3, ws3)), sx, f3);
        }
        let sc0 = _mm256_loadu_ps(scales.add(j));
        let sc1 = _mm256_loadu_ps(scales.add(j + 8));
        let sc2 = _mm256_loadu_ps(scales.add(j + 16));
        let sc3 = _mm256_loadu_ps(scales.add(j + 24));
        let (b0, b1, b2, b3) = if bp.is_null() {
            (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            )
        } else {
            (
                _mm256_loadu_ps(bp.add(j)),
                _mm256_loadu_ps(bp.add(j + 8)),
                _mm256_loadu_ps(bp.add(j + 16)),
                _mm256_loadu_ps(bp.add(j + 24)),
            )
        };
        let mut v0 = _mm256_fmadd_ps(f0, sc0, b0);
        let mut v1 = _mm256_fmadd_ps(f1, sc1, b1);
        let mut v2 = _mm256_fmadd_ps(f2, sc2, b2);
        let mut v3 = _mm256_fmadd_ps(f3, sc3, b3);
        let yp = y.add(j);
        if accumulate {
            v0 = _mm256_add_ps(_mm256_loadu_ps(yp), v0);
            v1 = _mm256_add_ps(_mm256_loadu_ps(yp.add(8)), v1);
            v2 = _mm256_add_ps(_mm256_loadu_ps(yp.add(16)), v2);
            v3 = _mm256_add_ps(_mm256_loadu_ps(yp.add(24)), v3);
        }
        _mm256_storeu_ps(yp, v0);
        _mm256_storeu_ps(yp.add(8), v1);
        _mm256_storeu_ps(yp.add(16), v2);
        _mm256_storeu_ps(yp.add(24), v3);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_vnni<const R: usize>(
    a: &QuantizedRows,
    strip: *const i8,
    wsum: *const i16,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut facc = [[_mm256_setzero_ps(); 2]; R];
        let xq = a.q.as_ptr().add(i * a.k_pad);
        let xs = a.scales.as_ptr().add(i * a.groups);
        for g in 0..a.groups {
            let mut iacc = [[_mm256_setzero_si256(); 2]; R];
            for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                let wp = strip.add(kk4 * 64);
                let w0 = _mm256_loadu_si256(wp as *const __m256i);
                let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                for (r, acc_row) in iacc.iter_mut().enumerate() {
                    let x4 = (xq.add(r * a.k_pad + kk4 * 4) as *const i32).read_unaligned()
                        ^ (0x8080_8080u32 as i32);
                    let xv = _mm256_set1_epi32(x4);
                    acc_row[0] = _mm256_dpbusd_epi32(acc_row[0], xv, w0);
                    acc_row[1] = _mm256_dpbusd_epi32(acc_row[1], xv, w1);
                }
            }
            let ws0 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum.add(g * 16) as *const __m128i)),
                7,
            );
            let ws1 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum.add(g * 16 + 8) as *const __m128i)),
                7,
            );
            for r in 0..R {
                let sx = _mm256_set1_ps(*xs.add(r * a.groups + g));
                facc[r][0] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(iacc[r][0], ws0)),
                    sx,
                    facc[r][0],
                );
                facc[r][1] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(iacc[r][1], ws1)),
                    sx,
                    facc[r][1],
                );
            }
        }
        if j + 16 <= n {
            let sc0 = _mm256_loadu_ps(scales.add(j));
            let sc1 = _mm256_loadu_ps(scales.add(j + 8));
            let (b0, b1) = if bp.is_null() {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            } else {
                (_mm256_loadu_ps(bp.add(j)), _mm256_loadu_ps(bp.add(j + 8)))
            };
            for (r, facc_row) in facc.iter().enumerate() {
                let mut v0 = _mm256_fmadd_ps(facc_row[0], sc0, b0);
                let mut v1 = _mm256_fmadd_ps(facc_row[1], sc1, b1);
                let yp = y.add((i + r) * n + j);
                if accumulate {
                    v0 = _mm256_add_ps(_mm256_loadu_ps(yp), v0);
                    v1 = _mm256_add_ps(_mm256_loadu_ps(yp.add(8)), v1);
                }
                _mm256_storeu_ps(yp, v0);
                _mm256_storeu_ps(yp.add(8), v1);
            }
        } else {
            let mut tile = [[0f32; 16]; R];
            for r in 0..R {
                _mm256_storeu_ps(tile[r].as_mut_ptr(), facc[r][0]);
                _mm256_storeu_ps(tile[r].as_mut_ptr().add(8), facc[r][1]);
            }
            store_tile(&tile, scales, bp, y, i, j, n, accumulate);
        }
    }
}

/// AVX-VNNI (VEX-encoded `vpdpbusd`, without AVX-512) kernel for Intel 12th+
/// gen (Alder Lake / Raptor Lake / Core Ultra) and other AVX-VNNI CPUs.
/// Fits within 16 YMM registers (or 8 on 32-bit x86), replacing the 3-op AVX2
/// dot-product sequence with a single `vpdpbusd` instruction.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn matmul_q8_avxvnni(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    let (a, w, bp, m, accumulate) = p.parts();
    let std::ops::Range { start: b0, end: b1 } = blocks;
    let qp = w.q().as_ptr();
    let sp = w.scales().as_ptr();
    let wsp = w.w_sum().as_ptr();
    let w_groups = w.k_pad / GROUP;
    #[cfg(target_arch = "x86_64")]
    if m == 1 {
        let mut jb = b0;
        while jb + 2 <= b1 && (jb + 2) * 16 <= w.n {
            let strip0 = unsafe { qp.add(jb * w.k_pad * 16) };
            let strip1 = unsafe { qp.add((jb + 1) * w.k_pad * 16) };
            let ws0 = unsafe { wsp.add(jb * w_groups * 16) };
            let ws1 = unsafe { wsp.add((jb + 1) * w_groups * 16) };
            unsafe {
                micro_q8_avxvnni_1x32(a, strip0, strip1, ws0, ws1, sp, bp, y, jb * 16, accumulate)
            };
            jb += 2;
        }
        while jb < b1 {
            let strip = unsafe { qp.add(jb * w.k_pad * 16) };
            let ws = unsafe { wsp.add(jb * w_groups * 16) };
            unsafe { micro_q8_avxvnni_1x16(a, strip, ws, sp, bp, y, 0, jb * 16, w.n, accumulate) };
            jb += 1;
        }
        return;
    }
    for jb in b0..b1 {
        let strip = unsafe { qp.add(jb * w.k_pad * 16) };
        let ws = unsafe { wsp.add(jb * w_groups * 16) };
        let j = jb * 16;
        let mut i = 0;
        while i < m {
            let rows = (m - i).min(AVX2_ROWS);
            unsafe {
                match rows {
                    #[cfg(target_arch = "x86_64")]
                    1 => micro_q8_avxvnni_1x16(a, strip, ws, sp, bp, y, i, j, w.n, accumulate),
                    #[cfg(target_arch = "x86_64")]
                    2 => micro_q8_avxvnni_2x16(a, strip, ws, sp, bp, y, i, j, w.n, accumulate),
                    #[cfg(target_arch = "x86")]
                    1 => micro_q8_avxvnni::<1>(a, strip, ws, sp, bp, y, i, j, w.n, accumulate),
                    #[cfg(target_arch = "x86")]
                    2 => micro_q8_avxvnni::<2>(a, strip, ws, sp, bp, y, i, j, w.n, accumulate),
                    #[cfg(target_arch = "x86_64")]
                    3 => micro_q8_avxvnni::<3>(a, strip, ws, sp, bp, y, i, j, w.n, accumulate),
                    #[cfg(target_arch = "x86_64")]
                    _ => micro_q8_avxvnni::<4>(a, strip, ws, sp, bp, y, i, j, w.n, accumulate),
                    #[cfg(target_arch = "x86")]
                    _ => unreachable!(),
                }
            }
            i += rows;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avxvnni_1x32(
    a: &QuantizedRows,
    strip0: *const i8,
    strip1: *const i8,
    wsum0: *const i16,
    wsum1: *const i16,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    j: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut f0 = _mm256_setzero_ps();
        let mut f1 = _mm256_setzero_ps();
        let mut f2 = _mm256_setzero_ps();
        let mut f3 = _mm256_setzero_ps();
        let xq = a.q.as_ptr();
        let xs = a.scales.as_ptr();
        for g in 0..a.groups {
            let mut i0 = _mm256_setzero_si256();
            let mut i1 = _mm256_setzero_si256();
            let mut i2 = _mm256_setzero_si256();
            let mut i3 = _mm256_setzero_si256();
            for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                let x4 = (xq.add(kk4 * 4) as *const i32).read_unaligned() ^ (0x8080_8080u32 as i32);
                let xv = _mm256_set1_epi32(x4);
                let wp0 = strip0.add(kk4 * 64);
                let wp1 = strip1.add(kk4 * 64);
                let w0 = _mm256_loadu_si256(wp0 as *const __m256i);
                let w1 = _mm256_loadu_si256(wp0.add(32) as *const __m256i);
                let w2 = _mm256_loadu_si256(wp1 as *const __m256i);
                let w3 = _mm256_loadu_si256(wp1.add(32) as *const __m256i);
                i0 = _mm256_dpbusd_avx_epi32(i0, xv, w0);
                i1 = _mm256_dpbusd_avx_epi32(i1, xv, w1);
                i2 = _mm256_dpbusd_avx_epi32(i2, xv, w2);
                i3 = _mm256_dpbusd_avx_epi32(i3, xv, w3);
            }
            let ws0 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum0.add(g * 16) as *const __m128i)),
                7,
            );
            let ws1 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum0.add(g * 16 + 8) as *const __m128i)),
                7,
            );
            let ws2 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum1.add(g * 16) as *const __m128i)),
                7,
            );
            let ws3 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum1.add(g * 16 + 8) as *const __m128i)),
                7,
            );
            let sx = _mm256_set1_ps(*xs.add(g));
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i0, ws0)), sx, f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i1, ws1)), sx, f1);
            f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i2, ws2)), sx, f2);
            f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i3, ws3)), sx, f3);
        }
        let sc0 = _mm256_loadu_ps(scales.add(j));
        let sc1 = _mm256_loadu_ps(scales.add(j + 8));
        let sc2 = _mm256_loadu_ps(scales.add(j + 16));
        let sc3 = _mm256_loadu_ps(scales.add(j + 24));
        let (b0, b1, b2, b3) = if bp.is_null() {
            (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            )
        } else {
            (
                _mm256_loadu_ps(bp.add(j)),
                _mm256_loadu_ps(bp.add(j + 8)),
                _mm256_loadu_ps(bp.add(j + 16)),
                _mm256_loadu_ps(bp.add(j + 24)),
            )
        };
        let mut v0 = _mm256_fmadd_ps(f0, sc0, b0);
        let mut v1 = _mm256_fmadd_ps(f1, sc1, b1);
        let mut v2 = _mm256_fmadd_ps(f2, sc2, b2);
        let mut v3 = _mm256_fmadd_ps(f3, sc3, b3);
        let yp = y.add(j);
        if accumulate {
            v0 = _mm256_add_ps(_mm256_loadu_ps(yp), v0);
            v1 = _mm256_add_ps(_mm256_loadu_ps(yp.add(8)), v1);
            v2 = _mm256_add_ps(_mm256_loadu_ps(yp.add(16)), v2);
            v3 = _mm256_add_ps(_mm256_loadu_ps(yp.add(24)), v3);
        }
        _mm256_storeu_ps(yp, v0);
        _mm256_storeu_ps(yp.add(8), v1);
        _mm256_storeu_ps(yp.add(16), v2);
        _mm256_storeu_ps(yp.add(24), v3);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avxvnni_1x16(
    a: &QuantizedRows,
    strip: *const i8,
    wsum: *const i16,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut f0 = _mm256_setzero_ps();
        let mut f1 = _mm256_setzero_ps();
        let xq = a.q.as_ptr().add(i * a.k_pad);
        let xs = a.scales.as_ptr().add(i * a.groups);
        for g in 0..a.groups {
            let mut i0 = _mm256_setzero_si256();
            let mut i1 = _mm256_setzero_si256();
            for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                let wp = strip.add(kk4 * 64);
                let w0 = _mm256_loadu_si256(wp as *const __m256i);
                let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                let x4 = (xq.add(kk4 * 4) as *const i32).read_unaligned() ^ (0x8080_8080u32 as i32);
                let xv = _mm256_set1_epi32(x4);
                i0 = _mm256_dpbusd_avx_epi32(i0, xv, w0);
                i1 = _mm256_dpbusd_avx_epi32(i1, xv, w1);
            }
            let ws0 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum.add(g * 16) as *const __m128i)),
                7,
            );
            let ws1 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum.add(g * 16 + 8) as *const __m128i)),
                7,
            );
            let sx = _mm256_set1_ps(*xs.add(g));
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i0, ws0)), sx, f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i1, ws1)), sx, f1);
        }
        if j + 16 <= n {
            let sc0 = _mm256_loadu_ps(scales.add(j));
            let sc1 = _mm256_loadu_ps(scales.add(j + 8));
            let (b0, b1) = if bp.is_null() {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            } else {
                (_mm256_loadu_ps(bp.add(j)), _mm256_loadu_ps(bp.add(j + 8)))
            };
            let mut v0 = _mm256_fmadd_ps(f0, sc0, b0);
            let mut v1 = _mm256_fmadd_ps(f1, sc1, b1);
            let yp = y.add(i * n + j);
            if accumulate {
                v0 = _mm256_add_ps(_mm256_loadu_ps(yp), v0);
                v1 = _mm256_add_ps(_mm256_loadu_ps(yp.add(8)), v1);
            }
            _mm256_storeu_ps(yp, v0);
            _mm256_storeu_ps(yp.add(8), v1);
        } else {
            let mut tile = [[0f32; 16]; 1];
            _mm256_storeu_ps(tile[0].as_mut_ptr(), f0);
            _mm256_storeu_ps(tile[0].as_mut_ptr().add(8), f1);
            store_tile(&tile, scales, bp, y, i, j, n, accumulate);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avxvnni_2x16(
    a: &QuantizedRows,
    strip: *const i8,
    wsum: *const i16,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut f00 = _mm256_setzero_ps();
        let mut f01 = _mm256_setzero_ps();
        let mut f10 = _mm256_setzero_ps();
        let mut f11 = _mm256_setzero_ps();
        let xq0 = a.q.as_ptr().add(i * a.k_pad);
        let xq1 = xq0.add(a.k_pad);
        let xs0 = a.scales.as_ptr().add(i * a.groups);
        let xs1 = xs0.add(a.groups);
        for g in 0..a.groups {
            let mut i00 = _mm256_setzero_si256();
            let mut i01 = _mm256_setzero_si256();
            let mut i10 = _mm256_setzero_si256();
            let mut i11 = _mm256_setzero_si256();
            for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                let wp = strip.add(kk4 * 64);
                let w0 = _mm256_loadu_si256(wp as *const __m256i);
                let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                let xv0 = _mm256_set1_epi32(
                    (xq0.add(kk4 * 4) as *const i32).read_unaligned() ^ (0x8080_8080u32 as i32),
                );
                i00 = _mm256_dpbusd_avx_epi32(i00, xv0, w0);
                i01 = _mm256_dpbusd_avx_epi32(i01, xv0, w1);

                let xv1 = _mm256_set1_epi32(
                    (xq1.add(kk4 * 4) as *const i32).read_unaligned() ^ (0x8080_8080u32 as i32),
                );
                i10 = _mm256_dpbusd_avx_epi32(i10, xv1, w0);
                i11 = _mm256_dpbusd_avx_epi32(i11, xv1, w1);
            }
            let ws0 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum.add(g * 16) as *const __m128i)),
                7,
            );
            let ws1 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum.add(g * 16 + 8) as *const __m128i)),
                7,
            );
            let sx0 = _mm256_set1_ps(*xs0.add(g));
            f00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i00, ws0)), sx0, f00);
            f01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i01, ws1)), sx0, f01);
            let sx1 = _mm256_set1_ps(*xs1.add(g));
            f10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i10, ws0)), sx1, f10);
            f11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(i11, ws1)), sx1, f11);
        }
        if j + 16 <= n {
            let sc0 = _mm256_loadu_ps(scales.add(j));
            let sc1 = _mm256_loadu_ps(scales.add(j + 8));
            let (b0, b1) = if bp.is_null() {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            } else {
                (_mm256_loadu_ps(bp.add(j)), _mm256_loadu_ps(bp.add(j + 8)))
            };
            let mut v00 = _mm256_fmadd_ps(f00, sc0, b0);
            let mut v01 = _mm256_fmadd_ps(f01, sc1, b1);
            let mut v10 = _mm256_fmadd_ps(f10, sc0, b0);
            let mut v11 = _mm256_fmadd_ps(f11, sc1, b1);
            let yp0 = y.add(i * n + j);
            let yp1 = yp0.add(n);
            if accumulate {
                v00 = _mm256_add_ps(_mm256_loadu_ps(yp0), v00);
                v01 = _mm256_add_ps(_mm256_loadu_ps(yp0.add(8)), v01);
                v10 = _mm256_add_ps(_mm256_loadu_ps(yp1), v10);
                v11 = _mm256_add_ps(_mm256_loadu_ps(yp1.add(8)), v11);
            }
            _mm256_storeu_ps(yp0, v00);
            _mm256_storeu_ps(yp0.add(8), v01);
            _mm256_storeu_ps(yp1, v10);
            _mm256_storeu_ps(yp1.add(8), v11);
        } else {
            let mut tile = [[0f32; 16]; 2];
            _mm256_storeu_ps(tile[0].as_mut_ptr(), f00);
            _mm256_storeu_ps(tile[0].as_mut_ptr().add(8), f01);
            _mm256_storeu_ps(tile[1].as_mut_ptr(), f10);
            _mm256_storeu_ps(tile[1].as_mut_ptr().add(8), f11);
            store_tile(&tile, scales, bp, y, i, j, n, accumulate);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avxvnni<const R: usize>(
    a: &QuantizedRows,
    strip: *const i8,
    wsum: *const i16,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[repr(align(32))]
    struct AlignedTile<const N: usize>([[f32; 16]; N]);
    unsafe {
        let mut tile = AlignedTile([[0f32; 16]; R]);
        let xq = a.q.as_ptr().add(i * a.k_pad);
        let xs = a.scales.as_ptr().add(i * a.groups);
        for g in 0..a.groups {
            let ws0 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum.add(g * 16) as *const __m128i)),
                7,
            );
            let ws1 = _mm256_slli_epi32(
                _mm256_cvtepi16_epi32(_mm_loadu_si128(wsum.add(g * 16 + 8) as *const __m128i)),
                7,
            );
            // Seed the integer sums once with the correction for the
            // unsigned input. This saves two subtracts per row and group.
            let zero = _mm256_setzero_si256();
            let mut iacc = [[_mm256_sub_epi32(zero, ws0), _mm256_sub_epi32(zero, ws1)]; R];
            for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                let wp = strip.add(kk4 * 64);
                let w0 = _mm256_loadu_si256(wp as *const __m256i);
                let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                for (r, acc_row) in iacc.iter_mut().enumerate() {
                    let x4 = (xq.add(r * a.k_pad + kk4 * 4) as *const i32).read_unaligned()
                        ^ (0x8080_8080u32 as i32);
                    let xv = _mm256_set1_epi32(x4);
                    acc_row[0] = _mm256_dpbusd_avx_epi32(acc_row[0], xv, w0);
                    acc_row[1] = _mm256_dpbusd_avx_epi32(acc_row[1], xv, w1);
                }
            }
            for r in 0..R {
                let sx = _mm256_set1_ps(*xs.add(r * a.groups + g));
                let tp = tile.0[r].as_mut_ptr();
                let f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[r][0]), sx, _mm256_load_ps(tp));
                let f1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(iacc[r][1]),
                    sx,
                    _mm256_load_ps(tp.add(8)),
                );
                _mm256_store_ps(tp, f0);
                _mm256_store_ps(tp.add(8), f1);
            }
        }
        if j + 16 <= n {
            let sc0 = _mm256_loadu_ps(scales.add(j));
            let sc1 = _mm256_loadu_ps(scales.add(j + 8));
            let (b0, b1) = if bp.is_null() {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            } else {
                (_mm256_loadu_ps(bp.add(j)), _mm256_loadu_ps(bp.add(j + 8)))
            };
            for (r, tile_row) in tile.0.iter().enumerate() {
                let tp = tile_row.as_ptr();
                let mut v0 = _mm256_fmadd_ps(_mm256_load_ps(tp), sc0, b0);
                let mut v1 = _mm256_fmadd_ps(_mm256_load_ps(tp.add(8)), sc1, b1);
                let yp = y.add((i + r) * n + j);
                if accumulate {
                    v0 = _mm256_add_ps(_mm256_loadu_ps(yp), v0);
                    v1 = _mm256_add_ps(_mm256_loadu_ps(yp.add(8)), v1);
                }
                _mm256_storeu_ps(yp, v0);
                _mm256_storeu_ps(yp.add(8), v1);
            }
        } else {
            store_tile(&tile.0, scales, bp, y, i, j, n, accumulate);
        }
    }
}

/// Rows per tile of the AVX2 kernel: 32-bit x86 has only 8 vector registers.
#[cfg(target_arch = "x86_64")]
const AVX2_ROWS: usize = 4;
#[cfg(target_arch = "x86")]
const AVX2_ROWS: usize = 2;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_q8_avx2(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    let (a, w, bp, m, accumulate) = p.parts();
    let std::ops::Range { start: b0, end: b1 } = blocks;
    #[cfg(target_arch = "x86_64")]
    // The 1x32 kernel applies activation signs to weights. A shifted
    // single-row tail uses the batch kernel's 1x16 offset correction.
    if m == 1 && !a.shifted {
        let qp = w.q().as_ptr();
        let sp = w.scales().as_ptr();
        let mut jb = b0;
        while jb + 2 <= b1 && (jb + 2) * 16 <= w.n {
            let strip0 = unsafe { qp.add(jb * w.k_pad * 16) };
            let strip1 = unsafe { qp.add((jb + 1) * w.k_pad * 16) };
            unsafe { micro_q8_avx2_1x32(a, strip0, strip1, sp, bp, y, jb * 16, accumulate) };
            jb += 2;
        }
        while jb < b1 {
            let strip = unsafe { qp.add(jb * w.k_pad * 16) };
            unsafe {
                micro_q8_avx2_1x16(
                    a,
                    strip,
                    sp,
                    bp,
                    y,
                    0,
                    jb * 16,
                    w.n,
                    accumulate,
                    0,
                    a.groups,
                )
            };
            jb += 1;
        }
        return;
    }
    if a.shifted {
        unsafe { avx2_batch::<true>(a, w, bp, y, m, b0, b1, accumulate) };
    } else {
        unsafe { avx2_batch::<false>(a, w, bp, y, m, b0, b1, accumulate) };
    }
}

#[cfg(target_arch = "x86_64")]
type PairMask = [u32; 4];

/// Each shifted activation is in 1..=127. In each i16 lane, bound the
/// positive and negative weights of two consecutive chunks separately.
/// 258 * 127 = 32766. If any lane exceeds this sufficient bound, widen
/// each pair to i32 before addition as usual.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pairable_group(group: &[i8; GROUP * 16]) -> bool {
    use std::arch::x86_64::*;
    const { assert!(GROUP == 32) };
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi8(1);
    let limit = _mm256_set1_epi16(i16::MAX / 127);
    let mut high = zero;
    for pair in group.as_chunks::<128>().0 {
        for i in [0, 32] {
            // SAFETY: both loads are within the same 128-byte pair.
            let a = unsafe { _mm256_loadu_si256(pair.as_ptr().add(i).cast()) };
            let b = unsafe { _mm256_loadu_si256(pair.as_ptr().add(i + 64).cast()) };
            let pos = _mm256_add_epi16(
                _mm256_maddubs_epi16(one, _mm256_max_epi8(a, zero)),
                _mm256_maddubs_epi16(one, _mm256_max_epi8(b, zero)),
            );
            let neg = _mm256_add_epi16(
                _mm256_maddubs_epi16(one, _mm256_min_epi8(a, zero)),
                _mm256_maddubs_epi16(one, _mm256_min_epi8(b, zero)),
            );
            high = _mm256_max_epi16(high, _mm256_max_epi16(pos, _mm256_sub_epi16(zero, neg)));
        }
    }
    _mm256_movemask_epi8(_mm256_cmpgt_epi16(high, limit)) == 0
}

#[cfg(target_arch = "x86_64")]
impl Q8Matrix {
    // Cache only the words this shape needs (one per 32 groups). A
    // 768-wide matrix uses a single word per strip, a 3072-wide one three.
    #[inline]
    fn pair_mask(&self, jb: usize, check: impl Fn(&[i8; GROUP * 16]) -> bool) -> PairMask {
        let len = self.k_pad * 16;
        let groups = self.k_pad / GROUP;
        let words = groups.div_ceil(32);
        let mut mask = [0; 4];
        if words > mask.len() {
            return mask;
        }
        let flags = self.pairable.get_or_init(|| {
            (0..self.n_blocks * words)
                .map(|_| OnceLock::new())
                .collect()
        });
        let strip = &self.q()[jb * len..][..len];
        for (word, chunk) in strip.as_chunks::<{ GROUP * 16 }>().0.chunks(32).enumerate() {
            mask[word] = *flags[jb * words + word].get_or_init(|| {
                let mut bits = 0;
                for (g, group) in chunk.iter().enumerate() {
                    if check(group) {
                        bits |= 1 << g;
                    }
                }
                bits
            });
        }
        mask
    }
}

/// A down-projection strip spans 48 KiB at k=3072. Reuse each 12 KiB
/// panel across up to 24 rows, without changing the floating-point sum
/// order. Bias and output scales apply only after the last panel.
/// Returns the first row still needing the small-batch kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn avx2_down_panels(
    pair: &PairMask,
    a: &QuantizedRows,
    strip: *const i8,
    ws: *const i16,
    sp: *const f32,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    j: usize,
    n: usize,
    accumulate: bool,
) -> usize {
    const PANEL: usize = 24;
    let mut carry = [[0.0f32; 3 * 16]; 8];
    let mut i = 0;
    while i + 12 <= m {
        let tiles = ((m - i) / 3).min(carry.len());
        for g in (0..a.groups).step_by(PANEL) {
            for (tile, sums) in carry[..tiles].iter_mut().enumerate() {
                // Each tile holds three full rows of sixteen unscaled sums.
                unsafe {
                    micro_q8_avx2_3x16_shifted_reg::<true>(
                        pair,
                        a,
                        strip,
                        ws,
                        sp,
                        bp,
                        y,
                        i + tile * 3,
                        j,
                        n,
                        accumulate,
                        g,
                        (g + PANEL).min(a.groups),
                        sums.as_mut_ptr(),
                    );
                }
            }
        }
        i += tiles * 3;
    }
    i
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn avx2_batch<const SHIFTED: bool>(
    a: &QuantizedRows,
    w: &Q8Matrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    b0: usize,
    b1: usize,
    accumulate: bool,
) {
    let qp = w.q().as_ptr();
    let sp = w.scales().as_ptr();
    let wsp = w.w_sum().as_ptr();
    if a.groups > 128 && m > AVX2_ROWS {
        const G_BLOCK: usize = 32;
        for jb in b0..b1 {
            let strip = unsafe { qp.add(jb * w.k_pad * 16) };
            let j = jb * 16;
            let ws = unsafe { wsp.add(j * a.groups) };
            let mut g0 = 0;
            while g0 < a.groups {
                let g1 = (g0 + G_BLOCK).min(a.groups);
                let first = g0 == 0;
                let block_bp = if first { bp } else { std::ptr::null() };
                let block_acc = if first { accumulate } else { true };
                let mut i = 0;
                while i < m {
                    let rows = (m - i).min(AVX2_ROWS);
                    unsafe {
                        match rows {
                            #[cfg(target_arch = "x86_64")]
                            1 if !SHIFTED => micro_q8_avx2_1x16(
                                a, strip, sp, block_bp, y, i, j, w.n, block_acc, g0, g1,
                            ),
                            #[cfg(target_arch = "x86_64")]
                            2 if !SHIFTED => micro_q8_avx2_2x16(
                                a, strip, sp, block_bp, y, i, j, w.n, block_acc, g0, g1,
                            ),
                            1 => micro_q8_avx2::<1, SHIFTED>(
                                a, strip, ws, sp, block_bp, y, i, j, w.n, block_acc, g0, g1,
                            ),
                            2 => micro_q8_avx2::<2, SHIFTED>(
                                a, strip, ws, sp, block_bp, y, i, j, w.n, block_acc, g0, g1,
                            ),
                            #[cfg(target_arch = "x86_64")]
                            3 => micro_q8_avx2::<3, SHIFTED>(
                                a, strip, ws, sp, block_bp, y, i, j, w.n, block_acc, g0, g1,
                            ),
                            #[cfg(target_arch = "x86_64")]
                            _ => micro_q8_avx2::<4, SHIFTED>(
                                a, strip, ws, sp, block_bp, y, i, j, w.n, block_acc, g0, g1,
                            ),
                            #[cfg(target_arch = "x86")]
                            _ => unreachable!(),
                        }
                    }
                    i += rows;
                }
                g0 = g1;
            }
        }
        return;
    }
    for jb in b0..b1 {
        let strip = unsafe { qp.add(jb * w.k_pad * 16) };
        let j = jb * 16;
        let ws = unsafe { wsp.add(j * a.groups) };
        let mut i = 0;
        #[cfg(target_arch = "x86_64")]
        if SHIFTED && a.qmax <= 63 {
            let pair = if m >= 2 && a.groups <= 128 {
                &w.pair_mask(jb, |group| unsafe { pairable_group(group) })
            } else {
                &[0; 4]
            };
            if a.groups >= 64 && m >= 12 {
                i = unsafe {
                    avx2_down_panels(pair, a, strip, ws, sp, bp, y, m, j, w.n, accumulate)
                };
            }
            while i < m {
                let rem = m - i;
                unsafe {
                    // Two paired tiles also cover a four-row tail. Use the
                    // original four-row tile when no group can pair.
                    if rem == 4 && *pair == [0; 4] {
                        micro_q8_avx2::<4, true>(
                            a, strip, ws, sp, bp, y, i, j, w.n, accumulate, 0, a.groups,
                        );
                        i += 4;
                    } else if rem >= 3 && rem != 4 {
                        micro_q8_avx2_3x16_shifted_reg::<false>(
                            pair,
                            a,
                            strip,
                            ws,
                            sp,
                            bp,
                            y,
                            i,
                            j,
                            w.n,
                            accumulate,
                            0,
                            a.groups,
                            std::ptr::null_mut(),
                        );
                        i += 3;
                    } else if rem >= 2 {
                        micro_q8_avx2_2x16_shifted_reg(
                            pair, a, strip, ws, sp, bp, y, i, j, w.n, accumulate, 0, a.groups,
                        );
                        i += 2;
                    } else {
                        micro_q8_avx2_1x16_shifted_reg(
                            a, strip, ws, sp, bp, y, i, j, w.n, accumulate, 0, a.groups,
                        );
                        i += 1;
                    }
                }
            }
            continue;
        }
        while i < m {
            let rows = (m - i).min(AVX2_ROWS);
            unsafe {
                match rows {
                    #[cfg(target_arch = "x86_64")]
                    1 if !SHIFTED => {
                        micro_q8_avx2_1x16(a, strip, sp, bp, y, i, j, w.n, accumulate, 0, a.groups)
                    }
                    #[cfg(target_arch = "x86_64")]
                    2 if !SHIFTED => {
                        micro_q8_avx2_2x16(a, strip, sp, bp, y, i, j, w.n, accumulate, 0, a.groups)
                    }
                    1 => micro_q8_avx2::<1, SHIFTED>(
                        a, strip, ws, sp, bp, y, i, j, w.n, accumulate, 0, a.groups,
                    ),
                    2 => micro_q8_avx2::<2, SHIFTED>(
                        a, strip, ws, sp, bp, y, i, j, w.n, accumulate, 0, a.groups,
                    ),
                    #[cfg(target_arch = "x86_64")]
                    3 => micro_q8_avx2::<3, SHIFTED>(
                        a, strip, ws, sp, bp, y, i, j, w.n, accumulate, 0, a.groups,
                    ),
                    #[cfg(target_arch = "x86_64")]
                    _ => micro_q8_avx2::<4, SHIFTED>(
                        a, strip, ws, sp, bp, y, i, j, w.n, accumulate, 0, a.groups,
                    ),
                    #[cfg(target_arch = "x86")]
                    _ => unreachable!(),
                }
            }
            i += rows;
        }
    }
}

/// 1 row x 32 columns (two adjacent 16-column strips) with all float
/// accumulators held in YMM registers. Halves activation broadcast overhead
/// and doubles ILP for single-token generation (`m == 1`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avx2_1x32(
    a: &QuantizedRows,
    strip0: *const i8,
    strip1: *const i8,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    j: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut f0 = _mm256_setzero_ps();
        let mut f1 = _mm256_setzero_ps();
        let mut f2 = _mm256_setzero_ps();
        let mut f3 = _mm256_setzero_ps();
        let xq = a.q.as_ptr();
        let xs = a.scales.as_ptr();
        for g in 0..a.groups {
            let mut i0 = _mm256_setzero_si256();
            let mut i1 = _mm256_setzero_si256();
            let mut i2 = _mm256_setzero_si256();
            let mut i3 = _mm256_setzero_si256();
            if a.qmax <= 63 {
                const { assert!(GROUP == 32) };
                // Each strip supplies 512 bytes per padded 32-byte group.
                // Process two four-byte chunks together. Each word contains
                // four products at most 63 * 127 in magnitude. Widen before
                // accumulating more chunks, keeping all four sums in registers.
                std::arch::asm!(
                    ".irp off, 0, 8, 16, 24",
                    r"vpbroadcastd ymm4, dword ptr [{x} + \off]",
                    r"vpbroadcastd ymm5, dword ptr [{x} + \off + 4]",
                    "vpabsb ymm6, ymm4",
                    "vpabsb ymm7, ymm5",
                    r"vmovdqu ymm8, [{w0} + 16 * \off + 0]",
                    r"vmovdqu ymm9, [{w0} + 16 * \off + 64]",
                    "vpsignb ymm8, ymm8, ymm4",
                    "vpsignb ymm9, ymm9, ymm5",
                    "vpmaddubsw ymm8, ymm6, ymm8",
                    "vpmaddubsw ymm9, ymm7, ymm9",
                    "vpaddw ymm8, ymm8, ymm9",
                    "vpmaddwd ymm8, ymm8, {ones}",
                    "vpaddd ymm0, ymm0, ymm8",
                    r"vmovdqu ymm8, [{w0} + 16 * \off + 32]",
                    r"vmovdqu ymm9, [{w0} + 16 * \off + 96]",
                    "vpsignb ymm8, ymm8, ymm4",
                    "vpsignb ymm9, ymm9, ymm5",
                    "vpmaddubsw ymm8, ymm6, ymm8",
                    "vpmaddubsw ymm9, ymm7, ymm9",
                    "vpaddw ymm8, ymm8, ymm9",
                    "vpmaddwd ymm8, ymm8, {ones}",
                    "vpaddd ymm1, ymm1, ymm8",
                    r"vmovdqu ymm8, [{w1} + 16 * \off + 0]",
                    r"vmovdqu ymm9, [{w1} + 16 * \off + 64]",
                    "vpsignb ymm8, ymm8, ymm4",
                    "vpsignb ymm9, ymm9, ymm5",
                    "vpmaddubsw ymm8, ymm6, ymm8",
                    "vpmaddubsw ymm9, ymm7, ymm9",
                    "vpaddw ymm8, ymm8, ymm9",
                    "vpmaddwd ymm8, ymm8, {ones}",
                    "vpaddd ymm2, ymm2, ymm8",
                    r"vmovdqu ymm8, [{w1} + 16 * \off + 32]",
                    r"vmovdqu ymm9, [{w1} + 16 * \off + 96]",
                    "vpsignb ymm8, ymm8, ymm4",
                    "vpsignb ymm9, ymm9, ymm5",
                    "vpmaddubsw ymm8, ymm6, ymm8",
                    "vpmaddubsw ymm9, ymm7, ymm9",
                    "vpaddw ymm8, ymm8, ymm9",
                    "vpmaddwd ymm8, ymm8, {ones}",
                    "vpaddd ymm3, ymm3, ymm8",
                    ".endr",
                    x = in(reg) xq.add(g * GROUP),
                    w0 = in(reg) strip0.add(g * GROUP * 16),
                    w1 = in(reg) strip1.add(g * GROUP * 16),
                    ones = in(ymm_reg) ones,
                    inout("ymm0") i0, inout("ymm1") i1,
                    inout("ymm2") i2, inout("ymm3") i3,
                    out("ymm4") _, out("ymm5") _, out("ymm6") _,
                    out("ymm7") _, out("ymm8") _, out("ymm9") _,
                    options(pure, readonly, nostack, preserves_flags),
                );
            } else {
                for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                    let x4 = (xq.add(kk4 * 4) as *const i32).read_unaligned();
                    let xv = _mm256_set1_epi32(x4);
                    let xa = _mm256_abs_epi8(xv);
                    let wp0 = strip0.add(kk4 * 64);
                    let wp1 = strip1.add(kk4 * 64);
                    let w0 = _mm256_loadu_si256(wp0 as *const __m256i);
                    let w1 = _mm256_loadu_si256(wp0.add(32) as *const __m256i);
                    let w2 = _mm256_loadu_si256(wp1 as *const __m256i);
                    let w3 = _mm256_loadu_si256(wp1.add(32) as *const __m256i);
                    let p0 = _mm256_maddubs_epi16(xa, _mm256_sign_epi8(w0, xv));
                    let p1 = _mm256_maddubs_epi16(xa, _mm256_sign_epi8(w1, xv));
                    let p2 = _mm256_maddubs_epi16(xa, _mm256_sign_epi8(w2, xv));
                    let p3 = _mm256_maddubs_epi16(xa, _mm256_sign_epi8(w3, xv));
                    i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(p0, ones));
                    i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(p1, ones));
                    i2 = _mm256_add_epi32(i2, _mm256_madd_epi16(p2, ones));
                    i3 = _mm256_add_epi32(i3, _mm256_madd_epi16(p3, ones));
                }
            }
            let sx = _mm256_set1_ps(*xs.add(g));
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), sx, f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), sx, f1);
            f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i2), sx, f2);
            f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i3), sx, f3);
        }
        let sc0 = _mm256_loadu_ps(scales.add(j));
        let sc1 = _mm256_loadu_ps(scales.add(j + 8));
        let sc2 = _mm256_loadu_ps(scales.add(j + 16));
        let sc3 = _mm256_loadu_ps(scales.add(j + 24));
        let (b0, b1, b2, b3) = if bp.is_null() {
            (
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            )
        } else {
            (
                _mm256_loadu_ps(bp.add(j)),
                _mm256_loadu_ps(bp.add(j + 8)),
                _mm256_loadu_ps(bp.add(j + 16)),
                _mm256_loadu_ps(bp.add(j + 24)),
            )
        };
        let mut v0 = _mm256_fmadd_ps(f0, sc0, b0);
        let mut v1 = _mm256_fmadd_ps(f1, sc1, b1);
        let mut v2 = _mm256_fmadd_ps(f2, sc2, b2);
        let mut v3 = _mm256_fmadd_ps(f3, sc3, b3);
        let yp = y.add(j);
        if accumulate {
            v0 = _mm256_add_ps(_mm256_loadu_ps(yp), v0);
            v1 = _mm256_add_ps(_mm256_loadu_ps(yp.add(8)), v1);
            v2 = _mm256_add_ps(_mm256_loadu_ps(yp.add(16)), v2);
            v3 = _mm256_add_ps(_mm256_loadu_ps(yp.add(24)), v3);
        }
        _mm256_storeu_ps(yp, v0);
        _mm256_storeu_ps(yp.add(8), v1);
        _mm256_storeu_ps(yp.add(16), v2);
        _mm256_storeu_ps(yp.add(24), v3);
    }
}

/// 1 row x 16 columns with float accumulators kept in YMM registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avx2_1x16(
    a: &QuantizedRows,
    strip: *const i8,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
    g_start: usize,
    g_end: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut f0 = _mm256_setzero_ps();
        let mut f1 = _mm256_setzero_ps();
        let xq = a.q.as_ptr().add(i * a.k_pad);
        let xs = a.scales.as_ptr().add(i * a.groups);
        for g in g_start..g_end {
            let mut i0 = _mm256_setzero_si256();
            let mut i1 = _mm256_setzero_si256();
            if a.qmax <= 63 {
                for kk4 in (g * GROUP / 4..(g + 1) * GROUP / 4).step_by(2) {
                    let wpa = strip.add(kk4 * 64);
                    let wpb = wpa.add(64);
                    let xv_a = _mm256_set1_epi32((xq.add(kk4 * 4) as *const i32).read_unaligned());
                    let xa_a = _mm256_abs_epi8(xv_a);
                    let p0a = _mm256_maddubs_epi16(
                        xa_a,
                        _mm256_sign_epi8(_mm256_loadu_si256(wpa as *const __m256i), xv_a),
                    );
                    let p1a = _mm256_maddubs_epi16(
                        xa_a,
                        _mm256_sign_epi8(_mm256_loadu_si256(wpa.add(32) as *const __m256i), xv_a),
                    );
                    let xv_b =
                        _mm256_set1_epi32((xq.add((kk4 + 1) * 4) as *const i32).read_unaligned());
                    let xa_b = _mm256_abs_epi8(xv_b);
                    let p0 = _mm256_add_epi16(
                        p0a,
                        _mm256_maddubs_epi16(
                            xa_b,
                            _mm256_sign_epi8(_mm256_loadu_si256(wpb as *const __m256i), xv_b),
                        ),
                    );
                    let p1 = _mm256_add_epi16(
                        p1a,
                        _mm256_maddubs_epi16(
                            xa_b,
                            _mm256_sign_epi8(
                                _mm256_loadu_si256(wpb.add(32) as *const __m256i),
                                xv_b,
                            ),
                        ),
                    );
                    i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(p0, ones));
                    i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(p1, ones));
                }
            } else {
                for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                    let wp = strip.add(kk4 * 64);
                    let w0 = _mm256_loadu_si256(wp as *const __m256i);
                    let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                    let x4 = (xq.add(kk4 * 4) as *const i32).read_unaligned();
                    let xv = _mm256_set1_epi32(x4);
                    let xa = _mm256_abs_epi8(xv);
                    let p0 = _mm256_maddubs_epi16(xa, _mm256_sign_epi8(w0, xv));
                    let p1 = _mm256_maddubs_epi16(xa, _mm256_sign_epi8(w1, xv));
                    i0 = _mm256_add_epi32(i0, _mm256_madd_epi16(p0, ones));
                    i1 = _mm256_add_epi32(i1, _mm256_madd_epi16(p1, ones));
                }
            }
            let sx = _mm256_set1_ps(*xs.add(g));
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), sx, f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), sx, f1);
        }
        if j + 16 <= n {
            let sc0 = _mm256_loadu_ps(scales.add(j));
            let sc1 = _mm256_loadu_ps(scales.add(j + 8));
            let (b0, b1) = if bp.is_null() {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            } else {
                (_mm256_loadu_ps(bp.add(j)), _mm256_loadu_ps(bp.add(j + 8)))
            };
            let mut v0 = _mm256_fmadd_ps(f0, sc0, b0);
            let mut v1 = _mm256_fmadd_ps(f1, sc1, b1);
            let yp = y.add(i * n + j);
            if accumulate {
                v0 = _mm256_add_ps(_mm256_loadu_ps(yp), v0);
                v1 = _mm256_add_ps(_mm256_loadu_ps(yp.add(8)), v1);
            }
            _mm256_storeu_ps(yp, v0);
            _mm256_storeu_ps(yp.add(8), v1);
        } else {
            let mut tile = [[0f32; 16]; 1];
            _mm256_storeu_ps(tile[0].as_mut_ptr(), f0);
            _mm256_storeu_ps(tile[0].as_mut_ptr().add(8), f1);
            store_tile(&tile, scales, bp, y, i, j, n, accumulate);
        }
    }
}

/// 2 rows x 16 columns with all float accumulators kept in YMM registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avx2_2x16(
    a: &QuantizedRows,
    strip: *const i8,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
    g_start: usize,
    g_end: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut f00 = _mm256_setzero_ps();
        let mut f01 = _mm256_setzero_ps();
        let mut f10 = _mm256_setzero_ps();
        let mut f11 = _mm256_setzero_ps();
        let xq0 = a.q.as_ptr().add(i * a.k_pad);
        let xq1 = xq0.add(a.k_pad);
        let xs0 = a.scales.as_ptr().add(i * a.groups);
        let xs1 = xs0.add(a.groups);
        for g in g_start..g_end {
            let mut i00 = _mm256_setzero_si256();
            let mut i01 = _mm256_setzero_si256();
            let mut i10 = _mm256_setzero_si256();
            let mut i11 = _mm256_setzero_si256();
            if a.qmax <= 63 {
                for kk4 in (g * GROUP / 4..(g + 1) * GROUP / 4).step_by(2) {
                    let wpa = strip.add(kk4 * 64);
                    let w0a = _mm256_loadu_si256(wpa as *const __m256i);
                    let w1a = _mm256_loadu_si256(wpa.add(32) as *const __m256i);
                    let wpb = wpa.add(64);
                    let w0b = _mm256_loadu_si256(wpb as *const __m256i);
                    let w1b = _mm256_loadu_si256(wpb.add(32) as *const __m256i);

                    let xv0a = _mm256_set1_epi32((xq0.add(kk4 * 4) as *const i32).read_unaligned());
                    let xa0a = _mm256_abs_epi8(xv0a);
                    let p00a = _mm256_maddubs_epi16(xa0a, _mm256_sign_epi8(w0a, xv0a));
                    let p01a = _mm256_maddubs_epi16(xa0a, _mm256_sign_epi8(w1a, xv0a));
                    let xv0b =
                        _mm256_set1_epi32((xq0.add((kk4 + 1) * 4) as *const i32).read_unaligned());
                    let xa0b = _mm256_abs_epi8(xv0b);
                    let p00 = _mm256_add_epi16(
                        p00a,
                        _mm256_maddubs_epi16(xa0b, _mm256_sign_epi8(w0b, xv0b)),
                    );
                    let p01 = _mm256_add_epi16(
                        p01a,
                        _mm256_maddubs_epi16(xa0b, _mm256_sign_epi8(w1b, xv0b)),
                    );
                    i00 = _mm256_add_epi32(i00, _mm256_madd_epi16(p00, ones));
                    i01 = _mm256_add_epi32(i01, _mm256_madd_epi16(p01, ones));

                    let xv1a = _mm256_set1_epi32((xq1.add(kk4 * 4) as *const i32).read_unaligned());
                    let xa1a = _mm256_abs_epi8(xv1a);
                    let p10a = _mm256_maddubs_epi16(xa1a, _mm256_sign_epi8(w0a, xv1a));
                    let p11a = _mm256_maddubs_epi16(xa1a, _mm256_sign_epi8(w1a, xv1a));
                    let xv1b =
                        _mm256_set1_epi32((xq1.add((kk4 + 1) * 4) as *const i32).read_unaligned());
                    let xa1b = _mm256_abs_epi8(xv1b);
                    let p10 = _mm256_add_epi16(
                        p10a,
                        _mm256_maddubs_epi16(xa1b, _mm256_sign_epi8(w0b, xv1b)),
                    );
                    let p11 = _mm256_add_epi16(
                        p11a,
                        _mm256_maddubs_epi16(xa1b, _mm256_sign_epi8(w1b, xv1b)),
                    );
                    i10 = _mm256_add_epi32(i10, _mm256_madd_epi16(p10, ones));
                    i11 = _mm256_add_epi32(i11, _mm256_madd_epi16(p11, ones));
                }
            } else {
                for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                    let wp = strip.add(kk4 * 64);
                    let w0 = _mm256_loadu_si256(wp as *const __m256i);
                    let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                    let xv0 = _mm256_set1_epi32((xq0.add(kk4 * 4) as *const i32).read_unaligned());
                    let xa0 = _mm256_abs_epi8(xv0);
                    let p00 = _mm256_maddubs_epi16(xa0, _mm256_sign_epi8(w0, xv0));
                    let p01 = _mm256_maddubs_epi16(xa0, _mm256_sign_epi8(w1, xv0));
                    i00 = _mm256_add_epi32(i00, _mm256_madd_epi16(p00, ones));
                    i01 = _mm256_add_epi32(i01, _mm256_madd_epi16(p01, ones));

                    let xv1 = _mm256_set1_epi32((xq1.add(kk4 * 4) as *const i32).read_unaligned());
                    let xa1 = _mm256_abs_epi8(xv1);
                    let p10 = _mm256_maddubs_epi16(xa1, _mm256_sign_epi8(w0, xv1));
                    let p11 = _mm256_maddubs_epi16(xa1, _mm256_sign_epi8(w1, xv1));
                    i10 = _mm256_add_epi32(i10, _mm256_madd_epi16(p10, ones));
                    i11 = _mm256_add_epi32(i11, _mm256_madd_epi16(p11, ones));
                }
            }
            let sx0 = _mm256_set1_ps(*xs0.add(g));
            f00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i00), sx0, f00);
            f01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i01), sx0, f01);
            let sx1 = _mm256_set1_ps(*xs1.add(g));
            f10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i10), sx1, f10);
            f11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i11), sx1, f11);
        }
        if j + 16 <= n {
            let sc0 = _mm256_loadu_ps(scales.add(j));
            let sc1 = _mm256_loadu_ps(scales.add(j + 8));
            let (b0, b1) = if bp.is_null() {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            } else {
                (_mm256_loadu_ps(bp.add(j)), _mm256_loadu_ps(bp.add(j + 8)))
            };
            let mut v00 = _mm256_fmadd_ps(f00, sc0, b0);
            let mut v01 = _mm256_fmadd_ps(f01, sc1, b1);
            let mut v10 = _mm256_fmadd_ps(f10, sc0, b0);
            let mut v11 = _mm256_fmadd_ps(f11, sc1, b1);
            let yp0 = y.add(i * n + j);
            let yp1 = yp0.add(n);
            if accumulate {
                v00 = _mm256_add_ps(_mm256_loadu_ps(yp0), v00);
                v01 = _mm256_add_ps(_mm256_loadu_ps(yp0.add(8)), v01);
                v10 = _mm256_add_ps(_mm256_loadu_ps(yp1), v10);
                v11 = _mm256_add_ps(_mm256_loadu_ps(yp1.add(8)), v11);
            }
            _mm256_storeu_ps(yp0, v00);
            _mm256_storeu_ps(yp0.add(8), v01);
            _mm256_storeu_ps(yp1, v10);
            _mm256_storeu_ps(yp1.add(8), v11);
        } else {
            let mut tile = [[0f32; 16]; 2];
            _mm256_storeu_ps(tile[0].as_mut_ptr(), f00);
            _mm256_storeu_ps(tile[0].as_mut_ptr().add(8), f01);
            _mm256_storeu_ps(tile[1].as_mut_ptr(), f10);
            _mm256_storeu_ps(tile[1].as_mut_ptr().add(8), f11);
            store_tile(&tile, scales, bp, y, i, j, n, accumulate);
        }
    }
}

/// Add one group of four pre-biased activation rows to eight column vectors.
/// Requires 32 readable bytes per row and a packed 32 x 16 weight strip.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_shifted_4x16(
    x: *const i8,
    stride: usize,
    weights: *const i8,
    acc: &mut [[std::arch::x86_64::__m256i; 2]],
) {
    use std::arch::x86_64::_mm256_set1_epi16;
    const { assert!(GROUP == 32) };
    // Each weight load feeds four rows. Keep eight independent i32
    // accumulation chains live across all eight chunks. The pairwise
    // maddubs result fits i16 because shifted activations are at most 127.
    unsafe {
        std::arch::asm!(
            ".irp off, 0, 4, 8, 12, 16, 20, 24, 28",
            r"vmovdqu ymm8, [{weights} + 16 * \off]",
            r"vmovdqu ymm9, [{weights} + 16 * \off + 32]",
            r"vpbroadcastd ymm10, dword ptr [{x0} + \off]",
            "vpmaddubsw ymm11, ymm10, ymm8",
            "vpmaddubsw ymm12, ymm10, ymm9",
            "vpmaddwd ymm11, ymm11, {ones}",
            "vpmaddwd ymm12, ymm12, {ones}",
            "vpaddd ymm0, ymm0, ymm11",
            "vpaddd ymm1, ymm1, ymm12",
            r"vpbroadcastd ymm10, dword ptr [{x1} + \off]",
            "vpmaddubsw ymm11, ymm10, ymm8",
            "vpmaddubsw ymm12, ymm10, ymm9",
            "vpmaddwd ymm11, ymm11, {ones}",
            "vpmaddwd ymm12, ymm12, {ones}",
            "vpaddd ymm2, ymm2, ymm11",
            "vpaddd ymm3, ymm3, ymm12",
            r"vpbroadcastd ymm10, dword ptr [{x2} + \off]",
            "vpmaddubsw ymm11, ymm10, ymm8",
            "vpmaddubsw ymm12, ymm10, ymm9",
            "vpmaddwd ymm11, ymm11, {ones}",
            "vpmaddwd ymm12, ymm12, {ones}",
            "vpaddd ymm4, ymm4, ymm11",
            "vpaddd ymm5, ymm5, ymm12",
            r"vpbroadcastd ymm10, dword ptr [{x3} + \off]",
            "vpmaddubsw ymm11, ymm10, ymm8",
            "vpmaddubsw ymm12, ymm10, ymm9",
            "vpmaddwd ymm11, ymm11, {ones}",
            "vpmaddwd ymm12, ymm12, {ones}",
            "vpaddd ymm6, ymm6, ymm11",
            "vpaddd ymm7, ymm7, ymm12",
            ".endr",
            weights = in(reg) weights,
            x0 = in(reg) x,
            x1 = in(reg) x.add(stride),
            x2 = in(reg) x.add(2 * stride),
            x3 = in(reg) x.add(3 * stride),
            ones = in(ymm_reg) _mm256_set1_epi16(1),
            inout("ymm0") acc[0][0],
            inout("ymm1") acc[0][1],
            inout("ymm2") acc[1][0],
            inout("ymm3") acc[1][1],
            inout("ymm4") acc[2][0],
            inout("ymm5") acc[2][1],
            inout("ymm6") acc[3][0],
            inout("ymm7") acc[3][1],
            out("ymm8") _, out("ymm9") _, out("ymm10") _,
            out("ymm11") _, out("ymm12") _,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
}

/// `R` rows x 16 columns. For seven-bit activations use
/// sum((x + 64) * w) - 64 * sum(w), with the weight sums already packed
/// for VNNI. The shifted bytes are in 1..=127, so each signed pair fits
/// i16 even at 2 * 127 * 128. Full-range inputs still use sign transfer.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avx2<const R: usize, const SHIFTED: bool>(
    a: &QuantizedRows,
    strip: *const i8,
    sums: *const i16,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
    g_start: usize,
    g_end: usize,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    #[repr(align(32))]
    struct AlignedTile<const N: usize>([[f32; 16]; N]);
    unsafe {
        let ones = _mm256_set1_epi16(1);
        // Keep float accumulators in L1-aligned stack across groups so the hot
        // `kk4` inner loop uses <= 15 YMM registers with zero stack spills even
        // at R = 4 on x86_64.
        let mut tile = AlignedTile([[0f32; 16]; R]);
        let xq = a.q.as_ptr().add(i * a.k_pad);
        let xs = a.scales.as_ptr().add(i * a.groups);
        for g in g_start..g_end {
            let mut iacc = [[_mm256_setzero_si256(); 2]; R];
            if a.qmax <= 63 {
                let bias = _mm256_set1_epi8(if SHIFTED { 0 } else { 64 });
                let ws = sums.add(g * 16);
                let bias0 =
                    _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws.cast())));
                let bias1 = _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                    ws.add(8).cast(),
                )));
                for acc_row in &mut iacc {
                    acc_row[0] = _mm256_sub_epi32(_mm256_setzero_si256(), bias0);
                    acc_row[1] = _mm256_sub_epi32(_mm256_setzero_si256(), bias1);
                }
                if cfg!(target_arch = "x86_64") && SHIFTED && R == 4 {
                    #[cfg(target_arch = "x86_64")]
                    dot_shifted_4x16(
                        xq.add(g * GROUP),
                        a.k_pad,
                        strip.add(g * GROUP * 16),
                        &mut iacc,
                    );
                } else {
                    for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                        let wp = strip.add(kk4 * 64);
                        let w0 = _mm256_loadu_si256(wp.cast());
                        let w1 = _mm256_loadu_si256(wp.add(32).cast());
                        for (r, acc_row) in iacc.iter_mut().enumerate() {
                            let xp = xq.add(r * a.k_pad + kk4 * 4);
                            let xv = _mm256_add_epi8(
                                bias,
                                _mm256_set1_epi32(xp.cast::<i32>().read_unaligned()),
                            );
                            let p0 = _mm256_maddubs_epi16(xv, w0);
                            let p1 = _mm256_maddubs_epi16(xv, w1);
                            acc_row[0] = _mm256_add_epi32(acc_row[0], _mm256_madd_epi16(p0, ones));
                            acc_row[1] = _mm256_add_epi32(acc_row[1], _mm256_madd_epi16(p1, ones));
                        }
                    }
                }
            } else {
                for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                    let wp = strip.add(kk4 * 64);
                    let w0 = _mm256_loadu_si256(wp as *const __m256i);
                    let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                    for (r, acc_row) in iacc.iter_mut().enumerate() {
                        let x4 = (xq.add(r * a.k_pad + kk4 * 4) as *const i32).read_unaligned();
                        let xv = _mm256_set1_epi32(x4);
                        let xa = _mm256_abs_epi8(xv);
                        let p0 = _mm256_maddubs_epi16(xa, _mm256_sign_epi8(w0, xv));
                        let p1 = _mm256_maddubs_epi16(xa, _mm256_sign_epi8(w1, xv));
                        acc_row[0] = _mm256_add_epi32(acc_row[0], _mm256_madd_epi16(p0, ones));
                        acc_row[1] = _mm256_add_epi32(acc_row[1], _mm256_madd_epi16(p1, ones));
                    }
                }
            }
            for r in 0..R {
                let sx = _mm256_set1_ps(*xs.add(r * a.groups + g));
                let tp = tile.0[r].as_mut_ptr();
                let f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[r][0]), sx, _mm256_load_ps(tp));
                let f1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(iacc[r][1]),
                    sx,
                    _mm256_load_ps(tp.add(8)),
                );
                _mm256_store_ps(tp, f0);
                _mm256_store_ps(tp.add(8), f1);
            }
        }
        if j + 16 <= n {
            let sc0 = _mm256_loadu_ps(scales.add(j));
            let sc1 = _mm256_loadu_ps(scales.add(j + 8));
            let (b0, b1) = if bp.is_null() {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            } else {
                (_mm256_loadu_ps(bp.add(j)), _mm256_loadu_ps(bp.add(j + 8)))
            };
            for (r, tile_row) in tile.0.iter().enumerate() {
                let tp = tile_row.as_ptr();
                let mut v0 = _mm256_fmadd_ps(_mm256_load_ps(tp), sc0, b0);
                let mut v1 = _mm256_fmadd_ps(_mm256_load_ps(tp.add(8)), sc1, b1);
                let yp = y.add((i + r) * n + j);
                if accumulate {
                    v0 = _mm256_add_ps(_mm256_loadu_ps(yp), v0);
                    v1 = _mm256_add_ps(_mm256_loadu_ps(yp.add(8)), v1);
                }
                _mm256_storeu_ps(yp, v0);
                _mm256_storeu_ps(yp.add(8), v1);
            }
        } else {
            store_tile(&tile.0, scales, bp, y, i, j, n, accumulate);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn matmul_q8_dotprod(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    let (a, w, bp, m, accumulate) = p.parts();
    let std::ops::Range { start: b0, end: b1 } = blocks;
    let qp = w.q().as_ptr();
    let sp = w.scales().as_ptr();
    if m == 1 {
        let mut jb = b0;
        while jb + 2 <= b1 && (jb + 2) * 16 <= w.n {
            let strip0 = unsafe { qp.add(jb * w.k_pad * 16) };
            let strip1 = unsafe { qp.add((jb + 1) * w.k_pad * 16) };
            unsafe { micro_q8_dotprod_1x32(a, strip0, strip1, sp, bp, y, jb * 16, accumulate) };
            jb += 2;
        }
        while jb < b1 {
            let strip = unsafe { qp.add(jb * w.k_pad * 16) };
            unsafe { micro_q8_dotprod::<1>(a, strip, sp, bp, y, 0, jb * 16, w.n, accumulate) };
            jb += 1;
        }
        return;
    }
    for jb in b0..b1 {
        let strip = unsafe { qp.add(jb * w.k_pad * 16) };
        let j = jb * 16;
        let mut i = 0;
        while i < m {
            let rows = (m - i).min(3);
            unsafe {
                match rows {
                    1 => micro_q8_dotprod::<1>(a, strip, sp, bp, y, i, j, w.n, accumulate),
                    2 => micro_q8_dotprod::<2>(a, strip, sp, bp, y, i, j, w.n, accumulate),
                    _ => micro_q8_dotprod::<3>(a, strip, sp, bp, y, i, j, w.n, accumulate),
                }
            }
            i += rows;
        }
    }
}

/// 1 row x 32 columns (two adjacent 16-column strips) with `SDOT` lane
/// broadcasts: loads 16 activation bytes at once and reuses each lane across
/// both strips.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_dotprod_1x32(
    a: &QuantizedRows,
    strip0: *const i8,
    strip1: *const i8,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    j: usize,
    accumulate: bool,
) {
    use std::arch::aarch64::*;
    unsafe {
        let mut facc0 = [vdupq_n_f32(0.0); 4];
        let mut facc1 = [vdupq_n_f32(0.0); 4];
        let xq = a.q.as_ptr();
        let xs = a.scales.as_ptr();
        for g in 0..a.groups {
            let mut iacc0 = [vdupq_n_s32(0); 4];
            let mut iacc1 = [vdupq_n_s32(0); 4];
            let xp = xq.add(g * GROUP);
            let x_lo = vld1q_s8(xp);
            let x_hi = vld1q_s8(xp.add(16));
            let base = g * (GROUP / 4);
            macro_rules! step_lane {
                ($kk_off:expr, $xv:expr, $lane:expr) => {{
                    let wp0 = strip0.add((base + $kk_off) * 64);
                    let wp1 = strip1.add((base + $kk_off) * 64);
                    iacc0[0] = vdotq_laneq_s32::<$lane>(iacc0[0], vld1q_s8(wp0), $xv);
                    iacc0[1] = vdotq_laneq_s32::<$lane>(iacc0[1], vld1q_s8(wp0.add(16)), $xv);
                    iacc0[2] = vdotq_laneq_s32::<$lane>(iacc0[2], vld1q_s8(wp0.add(32)), $xv);
                    iacc0[3] = vdotq_laneq_s32::<$lane>(iacc0[3], vld1q_s8(wp0.add(48)), $xv);
                    iacc1[0] = vdotq_laneq_s32::<$lane>(iacc1[0], vld1q_s8(wp1), $xv);
                    iacc1[1] = vdotq_laneq_s32::<$lane>(iacc1[1], vld1q_s8(wp1.add(16)), $xv);
                    iacc1[2] = vdotq_laneq_s32::<$lane>(iacc1[2], vld1q_s8(wp1.add(32)), $xv);
                    iacc1[3] = vdotq_laneq_s32::<$lane>(iacc1[3], vld1q_s8(wp1.add(48)), $xv);
                }};
            }
            step_lane!(0, x_lo, 0);
            step_lane!(1, x_lo, 1);
            step_lane!(2, x_lo, 2);
            step_lane!(3, x_lo, 3);
            step_lane!(4, x_hi, 0);
            step_lane!(5, x_hi, 1);
            step_lane!(6, x_hi, 2);
            step_lane!(7, x_hi, 3);
            let sx = vdupq_n_f32(*xs.add(g));
            for c in 0..4 {
                facc0[c] = vfmaq_f32(facc0[c], vcvtq_f32_s32(iacc0[c]), sx);
                facc1[c] = vfmaq_f32(facc1[c], vcvtq_f32_s32(iacc1[c]), sx);
            }
        }
        let yp = y.add(j);
        for c in 0..4 {
            let off0 = c * 4;
            let sc0 = vld1q_f32(scales.add(j + off0));
            let b0 = if bp.is_null() {
                vdupq_n_f32(0.0)
            } else {
                vld1q_f32(bp.add(j + off0))
            };
            let mut v0 = vfmaq_f32(b0, facc0[c], sc0);
            if accumulate {
                v0 = vaddq_f32(vld1q_f32(yp.add(off0)), v0);
            }
            vst1q_f32(yp.add(off0), v0);

            let off1 = 16 + c * 4;
            let sc1 = vld1q_f32(scales.add(j + off1));
            let b1 = if bp.is_null() {
                vdupq_n_f32(0.0)
            } else {
                vld1q_f32(bp.add(j + off1))
            };
            let mut v1 = vfmaq_f32(b1, facc1[c], sc1);
            if accumulate {
                v1 = vaddq_f32(vld1q_f32(yp.add(off1)), v1);
            }
            vst1q_f32(yp.add(off1), v1);
        }
    }
}

/// `R` rows x 16 columns with `SDOT`: loads 16 activation bytes per half-group
/// and uses indexed lane `vdotq_laneq_s32` so each instruction adds four 4-byte
/// dot products without scalar loads or broadcasts.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_dotprod<const R: usize>(
    a: &QuantizedRows,
    strip: *const i8,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
) {
    use std::arch::aarch64::*;
    unsafe {
        let mut facc = [[vdupq_n_f32(0.0); 4]; R];
        let xq = a.q.as_ptr().add(i * a.k_pad);
        let xs = a.scales.as_ptr().add(i * a.groups);
        for g in 0..a.groups {
            let mut iacc = [[vdupq_n_s32(0); 4]; R];
            let base = g * (GROUP / 4);
            for half in 0..2 {
                let mut xv = [vdupq_n_s8(0); R];
                for (r, slot) in xv.iter_mut().enumerate() {
                    *slot = vld1q_s8(xq.add(r * a.k_pad + g * GROUP + half * 16));
                }
                macro_rules! step_lane {
                    ($lane:expr) => {{
                        let wp = strip.add((base + half * 4 + $lane) * 64);
                        let wv = [
                            vld1q_s8(wp),
                            vld1q_s8(wp.add(16)),
                            vld1q_s8(wp.add(32)),
                            vld1q_s8(wp.add(48)),
                        ];
                        for r in 0..R {
                            for c in 0..4 {
                                iacc[r][c] = vdotq_laneq_s32::<$lane>(iacc[r][c], wv[c], xv[r]);
                            }
                        }
                    }};
                }
                step_lane!(0);
                step_lane!(1);
                step_lane!(2);
                step_lane!(3);
            }
            for r in 0..R {
                let sx = vdupq_n_f32(*xs.add(r * a.groups + g));
                for c in 0..4 {
                    facc[r][c] = vfmaq_f32(facc[r][c], vcvtq_f32_s32(iacc[r][c]), sx);
                }
            }
        }
        if j + 16 <= n {
            let sc = [
                vld1q_f32(scales.add(j)),
                vld1q_f32(scales.add(j + 4)),
                vld1q_f32(scales.add(j + 8)),
                vld1q_f32(scales.add(j + 12)),
            ];
            let bv = if bp.is_null() {
                [vdupq_n_f32(0.0); 4]
            } else {
                [
                    vld1q_f32(bp.add(j)),
                    vld1q_f32(bp.add(j + 4)),
                    vld1q_f32(bp.add(j + 8)),
                    vld1q_f32(bp.add(j + 12)),
                ]
            };
            for (r, facc_row) in facc.iter().enumerate() {
                let yp = y.add((i + r) * n + j);
                for c in 0..4 {
                    let p = yp.add(c * 4);
                    let mut v = vfmaq_f32(bv[c], facc_row[c], sc[c]);
                    if accumulate {
                        v = vaddq_f32(vld1q_f32(p), v);
                    }
                    vst1q_f32(p, v);
                }
            }
        } else {
            let mut tile = [[0f32; 16]; R];
            for r in 0..R {
                for (c, &fval) in facc[r].iter().enumerate() {
                    vst1q_f32(tile[r].as_mut_ptr().add(c * 4), fval);
                }
            }
            store_tile(&tile, scales, bp, y, i, j, n, accumulate);
        }
    }
}

/// For aarch64 CPUs without `SDOT` (Cortex-A53, A73 and older phones).
#[cfg(target_arch = "aarch64")]
unsafe fn matmul_q8_neon(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    let (a, w, bp, m, accumulate) = p.parts();
    let std::ops::Range { start: b0, end: b1 } = blocks;
    let qp = w.q().as_ptr();
    let sp = w.scales().as_ptr();
    for jb in b0..b1 {
        let strip = unsafe { qp.add(jb * w.k_pad * 16) };
        let j = jb * 16;
        let mut i = 0;
        while i < m {
            let rows = (m - i).min(2);
            unsafe {
                match rows {
                    1 => micro_q8_neon::<1>(a, strip, sp, bp, y, i, j, w.n, accumulate),
                    _ => micro_q8_neon::<2>(a, strip, sp, bp, y, i, j, w.n, accumulate),
                }
            }
            i += rows;
        }
    }
}

/// `R` rows x 16 columns with widening multiplies: `SMULL` gives 16-bit
/// products of two columns x 4 k, and `SADALP` adds adjacent pairs to 32-bit
/// lanes. A final pairwise add leaves one lane per column.
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_neon<const R: usize>(
    a: &QuantizedRows,
    strip: *const i8,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
) {
    use std::arch::aarch64::*;
    unsafe {
        let mut facc = [[vdupq_n_f32(0.0); 4]; R];
        let xq = a.q.as_ptr().add(i * a.k_pad);
        let xs = a.scales.as_ptr().add(i * a.groups);
        for g in 0..a.groups {
            // Lanes of iacc[r][2c] and [2c + 1]: columns 4c..4c+4, two
            // partial sums each.
            let mut iacc = [[vdupq_n_s32(0); 8]; R];
            for kk4 in g * GROUP / 4..(g + 1) * GROUP / 4 {
                let wp = strip.add(kk4 * 64);
                let wv = [
                    vld1q_s8(wp),
                    vld1q_s8(wp.add(16)),
                    vld1q_s8(wp.add(32)),
                    vld1q_s8(wp.add(48)),
                ];
                for (r, acc_row) in iacc.iter_mut().enumerate() {
                    let x4 = (xq.add(r * a.k_pad + kk4 * 4) as *const i32).read_unaligned();
                    let xv = vreinterpretq_s8_s32(vdupq_n_s32(x4));
                    for c in 0..4 {
                        let lo = vmull_s8(vget_low_s8(wv[c]), vget_low_s8(xv));
                        let hi = vmull_high_s8(wv[c], xv);
                        acc_row[2 * c] = vpadalq_s16(acc_row[2 * c], lo);
                        acc_row[2 * c + 1] = vpadalq_s16(acc_row[2 * c + 1], hi);
                    }
                }
            }
            for r in 0..R {
                let sx = vdupq_n_f32(*xs.add(r * a.groups + g));
                for c in 0..4 {
                    let sums = vpaddq_s32(iacc[r][2 * c], iacc[r][2 * c + 1]);
                    facc[r][c] = vfmaq_f32(facc[r][c], vcvtq_f32_s32(sums), sx);
                }
            }
        }
        if j + 16 <= n {
            let sc = [
                vld1q_f32(scales.add(j)),
                vld1q_f32(scales.add(j + 4)),
                vld1q_f32(scales.add(j + 8)),
                vld1q_f32(scales.add(j + 12)),
            ];
            let bv = if bp.is_null() {
                [vdupq_n_f32(0.0); 4]
            } else {
                [
                    vld1q_f32(bp.add(j)),
                    vld1q_f32(bp.add(j + 4)),
                    vld1q_f32(bp.add(j + 8)),
                    vld1q_f32(bp.add(j + 12)),
                ]
            };
            for (r, facc_row) in facc.iter().enumerate() {
                let yp = y.add((i + r) * n + j);
                for c in 0..4 {
                    let p = yp.add(c * 4);
                    let mut v = vfmaq_f32(bv[c], facc_row[c], sc[c]);
                    if accumulate {
                        v = vaddq_f32(vld1q_f32(p), v);
                    }
                    vst1q_f32(p, v);
                }
            }
        } else {
            let mut tile = [[0f32; 16]; R];
            for r in 0..R {
                for (c, &fval) in facc[r].iter().enumerate() {
                    vst1q_f32(tile[r].as_mut_ptr().add(c * 4), fval);
                }
            }
            store_tile(&tile, scales, bp, y, i, j, n, accumulate);
        }
    }
}

/// Vector dot product `sum_i a[i] * b[i]`.
#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA checked above and slices have equal length.
        return unsafe { dot_avx2(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE4.1 is available.
        return unsafe { sse::dot(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_neon(a, b) };
    }
    #[allow(unreachable_code)]
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `out[i] += w * v[i]`
#[inline]
pub(crate) fn axpy_f32(out: &mut [f32], v: &[f32], w: f32) {
    assert_eq!(out.len(), v.len());
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA checked above and slices have equal length.
        unsafe { axpy_avx2(out, v, w) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE4.1 is available.
        unsafe { sse::axpy(out, v, w) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { axpy_neon(out, v, w) };
        return;
    }
    #[allow(unreachable_code)]
    for (o, &val) in out.iter_mut().zip(v) {
        *o += w * val;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let len = a.len();
    let mut i = 0;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 16 <= len {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            acc2 = vfmaq_f32(acc2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
            acc3 = vfmaq_f32(acc3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
            i += 16;
        }
        acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
        while i + 4 <= len {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            i += 4;
        }
        let mut total = vaddvq_f32(acc0);
        while i < len {
            total += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_neon(out: &mut [f32], v: &[f32], w: f32) {
    use std::arch::aarch64::*;
    let len = out.len();
    let mut i = 0;
    let wv = vdupq_n_f32(w);
    unsafe {
        let op = out.as_mut_ptr();
        let vp = v.as_ptr();
        while i + 16 <= len {
            vst1q_f32(
                op.add(i),
                vfmaq_f32(vld1q_f32(op.add(i)), wv, vld1q_f32(vp.add(i))),
            );
            vst1q_f32(
                op.add(i + 4),
                vfmaq_f32(vld1q_f32(op.add(i + 4)), wv, vld1q_f32(vp.add(i + 4))),
            );
            vst1q_f32(
                op.add(i + 8),
                vfmaq_f32(vld1q_f32(op.add(i + 8)), wv, vld1q_f32(vp.add(i + 8))),
            );
            vst1q_f32(
                op.add(i + 12),
                vfmaq_f32(vld1q_f32(op.add(i + 12)), wv, vld1q_f32(vp.add(i + 12))),
            );
            i += 16;
        }
        while i + 4 <= len {
            vst1q_f32(
                op.add(i),
                vfmaq_f32(vld1q_f32(op.add(i)), wv, vld1q_f32(vp.add(i))),
            );
            i += 4;
        }
        while i < len {
            *op.add(i) += w * *vp.add(i);
            i += 1;
        }
    }
}

/// Fast vectorized `exp(x)` for 4 f32 NEON lanes using Cody-Waite range
/// reduction and a degree-5 minimax polynomial. Accurate to `< 1e-6`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn exp_ps_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let x = vmaxq_f32(
        vminq_f32(x, vdupq_n_f32(88.376_26)),
        vdupq_n_f32(-88.376_26),
    );
    let fx = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(std::f32::consts::LOG2_E)));
    let r = vfmsq_f32(
        vfmsq_f32(x, fx, vdupq_n_f32(0.693_359_4)),
        fx,
        vdupq_n_f32(-2.121_944_4e-4),
    );
    let mut p = vdupq_n_f32(1.388_888_9e-3);
    p = vfmaq_f32(vdupq_n_f32(8.333_334e-3), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.166_666_8e-2), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.666_666_7e-1), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0)), p, vmulq_f32(r, r));
    let k = vcvtnq_s32_f32(fx);
    let pow2k = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k, vdupq_n_s32(127))));
    vmulq_f32(p, pow2k)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 16 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                acc1,
            );
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        while i + 8 <= len {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            i += 8;
        }
        let hi = _mm256_extractf128_ps(acc0, 1);
        let lo = _mm256_castps256_ps128(acc0);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        while i < len {
            total += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        total
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(out: &mut [f32], v: &[f32], w: f32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let len = out.len();
    let mut i = 0;
    let wv = _mm256_set1_ps(w);
    unsafe {
        let op = out.as_mut_ptr();
        let vp = v.as_ptr();
        while i + 16 <= len {
            let o0 = _mm256_loadu_ps(op.add(i));
            let o1 = _mm256_loadu_ps(op.add(i + 8));
            _mm256_storeu_ps(
                op.add(i),
                _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(i)), o0),
            );
            _mm256_storeu_ps(
                op.add(i + 8),
                _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(i + 8)), o1),
            );
            i += 16;
        }
        while i + 8 <= len {
            let o0 = _mm256_loadu_ps(op.add(i));
            _mm256_storeu_ps(
                op.add(i),
                _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(i)), o0),
            );
            i += 8;
        }
        while i < len {
            *op.add(i) += w * *vp.add(i);
            i += 1;
        }
    }
}

/// Fast vectorized `exp(x)` for 8 f32 lanes using Cody-Waite range reduction
/// and a degree-5 minimax polynomial. Accurate to `< 1e-6` relative error.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(
        _mm256_min_ps(x, _mm256_set1_ps(88.376_26)),
        _mm256_set1_ps(-88.376_26),
    );
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let fx = _mm256_round_ps(
        _mm256_mul_ps(x, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    // Cody-Waite range reduction: r = x - fx * ln2_hi - fx * ln2_lo
    let ln2_hi = _mm256_set1_ps(0.693_359_4);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4);
    let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));
    let mut p = _mm256_set1_ps(1.388_888_9e-3);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_334e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_666_8e-2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666_666_7e-1));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(
        p,
        _mm256_mul_ps(r, r),
        _mm256_add_ps(r, _mm256_set1_ps(1.0)),
    );
    let k = _mm256_cvtps_epi32(fx);
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(k, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, pow2k)
}

#[cfg(target_arch = "x86")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn hsum256_ps(v: std::arch::x86::__m256) -> f32 {
    use std::arch::x86::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// In-place GPT-2 GELU (`x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715 * x^3)))`).
pub(crate) fn gelu_f32(v: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { gelu_avx2(v) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE4.1 is available.
        unsafe { sse::gelu(v) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { gelu_neon(v) };
        return;
    }
    #[allow(unreachable_code)]
    {
        const C: f32 = -1.595_769_2;
        for x in v {
            let exponent = C * (*x + 0.044715 * *x * *x * *x);
            *x /= 1.0 + exponent.exp();
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gelu_neon(v: &mut [f32]) {
    use std::arch::aarch64::*;
    const C: f32 = -1.595_769_2;
    let c_vec = vdupq_n_f32(C);
    let k_vec = vdupq_n_f32(0.044715);
    let one = vdupq_n_f32(1.0);
    let len = v.len();
    let ptr = v.as_mut_ptr();
    let mut i = 0;
    unsafe {
        while i + 8 <= len {
            let x0 = vld1q_f32(ptr.add(i));
            let x1 = vld1q_f32(ptr.add(i + 4));
            let inner0 = vfmaq_f32(x0, k_vec, vmulq_f32(vmulq_f32(x0, x0), x0));
            let inner1 = vfmaq_f32(x1, k_vec, vmulq_f32(vmulq_f32(x1, x1), x1));
            let exp0 = exp_ps_neon(vmulq_f32(c_vec, inner0));
            let exp1 = exp_ps_neon(vmulq_f32(c_vec, inner1));
            vst1q_f32(ptr.add(i), vdivq_f32(x0, vaddq_f32(one, exp0)));
            vst1q_f32(ptr.add(i + 4), vdivq_f32(x1, vaddq_f32(one, exp1)));
            i += 8;
        }
        while i + 4 <= len {
            let x = vld1q_f32(ptr.add(i));
            let inner = vfmaq_f32(x, k_vec, vmulq_f32(vmulq_f32(x, x), x));
            let exp_val = exp_ps_neon(vmulq_f32(c_vec, inner));
            vst1q_f32(ptr.add(i), vdivq_f32(x, vaddq_f32(one, exp_val)));
            i += 4;
        }
        while i < len {
            let x = *ptr.add(i);
            let exponent = C * (x + 0.044715 * x * x * x);
            *ptr.add(i) = x / (1.0 + exponent.exp());
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_avx2(v: &mut [f32]) {
    use std::arch::x86_64::*;
    const C: f32 = -1.595_769_2;
    let c_vec = _mm256_set1_ps(C);
    let k_vec = _mm256_set1_ps(0.044715);
    let one = _mm256_set1_ps(1.0);
    let len = v.len();
    let ptr = v.as_mut_ptr();
    let mut i = 0;
    unsafe {
        while i + 16 <= len {
            let x0 = _mm256_loadu_ps(ptr.add(i));
            let x1 = _mm256_loadu_ps(ptr.add(i + 8));
            let x0_2 = _mm256_mul_ps(x0, x0);
            let x1_2 = _mm256_mul_ps(x1, x1);
            let inner0 = _mm256_fmadd_ps(k_vec, _mm256_mul_ps(x0_2, x0), x0);
            let inner1 = _mm256_fmadd_ps(k_vec, _mm256_mul_ps(x1_2, x1), x1);
            let exp0 = exp_ps_avx2(_mm256_mul_ps(c_vec, inner0));
            let exp1 = exp_ps_avx2(_mm256_mul_ps(c_vec, inner1));
            _mm256_storeu_ps(ptr.add(i), _mm256_div_ps(x0, _mm256_add_ps(one, exp0)));
            _mm256_storeu_ps(ptr.add(i + 8), _mm256_div_ps(x1, _mm256_add_ps(one, exp1)));
            i += 16;
        }
        while i + 8 <= len {
            let x = _mm256_loadu_ps(ptr.add(i));
            let x2 = _mm256_mul_ps(x, x);
            let x3 = _mm256_mul_ps(x2, x);
            let inner = _mm256_fmadd_ps(k_vec, x3, x);
            let exp_val = exp_ps_avx2(_mm256_mul_ps(c_vec, inner));
            let res = _mm256_div_ps(x, _mm256_add_ps(one, exp_val));
            _mm256_storeu_ps(ptr.add(i), res);
            i += 8;
        }
        while i < len {
            let x = *ptr.add(i);
            let exponent = C * (x + 0.044715 * x * x * x);
            *ptr.add(i) = x / (1.0 + exponent.exp());
            i += 1;
        }
    }
}

/// Fused GELU + per-group INT8 quantization for `g0..g1` groups of one row on AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_gelu_group_range_avx2(
    src: &[f32],
    _k_pad: usize,
    q: &mut [i8],
    scales: &mut [f32],
    g0: usize,
    g1: usize,
    shift: bool,
) {
    use std::arch::x86_64::*;
    const C: f32 = -1.595_769_2;
    let k = src.len();
    let c_vec = _mm256_set1_ps(C);
    let k_vec = _mm256_set1_ps(0.044715);
    let one = _mm256_set1_ps(1.0);
    let qmax = f32::from(activation_qmax());
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let pos_127 = _mm256_set1_ps(qmax);
    let neg_127 = _mm256_set1_ps(-qmax);
    let bias_vec = _mm256_set1_epi8(if shift { 64 } else { 0 });
    let sp = src.as_ptr();
    let qp = q.as_mut_ptr();
    for (offset, scale_slot) in scales[g0..g1].iter_mut().enumerate() {
        let g = g0 + offset;
        let lo = g * GROUP;
        if lo >= k {
            break;
        }
        let hi = (lo + GROUP).min(k);
        if hi - lo == GROUP {
            unsafe {
                let gelu8 = |p: *const f32| -> __m256 {
                    let x = _mm256_loadu_ps(p);
                    let x2 = _mm256_mul_ps(x, x);
                    let inner = _mm256_fmadd_ps(k_vec, _mm256_mul_ps(x2, x), x);
                    let exp_val = exp_ps_avx2(_mm256_mul_ps(c_vec, inner));
                    let denom = _mm256_add_ps(one, exp_val);
                    // One Newton-Raphson step on rcp gives ~23-bit precision.
                    let r = _mm256_rcp_ps(denom);
                    let r = _mm256_mul_ps(r, _mm256_fnmadd_ps(denom, r, _mm256_set1_ps(2.0)));
                    _mm256_mul_ps(x, r)
                };
                let p = sp.add(lo);
                let v0 = gelu8(p);
                let v1 = gelu8(p.add(8));
                let v2 = gelu8(p.add(16));
                let v3 = gelu8(p.add(24));
                store_quantized_group_avx2(
                    v0,
                    v1,
                    v2,
                    v3,
                    qmax,
                    abs_mask,
                    pos_127,
                    neg_127,
                    bias_vec,
                    scale_slot,
                    qp.add(lo),
                );
            }
            continue;
        }
        let mut tmp = [0f32; GROUP];
        let mut max_abs = 0f32;
        for (idx, slot) in tmp[..hi - lo].iter_mut().enumerate() {
            let x = src[lo + idx];
            let exponent = C * (x + 0.044715 * x * x * x);
            let y = x / (1.0 + exponent.exp());
            *slot = y;
            max_abs = max_abs.max(y.abs());
        }
        store_quantized_tail(
            &tmp[..hi - lo],
            max_abs,
            qmax,
            shift,
            scale_slot,
            &mut q[lo..lo + GROUP],
        );
    }
}

/// Fused GELU + per-group INT8 quantization for one row on AVX2+FMA without
/// writing intermediate GELU values back to `src`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_gelu_row_avx2(
    src: &[f32],
    k_pad: usize,
    q: &mut [i8],
    scales: &mut [f32],
    shift: bool,
) {
    let groups = k_pad / GROUP;
    unsafe { quantize_gelu_group_range_avx2(src, k_pad, q, scales, 0, groups, shift) };
}

/// Fused GELU + per-group INT8 quantization for one row on AArch64 NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_gelu_row_neon(src: &[f32], k_pad: usize, q: &mut [i8], scales: &mut [f32]) {
    use std::arch::aarch64::*;
    const C: f32 = -1.595_769_2;
    let k = src.len();
    let groups = k_pad / GROUP;
    let c_vec = vdupq_n_f32(C);
    let k_vec = vdupq_n_f32(0.044715);
    let one = vdupq_n_f32(1.0);
    let pos_127 = vdupq_n_f32(127.0);
    let neg_127 = vdupq_n_f32(-127.0);
    let zero_i8 = vdupq_n_s8(0);
    let sp = src.as_ptr();
    let qp = q.as_mut_ptr();
    for (g, scale_slot) in scales.iter_mut().enumerate().take(groups) {
        let lo = g * GROUP;
        if lo >= k {
            break;
        }
        let hi = (lo + GROUP).min(k);
        if hi - lo == GROUP {
            unsafe {
                let gelu4 = |p: *const f32| -> float32x4_t {
                    let x = vld1q_f32(p);
                    let inner = vfmaq_f32(x, k_vec, vmulq_f32(vmulq_f32(x, x), x));
                    let exp_val = exp_ps_neon(vmulq_f32(c_vec, inner));
                    let denom = vaddq_f32(one, exp_val);
                    let r = vrecpeq_f32(denom);
                    let r = vmulq_f32(r, vrecpsq_f32(denom, r));
                    let r = vmulq_f32(r, vrecpsq_f32(denom, r));
                    vmulq_f32(x, r)
                };
                let p = sp.add(lo);
                let v0 = gelu4(p);
                let v1 = gelu4(p.add(4));
                let v2 = gelu4(p.add(8));
                let v3 = gelu4(p.add(12));
                let v4 = gelu4(p.add(16));
                let v5 = gelu4(p.add(20));
                let v6 = gelu4(p.add(24));
                let v7 = gelu4(p.add(28));
                let m01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
                let m23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
                let m45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
                let m67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
                let mv = vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67));
                let max_abs = vmaxvq_f32(mv);
                let dp = qp.add(lo);
                if !(max_abs > 0.0 && max_abs.is_finite()) {
                    *scale_slot = 0.0;
                    vst1q_s8(dp, zero_i8);
                    vst1q_s8(dp.add(16), zero_i8);
                    continue;
                }
                *scale_slot = max_abs / 127.0;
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
        let mut tmp = [0f32; GROUP];
        let mut max_abs = 0f32;
        for (idx, slot) in tmp[..hi - lo].iter_mut().enumerate() {
            let x = src[lo + idx];
            let exponent = C * (x + 0.044715 * x * x * x);
            let y = x / (1.0 + exponent.exp());
            *slot = y;
            max_abs = max_abs.max(y.abs());
        }
        let dst_full = &mut q[lo..lo + GROUP];
        if !(max_abs > 0.0 && max_abs.is_finite()) {
            *scale_slot = 0.0;
            dst_full.fill(0);
            continue;
        }
        *scale_slot = max_abs / 127.0;
        let inv = 127.0 / max_abs;
        for (dst, &val) in dst_full[..hi - lo].iter_mut().zip(&tmp[..hi - lo]) {
            *dst = (val * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        dst_full[hi - lo..].fill(0);
    }
}

/// Fused LayerNorm + per-group INT8 quantization for one row on AVX2+FMA.
/// Keeps normalized values in YMM registers and quantizes each 32-element
/// group directly without a temporary float buffer.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_layer_norm_row_avx2(
    xr: &[f32],
    w: &[f32],
    b: &[f32],
    eps: f32,
    k_pad: usize,
    q: &mut [i8],
    scales: &mut [f32],
    shift: bool,
) {
    use std::arch::x86_64::*;
    let e = w.len();
    let inv_e = 1.0 / e as f32;
    let xp = xr.as_ptr();
    let wp = w.as_ptr();
    let bp = b.as_ptr();
    let qp = q.as_mut_ptr();
    unsafe {
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= e {
            s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xp.add(i)));
            s1 = _mm256_add_ps(s1, _mm256_loadu_ps(xp.add(i + 8)));
            i += 16;
        }
        s0 = _mm256_add_ps(s0, s1);
        while i + 8 <= e {
            s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xp.add(i)));
            i += 8;
        }
        let mut sum = hsum256_ps(s0);
        while i < e {
            sum += *xp.add(i);
            i += 1;
        }
        let mean = sum * inv_e;
        let vmean = _mm256_set1_ps(mean);
        let mut v0 = _mm256_setzero_ps();
        let mut v1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= e {
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmean);
            let d1 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i + 8)), vmean);
            v0 = _mm256_fmadd_ps(d0, d0, v0);
            v1 = _mm256_fmadd_ps(d1, d1, v1);
            i += 16;
        }
        v0 = _mm256_add_ps(v0, v1);
        while i + 8 <= e {
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmean);
            v0 = _mm256_fmadd_ps(d0, d0, v0);
            i += 8;
        }
        let mut var_sum = hsum256_ps(v0);
        while i < e {
            let d = *xp.add(i) - mean;
            var_sum += d * d;
            i += 1;
        }
        let inv = 1.0 / (var_sum * inv_e + eps).sqrt();
        let vinv = _mm256_set1_ps(inv);
        let qmax = f32::from(activation_qmax());
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let pos_127 = _mm256_set1_ps(qmax);
        let neg_127 = _mm256_set1_ps(-qmax);
        let bias_vec = _mm256_set1_epi8(if shift { 64 } else { 0 });
        let groups = k_pad / GROUP;
        for (g, scale_slot) in scales.iter_mut().enumerate().take(groups) {
            let lo = g * GROUP;
            if lo >= e {
                break;
            }
            let hi = (lo + GROUP).min(e);
            if hi - lo == GROUP {
                let norm8 = |off: usize| -> __m256 {
                    let d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(off)), vmean), vinv);
                    _mm256_fmadd_ps(
                        d,
                        _mm256_loadu_ps(wp.add(off)),
                        _mm256_loadu_ps(bp.add(off)),
                    )
                };
                let y0 = norm8(lo);
                let y1 = norm8(lo + 8);
                let y2 = norm8(lo + 16);
                let y3 = norm8(lo + 24);
                store_quantized_group_avx2(
                    y0,
                    y1,
                    y2,
                    y3,
                    qmax,
                    abs_mask,
                    pos_127,
                    neg_127,
                    bias_vec,
                    scale_slot,
                    qp.add(lo),
                );
                continue;
            }
            let mut tmp = [0f32; GROUP];
            let mut max_abs = 0f32;
            for (idx, slot) in tmp[..hi - lo].iter_mut().enumerate() {
                let y = (*xp.add(lo + idx) - mean) * inv * *wp.add(lo + idx) + *bp.add(lo + idx);
                *slot = y;
                max_abs = max_abs.max(y.abs());
            }
            store_quantized_tail(
                &tmp[..hi - lo],
                max_abs,
                qmax,
                shift,
                scale_slot,
                &mut q[lo..lo + GROUP],
            );
        }
    }
}

/// Fused LayerNorm + per-group INT8 quantization for one row on AArch64 NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_layer_norm_row_neon(
    xr: &[f32],
    w: &[f32],
    b: &[f32],
    eps: f32,
    k_pad: usize,
    q: &mut [i8],
    scales: &mut [f32],
) {
    use std::arch::aarch64::*;
    let e = w.len();
    let inv_e = 1.0 / e as f32;
    let xp = xr.as_ptr();
    let wp = w.as_ptr();
    let bp = b.as_ptr();
    let qp = q.as_mut_ptr();
    unsafe {
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 8 <= e {
            s0 = vaddq_f32(s0, vld1q_f32(xp.add(i)));
            s1 = vaddq_f32(s1, vld1q_f32(xp.add(i + 4)));
            i += 8;
        }
        s0 = vaddq_f32(s0, s1);
        while i + 4 <= e {
            s0 = vaddq_f32(s0, vld1q_f32(xp.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(s0);
        while i < e {
            sum += *xp.add(i);
            i += 1;
        }
        let mean = sum * inv_e;
        let vmean = vdupq_n_f32(mean);
        let mut v0 = vdupq_n_f32(0.0);
        let mut v1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 8 <= e {
            let d0 = vsubq_f32(vld1q_f32(xp.add(i)), vmean);
            let d1 = vsubq_f32(vld1q_f32(xp.add(i + 4)), vmean);
            v0 = vfmaq_f32(v0, d0, d0);
            v1 = vfmaq_f32(v1, d1, d1);
            i += 8;
        }
        v0 = vaddq_f32(v0, v1);
        while i + 4 <= e {
            let d0 = vsubq_f32(vld1q_f32(xp.add(i)), vmean);
            v0 = vfmaq_f32(v0, d0, d0);
            i += 4;
        }
        let mut var_sum = vaddvq_f32(v0);
        while i < e {
            let d = *xp.add(i) - mean;
            var_sum += d * d;
            i += 1;
        }
        let inv = 1.0 / (var_sum * inv_e + eps).sqrt();
        let vinv = vdupq_n_f32(inv);
        let pos_127 = vdupq_n_f32(127.0);
        let neg_127 = vdupq_n_f32(-127.0);
        let zero_i8 = vdupq_n_s8(0);
        let groups = k_pad / GROUP;
        for (g, scale_slot) in scales.iter_mut().enumerate().take(groups) {
            let lo = g * GROUP;
            if lo >= e {
                break;
            }
            let hi = (lo + GROUP).min(e);
            if hi - lo == GROUP {
                let norm4 = |off: usize| -> float32x4_t {
                    let d = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(off)), vmean), vinv);
                    vfmaq_f32(vld1q_f32(bp.add(off)), d, vld1q_f32(wp.add(off)))
                };
                let y0 = norm4(lo);
                let y1 = norm4(lo + 4);
                let y2 = norm4(lo + 8);
                let y3 = norm4(lo + 12);
                let y4 = norm4(lo + 16);
                let y5 = norm4(lo + 20);
                let y6 = norm4(lo + 24);
                let y7 = norm4(lo + 28);
                let m01 = vmaxq_f32(vabsq_f32(y0), vabsq_f32(y1));
                let m23 = vmaxq_f32(vabsq_f32(y2), vabsq_f32(y3));
                let m45 = vmaxq_f32(vabsq_f32(y4), vabsq_f32(y5));
                let m67 = vmaxq_f32(vabsq_f32(y6), vabsq_f32(y7));
                let mv = vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67));
                let max_abs = vmaxvq_f32(mv);
                let dp = qp.add(lo);
                if !(max_abs > 0.0 && max_abs.is_finite()) {
                    *scale_slot = 0.0;
                    vst1q_s8(dp, zero_i8);
                    vst1q_s8(dp.add(16), zero_i8);
                    continue;
                }
                *scale_slot = max_abs / 127.0;
                let qinv = vdupq_n_f32(127.0 / max_abs);
                let cvt = |v: float32x4_t| {
                    let s = vminq_f32(vmaxq_f32(vmulq_f32(v, qinv), neg_127), pos_127);
                    vqmovn_s32(vcvtnq_s32_f32(s))
                };
                let s01 = vcombine_s16(cvt(y0), cvt(y1));
                let s23 = vcombine_s16(cvt(y2), cvt(y3));
                let s45 = vcombine_s16(cvt(y4), cvt(y5));
                let s67 = vcombine_s16(cvt(y6), cvt(y7));
                vst1q_s8(dp, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
                vst1q_s8(dp.add(16), vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
                continue;
            }
            let mut tmp = [0f32; GROUP];
            let mut max_abs = 0f32;
            for (idx, slot) in tmp[..hi - lo].iter_mut().enumerate() {
                let y = (*xp.add(lo + idx) - mean) * inv * *wp.add(lo + idx) + *bp.add(lo + idx);
                *slot = y;
                max_abs = max_abs.max(y.abs());
            }
            let dst_full = &mut q[lo..lo + GROUP];
            if !(max_abs > 0.0 && max_abs.is_finite()) {
                *scale_slot = 0.0;
                dst_full.fill(0);
                continue;
            }
            *scale_slot = max_abs / 127.0;
            let qinv = 127.0 / max_abs;
            for (dst, &val) in dst_full[..hi - lo].iter_mut().zip(&tmp[..hi - lo]) {
                *dst = (val * qinv).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
            dst_full[hi - lo..].fill(0);
        }
    }
}

/// Returns `(argmax_index, max_value)` for `logits`, using SIMD when available.
pub(crate) fn argmax_with_max_f32(logits: &[f32]) -> (usize, f32) {
    let Some(&first) = logits.first() else {
        return (0, f32::NEG_INFINITY);
    };
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 is available.
        return unsafe { argmax_with_max_avx2(logits) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE4.1 is available.
        return unsafe { sse::argmax_with_max(logits) };
    }
    let mut best = 0usize;
    let mut best_val = first;
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v > best_val {
            best = i;
            best_val = v;
        }
    }
    (best, best_val)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn argmax_with_max_avx2(logits: &[f32]) -> (usize, f32) {
    use std::arch::x86_64::*;
    let len = logits.len();
    let ptr = logits.as_ptr();
    unsafe {
        let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut vmax1 = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut i = 0usize;
        while i + 16 <= len {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(ptr.add(i)));
            vmax1 = _mm256_max_ps(vmax1, _mm256_loadu_ps(ptr.add(i + 8)));
            i += 16;
        }
        vmax0 = _mm256_max_ps(vmax0, vmax1);
        while i + 8 <= len {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(ptr.add(i)));
            i += 8;
        }
        let hi = _mm256_extractf128_ps(vmax0, 1);
        let lo = _mm256_castps256_ps128(vmax0);
        let m128 = _mm_max_ps(lo, hi);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        let mut mx = _mm_cvtss_f32(m32);
        while i < len {
            let v = *ptr.add(i);
            if v > mx {
                mx = v;
            }
            i += 1;
        }
        // Locate the first index matching `mx` with SIMD equality.
        let vmx = _mm256_set1_ps(mx);
        let mut j = 0usize;
        while j + 8 <= len {
            let eq = _mm256_cmp_ps::<_CMP_EQ_OQ>(_mm256_loadu_ps(ptr.add(j)), vmx);
            let mask = _mm256_movemask_ps(eq);
            if mask != 0 {
                return (j + mask.trailing_zeros() as usize, mx);
            }
            j += 8;
        }
        while j < len {
            if *ptr.add(j) == mx {
                return (j, mx);
            }
            j += 1;
        }
        (0, *ptr)
    }
}

/// Returns `ln(sum(exp(logits - mx)))` given a precomputed `mx = max(logits)`.
pub(crate) fn log_sum_exp_with_max_f32(logits: &[f32], mx: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2+FMA is available.
        return unsafe { log_sum_exp_with_max_avx2(logits, mx) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE4.1 is available.
        return unsafe { sse::log_sum_exp_with_max(logits, mx) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        return unsafe { log_sum_exp_with_max_neon(logits, mx) };
    }
    #[allow(unreachable_code)]
    {
        let sum: f32 = logits.iter().map(|v| (v - mx).exp()).sum();
        sum.ln()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn log_sum_exp_with_max_avx2(logits: &[f32], mx: f32) -> f32 {
    use std::arch::x86_64::*;
    let len = logits.len();
    let ptr = logits.as_ptr();
    unsafe {
        let vmx = _mm256_set1_ps(mx);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let mut j = 0;
        while j + 16 <= len {
            let e0 = exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j)), vmx));
            let e1 = exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j + 8)), vmx));
            sum0 = _mm256_add_ps(sum0, e0);
            sum1 = _mm256_add_ps(sum1, e1);
            j += 16;
        }
        sum0 = _mm256_add_ps(sum0, sum1);
        while j + 8 <= len {
            let e0 = exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j)), vmx));
            sum0 = _mm256_add_ps(sum0, e0);
            j += 8;
        }
        let mut sum = hsum256_ps(sum0);
        while j < len {
            sum += (*ptr.add(j) - mx).exp();
            j += 1;
        }
        sum.ln()
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn log_sum_exp_with_max_neon(logits: &[f32], mx: f32) -> f32 {
    use std::arch::aarch64::*;
    let len = logits.len();
    let ptr = logits.as_ptr();
    unsafe {
        let vmx = vdupq_n_f32(mx);
        let mut sum0 = vdupq_n_f32(0.0);
        let mut sum1 = vdupq_n_f32(0.0);
        let mut j = 0;
        while j + 8 <= len {
            let e0 = exp_ps_neon(vsubq_f32(vld1q_f32(ptr.add(j)), vmx));
            let e1 = exp_ps_neon(vsubq_f32(vld1q_f32(ptr.add(j + 4)), vmx));
            sum0 = vaddq_f32(sum0, e0);
            sum1 = vaddq_f32(sum1, e1);
            j += 8;
        }
        sum0 = vaddq_f32(sum0, sum1);
        while j + 4 <= len {
            sum0 = vaddq_f32(sum0, exp_ps_neon(vsubq_f32(vld1q_f32(ptr.add(j)), vmx)));
            j += 4;
        }
        let mut sum = vaddvq_f32(sum0);
        while j < len {
            sum += (*ptr.add(j) - mx).exp();
            j += 1;
        }
        sum.ln()
    }
}

/// Returns `(max(logits), ln(sum(exp(logits - max))))`.
pub(crate) fn log_normalizer_f32(logits: &[f32]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { log_normalizer_avx2(logits) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE4.1 is available.
        return unsafe { sse::log_normalizer(logits) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { log_normalizer_neon(logits) };
    }
    #[allow(unreachable_code)]
    {
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|v| (v - mx).exp()).sum();
        (mx, sum.ln())
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn log_normalizer_neon(logits: &[f32]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let len = logits.len();
    let ptr = logits.as_ptr();
    let mut i = 0;
    let mut vmax0 = vdupq_n_f32(f32::NEG_INFINITY);
    let mut vmax1 = vdupq_n_f32(f32::NEG_INFINITY);
    unsafe {
        while i + 8 <= len {
            vmax0 = vmaxq_f32(vmax0, vld1q_f32(ptr.add(i)));
            vmax1 = vmaxq_f32(vmax1, vld1q_f32(ptr.add(i + 4)));
            i += 8;
        }
        vmax0 = vmaxq_f32(vmax0, vmax1);
        while i + 4 <= len {
            vmax0 = vmaxq_f32(vmax0, vld1q_f32(ptr.add(i)));
            i += 4;
        }
        let mut mx = vmaxvq_f32(vmax0);
        while i < len {
            mx = mx.max(*ptr.add(i));
            i += 1;
        }

        let vmx = vdupq_n_f32(mx);
        let mut sum0 = vdupq_n_f32(0.0);
        let mut sum1 = vdupq_n_f32(0.0);
        let mut j = 0;
        while j + 8 <= len {
            let e0 = exp_ps_neon(vsubq_f32(vld1q_f32(ptr.add(j)), vmx));
            let e1 = exp_ps_neon(vsubq_f32(vld1q_f32(ptr.add(j + 4)), vmx));
            sum0 = vaddq_f32(sum0, e0);
            sum1 = vaddq_f32(sum1, e1);
            j += 8;
        }
        sum0 = vaddq_f32(sum0, sum1);
        while j + 4 <= len {
            sum0 = vaddq_f32(sum0, exp_ps_neon(vsubq_f32(vld1q_f32(ptr.add(j)), vmx)));
            j += 4;
        }
        let mut sum = vaddvq_f32(sum0);
        while j < len {
            sum += (*ptr.add(j) - mx).exp();
            j += 1;
        }
        (mx, sum.ln())
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn log_normalizer_avx2(logits: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let len = logits.len();
    let ptr = logits.as_ptr();
    let mut i = 0;
    let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut vmax1 = _mm256_set1_ps(f32::NEG_INFINITY);
    unsafe {
        while i + 16 <= len {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(ptr.add(i)));
            vmax1 = _mm256_max_ps(vmax1, _mm256_loadu_ps(ptr.add(i + 8)));
            i += 16;
        }
        vmax0 = _mm256_max_ps(vmax0, vmax1);
        while i + 8 <= len {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(ptr.add(i)));
            i += 8;
        }
        let hi = _mm256_extractf128_ps(vmax0, 1);
        let lo = _mm256_castps256_ps128(vmax0);
        let m128 = _mm_max_ps(lo, hi);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        let mut mx = _mm_cvtss_f32(m32);
        while i < len {
            mx = mx.max(*ptr.add(i));
            i += 1;
        }

        let vmx = _mm256_set1_ps(mx);
        let mut sum0 = _mm256_setzero_ps();
        let mut sum1 = _mm256_setzero_ps();
        let mut j = 0;
        while j + 16 <= len {
            let e0 = exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j)), vmx));
            let e1 = exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j + 8)), vmx));
            sum0 = _mm256_add_ps(sum0, e0);
            sum1 = _mm256_add_ps(sum1, e1);
            j += 16;
        }
        sum0 = _mm256_add_ps(sum0, sum1);
        while j + 8 <= len {
            let e0 = exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j)), vmx));
            sum0 = _mm256_add_ps(sum0, e0);
            j += 8;
        }
        let mut sum = hsum256_ps(sum0);
        while j < len {
            sum += (*ptr.add(j) - mx).exp();
            j += 1;
        }
        (mx, sum.ln())
    }
}

/// Row-wise LayerNorm across `x` (`[rows, e]`) into `out`.
#[cfg(test)]
pub(crate) fn layer_norm_f32(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    assert!(b.len() >= w.len());
    layer_norm_dispatch(x, w, b, eps, out);
}

#[inline]
fn layer_norm_dispatch(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let e = w.len();
    assert!(e > 0 && b.len() >= e);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { layer_norm_avx2(x, w, b, eps, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_sse2() {
        // SAFETY: SSE4.1 is available.
        unsafe { sse::layer_norm(x, w, b, eps, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { layer_norm_neon(x, w, b, eps, out) };
        return;
    }
    #[allow(unreachable_code)]
    {
        let e = w.len();
        for (xr, or) in x.chunks_exact(e).zip(out.chunks_exact_mut(e)) {
            let mean = xr.iter().sum::<f32>() / e as f32;
            let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / e as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for i in 0..e {
                or[i] = (xr[i] - mean) * inv * w[i] + b[i];
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn layer_norm_neon(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let e = w.len();
    let inv_e = 1.0 / e as f32;
    let wp = w.as_ptr();
    let bp = b.as_ptr();
    for (xr, or) in x.chunks_exact(e).zip(out.chunks_exact_mut(e)) {
        unsafe {
            let xp = xr.as_ptr();
            let op = or.as_mut_ptr();
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut i = 0;
            while i + 8 <= e {
                s0 = vaddq_f32(s0, vld1q_f32(xp.add(i)));
                s1 = vaddq_f32(s1, vld1q_f32(xp.add(i + 4)));
                i += 8;
            }
            s0 = vaddq_f32(s0, s1);
            while i + 4 <= e {
                s0 = vaddq_f32(s0, vld1q_f32(xp.add(i)));
                i += 4;
            }
            let mut sum = vaddvq_f32(s0);
            while i < e {
                sum += *xp.add(i);
                i += 1;
            }
            let mean = sum * inv_e;
            let vmean = vdupq_n_f32(mean);
            let mut v0 = vdupq_n_f32(0.0);
            let mut v1 = vdupq_n_f32(0.0);
            let mut i = 0;
            while i + 8 <= e {
                let d0 = vsubq_f32(vld1q_f32(xp.add(i)), vmean);
                let d1 = vsubq_f32(vld1q_f32(xp.add(i + 4)), vmean);
                v0 = vfmaq_f32(v0, d0, d0);
                v1 = vfmaq_f32(v1, d1, d1);
                i += 8;
            }
            v0 = vaddq_f32(v0, v1);
            while i + 4 <= e {
                let d0 = vsubq_f32(vld1q_f32(xp.add(i)), vmean);
                v0 = vfmaq_f32(v0, d0, d0);
                i += 4;
            }
            let mut var_sum = vaddvq_f32(v0);
            while i < e {
                let d = *xp.add(i) - mean;
                var_sum += d * d;
                i += 1;
            }
            let inv = 1.0 / (var_sum * inv_e + eps).sqrt();
            let vinv = vdupq_n_f32(inv);
            let mut i = 0;
            while i + 8 <= e {
                let d0 = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i)), vmean), vinv);
                let d1 = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i + 4)), vmean), vinv);
                vst1q_f32(
                    op.add(i),
                    vfmaq_f32(vld1q_f32(bp.add(i)), d0, vld1q_f32(wp.add(i))),
                );
                vst1q_f32(
                    op.add(i + 4),
                    vfmaq_f32(vld1q_f32(bp.add(i + 4)), d1, vld1q_f32(wp.add(i + 4))),
                );
                i += 8;
            }
            while i + 4 <= e {
                let d0 = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i)), vmean), vinv);
                vst1q_f32(
                    op.add(i),
                    vfmaq_f32(vld1q_f32(bp.add(i)), d0, vld1q_f32(wp.add(i))),
                );
                i += 4;
            }
            while i < e {
                *op.add(i) = (*xp.add(i) - mean) * inv * *wp.add(i) + *bp.add(i);
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn layer_norm_avx2(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let e = w.len();
    let inv_e = 1.0 / e as f32;
    let wp = w.as_ptr();
    let bp = b.as_ptr();
    for (xr, or) in x.chunks_exact(e).zip(out.chunks_exact_mut(e)) {
        unsafe {
            let xp = xr.as_ptr();
            let op = or.as_mut_ptr();
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut i = 0;
            while i + 16 <= e {
                s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xp.add(i)));
                s1 = _mm256_add_ps(s1, _mm256_loadu_ps(xp.add(i + 8)));
                i += 16;
            }
            s0 = _mm256_add_ps(s0, s1);
            while i + 8 <= e {
                s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xp.add(i)));
                i += 8;
            }
            let mut sum = hsum256_ps(s0);
            while i < e {
                sum += *xp.add(i);
                i += 1;
            }
            let mean = sum * inv_e;
            let vmean = _mm256_set1_ps(mean);
            let mut v0 = _mm256_setzero_ps();
            let mut v1 = _mm256_setzero_ps();
            let mut i = 0;
            while i + 16 <= e {
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmean);
                let d1 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i + 8)), vmean);
                v0 = _mm256_fmadd_ps(d0, d0, v0);
                v1 = _mm256_fmadd_ps(d1, d1, v1);
                i += 16;
            }
            v0 = _mm256_add_ps(v0, v1);
            while i + 8 <= e {
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmean);
                v0 = _mm256_fmadd_ps(d0, d0, v0);
                i += 8;
            }
            let mut var_sum = hsum256_ps(v0);
            while i < e {
                let d = *xp.add(i) - mean;
                var_sum += d * d;
                i += 1;
            }
            let inv = 1.0 / (var_sum * inv_e + eps).sqrt();
            let vinv = _mm256_set1_ps(inv);
            let mut i = 0;
            while i + 16 <= e {
                let d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmean), vinv);
                let d1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(i + 8)), vmean), vinv);
                let y0 =
                    _mm256_fmadd_ps(d0, _mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(bp.add(i)));
                let y1 = _mm256_fmadd_ps(
                    d1,
                    _mm256_loadu_ps(wp.add(i + 8)),
                    _mm256_loadu_ps(bp.add(i + 8)),
                );
                _mm256_storeu_ps(op.add(i), y0);
                _mm256_storeu_ps(op.add(i + 8), y1);
                i += 16;
            }
            while i + 8 <= e {
                let d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), vmean), vinv);
                let y = _mm256_fmadd_ps(d, _mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(bp.add(i)));
                _mm256_storeu_ps(op.add(i), y);
                i += 8;
            }
            while i < e {
                *op.add(i) = (*xp.add(i) - mean) * inv * *wp.add(i) + *bp.add(i);
                i += 1;
            }
        }
    }
}

/// In-place `gate[i] = silu(gate[i]) * up[i]` where `silu(x) = x / (1 + exp(-x))`.
fn swiglu_row_f32(gate: &mut [f32], up: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { swiglu_row_avx2(gate, up) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { swiglu_row_neon(gate, up) };
        return;
    }
    #[allow(unreachable_code)]
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = (*g / (1.0 + (-*g).exp())) * u;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_row_avx2(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::*;
    let len = gate.len().min(up.len());
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let one = _mm256_set1_ps(1.0);
    let neg_zero = _mm256_set1_ps(-0.0);
    let mut i = 0;
    unsafe {
        while i + 16 <= len {
            let g0 = _mm256_loadu_ps(gp.add(i));
            let g1 = _mm256_loadu_ps(gp.add(i + 8));
            let u0 = _mm256_loadu_ps(up_p.add(i));
            let u1 = _mm256_loadu_ps(up_p.add(i + 8));
            let e0 = exp_ps_avx2(_mm256_xor_ps(g0, neg_zero));
            let e1 = exp_ps_avx2(_mm256_xor_ps(g1, neg_zero));
            let s0 = _mm256_div_ps(g0, _mm256_add_ps(one, e0));
            let s1 = _mm256_div_ps(g1, _mm256_add_ps(one, e1));
            _mm256_storeu_ps(gp.add(i), _mm256_mul_ps(s0, u0));
            _mm256_storeu_ps(gp.add(i + 8), _mm256_mul_ps(s1, u1));
            i += 16;
        }
        while i + 8 <= len {
            let g0 = _mm256_loadu_ps(gp.add(i));
            let u0 = _mm256_loadu_ps(up_p.add(i));
            let e0 = exp_ps_avx2(_mm256_xor_ps(g0, neg_zero));
            let s0 = _mm256_div_ps(g0, _mm256_add_ps(one, e0));
            _mm256_storeu_ps(gp.add(i), _mm256_mul_ps(s0, u0));
            i += 8;
        }
        while i < len {
            let g = *gp.add(i);
            *gp.add(i) = (g / (1.0 + (-g).exp())) * *up_p.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn swiglu_row_neon(gate: &mut [f32], up: &[f32]) {
    use std::arch::aarch64::*;
    let len = gate.len().min(up.len());
    let gp = gate.as_mut_ptr();
    let up_p = up.as_ptr();
    let one = vdupq_n_f32(1.0);
    let mut i = 0;
    unsafe {
        while i + 4 <= len {
            let g = vld1q_f32(gp.add(i));
            let u = vld1q_f32(up_p.add(i));
            let e = exp_ps_neon(vnegq_f32(g));
            let s = vdivq_f32(g, vaddq_f32(one, e));
            vst1q_f32(gp.add(i), vmulq_f32(s, u));
            i += 4;
        }
        while i < len {
            let g = *gp.add(i);
            *gp.add(i) = (g / (1.0 + (-g).exp())) * *up_p.add(i);
            i += 1;
        }
    }
}

#[inline]
fn rms_norm_dispatch(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let e = w.len();
    assert!(e > 0 && x.len() >= e && out.len() >= e);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { rms_norm_avx2(x, w, eps, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { rms_norm_neon(x, w, eps, out) };
        return;
    }
    #[allow(unreachable_code)]
    {
        let e = w.len();
        let ms = x.iter().map(|v| v * v).sum::<f32>() / e as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..e {
            out[i] = x[i] * inv * w[i];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_avx2(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let e = w.len();
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let op = out.as_mut_ptr();
    unsafe {
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= e {
            let v0 = _mm256_loadu_ps(xp.add(i));
            let v1 = _mm256_loadu_ps(xp.add(i + 8));
            s0 = _mm256_fmadd_ps(v0, v0, s0);
            s1 = _mm256_fmadd_ps(v1, v1, s1);
            i += 16;
        }
        s0 = _mm256_add_ps(s0, s1);
        while i + 8 <= e {
            let v0 = _mm256_loadu_ps(xp.add(i));
            s0 = _mm256_fmadd_ps(v0, v0, s0);
            i += 8;
        }
        let mut sq_sum = hsum256_ps(s0);
        while i < e {
            let v = *xp.add(i);
            sq_sum += v * v;
            i += 1;
        }
        let inv = 1.0 / (sq_sum / e as f32 + eps).sqrt();
        let vinv = _mm256_set1_ps(inv);
        let mut i = 0;
        while i + 16 <= e {
            let y0 = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vinv),
                _mm256_loadu_ps(wp.add(i)),
            );
            let y1 = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), vinv),
                _mm256_loadu_ps(wp.add(i + 8)),
            );
            _mm256_storeu_ps(op.add(i), y0);
            _mm256_storeu_ps(op.add(i + 8), y1);
            i += 16;
        }
        while i + 8 <= e {
            let y0 = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vinv),
                _mm256_loadu_ps(wp.add(i)),
            );
            _mm256_storeu_ps(op.add(i), y0);
            i += 8;
        }
        while i < e {
            *op.add(i) = *xp.add(i) * inv * *wp.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rms_norm_neon(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let e = w.len();
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let op = out.as_mut_ptr();
    unsafe {
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 8 <= e {
            let v0 = vld1q_f32(xp.add(i));
            let v1 = vld1q_f32(xp.add(i + 4));
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
            i += 8;
        }
        s0 = vaddq_f32(s0, s1);
        while i + 4 <= e {
            let v0 = vld1q_f32(xp.add(i));
            s0 = vfmaq_f32(s0, v0, v0);
            i += 4;
        }
        let mut sq_sum = vaddvq_f32(s0);
        while i < e {
            let v = *xp.add(i);
            sq_sum += v * v;
            i += 1;
        }
        let inv = 1.0 / (sq_sum / e as f32 + eps).sqrt();
        let vinv = vdupq_n_f32(inv);
        let mut i = 0;
        while i + 4 <= e {
            let y = vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i)), vinv), vld1q_f32(wp.add(i)));
            vst1q_f32(op.add(i), y);
            i += 4;
        }
        while i < e {
            *op.add(i) = *xp.add(i) * inv * *wp.add(i);
            i += 1;
        }
    }
}

/// Applies interleaved (LLaMA GGUF) RoPE in-place to `n_head` heads of width `hd`.
pub(crate) fn apply_rope_interleaved_f32(
    buf: &mut [f32],
    n_head: usize,
    hd: usize,
    rope_dim: usize,
    pos: usize,
    theta: f32,
) {
    let pairs = (rope_dim.min(hd)) / 2;
    if pairs == 0 {
        return;
    }
    let pos_f = pos as f32;
    let inv_dim = -2.0 / rope_dim as f32;
    let mut cos_stack = [0.0f32; 64];
    let mut sin_stack = [0.0f32; 64];
    let mut cos_heap = Vec::new();
    let mut sin_heap = Vec::new();
    let (cos_tab, sin_tab): (&mut [f32], &mut [f32]) = if pairs <= cos_stack.len() {
        (&mut cos_stack[..pairs], &mut sin_stack[..pairs])
    } else {
        cos_heap.resize(pairs, 0.0);
        sin_heap.resize(pairs, 0.0);
        (&mut cos_heap, &mut sin_heap)
    };
    for p in 0..pairs {
        let angle = pos_f * theta.powf(p as f32 * inv_dim);
        let (s, c) = angle.sin_cos();
        cos_tab[p] = c;
        sin_tab[p] = s;
    }
    for h in 0..n_head {
        let head = &mut buf[h * hd..h * hd + pairs * 2];
        for p in 0..pairs {
            let x0 = head[2 * p];
            let x1 = head[2 * p + 1];
            let c = cos_tab[p];
            let s = sin_tab[p];
            head[2 * p] = x0 * c - x1 * s;
            head[2 * p + 1] = x0 * s + x1 * c;
        }
    }
}

/// Multi-head / grouped-query attention for one token row `i` when
/// `n_kv_head < nh`. `qkv` has row stride `qkv_dim = e + 2 * kv_dim`.
/// One layer's attention over a batch: the batch's fused query, key and
/// value rows, and the cached keys and values of the `past` earlier tokens.
#[derive(Clone, Copy)]
pub(crate) struct Attention<'a> {
    pub qkv: &'a [f32],
    pub kc: &'a [f32],
    pub vc: &'a [f32],
    pub past: usize,
    /// Model width, `nh * hd`.
    pub e: usize,
    pub nh: usize,
    /// Key and value heads, fewer than `nh` with grouped-query attention.
    pub n_kv_head: usize,
    pub hd: usize,
    pub scale: f32,
}

impl Attention<'_> {
    /// Returns true when every head can be quantized directly from YMM
    /// registers without touching an intermediate float row buffer.
    #[inline]
    pub fn can_quantize_head64_direct(&self, k_pad: usize) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            has_avx2_fma()
                && self.n_kv_head == self.nh
                && self.hd == 64
                && k_pad == self.e
                && self.e == self.nh * 64
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = k_pad;
            false
        }
    }

    /// Computes all heads of batch row `i` and quantizes directly into `(qp, sp)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub unsafe fn row_quantized(
        &self,
        i: usize,
        anc_i: &[usize],
        row_scores: &mut [f32],
        qp: *mut i8,
        sp: *mut f32,
        rel: usize,
        k_pad: usize,
        groups: usize,
        shift: bool,
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            attention_row64_quantized_avx2(
                self, i, anc_i, row_scores, qp, sp, rel, k_pad, groups, shift,
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (i, anc_i, row_scores, qp, sp, rel, k_pad, groups, shift);
            unreachable!();
        }
    }

    /// Writes the attention output of batch row `i` to `att_row`. The row
    /// attends to the cached tokens and the batch rows `anc_i`; `row_scores`
    /// holds at least `past + anc_i.len()` scores.
    #[inline]
    pub fn row(&self, i: usize, anc_i: &[usize], att_row: &mut [f32], row_scores: &mut [f32]) {
        if self.n_kv_head == self.nh {
            attention_row_f32(self, i, anc_i, att_row, row_scores);
        } else {
            attention_row_gqa_f32(self, i, anc_i, att_row, row_scores);
        }
    }
}

fn attention_row_gqa_f32(
    a: &Attention,
    i: usize,
    anc_i: &[usize],
    att_row: &mut [f32],
    row_scores: &mut [f32],
) {
    let Attention {
        qkv,
        kc,
        vc,
        past,
        e,
        nh,
        n_kv_head,
        hd,
        scale,
    } = *a;
    let kv_dim = n_kv_head * hd;
    let qkv_dim = e + 2 * kv_dim;
    let group_size = nh / n_kv_head;
    let n_ctx = past + anc_i.len();
    for hh in 0..nh {
        let q_off = hh * hd;
        let kv_off = (hh / group_size) * hd;
        let q = &qkv[i * qkv_dim + q_off..][..hd];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..past {
            let s = dot_f32(q, &kc[j * kv_dim + kv_off..][..hd]) * scale;
            row_scores[j] = s;
            mx = mx.max(s);
        }
        for (t, &anc) in anc_i.iter().enumerate() {
            let s = dot_f32(q, &qkv[anc * qkv_dim + e + kv_off..][..hd]) * scale;
            row_scores[past + t] = s;
            mx = mx.max(s);
        }
        let mut sum = 0f32;
        for s in &mut row_scores[..n_ctx] {
            *s = (*s - mx).exp();
            sum += *s;
        }
        let inv = sum.recip();
        let out = &mut att_row[q_off..][..hd];
        out.fill(0.0);
        for j in 0..past {
            axpy_f32(out, &vc[j * kv_dim + kv_off..][..hd], row_scores[j] * inv);
        }
        for (t, &anc) in anc_i.iter().enumerate() {
            axpy_f32(
                out,
                &qkv[anc * qkv_dim + e + kv_dim + kv_off..][..hd],
                row_scores[past + t] * inv,
            );
        }
    }
}

/// Computes multi-head attention for a single token row `i`, dispatching SIMD
/// once per row instead of on every head/key dot product.
fn attention_row_f32(
    a: &Attention,
    i: usize,
    anc_i: &[usize],
    att_row: &mut [f32],
    row_scores: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { attention_row_avx2(a, i, anc_i, att_row, row_scores) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { attention_row_neon(a, i, anc_i, att_row, row_scores) };
        return;
    }
    #[allow(unreachable_code)]
    let Attention {
        qkv,
        kc,
        vc,
        past,
        e,
        nh,
        hd,
        scale,
        ..
    } = *a;
    let n_ctx = past + anc_i.len();
    for hh in 0..nh {
        let off = hh * hd;
        let q = &qkv[i * 3 * e + off..][..hd];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..n_ctx {
            let k: &[f32] = if j < past {
                &kc[j * e + off..][..hd]
            } else {
                &qkv[anc_i[j - past] * 3 * e + e + off..][..hd]
            };
            let s = dot_f32(q, k) * scale;
            row_scores[j] = s;
            mx = mx.max(s);
        }
        let mut sum = 0.0;
        for s in &mut row_scores[..n_ctx] {
            *s = (*s - mx).exp();
            sum += *s;
        }
        let out = &mut att_row[off..][..hd];
        out.fill(0.0);
        let inv_sum = sum.recip();
        for j in 0..n_ctx {
            let w = row_scores[j] * inv_sum;
            let v: &[f32] = if j < past {
                &vc[j * e + off..][..hd]
            } else {
                &qkv[anc_i[j - past] * 3 * e + 2 * e + off..][..hd]
            };
            axpy_f32(out, v, w);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn attention_head64_avx2(
    a: &Attention,
    i: usize,
    hh: usize,
    anc_i: &[usize],
    row_scores: &mut [f32],
) -> [std::arch::x86_64::__m256; 8] {
    use std::arch::x86_64::*;
    let Attention {
        qkv,
        kc,
        vc,
        past,
        e,
        scale,
        ..
    } = *a;
    let n_ctx = past + anc_i.len();
    let q_base = i * 3 * e;
    let off = hh * 64;
    let qkv_p = qkv.as_ptr();
    let kc_p = kc.as_ptr();
    let vc_p = vc.as_ptr();
    let sp = row_scores.as_mut_ptr();
    unsafe {
        let vscale = _mm256_set1_ps(scale);
        let qp = qkv_p.add(q_base + off);
        let q0 = _mm256_mul_ps(_mm256_loadu_ps(qp), vscale);
        let q1 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(8)), vscale);
        let q2 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(16)), vscale);
        let q3 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(24)), vscale);
        let q4 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(32)), vscale);
        let q5 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(40)), vscale);
        let q6 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(48)), vscale);
        let q7 = _mm256_mul_ps(_mm256_loadu_ps(qp.add(56)), vscale);
        let mut mx = f32::NEG_INFINITY;
        let dot64 = |kp: *const f32| -> f32 {
            let mut a0 = _mm256_mul_ps(q0, _mm256_loadu_ps(kp));
            let mut a1 = _mm256_mul_ps(q1, _mm256_loadu_ps(kp.add(8)));
            let mut a2 = _mm256_mul_ps(q2, _mm256_loadu_ps(kp.add(16)));
            let mut a3 = _mm256_mul_ps(q3, _mm256_loadu_ps(kp.add(24)));
            a0 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(kp.add(32)), a0);
            a1 = _mm256_fmadd_ps(q5, _mm256_loadu_ps(kp.add(40)), a1);
            a2 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(kp.add(48)), a2);
            a3 = _mm256_fmadd_ps(q7, _mm256_loadu_ps(kp.add(56)), a3);
            hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
        };
        for j in 0..past {
            let s = dot64(kc_p.add(j * e + off));
            *sp.add(j) = s;
            mx = mx.max(s);
        }
        for (t, &anc) in anc_i.iter().enumerate() {
            let s = dot64(qkv_p.add(anc * 3 * e + e + off));
            *sp.add(past + t) = s;
            mx = mx.max(s);
        }
        let vmx = _mm256_set1_ps(mx);
        let mut sum_vec = _mm256_setzero_ps();
        let mut j = 0;
        while j + 8 <= n_ctx {
            let ev = exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(sp.add(j)), vmx));
            _mm256_storeu_ps(sp.add(j), ev);
            sum_vec = _mm256_add_ps(sum_vec, ev);
            j += 8;
        }
        let mut sum = hsum256_ps(sum_vec);
        while j < n_ctx {
            let ev = (*sp.add(j) - mx).exp();
            *sp.add(j) = ev;
            sum += ev;
            j += 1;
        }
        let vinv = _mm256_set1_ps(sum.recip());
        let mut o0 = _mm256_setzero_ps();
        let mut o1 = _mm256_setzero_ps();
        let mut o2 = _mm256_setzero_ps();
        let mut o3 = _mm256_setzero_ps();
        let mut o4 = _mm256_setzero_ps();
        let mut o5 = _mm256_setzero_ps();
        let mut o6 = _mm256_setzero_ps();
        let mut o7 = _mm256_setzero_ps();
        for j in 0..past {
            let wv = _mm256_set1_ps(*sp.add(j));
            let vp = vc_p.add(j * e + off);
            o0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp), o0);
            o1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(8)), o1);
            o2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(16)), o2);
            o3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(24)), o3);
            o4 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(32)), o4);
            o5 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(40)), o5);
            o6 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(48)), o6);
            o7 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(56)), o7);
        }
        for (t, &anc) in anc_i.iter().enumerate() {
            let wv = _mm256_set1_ps(*sp.add(past + t));
            let vp = qkv_p.add(anc * 3 * e + 2 * e + off);
            o0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp), o0);
            o1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(8)), o1);
            o2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(16)), o2);
            o3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(24)), o3);
            o4 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(32)), o4);
            o5 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(40)), o5);
            o6 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(48)), o6);
            o7 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vp.add(56)), o7);
        }
        [
            _mm256_mul_ps(o0, vinv),
            _mm256_mul_ps(o1, vinv),
            _mm256_mul_ps(o2, vinv),
            _mm256_mul_ps(o3, vinv),
            _mm256_mul_ps(o4, vinv),
            _mm256_mul_ps(o5, vinv),
            _mm256_mul_ps(o6, vinv),
            _mm256_mul_ps(o7, vinv),
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_row64_quantized_avx2(
    a: &Attention,
    i: usize,
    anc_i: &[usize],
    row_scores: &mut [f32],
    qp: *mut i8,
    sp_out: *mut f32,
    rel: usize,
    k_pad: usize,
    groups: usize,
    shift: bool,
) {
    use std::arch::x86_64::*;
    let n_ctx = a.past.checked_add(anc_i.len()).expect("attention ctx overflow");
    assert_eq!(a.e, a.nh * 64);
    assert!(row_scores.len() >= n_ctx && a.kc.len() >= a.past * a.e && a.vc.len() >= a.past * a.e);
    assert!(a.qkv.len() >= (i + 1) * 3 * a.e);
    for &anc in anc_i {
        assert!(a.qkv.len() >= (anc + 1) * 3 * a.e);
    }
    let qmax = f32::from(activation_qmax());
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let pos_qmax = _mm256_set1_ps(qmax);
    let neg_qmax = _mm256_set1_ps(-qmax);
    let bias_vec = _mm256_set1_epi8(if shift { 64 } else { 0 });
    let q_row = unsafe { qp.add(rel * k_pad) };
    let s_row = unsafe { sp_out.add(rel * groups) };
    for hh in 0..a.nh {
        unsafe {
            let [o0, o1, o2, o3, o4, o5, o6, o7] = attention_head64_avx2(a, i, hh, anc_i, row_scores);
            let q_dst = q_row.add(hh * 64);
            let s_dst = s_row.add(hh * 2);
            store_quantized_group_avx2(o0, o1, o2, o3, qmax, abs_mask, pos_qmax, neg_qmax, bias_vec, s_dst, q_dst);
            store_quantized_group_avx2(
                o4,
                o5,
                o6,
                o7,
                qmax,
                abs_mask,
                pos_qmax,
                neg_qmax,
                bias_vec,
                s_dst.add(1),
                q_dst.add(GROUP),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attention_row_avx2(
    a: &Attention,
    i: usize,
    anc_i: &[usize],
    att_row: &mut [f32],
    row_scores: &mut [f32],
) {
    let Attention {
        qkv,
        kc,
        vc,
        past,
        e,
        nh,
        hd,
        scale,
        ..
    } = *a;
    use std::arch::x86_64::*;
    let n_ctx = past
        .checked_add(anc_i.len())
        .expect("attention ctx overflow");
    assert_eq!(e, nh * hd, "attention head dim mismatch");
    assert!(att_row.len() >= e && row_scores.len() >= n_ctx);
    assert!(kc.len() >= past * e && vc.len() >= past * e);
    assert!(qkv.len() >= (i + 1) * 3 * e);
    for &anc in anc_i {
        assert!(qkv.len() >= (anc + 1) * 3 * e);
    }
    let q_base = i * 3 * e;
    let sp = row_scores.as_mut_ptr();
    let att_p = att_row.as_mut_ptr();
    if hd == 64 {
        for hh in 0..nh {
            unsafe {
                let [o0, o1, o2, o3, o4, o5, o6, o7] =
                    attention_head64_avx2(a, i, hh, anc_i, row_scores);
                let op = att_p.add(hh * 64);
                _mm256_storeu_ps(op, o0);
                _mm256_storeu_ps(op.add(8), o1);
                _mm256_storeu_ps(op.add(16), o2);
                _mm256_storeu_ps(op.add(24), o3);
                _mm256_storeu_ps(op.add(32), o4);
                _mm256_storeu_ps(op.add(40), o5);
                _mm256_storeu_ps(op.add(48), o6);
                _mm256_storeu_ps(op.add(56), o7);
            }
        }
        return;
    }
    for hh in 0..nh {
        let off = hh * hd;
        let q = &qkv[q_base + off..][..hd];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..past {
            let k = &kc[j * e + off..][..hd];
            let s = unsafe { dot_avx2(q, k) } * scale;
            row_scores[j] = s;
            mx = mx.max(s);
        }
        for (t, &anc) in anc_i.iter().enumerate() {
            let k = &qkv[anc * 3 * e + e + off..][..hd];
            let s = unsafe { dot_avx2(q, k) } * scale;
            row_scores[past + t] = s;
            mx = mx.max(s);
        }
        let vmx = _mm256_set1_ps(mx);
        let mut sum_vec = _mm256_setzero_ps();
        let mut j = 0;
        unsafe {
            while j + 8 <= n_ctx {
                let ev = exp_ps_avx2(_mm256_sub_ps(_mm256_loadu_ps(sp.add(j)), vmx));
                _mm256_storeu_ps(sp.add(j), ev);
                sum_vec = _mm256_add_ps(sum_vec, ev);
                j += 8;
            }
            let mut sum = hsum256_ps(sum_vec);
            while j < n_ctx {
                let ev = (*sp.add(j) - mx).exp();
                *sp.add(j) = ev;
                sum += ev;
                j += 1;
            }
            let out = &mut att_row[off..][..hd];
            out.fill(0.0);
            let inv_sum = sum.recip();
            for j in 0..past {
                let w = *sp.add(j) * inv_sum;
                axpy_avx2(out, &vc[j * e + off..][..hd], w);
            }
            for (t, &anc) in anc_i.iter().enumerate() {
                let w = *sp.add(past + t) * inv_sum;
                axpy_avx2(out, &qkv[anc * 3 * e + 2 * e + off..][..hd], w);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn attention_row_neon(
    a: &Attention,
    i: usize,
    anc_i: &[usize],
    att_row: &mut [f32],
    row_scores: &mut [f32],
) {
    let Attention {
        qkv,
        kc,
        vc,
        past,
        e,
        nh,
        hd,
        scale,
        ..
    } = *a;
    use std::arch::aarch64::*;
    let n_ctx = past
        .checked_add(anc_i.len())
        .expect("attention ctx overflow");
    assert_eq!(e, nh * hd, "attention head dim mismatch");
    assert!(att_row.len() >= e && row_scores.len() >= n_ctx);
    assert!(kc.len() >= past * e && vc.len() >= past * e);
    assert!(qkv.len() >= (i + 1) * 3 * e);
    for &anc in anc_i {
        assert!(qkv.len() >= (anc + 1) * 3 * e);
    }
    let q_base = i * 3 * e;
    let qkv_p = qkv.as_ptr();
    let kc_p = kc.as_ptr();
    let vc_p = vc.as_ptr();
    let sp = row_scores.as_mut_ptr();
    let att_p = att_row.as_mut_ptr();
    if hd == 64 {
        unsafe {
            for hh in 0..nh {
                let off = hh * 64;
                let qp = qkv_p.add(q_base + off);
                let vscale = vdupq_n_f32(scale);
                let mut q = [vdupq_n_f32(0.0); 16];
                for (c, q_slot) in q.iter_mut().enumerate() {
                    *q_slot = vmulq_f32(vld1q_f32(qp.add(c * 4)), vscale);
                }
                let mut mx = f32::NEG_INFINITY;
                let dot64 = |kp: *const f32| -> f32 {
                    let mut a0 = vmulq_f32(q[0], vld1q_f32(kp));
                    let mut a1 = vmulq_f32(q[1], vld1q_f32(kp.add(4)));
                    let mut a2 = vmulq_f32(q[2], vld1q_f32(kp.add(8)));
                    let mut a3 = vmulq_f32(q[3], vld1q_f32(kp.add(12)));
                    for b in 1..4 {
                        let c = b * 4;
                        a0 = vfmaq_f32(a0, q[c], vld1q_f32(kp.add(c * 4)));
                        a1 = vfmaq_f32(a1, q[c + 1], vld1q_f32(kp.add((c + 1) * 4)));
                        a2 = vfmaq_f32(a2, q[c + 2], vld1q_f32(kp.add((c + 2) * 4)));
                        a3 = vfmaq_f32(a3, q[c + 3], vld1q_f32(kp.add((c + 3) * 4)));
                    }
                    vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
                };
                for j in 0..past {
                    let s = dot64(kc_p.add(j * e + off));
                    *sp.add(j) = s;
                    mx = mx.max(s);
                }
                for (t, &anc) in anc_i.iter().enumerate() {
                    let s = dot64(qkv_p.add(anc * 3 * e + e + off));
                    *sp.add(past + t) = s;
                    mx = mx.max(s);
                }
                let vmx = vdupq_n_f32(mx);
                let mut sum_vec = vdupq_n_f32(0.0);
                let mut j = 0;
                while j + 4 <= n_ctx {
                    let ev = exp_ps_neon(vsubq_f32(vld1q_f32(sp.add(j)), vmx));
                    vst1q_f32(sp.add(j), ev);
                    sum_vec = vaddq_f32(sum_vec, ev);
                    j += 4;
                }
                let mut sum = vaddvq_f32(sum_vec);
                while j < n_ctx {
                    let ev = (*sp.add(j) - mx).exp();
                    *sp.add(j) = ev;
                    sum += ev;
                    j += 1;
                }
                let vinv_sum = vdupq_n_f32(sum.recip());
                let mut o = [vdupq_n_f32(0.0); 16];
                for j in 0..past {
                    let wv = vdupq_n_f32(*sp.add(j));
                    let vp = vc_p.add(j * e + off);
                    for (c, o_slot) in o.iter_mut().enumerate() {
                        *o_slot = vfmaq_f32(*o_slot, wv, vld1q_f32(vp.add(c * 4)));
                    }
                }
                for (t, &anc) in anc_i.iter().enumerate() {
                    let wv = vdupq_n_f32(*sp.add(past + t));
                    let vp = qkv_p.add(anc * 3 * e + 2 * e + off);
                    for (c, o_slot) in o.iter_mut().enumerate() {
                        *o_slot = vfmaq_f32(*o_slot, wv, vld1q_f32(vp.add(c * 4)));
                    }
                }
                let op = att_p.add(off);
                for (c, &o_val) in o.iter().enumerate() {
                    vst1q_f32(op.add(c * 4), vmulq_f32(o_val, vinv_sum));
                }
            }
        }
        return;
    }
    for hh in 0..nh {
        let off = hh * hd;
        let q = &qkv[q_base + off..][..hd];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..past {
            let s = unsafe { dot_neon(q, &kc[j * e + off..][..hd]) } * scale;
            row_scores[j] = s;
            mx = mx.max(s);
        }
        for (t, &anc) in anc_i.iter().enumerate() {
            let s = unsafe { dot_neon(q, &qkv[anc * 3 * e + e + off..][..hd]) } * scale;
            row_scores[past + t] = s;
            mx = mx.max(s);
        }
        let vmx = vdupq_n_f32(mx);
        let mut sum_vec = vdupq_n_f32(0.0);
        let mut j = 0;
        unsafe {
            while j + 4 <= n_ctx {
                let ev = exp_ps_neon(vsubq_f32(vld1q_f32(sp.add(j)), vmx));
                vst1q_f32(sp.add(j), ev);
                sum_vec = vaddq_f32(sum_vec, ev);
                j += 4;
            }
            let mut sum = vaddvq_f32(sum_vec);
            while j < n_ctx {
                let ev = (*sp.add(j) - mx).exp();
                *sp.add(j) = ev;
                sum += ev;
                j += 1;
            }
            let out = &mut att_row[off..][..hd];
            out.fill(0.0);
            let inv_sum = sum.recip();
            for j in 0..past {
                let w = *sp.add(j) * inv_sum;
                axpy_neon(out, &vc[j * e + off..][..hd], w);
            }
            for (t, &anc) in anc_i.iter().enumerate() {
                let w = *sp.add(past + t) * inv_sum;
                axpy_neon(out, &qkv[anc * 3 * e + 2 * e + off..][..hd], w);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn store_reg_pair_avx2(
    f0: std::arch::x86_64::__m256,
    f1: std::arch::x86_64::__m256,
    sc0: std::arch::x86_64::__m256,
    sc1: std::arch::x86_64::__m256,
    b0: std::arch::x86_64::__m256,
    b1: std::arch::x86_64::__m256,
    yp: *mut f32,
    accumulate: bool,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut v0 = _mm256_fmadd_ps(f0, sc0, b0);
        let mut v1 = _mm256_fmadd_ps(f1, sc1, b1);
        if accumulate {
            v0 = _mm256_add_ps(_mm256_loadu_ps(yp), v0);
            v1 = _mm256_add_ps(_mm256_loadu_ps(yp.add(8)), v1);
        }
        _mm256_storeu_ps(yp, v0);
        _mm256_storeu_ps(yp.add(8), v1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avx2_1x16_shifted_reg(
    a: &QuantizedRows,
    strip: *const i8,
    sums: *const i16,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
    g_start: usize,
    g_end: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut f0 = _mm256_setzero_ps();
        let mut f1 = _mm256_setzero_ps();
        let xq0 = a.q.as_ptr().add(i * a.k_pad);
        let xs0 = a.scales.as_ptr().add(i * a.groups);
        for g in g_start..g_end {
            let ws = sums.add(g * 16);
            let bias0 = _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws.cast())));
            let bias1 =
                _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws.add(8).cast())));
            let mut i0 = _mm256_sub_epi32(_mm256_setzero_si256(), bias0);
            let mut i1 = _mm256_sub_epi32(_mm256_setzero_si256(), bias1);
            std::arch::asm!(
                ".irp off, 0, 4, 8, 12, 16, 20, 24, 28",
                r"vmovdqu ymm2, [{weights} + 16 * \off]",
                r"vmovdqu ymm3, [{weights} + 16 * \off + 32]",
                r"vpbroadcastd ymm4, dword ptr [{x0} + \off]",
                "vpmaddubsw ymm5, ymm4, ymm2",
                "vpmaddubsw ymm6, ymm4, ymm3",
                "vpmaddwd ymm5, ymm5, {ones}",
                "vpmaddwd ymm6, ymm6, {ones}",
                "vpaddd ymm0, ymm0, ymm5",
                "vpaddd ymm1, ymm1, ymm6",
                ".endr",
                weights = in(reg) strip.add(g * GROUP * 16),
                x0 = in(reg) xq0.add(g * GROUP),
                ones = in(ymm_reg) ones,
                inout("ymm0") i0,
                inout("ymm1") i1,
                out("ymm2") _,
                out("ymm3") _,
                out("ymm4") _,
                out("ymm5") _,
                out("ymm6") _,
                options(pure, readonly, nostack, preserves_flags),
            );
            let sx = _mm256_set1_ps(*xs0.add(g));
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), sx, f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), sx, f1);
        }
        if j + 16 <= n {
            let sc0 = _mm256_loadu_ps(scales.add(j));
            let sc1 = _mm256_loadu_ps(scales.add(j + 8));
            let (b0, b1) = if bp.is_null() {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            } else {
                (_mm256_loadu_ps(bp.add(j)), _mm256_loadu_ps(bp.add(j + 8)))
            };
            store_reg_pair_avx2(f0, f1, sc0, sc1, b0, b1, y.add(i * n + j), accumulate);
        } else {
            let mut tile = [[0f32; 16]; 1];
            _mm256_storeu_ps(tile[0].as_mut_ptr(), f0);
            _mm256_storeu_ps(tile[0].as_mut_ptr().add(8), f1);
            store_tile(&tile, scales, bp, y, i, j, n, accumulate);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avx2_2x16_shifted_reg(
    pair: &PairMask,
    a: &QuantizedRows,
    strip: *const i8,
    sums: *const i16,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
    g_start: usize,
    g_end: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut f00 = _mm256_setzero_ps();
        let mut f01 = _mm256_setzero_ps();
        let mut f10 = _mm256_setzero_ps();
        let mut f11 = _mm256_setzero_ps();
        let xq0 = a.q.as_ptr().add(i * a.k_pad);
        let xq1 = xq0.add(a.k_pad);
        let xs0 = a.scales.as_ptr().add(i * a.groups);
        let xs1 = xs0.add(a.groups);
        for g in g_start..g_end {
            let ws = sums.add(g * 16);
            let bias0 = _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws.cast())));
            let bias1 =
                _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws.add(8).cast())));
            let mut i00 = _mm256_sub_epi32(_mm256_setzero_si256(), bias0);
            let mut i01 = _mm256_sub_epi32(_mm256_setzero_si256(), bias1);
            let mut i10 = i00;
            let mut i11 = i01;
            if g < 128 && pair[g / 32] & (1 << (g % 32)) != 0 {
                for offset in (0..GROUP).step_by(8) {
                    let k = g * GROUP + offset;
                    let wp = strip.add(k * 16);
                    let wa = _mm256_loadu_si256(wp.cast());
                    let wb = _mm256_loadu_si256(wp.add(32).cast());
                    let wc = _mm256_loadu_si256(wp.add(64).cast());
                    let wd = _mm256_loadu_si256(wp.add(96).cast());
                    let step = |x: *const i8, lo: &mut __m256i, hi: &mut __m256i| {
                        let x0 = _mm256_set1_epi32(x.add(k).cast::<i32>().read_unaligned());
                        let x1 = _mm256_set1_epi32(x.add(k + 4).cast::<i32>().read_unaligned());
                        let dot = |w0, w1| {
                            _mm256_madd_epi16(
                                _mm256_add_epi16(
                                    _mm256_maddubs_epi16(x0, w0),
                                    _mm256_maddubs_epi16(x1, w1),
                                ),
                                ones,
                            )
                        };
                        *lo = _mm256_add_epi32(*lo, dot(wa, wc));
                        *hi = _mm256_add_epi32(*hi, dot(wb, wd));
                    };
                    step(xq0, &mut i00, &mut i01);
                    step(xq1, &mut i10, &mut i11);
                }
            } else {
                std::arch::asm!(
                    ".irp off, 0, 4, 8, 12, 16, 20, 24, 28",
                    r"vmovdqu ymm4, [{weights} + 16 * \off]",
                    r"vmovdqu ymm5, [{weights} + 16 * \off + 32]",
                    r"vpbroadcastd ymm6, dword ptr [{x0} + \off]",
                    "vpmaddubsw ymm7, ymm6, ymm4",
                    "vpmaddubsw ymm8, ymm6, ymm5",
                    "vpmaddwd ymm7, ymm7, {ones}",
                    "vpmaddwd ymm8, ymm8, {ones}",
                    "vpaddd ymm0, ymm0, ymm7",
                    "vpaddd ymm1, ymm1, ymm8",
                    r"vpbroadcastd ymm6, dword ptr [{x1} + \off]",
                    "vpmaddubsw ymm7, ymm6, ymm4",
                    "vpmaddubsw ymm8, ymm6, ymm5",
                    "vpmaddwd ymm7, ymm7, {ones}",
                    "vpmaddwd ymm8, ymm8, {ones}",
                    "vpaddd ymm2, ymm2, ymm7",
                    "vpaddd ymm3, ymm3, ymm8",
                    ".endr",
                    weights = in(reg) strip.add(g * GROUP * 16),
                    x0 = in(reg) xq0.add(g * GROUP),
                    x1 = in(reg) xq1.add(g * GROUP),
                    ones = in(ymm_reg) ones,
                    inout("ymm0") i00,
                    inout("ymm1") i01,
                    inout("ymm2") i10,
                    inout("ymm3") i11,
                    out("ymm4") _,
                    out("ymm5") _,
                    out("ymm6") _,
                    out("ymm7") _,
                    out("ymm8") _,
                    options(pure, readonly, nostack, preserves_flags),
                );
            }
            let sx0 = _mm256_set1_ps(*xs0.add(g));
            f00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i00), sx0, f00);
            f01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i01), sx0, f01);
            let sx1 = _mm256_set1_ps(*xs1.add(g));
            f10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i10), sx1, f10);
            f11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i11), sx1, f11);
        }
        if j + 16 <= n {
            let sc0 = _mm256_loadu_ps(scales.add(j));
            let sc1 = _mm256_loadu_ps(scales.add(j + 8));
            let (b0, b1) = if bp.is_null() {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            } else {
                (_mm256_loadu_ps(bp.add(j)), _mm256_loadu_ps(bp.add(j + 8)))
            };
            let yp0 = y.add(i * n + j);
            store_reg_pair_avx2(f00, f01, sc0, sc1, b0, b1, yp0, accumulate);
            store_reg_pair_avx2(f10, f11, sc0, sc1, b0, b1, yp0.add(n), accumulate);
        } else {
            let mut tile = [[0f32; 16]; 2];
            _mm256_storeu_ps(tile[0].as_mut_ptr(), f00);
            _mm256_storeu_ps(tile[0].as_mut_ptr().add(8), f01);
            _mm256_storeu_ps(tile[1].as_mut_ptr(), f10);
            _mm256_storeu_ps(tile[1].as_mut_ptr().add(8), f11);
            store_tile(&tile, scales, bp, y, i, j, n, accumulate);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avx2_3x16_shifted_reg<const PARTIAL: bool>(
    pair: &PairMask,
    a: &QuantizedRows,
    strip: *const i8,
    sums: *const i16,
    scales: *const f32,
    bp: *const f32,
    y: *mut f32,
    i: usize,
    j: usize,
    n: usize,
    accumulate: bool,
    g_start: usize,
    g_end: usize,
    carry: *mut f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut f00 = _mm256_setzero_ps();
        let mut f01 = _mm256_setzero_ps();
        let mut f10 = _mm256_setzero_ps();
        let mut f11 = _mm256_setzero_ps();
        let mut f20 = _mm256_setzero_ps();
        let mut f21 = _mm256_setzero_ps();
        if PARTIAL && g_start != 0 {
            f00 = _mm256_loadu_ps(carry);
            f01 = _mm256_loadu_ps(carry.add(8));
            f10 = _mm256_loadu_ps(carry.add(16));
            f11 = _mm256_loadu_ps(carry.add(24));
            f20 = _mm256_loadu_ps(carry.add(32));
            f21 = _mm256_loadu_ps(carry.add(40));
        }
        let xq0 = a.q.as_ptr().add(i * a.k_pad);
        let xq1 = xq0.add(a.k_pad);
        let xq2 = xq1.add(a.k_pad);
        let xs0 = a.scales.as_ptr().add(i * a.groups);
        let xs1 = xs0.add(a.groups);
        let xs2 = xs1.add(a.groups);
        for g in g_start..g_end {
            let ws = sums.add(g * 16);
            let bias0 = _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws.cast())));
            let bias1 =
                _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws.add(8).cast())));
            let mut i00 = _mm256_sub_epi32(_mm256_setzero_si256(), bias0);
            let mut i01 = _mm256_sub_epi32(_mm256_setzero_si256(), bias1);
            let mut i10 = i00;
            let mut i11 = i01;
            let mut i20 = i00;
            let mut i21 = i01;
            if g < 128 && pair[g / 32] & (1 << (g % 32)) != 0 {
                // The mask proves vpaddw exact, so each 128-byte pair
                // needs just one widening reduction per lane.
                std::arch::asm!(
                    ".irp off, 0, 8, 16, 24",
                    r"vmovdqu ymm7, [{weights} + 16 * \off]",
                    r"vmovdqu ymm8, [{weights} + 16 * \off + 32]",
                    r"vmovdqu ymm9, [{weights} + 16 * \off + 64]",
                    r"vmovdqu ymm10, [{weights} + 16 * \off + 96]",
                    r"vpbroadcastd ymm11, dword ptr [{x0} + \off]",
                    r"vpbroadcastd ymm12, dword ptr [{x0} + \off + 4]",
                    "vpmaddubsw ymm13, ymm11, ymm7",
                    "vpmaddubsw ymm14, ymm12, ymm9",
                    "vpaddw ymm13, ymm13, ymm14",
                    "vpmaddwd ymm13, ymm13, ymm6",
                    "vpaddd ymm0, ymm0, ymm13",
                    "vpmaddubsw ymm13, ymm11, ymm8",
                    "vpmaddubsw ymm14, ymm12, ymm10",
                    "vpaddw ymm13, ymm13, ymm14",
                    "vpmaddwd ymm13, ymm13, ymm6",
                    "vpaddd ymm1, ymm1, ymm13",
                    r"vpbroadcastd ymm11, dword ptr [{x1} + \off]",
                    r"vpbroadcastd ymm12, dword ptr [{x1} + \off + 4]",
                    "vpmaddubsw ymm13, ymm11, ymm7",
                    "vpmaddubsw ymm14, ymm12, ymm9",
                    "vpaddw ymm13, ymm13, ymm14",
                    "vpmaddwd ymm13, ymm13, ymm6",
                    "vpaddd ymm2, ymm2, ymm13",
                    "vpmaddubsw ymm13, ymm11, ymm8",
                    "vpmaddubsw ymm14, ymm12, ymm10",
                    "vpaddw ymm13, ymm13, ymm14",
                    "vpmaddwd ymm13, ymm13, ymm6",
                    "vpaddd ymm3, ymm3, ymm13",
                    r"vpbroadcastd ymm11, dword ptr [{x2} + \off]",
                    r"vpbroadcastd ymm12, dword ptr [{x2} + \off + 4]",
                    "vpmaddubsw ymm13, ymm11, ymm7",
                    "vpmaddubsw ymm14, ymm12, ymm9",
                    "vpaddw ymm13, ymm13, ymm14",
                    "vpmaddwd ymm13, ymm13, ymm6",
                    "vpaddd ymm4, ymm4, ymm13",
                    "vpmaddubsw ymm13, ymm11, ymm8",
                    "vpmaddubsw ymm14, ymm12, ymm10",
                    "vpaddw ymm13, ymm13, ymm14",
                    "vpmaddwd ymm13, ymm13, ymm6",
                    "vpaddd ymm5, ymm5, ymm13",
                    ".endr",
                    weights = in(reg) strip.add(g * GROUP * 16),
                    x0 = in(reg) xq0.add(g * GROUP),
                    x1 = in(reg) xq1.add(g * GROUP),
                    x2 = in(reg) xq2.add(g * GROUP),
                    in("ymm6") _mm256_set1_epi16(1),
                    inout("ymm0") i00,
                    inout("ymm1") i01,
                    inout("ymm2") i10,
                    inout("ymm3") i11,
                    inout("ymm4") i20,
                    inout("ymm5") i21,
                    out("ymm7") _,
                    out("ymm8") _,
                    out("ymm9") _,
                    out("ymm10") _,
                    out("ymm11") _,
                    out("ymm12") _,
                    out("ymm13") _,
                    out("ymm14") _,
                    options(pure, readonly, nostack, preserves_flags),
                );
            } else {
                // Fold one weight load into maddubs to keep the ones vector in
                // ymm6 across all 48 maddwd instructions. This uses 10 YMM
                // registers here and leaves six for the floating accumulators.
                std::arch::asm!(
                    ".irp off, 0, 4, 8, 12, 16, 20, 24, 28",
                    r"vmovdqu ymm7, [{weights} + 16 * \off + 32]",
                    r"vpbroadcastd ymm8, dword ptr [{x0} + \off]",
                    r"vpmaddubsw ymm9, ymm8, ymmword ptr [{weights} + 16 * \off]",
                    "vpmaddwd ymm9, ymm9, ymm6",
                    "vpaddd ymm0, ymm0, ymm9",
                    "vpmaddubsw ymm9, ymm8, ymm7",
                    "vpmaddwd ymm9, ymm9, ymm6",
                    "vpaddd ymm1, ymm1, ymm9",
                    r"vpbroadcastd ymm8, dword ptr [{x1} + \off]",
                    r"vpmaddubsw ymm9, ymm8, ymmword ptr [{weights} + 16 * \off]",
                    "vpmaddwd ymm9, ymm9, ymm6",
                    "vpaddd ymm2, ymm2, ymm9",
                    "vpmaddubsw ymm9, ymm8, ymm7",
                    "vpmaddwd ymm9, ymm9, ymm6",
                    "vpaddd ymm3, ymm3, ymm9",
                    r"vpbroadcastd ymm8, dword ptr [{x2} + \off]",
                    r"vpmaddubsw ymm9, ymm8, ymmword ptr [{weights} + 16 * \off]",
                    "vpmaddwd ymm9, ymm9, ymm6",
                    "vpaddd ymm4, ymm4, ymm9",
                    "vpmaddubsw ymm9, ymm8, ymm7",
                    "vpmaddwd ymm9, ymm9, ymm6",
                    "vpaddd ymm5, ymm5, ymm9",
                    ".endr",
                    weights = in(reg) strip.add(g * GROUP * 16),
                    x0 = in(reg) xq0.add(g * GROUP),
                    x1 = in(reg) xq1.add(g * GROUP),
                    x2 = in(reg) xq2.add(g * GROUP),
                    in("ymm6") _mm256_set1_epi16(1),
                    inout("ymm0") i00,
                    inout("ymm1") i01,
                    inout("ymm2") i10,
                    inout("ymm3") i11,
                    inout("ymm4") i20,
                    inout("ymm5") i21,
                    out("ymm7") _,
                    out("ymm8") _,
                    out("ymm9") _,
                    options(pure, readonly, nostack, preserves_flags),
                );
            }
            let sx0 = _mm256_set1_ps(*xs0.add(g));
            f00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i00), sx0, f00);
            f01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i01), sx0, f01);
            let sx1 = _mm256_set1_ps(*xs1.add(g));
            f10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i10), sx1, f10);
            f11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i11), sx1, f11);
            let sx2 = _mm256_set1_ps(*xs2.add(g));
            f20 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i20), sx2, f20);
            f21 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i21), sx2, f21);
        }
        if PARTIAL && g_end < a.groups {
            _mm256_storeu_ps(carry, f00);
            _mm256_storeu_ps(carry.add(8), f01);
            _mm256_storeu_ps(carry.add(16), f10);
            _mm256_storeu_ps(carry.add(24), f11);
            _mm256_storeu_ps(carry.add(32), f20);
            _mm256_storeu_ps(carry.add(40), f21);
            return;
        }
        if j + 16 <= n {
            let sc0 = _mm256_loadu_ps(scales.add(j));
            let sc1 = _mm256_loadu_ps(scales.add(j + 8));
            let (b0, b1) = if bp.is_null() {
                (_mm256_setzero_ps(), _mm256_setzero_ps())
            } else {
                (_mm256_loadu_ps(bp.add(j)), _mm256_loadu_ps(bp.add(j + 8)))
            };
            let yp0 = y.add(i * n + j);
            store_reg_pair_avx2(f00, f01, sc0, sc1, b0, b1, yp0, accumulate);
            store_reg_pair_avx2(f10, f11, sc0, sc1, b0, b1, yp0.add(n), accumulate);
            store_reg_pair_avx2(f20, f21, sc0, sc1, b0, b1, yp0.add(2 * n), accumulate);
        } else {
            let mut tile = [[0f32; 16]; 3];
            _mm256_storeu_ps(tile[0].as_mut_ptr(), f00);
            _mm256_storeu_ps(tile[0].as_mut_ptr().add(8), f01);
            _mm256_storeu_ps(tile[1].as_mut_ptr(), f10);
            _mm256_storeu_ps(tile[1].as_mut_ptr().add(8), f11);
            _mm256_storeu_ps(tile[2].as_mut_ptr(), f20);
            _mm256_storeu_ps(tile[2].as_mut_ptr().add(8), f21);
            store_tile(&tile, scales, bp, y, i, j, n, accumulate);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_team_respects_pool_and_load_limits() {
        use sweet_engine::system_load::LoadState;
        for (high_cpu, high_memory, single, batch) in [
            (false, false, 6, 8),
            (true, false, 2, 2),
            (false, true, 4, 4),
            (true, true, 1, 1),
        ] {
            let load = LoadState {
                high_cpu,
                high_memory,
            };
            for n in 1..=8 {
                assert_eq!(team_limit(1, n, load), n.min(single));
                assert_eq!(team_limit(12, n, load), n.min(batch));
            }
        }
    }

    type Kernel = unsafe fn(&Product<Q8Matrix>, *mut f32, std::ops::Range<usize>);

    /// Every integer kernel this CPU can run, the portable one included.
    fn kernels() -> Vec<(&'static str, Kernel)> {
        let mut all: Vec<(&'static str, Kernel)> = vec![("generic", matmul_q8_generic)];
        #[cfg(target_arch = "x86_64")]
        if has_avx512vnni() {
            all.push(("avx512-vnni", matmul_q8_avx512vnni));
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if has_avxvnni() {
            all.push(("avx-vnni", matmul_q8_avxvnni));
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if has_avx2_fma() {
            all.push(("avx2", matmul_q8_avx2));
        }
        // The 128-bit builds for this level, at least SSE2.
        #[cfg(target_arch = "x86_64")]
        all.push(("sse", sse::matmul_q8));
        #[cfg(target_arch = "aarch64")]
        {
            all.push(("neon", matmul_q8_neon));
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                all.push(("neon-dotprod", matmul_q8_dotprod));
            }
        }
        all
    }

    fn test_matrix(m: usize, k: usize, n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        // Includes an outlier column of activations, as in GPT-2.
        let x = (0..m * k)
            .map(|i| {
                let v = ((i * 7 % 13) as f32 - 6.0) / 7.0;
                if i % k == 5 { v * 40.0 } else { v }
            })
            .collect();
        let w = (0..k * n)
            .map(|i| ((i * 11 % 17) as f32 - 8.0) / 9.0)
            .collect();
        let b = (0..n).map(|i| ((i * 5 % 11) as f32 - 5.0) / 10.0).collect();
        (x, w, b)
    }

    // The row counts cover every tile height. k = 65 and 200 leave a partial
    // group; n = 37 and 300 leave a partial strip.
    const SHAPES: [(usize, usize, usize); 8] = [
        (1, 1, 37),
        (1, 64, 37),
        (2, 65, 37),
        (3, 128, 16),
        (4, 200, 37),
        (7, 64, 48),
        (13, 130, 37),
        // Large enough to split across workers.
        (5, 512, 300),
    ];

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn avx2_offset_cancels_at_extremes_across_group_blocks() {
        if !has_avx2_fma() {
            return;
        }
        // Exercise both row tiles, a partial output strip, the split K loop
        // and a padded final group even on VNNI hosts with qmax=127.
        let (m, k, n) = (9, 65 * GROUP + 1, 51);
        let w: Vec<f32> = (0..k * n)
            .map(|i| {
                // Give the low and high eight columns opposite weight sums.
                if (i % n / 8 + i / n / GROUP) % 2 == 0 {
                    127.0
                } else {
                    -127.0
                }
            })
            .collect();
        let q = Q8Matrix::from_f32(&w, k, n);
        let mut a = QuantizedRows::default();
        a.quantize(&vec![0.0; m * k], m, k);
        a.qmax = 63;
        a.scales.fill(1.0);
        for (i, row) in a.q.chunks_mut(a.k_pad).enumerate() {
            row[..k].fill([-63, 0, 63][i % 3]);
        }
        let mut actual = vec![0.0; m * n];
        let mut expected = actual.clone();
        // SAFETY: feature check above and buffers cover all rows and columns.
        unsafe {
            matmul_q8_generic(
                &Product {
                    act: &a,
                    w: &q,
                    bias: None,
                    rows: m,
                    accumulate: false,
                },
                expected.as_mut_ptr(),
                0..q.n_blocks,
            );
            matmul_q8_avx2(
                &Product {
                    act: &a,
                    w: &q,
                    bias: None,
                    rows: m,
                    accumulate: false,
                },
                actual.as_mut_ptr(),
                0..q.n_blocks,
            );
        }
        assert_eq!(actual, expected);
        // Force the single-row two-strip kernel even on VNNI hosts.
        actual.fill(f32::NAN);
        // SAFETY: same feature check and buffers as above, using only row 0.
        unsafe {
            matmul_q8_avx2(
                &Product {
                    act: &a,
                    w: &q,
                    bias: None,
                    rows: 1,
                    accumulate: false,
                },
                actual.as_mut_ptr(),
                0..q.n_blocks,
            );
        }
        assert_eq!(actual[..n], expected[..n]);
        a.shifted = true;
        for v in &mut a.q {
            *v = v.wrapping_add(64);
        }
        for rows in 4..=m {
            actual.fill(f32::NAN);
            // SAFETY: same AVX2 check and buffers as above, with fewer rows.
            unsafe {
                matmul_q8_avx2(
                    &Product {
                        act: &a,
                        w: &q,
                        bias: None,
                        rows,
                        accumulate: false,
                    },
                    actual.as_mut_ptr(),
                    0..q.n_blocks,
                );
            }
            assert_eq!(actual[..rows * n], expected[..rows * n]);
        }
    }

    #[test]
    fn q8_kernels_match_the_integer_reference() {
        for (m, k, n) in SHAPES {
            let (x, w, b) = test_matrix(m, k, n);
            let q = Q8Matrix::from_f32(&w, k, n);
            let mut a = QuantizedRows::default();
            a.quantize(&x, m, k);
            let reference = |i: usize, j: usize| -> f64 {
                let (xq, xs) = a.row(i);
                let mut sum = 0f64;
                for (g, &sx) in xs.iter().enumerate() {
                    let dot: i64 = (g * GROUP..((g + 1) * GROUP).min(k))
                        .map(|kk| i64::from(xq[kk]) * i64::from(q.weight(kk, j)))
                        .sum();
                    sum += dot as f64 * f64::from(sx);
                }
                sum * f64::from(q.scales()[j])
            };
            for (name, kernel) in kernels() {
                let mut y = vec![1.0f32; m * n];
                let mut yb = vec![99.0f32; m * n];
                unsafe {
                    let product = Product {
                        act: &a,
                        w: &q,
                        bias: None,
                        rows: m,
                        accumulate: true,
                    };
                    kernel(&product, y.as_mut_ptr(), 0..q.n_blocks);
                    let product = Product {
                        bias: Some(&b),
                        accumulate: false,
                        ..product
                    };
                    kernel(&product, yb.as_mut_ptr(), 0..q.n_blocks);
                }
                for i in 0..m {
                    for j in 0..n {
                        let want = reference(i, j);
                        let tolerance = 1e-5 * (1.0 + want.abs());
                        let got = f64::from(y[i * n + j]) - 1.0;
                        assert!(
                            (got - want).abs() < tolerance,
                            "{name} {m}x{k}x{n} {i},{j}: {got} vs {want}"
                        );
                        let got = f64::from(yb[i * n + j]) - f64::from(b[j]);
                        assert!(
                            (got - want).abs() < tolerance,
                            "{name} bias {m}x{k}x{n} {i},{j}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn tiled_projection_matches_separate_projection_and_gelu() {
        if !has_avx2_fma() {
            return;
        }
        for m in [1, 3, 4, 7, 12, 25] {
            check_tiled_projection(m, false);
            if activation_qmax() == 63 {
                check_tiled_projection(m, true);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn check_tiled_projection(m: usize, shift: bool) {
        let (k, n) = (128, 96);
        let (x, w, b) = test_matrix(m, k, n);
        let mut a = QuantizedRows::default();
        a.quantize(&x, m, k);
        let w = WeightMatrix::Q8(Q8Matrix::from_f32(&w, k, n));
        let p = Product {
            act: &a,
            w: &w,
            bias: Some(&b),
            rows: m,
            accumulate: false,
        };
        let mut fp = vec![0.0; m * n];
        let mut other = fp.clone();
        let mut q = vec![0; m * n];
        let mut scales = vec![0.0; m * n / GROUP];
        let mut q2 = q.clone();
        let mut s2 = scales.clone();
        let counter = std::sync::atomic::AtomicUsize::new(0);
        unsafe {
            assert!(project_gelu_tiles(
                p,
                fp.as_mut_ptr(),
                q.as_mut_ptr(),
                scales.as_mut_ptr(),
                shift,
                &counter
            ));
            let WeightMatrix::Q8(weights) = &w else {
                unreachable!()
            };
            matmul_q8_blocks(&p.with(weights), other.as_mut_ptr(), 0..n / 16);
            quantize_gelu_team(
                other.as_mut_ptr(),
                n,
                n,
                n / GROUP,
                q2.as_mut_ptr(),
                s2.as_mut_ptr(),
                0,
                m,
                shift,
            );
        }
        assert_eq!(q, q2);
        assert_eq!(scales, s2);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gelu_worker_splits_match_individual_rows() {
        for (active, k) in [(1, GROUP), (1, 3072), (5, 3 * GROUP), (5, 77)] {
            let groups = k.div_ceil(GROUP);
            let padded = groups * GROUP;
            let (mut src, _, _) = test_matrix(active, k, 1);
            src[..GROUP].fill(0.0);
            for shift in [false, true] {
                if shift && activation_qmax() > 63 {
                    continue;
                }
                let mut reference = src.clone();
                let mut expected = vec![0; active * padded];
                let mut scales = vec![0.0; active * groups];
                // SAFETY: the buffers cover all rows, including padding.
                unsafe {
                    quantize_gelu_team(
                        reference.as_mut_ptr(),
                        k,
                        padded,
                        groups,
                        expected.as_mut_ptr(),
                        scales.as_mut_ptr(),
                        0,
                        active,
                        shift,
                    );
                }
                for threads in [1, 4, 7] {
                    let mut input = src.clone();
                    let mut got = vec![0; active * padded];
                    let mut actual_scales = vec![f32::NAN; active * groups];
                    for tid in 0..threads {
                        // SAFETY: each worker gets its own disjoint part of these buffers.
                        unsafe {
                            quantize_gelu_groups_team(
                                input.as_mut_ptr(),
                                k,
                                padded,
                                groups,
                                got.as_mut_ptr(),
                                actual_scales.as_mut_ptr(),
                                active,
                                shift,
                                tid,
                                threads,
                            );
                        }
                    }
                    assert_eq!(got, expected);
                    assert_eq!(actual_scales, scales);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn wide_projections_match_avx2_bit_for_bit() {
        use std::arch::is_x86_feature_detected as has;
        if !(has_avx2_fma() && has!("avx512f") && has!("avx512bw")) {
            return;
        }
        // Exercise every tail after a full tile, with nonzero initial
        // outputs, a partial group and an incomplete final weight strip.
        for m in 4..=16 {
            let (k, n) = (99, 37);
            let (x, weights, b) = test_matrix(m, k, n);
            let w = Q8Matrix::from_f32(&weights, k, n);
            let mut a = QuantizedRows::default();
            a.quantize(&x, m, k);
            for narrow in [false, true] {
                if narrow {
                    for v in &mut a.q {
                        *v = (*v).clamp(-63, 63) + 64;
                    }
                    a.shifted = true;
                    a.qmax = 63;
                } else if !has_avx512vnni() {
                    continue;
                }
                for (bias, accumulate) in [(None, false), (Some(b.as_slice()), true)] {
                    let product = Product {
                        act: &a,
                        w: &w,
                        bias,
                        rows: m,
                        accumulate,
                    };
                    let mut want = vec![0.125; m * n];
                    let mut got = want.clone();
                    // SAFETY: both kernels have the required features and
                    // both buffers cover all rows and output columns.
                    unsafe {
                        matmul_q8_avx2(&product, want.as_mut_ptr(), 0..w.n_blocks);
                        if narrow {
                            matmul_q8_avx512bw(&product, got.as_mut_ptr(), 0..w.n_blocks);
                        } else {
                            matmul_q8_avx512vnni(&product, got.as_mut_ptr(), 0..w.n_blocks);
                        }
                    }
                    assert_eq!(want, got, "rows={m}, narrow={narrow}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn paired_dot_checks_each_lane_and_preserves_extreme_products() {
        if !has_sse41() {
            return;
        }
        let check = |group: &[i8; GROUP * 16]| {
            // SAFETY: the SSE4.1 level requires both SSE4.1 and SSSE3.
            let ok = unsafe { sse::pairable_group(group) };
            if has_avx2_fma() {
                assert_eq!(ok, unsafe { pairable_group(group) });
            }
            ok
        };
        // One unsafe lane must veto the whole group, including when all
        // other lanes are zero. Exercise both halves of every weight load.
        for sign in [-1i8, 1] {
            for offset in (0..GROUP * 16).step_by(128) {
                for lane in (0..64).step_by(2) {
                    let mut group = [0i8; GROUP * 16];
                    let i = offset + lane;
                    group[i] = sign * 127;
                    group[i + 1] = sign * 127;
                    group[i + 64] = sign * 4;
                    assert!(check(&group));
                    group[i + 65] = sign;
                    assert!(!check(&group));
                }
            }
        }
        // Cross every mask word and end in a partial panel and strip.
        let (m, k, n) = (15, 98 * GROUP, 23);
        let mut weights = vec![0.0; k * n];
        for g in 0..98 {
            for col in 0..n {
                let sign = if (col + g / 2) % 2 == 0 { 1.0 } else { -1.0 };
                let base = (g * GROUP + (g % 4) * 8 + (g / 4 % 2) * 2) * n + col;
                weights[base] = sign * 127.0;
                weights[base + n] = sign * 127.0;
                // 127 + 127 + 4 fits, but adding 5 can overflow.
                weights[base + 4 * n] = sign * (4 + g % 2) as f32;
            }
        }
        let w = Q8Matrix::from_f32(&weights, k, n);
        for jb in 0..w.n_blocks {
            let mask = w.pair_mask(jb, check);
            assert_eq!(mask, [0x55555555, 0x55555555, 0x55555555, 1]);
        }
        let mut a = QuantizedRows::default();
        a.quantize(&vec![0.0; m * k], m, k);
        a.scales.fill(1.0);
        a.qmax = 63;
        for (i, row) in a.q.chunks_mut(k).enumerate() {
            row.fill([-63, 0, 63][i % 3]);
        }
        let mut expected = vec![0.0; m * n];
        let mut actual = expected.clone();
        // SAFETY: the buffers cover every row and column.
        unsafe {
            matmul_q8_generic(
                &Product {
                    act: &a,
                    w: &w,
                    bias: None,
                    rows: m,
                    accumulate: false,
                },
                expected.as_mut_ptr(),
                0..w.n_blocks,
            );
        }
        shift_i8_slice(&mut a.q);
        a.shifted = true;
        for rows in [2, m] {
            let product = Product {
                act: &a,
                w: &w,
                bias: None,
                rows,
                accumulate: false,
            };
            // SAFETY: same buffers, with at most m rows and features checked above.
            unsafe { sse::matmul_q8(&product, actual.as_mut_ptr(), 0..w.n_blocks) };
            assert_eq!(expected[..rows * n], actual[..rows * n]);
            if has_avx2_fma() {
                actual.fill(f32::NAN);
                unsafe { matmul_q8_avx2(&product, actual.as_mut_ptr(), 0..w.n_blocks) };
                assert_eq!(expected[..rows * n], actual[..rows * n]);
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn q8_shifted_kernels_match_generic() {
        if !has_avx2_fma() {
            return;
        }
        for m in (1..=15).chain([25, 49]) {
            for (k, n) in [(64, 37), (128, 64), (768, 48), (2051, 17), (3072, 32)] {
                let (x, w, b) = test_matrix(m, k, n);
                let q = Q8Matrix::from_f32(&w, k, n);
                let mut a = QuantizedRows::default();
                a.quantize(&x, m, k);
                a.qmax = 63;
                for v in &mut a.q {
                    *v /= 2;
                }
                for accumulate in [false, true] {
                    for use_bias in [false, true] {
                        let bias = use_bias.then_some(b.as_slice());
                        let mut expected = vec![1.5f32; m * n];
                        let mut actual = expected.clone();
                        unsafe {
                            matmul_q8_generic(
                                &Product {
                                    act: &a,
                                    w: &q,
                                    bias,
                                    rows: m,
                                    accumulate,
                                },
                                expected.as_mut_ptr(),
                                0..q.n_blocks,
                            );
                        }
                        for v in &mut a.q {
                            *v = v.wrapping_add(64);
                        }
                        a.shifted = true;
                        unsafe {
                            matmul_q8_avx2(
                                &Product {
                                    act: &a,
                                    w: &q,
                                    bias,
                                    rows: m,
                                    accumulate,
                                },
                                actual.as_mut_ptr(),
                                0..q.n_blocks,
                            );
                        }
                        a.shifted = false;
                        for v in &mut a.q {
                            *v = v.wrapping_sub(64);
                        }
                        for idx in 0..m * n {
                            let diff = (actual[idx] - expected[idx]).abs();
                            let tol = 1e-4 * (1.0 + expected[idx].abs());
                            assert!(
                                diff <= tol,
                                "m={m} k={k} n={n} acc={accumulate} bias={use_bias} idx={idx}: got {} vs want {}",
                                actual[idx],
                                expected[idx]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn q8_matmul_stays_close_to_the_float_product() {
        for (m, k, n) in SHAPES {
            let (x, w, b) = test_matrix(m, k, n);
            let q = Q8Matrix::from_f32(&w, k, n);
            let mut y = vec![0f32; m * n];
            matmul_q8_bias(&x, &q, Some(&b), &mut y, m, false);
            for i in 0..m {
                let row = &x[i * k..(i + 1) * k];
                let norm: f32 = row.iter().map(|v| v.abs()).sum();
                for j in 0..n {
                    let exact: f32 = b[j] + (0..k).map(|kk| row[kk] * w[kk * n + j]).sum::<f32>();
                    // Each weight and activation is off by at most half a step.
                    assert!(
                        (y[i * n + j] - exact).abs() < 0.02 * norm,
                        "{m}x{k}x{n} {i},{j}"
                    );
                }
            }
        }
    }

    #[test]
    fn simd_kernels_match_scalar_reference() {
        let a: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
        let bv: Vec<f32> = (0..64).map(|i| ((i * 3 % 19) as f32 - 9.0) * 0.2).collect();
        let want_dot: f32 = a.iter().zip(&bv).map(|(p, q)| p * q).sum();
        assert!((dot_f32(&a, &bv) - want_dot).abs() < 1e-4);
        let mut out = a.clone();
        axpy_f32(&mut out, &bv, 0.75);
        for i in 0..64 {
            assert!((out[i] - (a[i] + 0.75 * bv[i])).abs() < 1e-5);
        }

        // Verify SIMD GELU, log_normalizer, and layer_norm against scalar reference.
        let mut g: Vec<f32> = (-20..=20).map(|i| i as f32 * 0.4).collect();
        let g_orig = g.clone();
        gelu_f32(&mut g);
        for (&x, &y) in g_orig.iter().zip(&g) {
            let expected = 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh());
            assert!((y - expected).abs() < 2e-5, "gelu({x}): {y} vs {expected}");
        }

        let logits: Vec<f32> = (0..137)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.35)
            .collect();
        let (mx, lse) = log_normalizer_f32(&logits);
        let ref_mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let ref_lse: f32 = logits.iter().map(|v| (v - ref_mx).exp()).sum::<f32>().ln();
        assert!((mx - ref_mx).abs() < 1e-6);
        assert!((lse - ref_lse).abs() < 2e-5, "lse: {lse} vs {ref_lse}");

        let w_ln: Vec<f32> = (0..67).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let b_ln: Vec<f32> = (0..67).map(|i| -0.3 + (i % 5) as f32 * 0.15).collect();
        let x_ln: Vec<f32> = (0..67 * 2)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.25)
            .collect();
        let mut out_ln = vec![0f32; x_ln.len()];
        layer_norm_f32(&x_ln, &w_ln, &b_ln, 1e-5, &mut out_ln);
        for row in 0..2 {
            let xr = &x_ln[row * 67..(row + 1) * 67];
            let or = &out_ln[row * 67..(row + 1) * 67];
            let mean = xr.iter().sum::<f32>() / 67.0;
            let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 67.0;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for i in 0..67 {
                let want = (xr[i] - mean) * inv * w_ln[i] + b_ln[i];
                assert!(
                    (or[i] - want).abs() < 1e-4,
                    "ln[{row},{i}]: {} vs {want}",
                    or[i]
                );
            }
        }

        // Verify RMSNorm, SwiGLU, and interleaved RoPE against scalar references.
        let mut out_rms = vec![0f32; 67];
        rms_norm_dispatch(&x_ln[..67], &w_ln, 1e-6, &mut out_rms);
        let ms = x_ln[..67].iter().map(|v| v * v).sum::<f32>() / 67.0;
        let inv_rms = 1.0 / (ms + 1e-6).sqrt();
        for i in 0..67 {
            let want = x_ln[i] * inv_rms * w_ln[i];
            assert!(
                (out_rms[i] - want).abs() < 1e-4,
                "rms[{i}]: {} vs {want}",
                out_rms[i]
            );
        }

        let mut sw_gate: Vec<f32> = (0..67).map(|i| (i as f32 - 33.0) * 0.2).collect();
        let sw_up: Vec<f32> = (0..67)
            .map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.15)
            .collect();
        let sw_orig = sw_gate.clone();
        swiglu_row_f32(&mut sw_gate, &sw_up);
        for i in 0..67 {
            let want = (sw_orig[i] / (1.0 + (-sw_orig[i]).exp())) * sw_up[i];
            assert!(
                (sw_gate[i] - want).abs() < 2e-5,
                "swiglu[{i}]: {} vs {want}",
                sw_gate[i]
            );
        }

        let mut rope_buf = vec![1.0f32, 0.0, 0.0, 1.0, 2.0, -1.0, 0.5, 0.5];
        let rope_orig = rope_buf.clone();
        apply_rope_interleaved_f32(&mut rope_buf, 2, 4, 4, 3, 10_000.0);
        for h in 0..2 {
            for p in 0..2 {
                let angle = 3.0f32 * 10_000.0f32.powf(-((2 * p) as f32) / 4.0);
                let (s, c) = angle.sin_cos();
                let x0 = rope_orig[h * 4 + 2 * p];
                let x1 = rope_orig[h * 4 + 2 * p + 1];
                assert!((rope_buf[h * 4 + 2 * p] - (x0 * c - x1 * s)).abs() < 1e-6);
                assert!((rope_buf[h * 4 + 2 * p + 1] - (x0 * s + x1 * c)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn drop_prefix_rows_matches_tail_quantization() {
        let (rows, k, start) = (6, 64, 2);
        let x: Vec<f32> = (0..rows * k)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.1)
            .collect();
        let w: Vec<f32> = (0..k).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..k).map(|i| -0.2 + (i % 5) as f32 * 0.05).collect();
        let mut full = QuantizedRows::default();
        full.quantize_layer_norm(&x, &w, &b, 1e-5, rows, k);
        full.drop_prefix_rows(start);

        let mut tail = QuantizedRows::default();
        tail.quantize_layer_norm(&x[start * k..], &w, &b, 1e-5, rows - start, k);

        assert_eq!(full.rows, tail.rows);
        assert_eq!(full.k_pad, tail.k_pad);
        assert_eq!(full.groups, tail.groups);
        for r in 0..tail.rows {
            assert_eq!(full.row(r), tail.row(r), "row {r}");
        }
    }

    #[test]
    fn team_barrier_synchronizes_subset_and_full_pool() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool_n = pool().current_num_threads();
        for want in [1, 2.min(pool_n), pool_n] {
            let phase1 = AtomicUsize::new(0);
            let phase2 = AtomicUsize::new(0);
            run_team(want, |tid, threads, barrier| {
                assert_eq!(threads, want);
                phase1.fetch_add(1, Ordering::Relaxed);
                barrier.wait();
                assert_eq!(phase1.load(Ordering::Acquire), want);
                if tid == 0 {
                    phase2.store(42, Ordering::Release);
                }
                barrier.wait();
                assert_eq!(phase2.load(Ordering::Acquire), 42);
            });
        }
    }

    #[test]
    fn team_barrier_publishes_every_phase_across_wraparound() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let barrier = TeamBarrier::new(4);
        let start = usize::MAX << 8;
        barrier.state.0.store(start, Ordering::Relaxed);
        barrier.released.store(start, Ordering::Relaxed);
        let counts = [const { AtomicUsize::new(0) }; 4];
        std::thread::scope(|scope| {
            for (tid, count) in counts.iter().enumerate() {
                let barrier = &barrier;
                let counts = &counts;
                scope.spawn(move || {
                    let mut guard = BarrierAbortGuard {
                        barrier,
                        armed: true,
                    };
                    for phase in 1..=512 {
                        if phase % 128 == tid {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        count.store(phase, Ordering::Relaxed);
                        barrier.wait();
                        for peer in counts {
                            assert_eq!(peer.load(Ordering::Relaxed), phase);
                        }
                        barrier.wait();
                    }
                    guard.armed = false;
                });
            }
        });
    }

    #[test]
    fn team_barrier_abort_unblocks_parked_peer() {
        let barrier = std::sync::Arc::new(TeamBarrier::new(2));
        let peer = std::sync::Arc::clone(&barrier);
        let handle = std::thread::spawn(move || {
            peer.wait();
        });
        std::thread::sleep(std::time::Duration::from_millis(2));
        barrier.abort();
        handle.join().expect("peer thread should unblock on abort");
    }
}
