//! 128-bit kernels for x86-64 CPUs without AVX2, down to the SSE2 every
//! x86-64 CPU has. Integer matmul uses SSE2 (`pmaddwd` on widened bytes),
//! SSSE3 (signed inputs), SSE4.1 (biased inputs), and the latter in VEX
//! encoding for CPUs with AVX such as Sandy Bridge and Ivy Bridge. The
//! float helpers need only SSE2. All follow the portable code's arithmetic
//! (no fused multiply-add), so the integer matmul gives the same results bit
//! for bit.
//!
//! Callers check [`super::has_sse2`] first.

use std::arch::x86_64::*;

use super::{GROUP, Product, Q8Matrix, QuantizedRows, activation_qmax, store_tile};

/// How the activation bytes reach `pmaddubsw`, whose first operand is
/// unsigned.
const SIGNED: u8 = 0;
/// Rows in `[-63, 63]`: add 64 to each byte, then take `64 * sum(w)` off.
const BIASED: u8 = 1;
/// Rows the model already moved up by 64 for the whole batch.
const SHIFTED: u8 = 2;

/// Rows per weight load. With 16 columns, two rows fill the 16 XMM
/// registers: eight sums, four weight vectors and the temporaries.
const ROWS: usize = 2;

// SSE4.1 equivalent of the AVX2 lane bounds. No AVX instructions
// are required to initialize the mask on an older processor.
#[target_feature(enable = "sse4.1,ssse3")]
pub(super) unsafe fn pairable_group(group: &[i8; GROUP * 16]) -> bool {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi8(1);
    let mut high = zero;
    for pair in group.as_chunks::<128>().0 {
        for i in [0, 16, 32, 48] {
            // SAFETY: both 16-byte reads fit within this 128-byte pair.
            let a = unsafe { _mm_loadu_si128(pair.as_ptr().add(i).cast()) };
            let b = unsafe { _mm_loadu_si128(pair.as_ptr().add(i + 64).cast()) };
            let pos = _mm_add_epi16(
                _mm_maddubs_epi16(one, _mm_max_epi8(a, zero)),
                _mm_maddubs_epi16(one, _mm_max_epi8(b, zero)),
            );
            let neg = _mm_add_epi16(
                _mm_maddubs_epi16(one, _mm_min_epi8(a, zero)),
                _mm_maddubs_epi16(one, _mm_min_epi8(b, zero)),
            );
            high = _mm_max_epi16(high, _mm_max_epi16(pos, _mm_sub_epi16(zero, neg)));
        }
    }
    _mm_movemask_epi8(_mm_cmpgt_epi16(high, _mm_set1_epi16(i16::MAX / 127))) == 0
}

/// Integer matmul over the 16-column weight strips `blocks`.
pub(super) unsafe fn matmul_q8(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    if super::has_avx() {
        unsafe { matmul_q8_avx(p, y, blocks) };
    } else if super::has_sse41() {
        unsafe { matmul_q8_sse(p, y, blocks) };
    } else if super::simd_level() == super::SimdLevel::Ssse3 {
        unsafe { matmul_q8_ssse3(p, y, blocks) };
    } else {
        unsafe { matmul_q8_sse2(p, y, blocks) };
    }
}

/// Sign transfer needs only SSSE3. Keep the signed, full-range inputs
/// previously used by the SSE2 fallback on Merom and similar CPUs.
#[target_feature(enable = "ssse3")]
unsafe fn matmul_q8_ssse3(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    debug_assert!(!p.act.shifted);
    unsafe { matmul_q8_mode::<SIGNED, false>(p, y, blocks) };
}

/// The kernel in legacy SSE encoding.
#[target_feature(enable = "ssse3,sse4.1")]
unsafe fn matmul_q8_sse(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    unsafe { matmul_q8_modes::<false>(p, y, blocks) };
}

/// The same kernel in VEX encoding: three-operand forms need no register
/// copies, and the float sums take 256-bit steps.
#[target_feature(enable = "avx,ssse3,sse4.1")]
unsafe fn matmul_q8_avx(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    unsafe { matmul_q8_modes::<true>(p, y, blocks) };
}

// The bodies below carry no target features of their own: they are always
// inlined into the two entry points above, and compiled for each.

#[inline(always)]
unsafe fn matmul_q8_modes<const WIDE: bool>(
    p: &Product<Q8Matrix>,
    y: *mut f32,
    blocks: std::ops::Range<usize>,
) {
    let (a, _, _, _, _) = p.parts();
    unsafe {
        if a.shifted {
            debug_assert!(a.qmax <= 63, "shifted rows need the narrow range");
            matmul_q8_mode::<SHIFTED, WIDE>(p, y, blocks);
        } else if a.qmax <= 63 {
            matmul_q8_mode::<BIASED, WIDE>(p, y, blocks);
        } else {
            matmul_q8_mode::<SIGNED, WIDE>(p, y, blocks);
        }
    }
}

#[inline(always)]
unsafe fn matmul_q8_mode<const MODE: u8, const WIDE: bool>(
    p: &Product<Q8Matrix>,
    y: *mut f32,
    blocks: std::ops::Range<usize>,
) {
    let (a, w, bp, m, accumulate) = p.parts();
    let qp = w.q().as_ptr();
    let sp = w.scales().as_ptr();
    let wsp = w.w_sum().as_ptr();
    for jb in blocks {
        let strip = unsafe { qp.add(jb * w.k_pad * 16) };
        let sums = unsafe { wsp.add(jb * 16 * a.groups) };
        let pair = if MODE != SIGNED && m >= ROWS {
            w.pair_mask(jb, |group| unsafe { pairable_group(group) })
        } else {
            [0; 4]
        };
        let j = jb * 16;
        let mut i = 0;
        while i + ROWS <= m {
            unsafe {
                micro_q8::<ROWS, MODE, WIDE>(
                    &pair, a, strip, sums, sp, bp, y, i, j, w.n, accumulate,
                )
            };
            i += ROWS;
        }
        while i < m {
            unsafe {
                micro_q8::<1, MODE, WIDE>(&pair, a, strip, sums, sp, bp, y, i, j, w.n, accumulate)
            };
            i += 1;
        }
    }
}

/// The kernel for SSE2 alone, without `pmaddubsw`: it widens bytes to 16
/// bits and multiplies with `pmaddwd`. Each step's sums for two adjacent
/// `k` pairs stay apart until the end of the group, where one shuffle and
/// one add per four columns join them. Rows are always signed here
/// ([`activation_qmax`] keeps `[-127, 127]` below SSE4.1).
#[target_feature(enable = "sse2")]
unsafe fn matmul_q8_sse2(p: &Product<Q8Matrix>, y: *mut f32, blocks: std::ops::Range<usize>) {
    let (a, w, bp, m, accumulate) = p.parts();
    debug_assert!(!a.shifted, "the SSE2 kernel needs signed rows");
    let qp = w.q().as_ptr();
    let sp = w.scales().as_ptr();
    for jb in blocks {
        let strip = unsafe { qp.add(jb * w.k_pad * 16) };
        let j = jb * 16;
        let mut i = 0;
        while i + 4 <= m {
            unsafe { micro_q8_sse2::<4>(a, strip, sp, bp, y, i, j, w.n, accumulate) };
            i += 4;
        }
        // Reuse each widened weight vector across the final rows too.
        unsafe {
            match m - i {
                3 => micro_q8_sse2::<3>(a, strip, sp, bp, y, i, j, w.n, accumulate),
                2 => micro_q8_sse2::<2>(a, strip, sp, bp, y, i, j, w.n, accumulate),
                1 => micro_q8_sse2::<1>(a, strip, sp, bp, y, i, j, w.n, accumulate),
                _ => {}
            }
        }
    }
}

/// Sign-extends the low and high eight bytes of `v` to 16 bits.
#[inline]
#[target_feature(enable = "sse2")]
fn widen(v: __m128i) -> [__m128i; 2] {
    [
        _mm_srai_epi16::<8>(_mm_unpacklo_epi8(v, v)),
        _mm_srai_epi16::<8>(_mm_unpackhi_epi8(v, v)),
    ]
}

/// `R` rows x 16 columns, eight columns at a time. The rows share each
/// widened weight vector, which costs more than the multiplies it feeds;
/// four rows beat two by a few percent even though their sums spill.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_sse2<const R: usize>(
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
    unsafe {
        let mut tile = Tile([[0f32; 16]; R]);
        let xq = a.q.as_ptr().add(i * a.k_pad);
        let xs = a.scales.as_ptr().add(i * a.groups);
        for g in 0..a.groups {
            // The group's 32 activations per row as 16-bit lanes, `k`
            // 0..8, 8..16, 16..24 and 24..32.
            let x: [[__m128i; 4]; R] = std::array::from_fn(|r| {
                let xp = xq.add(r * a.k_pad + g * GROUP) as *const __m128i;
                let [a, b] = widen(_mm_loadu_si128(xp));
                let [c, d] = widen(_mm_loadu_si128(xp.add(1)));
                [a, b, c, d]
            });
            let wg = strip.add(g * GROUP * 16) as *const __m128i;
            for half in 0..2 {
                // Per row, four vectors of (column, k pair) sums for
                // columns 0-1, 2-3, 4-5 and 6-7 of this half.
                let mut acc = [[_mm_setzero_si128(); 4]; R];
                macro_rules! step {
                    ($t:literal, $imm:literal) => {{
                        let wp = wg.add($t * 4 + half * 2);
                        let [w0, w1] = widen(_mm_loadu_si128(wp));
                        let [w2, w3] = widen(_mm_loadu_si128(wp.add(1)));
                        for (acc, x) in acc.iter_mut().zip(&x) {
                            // The step's four activations, twice.
                            let xv = _mm_shuffle_epi32::<$imm>(x[$t / 2]);
                            acc[0] = _mm_add_epi32(acc[0], _mm_madd_epi16(w0, xv));
                            acc[1] = _mm_add_epi32(acc[1], _mm_madd_epi16(w1, xv));
                            acc[2] = _mm_add_epi32(acc[2], _mm_madd_epi16(w2, xv));
                            acc[3] = _mm_add_epi32(acc[3], _mm_madd_epi16(w3, xv));
                        }
                    }};
                }
                const { assert!(GROUP == 32) };
                step!(0, 0x44);
                step!(1, 0xEE);
                step!(2, 0x44);
                step!(3, 0xEE);
                step!(4, 0x44);
                step!(5, 0xEE);
                step!(6, 0x44);
                step!(7, 0xEE);
                for (r, (row, acc)) in tile.0.iter_mut().zip(&acc).enumerate() {
                    let sx = _mm_set1_ps(*xs.add(r * a.groups + g));
                    let tp = row.as_mut_ptr().add(half * 8);
                    for q in 0..2 {
                        // [c0 lo, c0 hi, c1 lo, c1 hi] and the same for
                        // c2, c3 become [c0, c1, c2, c3].
                        let (lo, hi) = (
                            _mm_castsi128_ps(acc[2 * q]),
                            _mm_castsi128_ps(acc[2 * q + 1]),
                        );
                        let sum = _mm_add_epi32(
                            _mm_castps_si128(_mm_shuffle_ps::<0x88>(lo, hi)),
                            _mm_castps_si128(_mm_shuffle_ps::<0xDD>(lo, hi)),
                        );
                        let f = _mm_load_ps(tp.add(q * 4));
                        let f = _mm_add_ps(f, _mm_mul_ps(_mm_cvtepi32_ps(sum), sx));
                        _mm_store_ps(tp.add(q * 4), f);
                    }
                }
            }
        }
        if j + 16 <= n {
            for (r, row) in tile.0.iter().enumerate() {
                let yp = y.add((i + r) * n + j);
                for c in 0..4 {
                    let mut v = _mm_mul_ps(
                        _mm_load_ps(row.as_ptr().add(c * 4)),
                        _mm_loadu_ps(scales.add(j + c * 4)),
                    );
                    if !bp.is_null() {
                        v = _mm_add_ps(v, _mm_loadu_ps(bp.add(j + c * 4)));
                    }
                    if accumulate {
                        v = _mm_add_ps(_mm_loadu_ps(yp.add(c * 4)), v);
                    }
                    _mm_storeu_ps(yp.add(c * 4), v);
                }
            }
        } else {
            store_tile(&tile.0, scales, bp, y, i, j, n, accumulate);
        }
    }
}

/// Float sums of one `R x 16` tile, kept in memory between groups so the
/// integer loop has the XMM registers to itself.
#[repr(align(32))]
struct Tile<const R: usize>([[f32; 16]; R]);

/// `R` rows x 16 columns: four XMM integer sums per row and group, folded
/// into float sums with the group's activation scale.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8<const R: usize, const MODE: u8, const WIDE: bool>(
    pair: &super::PairMask,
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
) {
    unsafe {
        let ones = _mm_set1_epi16(1);
        let bias = _mm_set1_epi8(if MODE == BIASED { 64 } else { 0 });
        let mut tile = Tile([[0f32; 16]; R]);
        let xq = a.q.as_ptr().add(i * a.k_pad);
        let xs = a.scales.as_ptr().add(i * a.groups);
        for g in 0..a.groups {
            // The unsigned rows add 64 * sum(w) per column; start below it.
            let start: [__m128i; 4] = if MODE == SIGNED {
                [_mm_setzero_si128(); 4]
            } else {
                std::array::from_fn(|c| {
                    let ws = _mm_loadl_epi64(sums.add(g * 16 + c * 4).cast());
                    _mm_sub_epi32(
                        _mm_setzero_si128(),
                        _mm_slli_epi32::<6>(_mm_cvtepi16_epi32(ws)),
                    )
                })
            };
            let mut acc = [start; R];
            // A group's 32 activation bytes per row, in two loads; each step
            // broadcasts one 4-byte slice of them.
            let x: [[__m128i; 2]; R] = std::array::from_fn(|r| {
                let xp = xq.add(r * a.k_pad + g * GROUP) as *const __m128i;
                std::array::from_fn(|h| {
                    let v = _mm_loadu_si128(xp.add(h));
                    match MODE {
                        SIGNED => v,
                        _ => _mm_add_epi8(v, bias),
                    }
                })
            });
            let wg = strip.add(g * GROUP * 16) as *const __m128i;
            macro_rules! step {
                ($t:literal, $imm:literal) => {{
                    let wv: [__m128i; 4] =
                        std::array::from_fn(|c| _mm_loadu_si128(wg.add($t * 4 + c)));
                    for (acc, x) in acc.iter_mut().zip(&x) {
                        let xv = _mm_shuffle_epi32::<$imm>(x[$t / 4]);
                        if MODE == SIGNED {
                            let xa = _mm_abs_epi8(xv);
                            for (sum, &wc) in acc.iter_mut().zip(&wv) {
                                let prod = _mm_maddubs_epi16(xa, _mm_sign_epi8(wc, xv));
                                *sum = _mm_add_epi32(*sum, _mm_madd_epi16(prod, ones));
                            }
                        } else {
                            for (sum, &wc) in acc.iter_mut().zip(&wv) {
                                let prod = _mm_maddubs_epi16(xv, wc);
                                *sum = _mm_add_epi32(*sum, _mm_madd_epi16(prod, ones));
                            }
                        }
                    }
                }};
            }
            const { assert!(GROUP == 32) };
            if MODE != SIGNED && g < 128 && pair[g / 32] & (1 << (g % 32)) != 0 {
                // Each exact i16 sum needs only one widening multiply-add.
                macro_rules! paired {
                    ($t:literal, $lo:literal, $hi:literal) => {{
                        for c in 0..4 {
                            let w0 = _mm_loadu_si128(wg.add($t * 4 + c));
                            let w1 = _mm_loadu_si128(wg.add($t * 4 + 4 + c));
                            for (acc, x) in acc.iter_mut().zip(&x) {
                                let lo = _mm_shuffle_epi32::<$lo>(x[$t / 4]);
                                let hi = _mm_shuffle_epi32::<$hi>(x[$t / 4]);
                                let sums = _mm_add_epi16(
                                    _mm_maddubs_epi16(lo, w0),
                                    _mm_maddubs_epi16(hi, w1),
                                );
                                acc[c] = _mm_add_epi32(acc[c], _mm_madd_epi16(sums, ones));
                            }
                        }
                    }};
                }
                paired!(0, 0x00, 0x55);
                paired!(2, 0xAA, 0xFF);
                paired!(4, 0x00, 0x55);
                paired!(6, 0xAA, 0xFF);
            } else {
                step!(0, 0x00);
                step!(1, 0x55);
                step!(2, 0xAA);
                step!(3, 0xFF);
                step!(4, 0x00);
                step!(5, 0x55);
                step!(6, 0xAA);
                step!(7, 0xFF);
            }
            for (r, (row, acc)) in tile.0.iter_mut().zip(&acc).enumerate() {
                let tp = row.as_mut_ptr();
                if WIDE {
                    // Same per-lane conversion, product and sum as below.
                    let sx = _mm256_set1_ps(*xs.add(r * a.groups + g));
                    for h in 0..2 {
                        let ac = _mm256_set_m128i(acc[2 * h + 1], acc[2 * h]);
                        let f = _mm256_load_ps(tp.add(h * 8));
                        let f = _mm256_add_ps(f, _mm256_mul_ps(_mm256_cvtepi32_ps(ac), sx));
                        _mm256_store_ps(tp.add(h * 8), f);
                    }
                } else {
                    let sx = _mm_set1_ps(*xs.add(r * a.groups + g));
                    for (c, &ac) in acc.iter().enumerate() {
                        let f = _mm_load_ps(tp.add(c * 4));
                        let f = _mm_add_ps(f, _mm_mul_ps(_mm_cvtepi32_ps(ac), sx));
                        _mm_store_ps(tp.add(c * 4), f);
                    }
                }
            }
        }
        if j + 16 <= n {
            for (r, row) in tile.0.iter().enumerate() {
                let yp = y.add((i + r) * n + j);
                for c in 0..4 {
                    let mut v = _mm_mul_ps(
                        _mm_load_ps(row.as_ptr().add(c * 4)),
                        _mm_loadu_ps(scales.add(j + c * 4)),
                    );
                    if !bp.is_null() {
                        v = _mm_add_ps(v, _mm_loadu_ps(bp.add(j + c * 4)));
                    }
                    if accumulate {
                        v = _mm_add_ps(_mm_loadu_ps(yp.add(c * 4)), v);
                    }
                    _mm_storeu_ps(yp.add(c * 4), v);
                }
            }
        } else {
            store_tile(&tile.0, scales, bp, y, i, j, n, accumulate);
        }
    }
}

#[inline]
#[target_feature(enable = "sse2")]
fn hsum(v: __m128) -> f32 {
    let pairs = _mm_add_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps::<1>(pairs, pairs)))
}

#[inline]
#[target_feature(enable = "sse2")]
fn hmax(v: __m128) -> f32 {
    let pairs = _mm_max_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_max_ss(pairs, _mm_shuffle_ps::<1>(pairs, pairs)))
}

/// Quantizes rows of `x` (`[m, k]`) to int8 groups of [`GROUP`] like the
/// portable `quantize_rows`, with the same round-half-to-even.
#[target_feature(enable = "sse2")]
pub(super) unsafe fn quantize_rows<const GELU: bool>(
    x: &[f32],
    m: usize,
    k: usize,
    k_pad: usize,
    q: &mut [i8],
    scales: &mut [f32],
    shift: bool,
) {
    // Fused callers supply whole groups. Other callers can have a short tail.
    debug_assert!(!GELU || k.is_multiple_of(GROUP));
    let bias: i8 = if shift { 64 } else { 0 };
    let offset = _mm_set1_epi8(bias);
    let groups = k_pad / GROUP;
    let qmax = f32::from(activation_qmax());
    let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let pos = _mm_set1_ps(qmax);
    let neg = _mm_set1_ps(-qmax);
    for i in 0..m {
        for g in 0..groups {
            let lo = g * GROUP;
            if lo >= k {
                break;
            }
            let hi = (lo + GROUP).min(k);
            let dst = &mut q[i * k_pad + lo..i * k_pad + lo + GROUP];
            if hi - lo < GROUP {
                let src = &x[i * k + lo..i * k + hi];
                let max_abs = src.iter().fold(0f32, |a, v| a.max(v.abs()));
                if !(max_abs > 0.0 && max_abs.is_finite()) {
                    scales[i * groups + g] = 0.0;
                    dst.fill(bias);
                    continue;
                }
                scales[i * groups + g] = max_abs / qmax;
                let inv = qmax / max_abs;
                for (d, &v) in dst.iter_mut().zip(src) {
                    *d = ((v * inv).round_ties_even().clamp(-qmax, qmax) as i8).wrapping_add(bias);
                }
                dst[hi - lo..].fill(bias);
                continue;
            }
            unsafe {
                let sp = x.as_ptr().add(i * k + lo);
                let v: [__m128; 8] = std::array::from_fn(|c| {
                    let x = _mm_loadu_ps(sp.add(c * 4));
                    if GELU { gelu4(x) } else { x }
                });
                let mut mv = _mm_and_ps(v[0], abs_mask);
                for &vc in &v[1..] {
                    mv = _mm_max_ps(mv, _mm_and_ps(vc, abs_mask));
                }
                let max_abs = hmax(mv);
                if !(max_abs > 0.0 && max_abs.is_finite()) {
                    scales[i * groups + g] = 0.0;
                    dst.fill(bias);
                    continue;
                }
                scales[i * groups + g] = max_abs / qmax;
                let inv = _mm_set1_ps(qmax / max_abs);
                // `cvtps` rounds half to even under the default MXCSR.
                let cvt = |v: __m128| {
                    _mm_cvtps_epi32(_mm_max_ps(_mm_min_ps(_mm_mul_ps(v, inv), pos), neg))
                };
                let dp = dst.as_mut_ptr() as *mut __m128i;
                for half in 0..2 {
                    let c = half * 4;
                    let s01 = _mm_packs_epi32(cvt(v[c]), cvt(v[c + 1]));
                    let s23 = _mm_packs_epi32(cvt(v[c + 2]), cvt(v[c + 3]));
                    _mm_storeu_si128(
                        dp.add(half),
                        _mm_add_epi8(_mm_packs_epi16(s01, s23), offset),
                    );
                }
            }
        }
    }
}

/// `sum_i a[i] * b[i]` for slices of equal length.
#[target_feature(enable = "sse2")]
pub(super) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut s0 = _mm_setzero_ps();
    let mut s1 = _mm_setzero_ps();
    let mut i = 0;
    unsafe {
        while i + 8 <= n {
            s0 = _mm_add_ps(
                s0,
                _mm_mul_ps(_mm_loadu_ps(ap.add(i)), _mm_loadu_ps(bp.add(i))),
            );
            s1 = _mm_add_ps(
                s1,
                _mm_mul_ps(_mm_loadu_ps(ap.add(i + 4)), _mm_loadu_ps(bp.add(i + 4))),
            );
            i += 8;
        }
        if i + 4 <= n {
            s0 = _mm_add_ps(
                s0,
                _mm_mul_ps(_mm_loadu_ps(ap.add(i)), _mm_loadu_ps(bp.add(i))),
            );
            i += 4;
        }
        let mut sum = hsum(_mm_add_ps(s0, s1));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }
}

/// `out[i] += w * v[i]`
#[target_feature(enable = "sse2")]
pub(super) unsafe fn axpy(out: &mut [f32], v: &[f32], w: f32) {
    let n = out.len().min(v.len());
    let (op, vp) = (out.as_mut_ptr(), v.as_ptr());
    let wv = _mm_set1_ps(w);
    let mut i = 0;
    unsafe {
        while i + 4 <= n {
            let o = _mm_add_ps(
                _mm_loadu_ps(op.add(i)),
                _mm_mul_ps(wv, _mm_loadu_ps(vp.add(i))),
            );
            _mm_storeu_ps(op.add(i), o);
            i += 4;
        }
        while i < n {
            *op.add(i) += w * *vp.add(i);
            i += 1;
        }
    }
}

/// `exp(x)` per lane, accurate to a few ulp over the clamped range, like
/// the AVX2 and NEON versions.
#[inline]
#[target_feature(enable = "sse2")]
fn exp_ps(x: __m128) -> __m128 {
    let x = _mm_max_ps(
        _mm_min_ps(x, _mm_set1_ps(88.376_26)),
        _mm_set1_ps(-88.376_26),
    );
    // Round to nearest, ties to even, like `roundps`: `cvtps2dq` rounds by
    // MXCSR, which Rust leaves at that default. |x * log2(e)| <= 128 fits.
    let k = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(std::f32::consts::LOG2_E)));
    let fx = _mm_cvtepi32_ps(k);
    // Cody-Waite range reduction: r = x - fx * ln2_hi - fx * ln2_lo
    let r = _mm_sub_ps(
        _mm_sub_ps(x, _mm_mul_ps(fx, _mm_set1_ps(0.693_359_4))),
        _mm_mul_ps(fx, _mm_set1_ps(-2.121_944_4e-4)),
    );
    let mut p = _mm_set1_ps(1.388_888_9e-3);
    for c in [8.333_334e-3, 4.166_666_8e-2, 1.666_666_7e-1, 0.5] {
        p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(c));
    }
    p = _mm_add_ps(
        _mm_mul_ps(p, _mm_mul_ps(r, r)),
        _mm_add_ps(r, _mm_set1_ps(1.0)),
    );
    let pow2k = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(k, _mm_set1_epi32(127))));
    _mm_mul_ps(p, pow2k)
}

#[inline]
#[target_feature(enable = "sse2")]
fn gelu4(x: __m128) -> __m128 {
    let c = _mm_set1_ps(-1.595_769_2);
    let k = _mm_set1_ps(0.044715);
    let inner = _mm_add_ps(x, _mm_mul_ps(k, _mm_mul_ps(_mm_mul_ps(x, x), x)));
    let e = exp_ps(_mm_mul_ps(c, inner));
    _mm_div_ps(x, _mm_add_ps(_mm_set1_ps(1.0), e))
}

/// In-place GPT-2 GELU, as `gelu_f32`.
#[target_feature(enable = "sse2")]
pub(super) unsafe fn gelu(v: &mut [f32]) {
    const C: f32 = -1.595_769_2;
    let len = v.len();
    let ptr = v.as_mut_ptr();
    let mut i = 0;
    unsafe {
        while i + 4 <= len {
            let x = _mm_loadu_ps(ptr.add(i));
            _mm_storeu_ps(ptr.add(i), gelu4(x));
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

/// Layer normalization of each `w.len()`-long row of `x` into `out`.
#[target_feature(enable = "sse2")]
pub(super) unsafe fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let e = w.len();
    for (xr, or) in x.chunks_exact(e).zip(out.chunks_exact_mut(e)) {
        let xp = xr.as_ptr();
        let mut s = _mm_setzero_ps();
        let mut i = 0;
        unsafe {
            while i + 4 <= e {
                s = _mm_add_ps(s, _mm_loadu_ps(xp.add(i)));
                i += 4;
            }
            let mut sum = hsum(s);
            for &v in &xr[i..] {
                sum += v;
            }
            let mean = sum / e as f32;
            let mv = _mm_set1_ps(mean);
            let mut s = _mm_setzero_ps();
            i = 0;
            while i + 4 <= e {
                let d = _mm_sub_ps(_mm_loadu_ps(xp.add(i)), mv);
                s = _mm_add_ps(s, _mm_mul_ps(d, d));
                i += 4;
            }
            let mut var = hsum(s);
            for &v in &xr[i..] {
                var += (v - mean) * (v - mean);
            }
            let inv = 1.0 / (var / e as f32 + eps).sqrt();
            let iv = _mm_set1_ps(inv);
            let op = or.as_mut_ptr();
            i = 0;
            while i + 4 <= e {
                let d = _mm_sub_ps(_mm_loadu_ps(xp.add(i)), mv);
                let v = _mm_add_ps(
                    _mm_mul_ps(_mm_mul_ps(d, iv), _mm_loadu_ps(w.as_ptr().add(i))),
                    _mm_loadu_ps(b.as_ptr().add(i)),
                );
                _mm_storeu_ps(op.add(i), v);
                i += 4;
            }
            while i < e {
                or[i] = (xr[i] - mean) * inv * w[i] + b[i];
                i += 1;
            }
        }
    }
}

/// The largest logit.
#[target_feature(enable = "sse2")]
unsafe fn max(logits: &[f32]) -> f32 {
    let len = logits.len();
    let ptr = logits.as_ptr();
    let mut m0 = _mm_set1_ps(f32::NEG_INFINITY);
    let mut m1 = m0;
    let mut i = 0;
    unsafe {
        while i + 8 <= len {
            m0 = _mm_max_ps(m0, _mm_loadu_ps(ptr.add(i)));
            m1 = _mm_max_ps(m1, _mm_loadu_ps(ptr.add(i + 4)));
            i += 8;
        }
    }
    let mut mx = hmax(_mm_max_ps(m0, m1));
    for &v in &logits[i..] {
        mx = mx.max(v);
    }
    mx
}

/// `(argmax, max)`, the first index on ties like the portable loop.
#[target_feature(enable = "sse2")]
pub(super) unsafe fn argmax_with_max(logits: &[f32]) -> (usize, f32) {
    let mx = unsafe { max(logits) };
    let target = _mm_set1_ps(mx);
    let ptr = logits.as_ptr();
    let mut i = 0;
    unsafe {
        while i + 4 <= logits.len() {
            let hits = _mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(ptr.add(i)), target));
            if hits != 0 {
                return (i + hits.trailing_zeros() as usize, mx);
            }
            i += 4;
        }
    }
    let index = logits[i..]
        .iter()
        .position(|&v| v == mx)
        .map_or(0, |p| i + p);
    (index, mx)
}

/// `ln(sum(exp(logits - mx)))`.
#[target_feature(enable = "sse2")]
pub(super) unsafe fn log_sum_exp_with_max(logits: &[f32], mx: f32) -> f32 {
    let len = logits.len();
    let ptr = logits.as_ptr();
    let mv = _mm_set1_ps(mx);
    let mut s0 = _mm_setzero_ps();
    let mut s1 = _mm_setzero_ps();
    let mut i = 0;
    unsafe {
        while i + 8 <= len {
            s0 = _mm_add_ps(s0, exp_ps(_mm_sub_ps(_mm_loadu_ps(ptr.add(i)), mv)));
            s1 = _mm_add_ps(s1, exp_ps(_mm_sub_ps(_mm_loadu_ps(ptr.add(i + 4)), mv)));
            i += 8;
        }
    }
    let mut sum = hsum(_mm_add_ps(s0, s1));
    for &v in &logits[i..] {
        sum += (v - mx).exp();
    }
    sum.ln()
}

/// `(max(logits), ln(sum(exp(logits - max))))`.
#[target_feature(enable = "sse2")]
pub(super) unsafe fn log_normalizer(logits: &[f32]) -> (f32, f32) {
    let mx = unsafe { max(logits) };
    (mx, unsafe { log_sum_exp_with_max(logits, mx) })
}

#[cfg(test)]
mod tests {
    use super::*;

    type Kernel = unsafe fn(&Product<Q8Matrix>, *mut f32, std::ops::Range<usize>);

    /// Every build this CPU can run.
    fn kernels() -> Vec<(&'static str, Kernel)> {
        let mut all: Vec<(&'static str, Kernel)> = vec![("sse2", matmul_q8_sse2)];
        if std::arch::is_x86_feature_detected!("ssse3") {
            all.push(("ssse3", matmul_q8_ssse3));
            if std::arch::is_x86_feature_detected!("sse4.1") {
                all.push(("sse4.1", matmul_q8_sse));
                if std::arch::is_x86_feature_detected!("avx") {
                    all.push(("avx", matmul_q8_avx));
                }
            }
        }
        all
    }

    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1 << 24) as f32 * 8.0 - 4.0
            })
            .collect()
    }

    fn close(a: f32, b: f32, rel: f32) -> bool {
        (a - b).abs() <= rel * (1.0 + a.abs().max(b.abs()))
    }

    /// Every activation mode gives the portable kernel's floats exactly.
    #[test]
    fn q8_matmul_equals_the_portable_kernel() {
        for (m, k, n) in [
            (1, 32, 16),
            (2, 64, 40),
            (3, 100, 33),
            (5, 768, 64),
            (7, 3072, 48),
        ] {
            let x = values(m * k, 7);
            let w = values(k * n, 8);
            let b = values(n, 9);
            let q = Q8Matrix::from_f32(&w, k, n);
            for qmax in [127i8, 63] {
                let mut a = QuantizedRows::default();
                a.quantize(&x, m, k);
                for v in &mut a.q {
                    *v = (*v).clamp(-qmax, qmax);
                }
                a.qmax = qmax as u8;
                for (bias, accumulate) in [(None, false), (Some(&b[..]), true)] {
                    let mut want = vec![0.5f32; m * n];
                    let product = Product {
                        act: &a,
                        w: &q,
                        bias,
                        rows: m,
                        accumulate,
                    };
                    unsafe {
                        super::super::matmul_q8_generic(&product, want.as_mut_ptr(), 0..q.n_blocks)
                    };
                    for (name, kernel) in kernels() {
                        let mut got = vec![0.5f32; m * n];
                        unsafe { kernel(&product, got.as_mut_ptr(), 0..q.n_blocks) };
                        assert_eq!(got, want, "{name} {m}x{k}x{n} qmax {qmax}");
                    }
                    if qmax == 63 {
                        let shifted = QuantizedRows {
                            q: a.q.iter().map(|v| v.wrapping_add(64)).collect(),
                            scales: a.scales.clone(),
                            k_pad: a.k_pad,
                            groups: a.groups,
                            rows: a.rows,
                            qmax: 63,
                            shifted: true,
                        };
                        let product = Product {
                            act: &shifted,
                            ..product
                        };
                        // Only the SSE4.1 and AVX kernels take biased bytes.
                        for (name, kernel) in kernels().into_iter().skip(2) {
                            let mut got = vec![0.5f32; m * n];
                            unsafe { kernel(&product, got.as_mut_ptr(), 0..q.n_blocks) };
                            assert_eq!(got, want, "{name} {m}x{k}x{n} shifted");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fused_gelu_matches_separate_steps_across_worker_boundaries() {
        for (m, k, threads) in [(1, 32, 8), (1, 3072, 7), (5, 768, 3)] {
            let mut x = values(m * k, 31);
            x[..GROUP].fill(0.0);
            let mut separate = x.clone();
            let mut expected = vec![0i8; m * k];
            let mut scales = vec![0.0; m * k / GROUP];
            unsafe {
                gelu(&mut separate);
                quantize_rows::<false>(&separate, m, k, k, &mut expected, &mut scales, false);
            }
            for shift in [false, true] {
                if shift {
                    super::super::shift_i8_slice(&mut expected);
                }
                let mut actual = vec![1i8; m * k];
                let mut got = vec![1.0; m * k / GROUP];
                for tid in 0..threads {
                    let first = tid * got.len() / threads;
                    let end = (tid + 1) * got.len() / threads;
                    let range = first * GROUP..end * GROUP;
                    unsafe {
                        quantize_rows::<true>(
                            &x[range.clone()],
                            1,
                            range.len(),
                            range.len(),
                            &mut actual[range],
                            &mut got[first..end],
                            shift,
                        );
                    }
                }
                assert_eq!(expected, actual);
                assert_eq!(scales, got);
            }
        }
    }

    #[test]
    fn quantized_rows_equal_the_portable_ones() {
        for k in [32usize, 40, 64, 768, 3072] {
            let m = 3;
            let k_pad = k.div_ceil(GROUP) * GROUP;
            let mut x = values(m * k, k as u32);
            x[1] = 0.5; // a value exactly between two steps after scaling
            let mut want_q = vec![0i8; m * k_pad];
            let mut want_s = vec![0f32; m * k_pad / GROUP];
            let mut got_q = vec![1i8; m * k_pad];
            let mut got_s = vec![1f32; m * k_pad / GROUP];
            // The portable rule, with this CPU's activation range.
            let qmax = f32::from(activation_qmax());
            let groups = k_pad / GROUP;
            for i in 0..m {
                for g in 0..groups {
                    let lo = g * GROUP;
                    let hi = (lo + GROUP).min(k);
                    let src = &x[i * k + lo..i * k + hi];
                    let max_abs = src.iter().fold(0f32, |a, v| a.max(v.abs()));
                    want_s[i * groups + g] = max_abs / qmax;
                    for (d, &v) in want_q[i * k_pad + lo..].iter_mut().zip(src) {
                        *d = (v * (qmax / max_abs)).round_ties_even().clamp(-qmax, qmax) as i8;
                    }
                }
            }
            unsafe { quantize_rows::<false>(&x, m, k, k_pad, &mut got_q, &mut got_s, false) };
            assert_eq!(got_q, want_q, "k={k}");
            assert_eq!(got_s, want_s, "k={k}");
        }
    }

    #[test]
    fn float_helpers_match_the_portable_code() {
        for n in [1, 3, 4, 7, 8, 64, 6003] {
            let a = values(n, 1);
            let b = values(n, 2);
            let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert!(close(unsafe { dot(&a, &b) }, want, 1e-5), "dot {n}");

            let mut want = b.clone();
            for (o, &v) in want.iter_mut().zip(&a) {
                *o += 0.25 * v;
            }
            let mut got = b.clone();
            unsafe { axpy(&mut got, &a, 0.25) };
            assert_eq!(got, want, "axpy {n}");

            let mut want = a.clone();
            for x in &mut want {
                *x /= 1.0 + (-1.595_769_2 * (*x + 0.044715 * *x * *x * *x)).exp();
            }
            let mut got = a.clone();
            unsafe { gelu(&mut got) };
            for (g, w) in got.iter().zip(&want) {
                assert!(close(*g, *w, 1e-5), "gelu {n}: {g} vs {w}");
            }

            let mut logits = a.clone();
            logits[n / 2] = 9.0;
            if n > 2 {
                logits[n - 1] = 9.0; // the first of equal maxima wins
            }
            assert_eq!(
                unsafe { argmax_with_max(&logits) },
                (n / 2, 9.0),
                "argmax {n}"
            );
            let mx = 9.0;
            let want = logits.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
            let (got_mx, got) = unsafe { log_normalizer(&logits) };
            assert_eq!(got_mx, mx);
            assert!(
                close(got, want, 1e-5),
                "log_normalizer {n}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn layer_norm_matches_the_portable_code() {
        for e in [4, 6, 768] {
            let x = values(2 * e, 3);
            let w = values(e, 4);
            let b = values(e, 5);
            let mut want = vec![0f32; 2 * e];
            for (xr, or) in x.chunks_exact(e).zip(want.chunks_exact_mut(e)) {
                let mean = xr.iter().sum::<f32>() / e as f32;
                let var = xr.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / e as f32;
                let inv = 1.0 / (var + 1e-5).sqrt();
                for i in 0..e {
                    or[i] = (xr[i] - mean) * inv * w[i] + b[i];
                }
            }
            let mut got = vec![0f32; 2 * e];
            unsafe { layer_norm(&x, &w, &b, 1e-5, &mut got) };
            for (g, w) in got.iter().zip(&want) {
                assert!(close(*g, *w, 1e-4), "layer_norm {e}: {g} vs {w}");
            }
        }
    }
}
