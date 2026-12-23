use super::*;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Rows per tile of the AVX2 kernel: 32-bit x86 has only 8 vector registers.
#[cfg(target_arch = "x86_64")]
pub(super) const AVX2_ROWS: usize = 4;
#[cfg(target_arch = "x86")]
pub(super) const AVX2_ROWS: usize = 2;

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn matmul_q8_avx2(
    p: &Product<Q8Matrix>,
    y: *mut f32,
    blocks: std::ops::Range<usize>,
) {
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
    #[cfg(target_arch = "x86_64")]
    // Pair adjacent strips for single-row shifted calls so we reuse each
    // broadcasted activation across 32 columns and exploit pairable groups.
    if m == 1 && a.shifted && a.qmax <= 63 {
        let qp = w.q().as_ptr();
        let sp = w.scales().as_ptr();
        let wsp = w.w_sum().as_ptr();
        let mut jb = b0;
        while jb + 2 <= b1 && (jb + 2) * 16 <= w.n {
            let strip0 = unsafe { qp.add(jb * w.k_pad * 16) };
            let strip1 = unsafe { qp.add((jb + 1) * w.k_pad * 16) };
            let j = jb * 16;
            let ws0 = unsafe { wsp.add(j * a.groups) };
            let ws1 = unsafe { wsp.add((j + 16) * a.groups) };
            let pair0 = if a.groups <= 128 {
                w.pair_mask(jb, |group| unsafe { pairable_group(group) })
            } else {
                [0; 4]
            };
            let pair1 = if a.groups <= 128 {
                w.pair_mask(jb + 1, |group| unsafe { pairable_group(group) })
            } else {
                [0; 4]
            };
            unsafe {
                micro_q8_avx2_1x32_shifted_reg(
                    &pair0, &pair1, a, strip0, strip1, ws0, ws1, sp, bp, y, 0, j, w.n, accumulate,
                    0, a.groups,
                );
            }
            jb += 2;
        }
        while jb < b1 {
            let strip = unsafe { qp.add(jb * w.k_pad * 16) };
            let j = jb * 16;
            let ws = unsafe { wsp.add(j * a.groups) };
            let pair = if a.groups <= 128 {
                w.pair_mask(jb, |group| unsafe { pairable_group(group) })
            } else {
                [0; 4]
            };
            unsafe {
                micro_q8_avx2_1x16_shifted_reg(
                    &pair, a, strip, ws, sp, bp, y, 0, j, w.n, accumulate, 0, a.groups,
                );
            }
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
pub(super) type PairMask = [u32; 4];

/// Each shifted activation is in 1..=127. In each i16 lane, bound the
/// positive and negative weights of two consecutive chunks separately.
/// 258 * 127 = 32766. If any lane exceeds this sufficient bound, widen
/// each pair to i32 before addition as usual.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pairable_group(group: &[i8; GROUP * 16]) -> bool {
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
    pub(super) fn pair_mask(
        &self,
        jb: usize,
        check: impl Fn(&[i8; GROUP * 16]) -> bool,
    ) -> PairMask {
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
                            pair, a, strip, ws, sp, bp, y, i, j, w.n, accumulate, 0, a.groups,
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
unsafe fn micro_q8_avx2_1x32_shifted_reg(
    pair0: &PairMask,
    pair1: &PairMask,
    a: &QuantizedRows,
    strip0: *const i8,
    strip1: *const i8,
    sums0: *const i16,
    sums1: *const i16,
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
    debug_assert!(j + 32 <= n);
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut f0 = _mm256_setzero_ps();
        let mut f1 = _mm256_setzero_ps();
        let mut f2 = _mm256_setzero_ps();
        let mut f3 = _mm256_setzero_ps();
        let xq0 = a.q.as_ptr().add(i * a.k_pad);
        let xs0 = a.scales.as_ptr().add(i * a.groups);
        for g in g_start..g_end {
            let ws0 = sums0.add(g * 16);
            let ws1 = sums1.add(g * 16);
            let bias0 = _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws0.cast())));
            let bias1 =
                _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws0.add(8).cast())));
            let bias2 = _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws1.cast())));
            let bias3 =
                _mm256_slli_epi32::<6>(_mm256_cvtepi16_epi32(_mm_loadu_si128(ws1.add(8).cast())));
            let mut i0 = _mm256_sub_epi32(_mm256_setzero_si256(), bias0);
            let mut i1 = _mm256_sub_epi32(_mm256_setzero_si256(), bias1);
            let mut i2 = _mm256_sub_epi32(_mm256_setzero_si256(), bias2);
            let mut i3 = _mm256_sub_epi32(_mm256_setzero_si256(), bias3);
            if g < 128 && (pair0[g / 32] & pair1[g / 32]) & (1 << (g % 32)) != 0 {
                std::arch::asm!(
                    ".irp off, 0, 8, 16, 24",
                    r"vpbroadcastd ymm5, dword ptr [{x0} + \off]",
                    r"vpbroadcastd ymm6, dword ptr [{x0} + \off + 4]",
                    r"vmovdqu ymm7, [{w0} + 16 * \off]",
                    r"vmovdqu ymm8, [{w0} + 16 * \off + 64]",
                    r"vmovdqu ymm9, [{w1} + 16 * \off]",
                    r"vmovdqu ymm10, [{w1} + 16 * \off + 64]",
                    "vpmaddubsw ymm7, ymm5, ymm7",
                    "vpmaddubsw ymm8, ymm6, ymm8",
                    "vpmaddubsw ymm9, ymm5, ymm9",
                    "vpmaddubsw ymm10, ymm6, ymm10",
                    "vpaddw ymm7, ymm7, ymm8",
                    "vpaddw ymm9, ymm9, ymm10",
                    "vpmaddwd ymm7, ymm7, ymm4",
                    "vpmaddwd ymm9, ymm9, ymm4",
                    "vpaddd ymm0, ymm0, ymm7",
                    "vpaddd ymm2, ymm2, ymm9",
                    r"vmovdqu ymm7, [{w0} + 16 * \off + 32]",
                    r"vmovdqu ymm8, [{w0} + 16 * \off + 96]",
                    r"vmovdqu ymm9, [{w1} + 16 * \off + 32]",
                    r"vmovdqu ymm10, [{w1} + 16 * \off + 96]",
                    "vpmaddubsw ymm7, ymm5, ymm7",
                    "vpmaddubsw ymm8, ymm6, ymm8",
                    "vpmaddubsw ymm9, ymm5, ymm9",
                    "vpmaddubsw ymm10, ymm6, ymm10",
                    "vpaddw ymm7, ymm7, ymm8",
                    "vpaddw ymm9, ymm9, ymm10",
                    "vpmaddwd ymm7, ymm7, ymm4",
                    "vpmaddwd ymm9, ymm9, ymm4",
                    "vpaddd ymm1, ymm1, ymm7",
                    "vpaddd ymm3, ymm3, ymm9",
                    ".endr",
                    w0 = in(reg) strip0.add(g * GROUP * 16),
                    w1 = in(reg) strip1.add(g * GROUP * 16),
                    x0 = in(reg) xq0.add(g * GROUP),
                    in("ymm4") ones,
                    inout("ymm0") i0,
                    inout("ymm1") i1,
                    inout("ymm2") i2,
                    inout("ymm3") i3,
                    out("ymm5") _,
                    out("ymm6") _,
                    out("ymm7") _,
                    out("ymm8") _,
                    out("ymm9") _,
                    out("ymm10") _,
                    options(pure, readonly, nostack, preserves_flags),
                );
            } else {
                std::arch::asm!(
                    ".irp off, 0, 4, 8, 12, 16, 20, 24, 28",
                    r"vpbroadcastd ymm5, dword ptr [{x0} + \off]",
                    r"vpmaddubsw ymm6, ymm5, ymmword ptr [{w0} + 16 * \off]",
                    r"vpmaddubsw ymm7, ymm5, ymmword ptr [{w0} + 16 * \off + 32]",
                    r"vpmaddubsw ymm8, ymm5, ymmword ptr [{w1} + 16 * \off]",
                    r"vpmaddubsw ymm9, ymm5, ymmword ptr [{w1} + 16 * \off + 32]",
                    "vpmaddwd ymm6, ymm6, ymm4",
                    "vpmaddwd ymm7, ymm7, ymm4",
                    "vpmaddwd ymm8, ymm8, ymm4",
                    "vpmaddwd ymm9, ymm9, ymm4",
                    "vpaddd ymm0, ymm0, ymm6",
                    "vpaddd ymm1, ymm1, ymm7",
                    "vpaddd ymm2, ymm2, ymm8",
                    "vpaddd ymm3, ymm3, ymm9",
                    ".endr",
                    w0 = in(reg) strip0.add(g * GROUP * 16),
                    w1 = in(reg) strip1.add(g * GROUP * 16),
                    x0 = in(reg) xq0.add(g * GROUP),
                    in("ymm4") ones,
                    inout("ymm0") i0,
                    inout("ymm1") i1,
                    inout("ymm2") i2,
                    inout("ymm3") i3,
                    out("ymm5") _,
                    out("ymm6") _,
                    out("ymm7") _,
                    out("ymm8") _,
                    out("ymm9") _,
                    options(pure, readonly, nostack, preserves_flags),
                );
            }
            let sx = _mm256_set1_ps(*xs0.add(g));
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
        let yp = y.add(i * n + j);
        store_reg_pair_avx2(f0, f1, sc0, sc1, b0, b1, yp, accumulate);
        store_reg_pair_avx2(f2, f3, sc2, sc3, b2, b3, yp.add(16), accumulate);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_avx2_1x16_shifted_reg(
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
            if g < 128 && pair[g / 32] & (1 << (g % 32)) != 0 {
                std::arch::asm!(
                    ".irp off, 0, 8, 16, 24",
                    r"vpbroadcastd ymm3, dword ptr [{x0} + \off]",
                    r"vpbroadcastd ymm4, dword ptr [{x0} + \off + 4]",
                    r"vmovdqu ymm5, [{weights} + 16 * \off]",
                    r"vmovdqu ymm6, [{weights} + 16 * \off + 32]",
                    r"vmovdqu ymm7, [{weights} + 16 * \off + 64]",
                    r"vmovdqu ymm8, [{weights} + 16 * \off + 96]",
                    "vpmaddubsw ymm9, ymm3, ymm5",
                    "vpmaddubsw ymm10, ymm4, ymm7",
                    "vpaddw ymm9, ymm9, ymm10",
                    "vpmaddwd ymm9, ymm9, ymm2",
                    "vpaddd ymm0, ymm0, ymm9",
                    "vpmaddubsw ymm9, ymm3, ymm6",
                    "vpmaddubsw ymm10, ymm4, ymm8",
                    "vpaddw ymm9, ymm9, ymm10",
                    "vpmaddwd ymm9, ymm9, ymm2",
                    "vpaddd ymm1, ymm1, ymm9",
                    ".endr",
                    weights = in(reg) strip.add(g * GROUP * 16),
                    x0 = in(reg) xq0.add(g * GROUP),
                    in("ymm2") ones,
                    inout("ymm0") i0,
                    inout("ymm1") i1,
                    out("ymm3") _,
                    out("ymm4") _,
                    out("ymm5") _,
                    out("ymm6") _,
                    out("ymm7") _,
                    out("ymm8") _,
                    out("ymm9") _,
                    out("ymm10") _,
                    options(pure, readonly, nostack, preserves_flags),
                );
            } else {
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
            }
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
