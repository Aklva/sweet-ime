use super::*;
use std::arch::aarch64::*;

#[target_feature(enable = "dotprod")]
pub(super) unsafe fn matmul_q8_dotprod(
    p: &Product<Q8Matrix>,
    y: *mut f32,
    blocks: std::ops::Range<usize>,
) {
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
pub(super) unsafe fn matmul_q8_neon(
    p: &Product<Q8Matrix>,
    y: *mut f32,
    blocks: std::ops::Range<usize>,
) {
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
