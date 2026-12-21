use super::*;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Skylake-X has AVX-512BW but no VNNI. Shifted seven-bit activations
/// bound each maddubs pair to i16, exactly as in the AVX2 kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
pub(super) unsafe fn matmul_q8_avx512bw(
    p: &Product<Q8Matrix>,
    y: *mut f32,
    blocks: std::ops::Range<usize>,
) {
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
pub(super) unsafe fn matmul_q8_avx512vnni(
    p: &Product<Q8Matrix>,
    y: *mut f32,
    blocks: std::ops::Range<usize>,
) {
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
                micro_q8_vnni_1x32::<true>(
                    a,
                    strip0,
                    strip1,
                    ws0,
                    ws1,
                    sp,
                    bp,
                    y,
                    jb * 16,
                    accumulate,
                )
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
// Inline into the caller so each CPU only executes its own VNNI encoding.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_q8_vnni_1x32<const AVX512: bool>(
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
    unsafe {
        let dot = |acc, x, w| {
            if AVX512 {
                _mm256_dpbusd_epi32(acc, x, w)
            } else {
                _mm256_dpbusd_avx_epi32(acc, x, w)
            }
        };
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
                i0 = dot(i0, xv, w0);
                i1 = dot(i1, xv, w1);
                i2 = dot(i2, xv, w2);
                i3 = dot(i3, xv, w3);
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
// Inline into the caller so each CPU only executes its own VNNI encoding.
#[inline(always)]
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
#[target_feature(enable = "avx2,fma,avxvnni")]
pub(super) unsafe fn matmul_q8_avxvnni(
    p: &Product<Q8Matrix>,
    y: *mut f32,
    blocks: std::ops::Range<usize>,
) {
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
                micro_q8_vnni_1x32::<false>(
                    a,
                    strip0,
                    strip1,
                    ws0,
                    ws1,
                    sp,
                    bp,
                    y,
                    jb * 16,
                    accumulate,
                )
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
