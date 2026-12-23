use super::*;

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
pub(super) unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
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
pub(super) unsafe fn axpy_neon(out: &mut [f32], v: &[f32], w: f32) {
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
pub(super) unsafe fn exp_ps_neon(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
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
pub(super) unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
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
pub(super) unsafe fn axpy_avx2(out: &mut [f32], v: &[f32], w: f32) {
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
pub(super) unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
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
pub(super) unsafe fn quantize_gelu_group_range_avx2(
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
pub(super) unsafe fn quantize_gelu_row_avx2(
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
pub(super) unsafe fn quantize_gelu_row_neon(
    src: &[f32],
    k_pad: usize,
    q: &mut [i8],
    scales: &mut [f32],
) {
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

// Use the same reduction order for floating-point and fused quantized outputs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn layer_stats_avx2(row: &[f32], eps: f32) -> (f32, f32) {
    use std::arch::x86_64::*;
    let xp = row.as_ptr();
    let e = row.len();
    let inv_e = 1.0 / e as f32;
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

        (mean, inv)
    }
}

// Use the same reduction order for floating-point and fused quantized outputs.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn layer_stats_neon(row: &[f32], eps: f32) -> (f32, f32) {
    use std::arch::aarch64::*;
    let xp = row.as_ptr();
    let e = row.len();
    let inv_e = 1.0 / e as f32;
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

        (mean, inv)
    }
}

/// Fused LayerNorm + per-group INT8 quantization for one row on AVX2+FMA.
/// Keeps normalized values in YMM registers and quantizes each 32-element
/// group directly without a temporary float buffer.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn quantize_layer_norm_row_avx2(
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
    let xp = xr.as_ptr();
    let wp = w.as_ptr();
    let bp = b.as_ptr();
    let qp = q.as_mut_ptr();
    unsafe {
        let (mean, inv) = layer_stats_avx2(xr, eps);
        let vmean = _mm256_set1_ps(mean);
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
pub(super) unsafe fn quantize_layer_norm_row_neon(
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
    let xp = xr.as_ptr();
    let wp = w.as_ptr();
    let bp = b.as_ptr();
    let qp = q.as_mut_ptr();
    unsafe {
        let (mean, inv) = layer_stats_neon(xr, eps);
        let vmean = vdupq_n_f32(mean);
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
        let mut best = 0usize;
        let mut best_val = *ptr;
        let mut i = 0usize;
        if len >= 16 {
            let base = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let step8 = _mm256_set1_epi32(8);
            let step16 = _mm256_set1_epi32(16);
            let mut cur0 = base;
            let mut cur1 = _mm256_add_epi32(base, step8);
            let mut vmax0 = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut vmax1 = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut vidx0 = cur0;
            let mut vidx1 = cur1;
            while i + 16 <= len {
                let v0 = _mm256_loadu_ps(ptr.add(i));
                let gt0 = _mm256_cmp_ps::<_CMP_GT_OQ>(v0, vmax0);
                vmax0 = _mm256_blendv_ps(vmax0, v0, gt0);
                vidx0 = _mm256_blendv_epi8(vidx0, cur0, _mm256_castps_si256(gt0));
                let v1 = _mm256_loadu_ps(ptr.add(i + 8));
                let gt1 = _mm256_cmp_ps::<_CMP_GT_OQ>(v1, vmax1);
                vmax1 = _mm256_blendv_ps(vmax1, v1, gt1);
                vidx1 = _mm256_blendv_epi8(vidx1, cur1, _mm256_castps_si256(gt1));
                cur0 = _mm256_add_epi32(cur0, step16);
                cur1 = _mm256_add_epi32(cur1, step16);
                i += 16;
            }
            if i + 8 <= len {
                let v0 = _mm256_loadu_ps(ptr.add(i));
                let gt0 = _mm256_cmp_ps::<_CMP_GT_OQ>(v0, vmax0);
                vmax0 = _mm256_blendv_ps(vmax0, v0, gt0);
                vidx0 = _mm256_blendv_epi8(vidx0, cur0, _mm256_castps_si256(gt0));
                i += 8;
            }
            let mut vals = [0.0f32; 16];
            let mut idxs = [0i32; 16];
            _mm256_storeu_ps(vals.as_mut_ptr(), vmax0);
            _mm256_storeu_ps(vals.as_mut_ptr().add(8), vmax1);
            _mm256_storeu_si256(idxs.as_mut_ptr().cast(), vidx0);
            _mm256_storeu_si256(idxs.as_mut_ptr().add(8).cast(), vidx1);
            for (&v, &idx) in vals.iter().zip(&idxs) {
                let u = idx as usize;
                if v > best_val || (v == best_val && u < best) {
                    best_val = v;
                    best = u;
                }
            }
        } else {
            i = 1;
        }
        while i < len {
            let v = *ptr.add(i);
            if v > best_val {
                best_val = v;
                best = i;
            }
            i += 1;
        }
        (best, best_val)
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
    let mut vmax2 = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut vmax3 = _mm256_set1_ps(f32::NEG_INFINITY);
    unsafe {
        while i + 32 <= len {
            vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(ptr.add(i)));
            vmax1 = _mm256_max_ps(vmax1, _mm256_loadu_ps(ptr.add(i + 8)));
            vmax2 = _mm256_max_ps(vmax2, _mm256_loadu_ps(ptr.add(i + 16)));
            vmax3 = _mm256_max_ps(vmax3, _mm256_loadu_ps(ptr.add(i + 24)));
            i += 32;
        }
        vmax0 = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));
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
pub(super) fn layer_norm_dispatch(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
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
    let wp = w.as_ptr();
    let bp = b.as_ptr();
    for (xr, or) in x.chunks_exact(e).zip(out.chunks_exact_mut(e)) {
        unsafe {
            let xp = xr.as_ptr();
            let op = or.as_mut_ptr();
            let (mean, inv) = layer_stats_neon(xr, eps);
            let vmean = vdupq_n_f32(mean);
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
    let wp = w.as_ptr();
    let bp = b.as_ptr();
    for (xr, or) in x.chunks_exact(e).zip(out.chunks_exact_mut(e)) {
        unsafe {
            let xp = xr.as_ptr();
            let op = or.as_mut_ptr();
            let (mean, inv) = layer_stats_avx2(xr, eps);
            let vmean = _mm256_set1_ps(mean);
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
pub(super) fn swiglu_row_f32(gate: &mut [f32], up: &[f32]) {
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
pub(super) fn rms_norm_dispatch(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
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
