use super::*;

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
    let n_ctx = a
        .past
        .checked_add(anc_i.len())
        .expect("attention ctx overflow");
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
            let [o0, o1, o2, o3, o4, o5, o6, o7] =
                attention_head64_avx2(a, i, hh, anc_i, row_scores);
            let q_dst = q_row.add(hh * 64);
            let s_dst = s_row.add(hh * 2);
            store_quantized_group_avx2(
                o0, o1, o2, o3, qmax, abs_mask, pos_qmax, neg_qmax, bias_vec, s_dst, q_dst,
            );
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
