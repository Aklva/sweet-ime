use super::*;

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
            if (i % n / 8 + i / n / GROUP).is_multiple_of(2) {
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
fn tiled_projection_matches_separate_for_q8_0_and_iq4xs() {
    if !has_avx2_fma() {
        return;
    }
    let (k, n) = (256, 96);
    let q80 =
        WeightMatrix::Q8_0(Q8_0Matrix::from_f32_row_major(&test_matrix(1, k, n).1, k, n).unwrap());
    let mut raw_iq4 = vec![0u8; n * IQ4_XS_BLOCK_BYTES];
    for j in 0..n {
        let off = j * IQ4_XS_BLOCK_BYTES;
        raw_iq4[off..off + 2]
            .copy_from_slice(&crate::kernels::quantized::f32_to_f16(0.02).to_le_bytes());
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
    let iq4 = WeightMatrix::Iq4Xs(Iq4XsMatrix::from_owned(k, n, Arc::from(raw_iq4)).unwrap());

    for m in [1usize, 2, 3, 4, 5, 6, 7, 8, 15] {
        let (x, _, b) = test_matrix(m, k, n);
        let mut a = QuantizedRows::default();
        a.quantize(&x, m, k);
        for (label, w) in [("q8_0", &q80), ("iq4xs", &iq4)] {
            let p = Product {
                act: &a,
                w,
                bias: Some(&b),
                rows: m,
                accumulate: false,
            };
            let mut fp = vec![0.0; m * n];
            let mut other = fp.clone();
            let mut q = vec![0i8; m * n];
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
                    false,
                    &counter
                ));
                matmul_weight_prequantized(&a, w, Some(&b), &mut other, m, false);
                quantize_gelu_team(
                    other.as_mut_ptr(),
                    n,
                    n,
                    n / GROUP,
                    q2.as_mut_ptr(),
                    s2.as_mut_ptr(),
                    0,
                    m,
                    false,
                );
            }
            assert_eq!(q, q2, "{label} tiled q mismatch (m={m})");
            assert_eq!(scales, s2, "{label} tiled scales mismatch (m={m})");
        }
    }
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn q8_shifted_1x32_matches_generic_and_f32_ref() {
    if !has_avx2_fma() {
        return;
    }
    for (k, n) in [
        (32, 32),
        (64, 33),
        (65, 48),
        (128, 63),
        (768, 80),
        (4128, 37),
    ] {
        let (x, w, b) = test_matrix(1, k, n);
        let q = Q8Matrix::from_f32(&w, k, n);
        let mut a = QuantizedRows::default();
        a.quantize(&x, 1, k);
        a.qmax = 63;
        for v in &mut a.q {
            *v /= 2;
        }
        for accumulate in [false, true] {
            for use_bias in [false, true] {
                let bias = use_bias.then_some(b.as_slice());
                let mut expected = vec![2.25f32; n];
                let mut actual = expected.clone();
                unsafe {
                    matmul_q8_generic(
                        &Product {
                            act: &a,
                            w: &q,
                            bias,
                            rows: 1,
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
                            rows: 1,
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
                for idx in 0..n {
                    let diff = (actual[idx] - expected[idx]).abs();
                    let tol = 1e-4 * (1.0 + expected[idx].abs());
                    assert!(
                        diff <= tol,
                        "1x32 k={k} n={n} acc={accumulate} bias={use_bias} idx={idx}: got {} vs want {}",
                        actual[idx],
                        expected[idx]
                    );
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

#[cfg(target_arch = "x86_64")]
#[test]
fn argmax_with_max_preserves_ties_and_edges() {
    for len in [0usize, 1, 7, 8, 15, 16, 17, 31, 32, 33, 6000] {
        let mut data: Vec<f32> = (0..len).map(|i| -10.0 + (i % 19) as f32).collect();
        let expected = |s: &[f32]| -> (usize, f32) {
            let Some(&first) = s.first() else {
                return (0, f32::NEG_INFINITY);
            };
            let mut best = 0;
            let mut best_val = first;
            for (i, &v) in s.iter().enumerate().skip(1) {
                if v > best_val {
                    best = i;
                    best_val = v;
                }
            }
            (best, best_val)
        };
        assert_eq!(argmax_with_max_f32(&data), expected(&data), "len={len}");
        if len >= 20 {
            // Tie across low/high lanes and across 16-element boundaries.
            data[3] = 99.0;
            data[11] = 99.0;
            data[19] = 99.0;
            assert_eq!(argmax_with_max_f32(&data), (3, 99.0), "tie len={len}");
            data.fill(f32::NEG_INFINITY);
            assert_eq!(
                argmax_with_max_f32(&data),
                (0, f32::NEG_INFINITY),
                "neginf len={len}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn attention_head64_matches_scalar_reference() {
    if !has_avx2_fma() {
        return;
    }
    let (nh, past, batch) = (4usize, 13usize, 7usize);
    let e = nh * 64;
    let qkv: Vec<f32> = (0..batch * 3 * e)
        .map(|i| ((i * 13 % 29) as f32 - 14.0) * 0.05)
        .collect();
    let kc: Vec<f32> = (0..past * e)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.05)
        .collect();
    let vc: Vec<f32> = (0..past * e)
        .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.05)
        .collect();
    let att = Attention {
        qkv: &qkv,
        kc: &kc,
        vc: &vc,
        past,
        e,
        nh,
        n_kv_head: nh,
        hd: 64,
        scale: 0.125,
    };
    let anc: Vec<usize> = (0..batch).collect();
    let mut scores_ref = vec![0.0f32; past + batch];
    let mut scores_simd = vec![0.0f32; past + batch];
    let mut out_ref = vec![0.0f32; e];
    let mut out_simd = vec![0.0f32; e];
    let mut out_q_row = vec![0i8; e];
    let mut out_s_row = vec![0.0f32; e / GROUP];
    // Reference scalar attention (same math as attention_row_gqa_f32).
    for hh in 0..nh {
        let off = hh * 64;
        let q = &qkv[(batch - 1) * 3 * e + off..][..64];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..past {
            let s = dot_f32(q, &kc[j * e + off..][..64]) * 0.125;
            scores_ref[j] = s;
            mx = mx.max(s);
        }
        for (t, &a) in anc.iter().enumerate() {
            let s = dot_f32(q, &qkv[a * 3 * e + e + off..][..64]) * 0.125;
            scores_ref[past + t] = s;
            mx = mx.max(s);
        }
        let mut sum = 0.0;
        for s in &mut scores_ref {
            *s = (*s - mx).exp();
            sum += *s;
        }
        let inv = sum.recip();
        for d in 0..64 {
            let mut acc = 0.0;
            for j in 0..past {
                acc += scores_ref[j] * vc[j * e + off + d];
            }
            for (t, &a) in anc.iter().enumerate() {
                acc += scores_ref[past + t] * qkv[a * 3 * e + 2 * e + off + d];
            }
            out_ref[off + d] = acc * inv;
        }
    }
    att.row(batch - 1, &anc, &mut out_simd, &mut scores_simd);
    for (i, (&g, &w)) in out_simd.iter().zip(&out_ref).enumerate() {
        assert!((g - w).abs() < 1e-5, "idx {i}: got={g} want={w}");
    }
    let mut out_q_row_b = vec![0i8; e];
    let mut out_s_row_b = vec![0.0f32; e / GROUP];
    unsafe {
        att.row_quantized(
            batch - 1,
            &anc,
            &mut scores_simd,
            out_q_row.as_mut_ptr(),
            out_s_row.as_mut_ptr(),
            0,
            e,
            e / GROUP,
            true,
        );
        att.row_quantized(
            batch - 1,
            &anc,
            &mut scores_simd,
            out_q_row_b.as_mut_ptr(),
            out_s_row_b.as_mut_ptr(),
            0,
            e,
            e / GROUP,
            true,
        );
    }
    assert_eq!(out_q_row, out_q_row_b);
    assert_eq!(out_s_row, out_s_row_b);
}
