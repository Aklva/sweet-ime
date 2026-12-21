//! Shared byte runs in typo lattice scoring. The caller rounds the match
//! down to a complete UTF-8 character (three bytes in a kana suffix).
#[inline]
pub(super) fn common<const BACK: bool>(a: &[u8], b: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if a.len().min(b.len()) >= 128 {
        return x86::dispatch::<BACK>(a, b);
    }
    narrow::<BACK>(a, b)
}

#[inline]
fn narrow<const BACK: bool>(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    #[cfg(target_arch = "x86_64")]
    while n - i >= 16 {
        use std::arch::x86_64::*;
        let start = |len: usize| if BACK { len - i - 16 } else { i };
        // SAFETY: SSE2 is baseline on x86-64. Both unaligned loads
        // are wholly inside the slices because i+16 <= min(len).
        let mask = unsafe {
            let x = _mm_loadu_si128(a.as_ptr().add(start(a.len())).cast());
            let y = _mm_loadu_si128(b.as_ptr().add(start(b.len())).cast());
            _mm_movemask_epi8(_mm_cmpeq_epi8(x, y)) as u16
        };
        if mask != u16::MAX {
            return i + if BACK {
                mask.leading_ones()
            } else {
                mask.trailing_ones()
            } as usize;
        }
        i += 16;
    }
    if n - i >= 8 {
        let chunk = |s: &[u8]| {
            let at = if BACK { s.len() - i - 8 } else { i };
            u64::from_le_bytes(s[at..at + 8].try_into().unwrap())
        };
        let diff = chunk(a) ^ chunk(b);
        if diff != 0 {
            return i
                + (if BACK {
                    diff.leading_zeros()
                } else {
                    diff.trailing_zeros()
                } / 8) as usize;
        }
        i += 8;
    }
    while i < n {
        let index = |len: usize| if BACK { len - i - 1 } else { i };
        if a[index(a.len())] != b[index(b.len())] {
            break;
        }
        i += 1;
    }
    i
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::narrow;
    use std::arch::x86_64::*;
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

    const COLD: u8 = 0;
    const SSE2: u8 = 1;
    const AVX2: u8 = 2;
    const AVX512: u8 = 3;

    // Count matching bytes starting at either end. The final partial
    // vector uses the exact same narrow code as the short-input path.
    macro_rules! wide {
        ($name:ident, $features:literal, $width:literal, $load:ident, $equal:expr) => {
            #[target_feature(enable=$features)]
            unsafe fn $name<const BACK: bool>(a: &[u8], b: &[u8]) -> usize {
                let n = a.len().min(b.len());
                let mut i = 0;
                while n - i >= $width {
                    let offset = |len: usize| if BACK { len - i - $width } else { i };
                    // SAFETY: both offsets leave at least one complete
                    // vector in bounds. Unaligned loads are intentional.
                    let mask = unsafe {
                        let x = $load(a.as_ptr().add(offset(a.len())).cast());
                        let y = $load(b.as_ptr().add(offset(b.len())).cast());
                        ($equal)(x, y)
                    };
                    if mask != !0 {
                        return i
                            + (if BACK {
                                mask.leading_ones()
                            } else {
                                mask.trailing_ones()
                            }) as usize;
                    }
                    i += $width;
                }
                let tail = |len: usize| if BACK { 0..len - i } else { i..len };
                i + narrow::<BACK>(&a[tail(a.len())], &b[tail(b.len())])
            }
        };
    }
    wide!(
        avx2,
        "avx2",
        32,
        _mm256_loadu_si256,
        |x, y| _mm256_movemask_epi8(_mm256_cmpeq_epi8(x, y)) as u32
    );
    wide!(
        avx512,
        "avx512f,avx512bw",
        64,
        _mm512_loadu_si512,
        |x, y| _mm512_cmpeq_epi8_mask(x, y)
    );

    #[inline]
    unsafe fn compare<const BACK: bool>(level: u8, a: &[u8], b: &[u8]) -> usize {
        // SAFETY: callers only use levels validated by supported().
        match level {
            AVX512 => unsafe { avx512::<BACK>(a, b) },
            AVX2 => unsafe { avx2::<BACK>(a, b) },
            _ => narrow::<BACK>(a, b),
        }
    }

    fn supported(level: u8) -> bool {
        match level {
            SSE2 => true,
            AVX2 => is_x86_feature_detected!("avx2"),
            AVX512 => is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw"),
            _ => false,
        }
    }

    const SAMPLES: [usize; 3] = [192, 384, 768];
    static LEVELS: [AtomicU8; SAMPLES.len()] = [const { AtomicU8::new(COLD) }; SAMPLES.len()];

    #[inline]
    pub(super) fn dispatch<const BACK: bool>(a: &[u8], b: &[u8]) -> usize {
        let bucket = match a.len().min(b.len()) {
            ..256 => 0,
            256..512 => 1,
            _ => 2,
        };
        let slot = &LEVELS[bucket];
        let mut level = slot.load(Relaxed);
        if level == COLD {
            // Publish a valid fallback first. Concurrent typing never
            // waits for the thread measuring this size class.
            level = match slot.compare_exchange(COLD, SSE2, Relaxed, Relaxed) {
                Ok(_) => {
                    let choice = calibrate(SAMPLES[bucket]);
                    slot.store(choice, Relaxed);
                    choice
                }
                Err(active) => active,
            };
        }
        // SAFETY: the only published levels are SSE2 or a measured CPU feature.
        unsafe { compare::<BACK>(level, a, b) }
    }

    #[cold]
    fn calibrate(n: usize) -> u8 {
        use std::{hint::black_box, time::Instant};
        if !supported(AVX2) && !supported(AVX512) {
            return SSE2;
        }
        let a = [0u8; SAMPLES[SAMPLES.len() - 1]];
        let mut b = a;
        let mut best = u128::MAX;
        let mut selected = SSE2;
        for level in [SSE2, AVX2, AVX512].into_iter().filter(|&l| supported(l)) {
            let mut times = [0; 5];
            for elapsed in &mut times {
                let start = Instant::now();
                for i in 0..32 {
                    let at = i * n / 32;
                    b[at] = 1;
                    let x = black_box(&a[..n]);
                    let y = black_box(&b[..n]);
                    // SAFETY: supported() checked this level above.
                    unsafe {
                        black_box(compare::<false>(level, x, y));
                        black_box(compare::<true>(level, x, y));
                    }
                    b[at] = 0;
                }
                *elapsed = start.elapsed().as_nanos();
            }
            times.sort_unstable();
            // Keep the narrower ISA when the difference is within noise.
            if level == SSE2 || times[2] * 100 < best * 95 {
                selected = level;
                best = times[2];
            }
        }
        selected
    }

    #[test]
    fn supported_widths_match_scalar_in_both_directions() {
        for level in [SSE2, AVX2, AVX512].into_iter().filter(|&l| supported(l)) {
            for n in [
                0, 15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 255, 256, 257, 511, 512,
                769,
            ] {
                let a = vec![0; n + 3];
                let mut b = vec![0; n];
                for i in 0..=n {
                    if i < n {
                        b[i] = 1;
                    }
                    // SAFETY: supported() checked this level above.
                    unsafe {
                        assert_eq!(compare::<false>(level, &a, &b), i);
                        assert_eq!(
                            compare::<true>(level, &b, &a),
                            if i == n { n } else { n - i - 1 }
                        );
                    }
                    if i < n {
                        b[i] = 0;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_scalar_at_every_block_boundary() {
        for n in 0..=520 {
            for mismatch in 0..=n {
                let a = vec![0; n + 5];
                let mut b = vec![0; n];
                if mismatch < n {
                    b[mismatch] = 1;
                }
                assert_eq!(common::<false>(&a, &b), mismatch);
                assert_eq!(
                    common::<true>(&b, &a),
                    if mismatch == n { n } else { n - 1 - mismatch }
                );
            }
        }
    }
}
