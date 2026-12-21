//! Shared byte runs in typo lattice scoring. The caller rounds the match
//! down to a complete UTF-8 character (three bytes in a kana suffix).
#[inline]
pub(super) fn common<const BACK: bool>(a: &[u8], b: &[u8]) -> usize {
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_scalar_at_every_block_boundary() {
        for n in 0..=66 {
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
