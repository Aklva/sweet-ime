//! Symmetric delete keys. Only fixed-width hiragana enter this index.
//! Verify every hit against the actual reading before proposing a change.
pub fn each(text: &str, mut emit: impl FnMut(u32)) {
    const BASE: u32 = 257;
    if text.len() > 48 {
        return;
    }
    let mut prefixes = [0u32; 17];
    let mut n = 0;
    for ch in text.chars() {
        if !('ぁ'..='ゖ').contains(&ch) {
            return;
        }
        prefixes[n + 1] = prefixes[n].wrapping_mul(BASE).wrapping_add(ch as u32);
        n += 1;
    }
    emit(prefixes[n]);
    let (mut power, mut suffix) = (1u32, 0u32);
    for (i, ch) in (0..n).rev().zip(text.chars().rev()) {
        emit(prefixes[i].wrapping_mul(power).wrapping_add(suffix));
        suffix = suffix.wrapping_add(power.wrapping_mul(ch as u32));
        power = power.wrapping_mul(BASE);
    }
}
