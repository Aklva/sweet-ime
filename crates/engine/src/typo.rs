//! Keystroke typo correction.
//!
//! Single edits of the typed romaji (a dropped, extra, swapped
//! or neighbouring key) are converted and compared with what was typed.
//! V2 also searches a bounded dictionary of frequent inputs.
//! A variant wins when its conversion is much more plausible than the
//! original's, by more than a per-edit penalty.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Duration;

#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn write(&mut self, _bytes: &[u8]) {
        unreachable!("IdentityHasher only hashes u64")
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

mod search;
mod signatures;
use crate::converter::ConverterApi;
use crate::romaji::{self, Composer};

/// Lattice cost charged for one edit (see `Slip::penalty`).
pub const EDIT_PENALTY: i32 = 2500;

/// QWERTY neighbours (same row and the rows above / below).
fn neighbours(c: char) -> &'static str {
    match c {
        'q' => "wa",
        'w' => "qeas",
        'e' => "wrsd",
        'r' => "etdf",
        't' => "ryfg",
        'y' => "tugh",
        'u' => "yihj",
        'i' => "uojk",
        'o' => "ipkl",
        'p' => "ol",
        'a' => "qwsz",
        's' => "awedxz",
        'd' => "serfcx",
        'f' => "drtgvc",
        'g' => "ftyhbv",
        'h' => "gyujnb",
        'j' => "huikmn",
        'k' => "jiolm",
        'l' => "kop",
        'z' => "asx",
        'x' => "zsdc",
        'c' => "xdfv",
        'v' => "cfgb",
        'b' => "vghn",
        'n' => "bhjm",
        'm' => "njk",
        _ => "",
    }
}

/// Keys around those that are left as letters (the "y" of "kakuynin"): a
/// fix has to change one of them. Letters show once a later key rules out
/// every romaji spelling, at most a few keys after the slip.
fn near_stray_letters(b: &[char]) -> Vec<bool> {
    let mut at = vec![false; b.len() + 1];
    let mut composer = Composer::new();
    let letters = |c: &Composer| c.kana().bytes().filter(u8::is_ascii_alphabetic).count();
    let mark = |i: usize, at: &mut Vec<bool>| {
        let end = (i + 1).min(b.len());
        for slot in &mut at[i.saturating_sub(4)..=end] {
            *slot = true;
        }
    };
    romaji::with_active(|table| {
        for (i, &ch) in b.iter().enumerate() {
            let before = letters(&composer);
            composer.push_with(table, ch);
            if letters(&composer) > before {
                mark(i, &mut at);
            }
        }
        let before = letters(&composer);
        composer.flush_with(table);
        if letters(&composer) > before {
            mark(b.len() - 1, &mut at);
            at[b.len()] = true;
        }
    });
    at
}

/// Romaji strings one edit away from `raw`, with their hiragana. Only
/// variants that are fully kana (no leftover letters) are kept, one per
/// distinct reading. Edits are limited to the keys around letters left
/// over, if any, or else to the last `window` keys.
pub fn variants(raw: &str, window: usize) -> Vec<(String, String)> {
    let b: Vec<char> = raw.chars().collect();
    edits_for_chars(&b, window, false)
        .into_iter()
        .map(|(spec, kana, _)| (spec.materialize(&b), kana))
        .collect()
}

/// The kind of slip a variant undoes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slip {
    /// A key was missed (the variant adds it).
    Missing,
    /// An omitted onset or doubled consonant. Many replacements are legal
    /// romaji, so these need stronger evidence than an omitted vowel.
    MissingConsonant,
    /// A key was pressed twice or brushed (the variant drops it).
    Extra,
    /// A stray key adjacent to either surrounding keystroke.
    BrushedNeighbour,
    Repeated,
    Swapped,
    /// A key next to the right one was pressed.
    Neighbour,
}

impl Slip {
    /// Lattice cost charged for undoing the slip. Tuned with the
    /// `typo_eval` example: dropping a key is the riskiest fix (it often
    /// leaves another valid word) unless a nearby key explains the slip.
    fn penalty(self) -> i32 {
        match self {
            Slip::Extra => EDIT_PENALTY + 1550,
            Slip::BrushedNeighbour => EDIT_PENALTY + 450,
            Slip::Repeated => EDIT_PENALTY,
            Slip::Swapped => EDIT_PENALTY - 500,
            Slip::Missing | Slip::Neighbour => EDIT_PENALTY,
            Slip::MissingConsonant => EDIT_PENALTY + 800,
        }
    }
}

/// Keys around suspicious kana byte spans (high-cost nodes/transitions on the
/// Viterbi best path). Maps each kana byte span back to the romaji key indices
/// that produced it, padded by a small margin so edits before/after are covered.
fn near_kana_spans(b: &[char], spans: &[(usize, usize)]) -> Vec<bool> {
    let mut at = vec![false; b.len() + 1];
    if spans.is_empty() {
        return at;
    }
    let mut composer = Composer::new();
    let mut key_kana_pos = Vec::with_capacity(b.len() + 1);
    key_kana_pos.push(0usize);
    let total_kana = romaji::with_active(|table| {
        for &ch in b {
            composer.push_with(table, ch);
            key_kana_pos.push(composer.kana().len());
        }
        composer.flush_with(table);
        composer.kana().len()
    });
    for &(start, end) in spans {
        let mut first_key = b.len();
        let mut last_key = 0usize;
        for i in 0..b.len() {
            let k_start = key_kana_pos[i];
            let k_end = if i + 1 == b.len() {
                total_kana
            } else {
                key_kana_pos[i + 1]
            };
            if k_end >= start && k_start <= end {
                first_key = first_key.min(i);
                last_key = last_key.max(i);
            }
        }
        if first_key <= last_key {
            let lo = first_key.saturating_sub(4);
            let hi = (last_key + 4).min(b.len());
            for flag in &mut at[lo..=hi] {
                *flag = true;
            }
        }
    }
    at
}

#[derive(Clone, Copy)]
struct EditSpec {
    i: usize,
    edit: [char; 2],
    edit_len: u8,
    tail_start: usize,
}

impl EditSpec {
    fn materialize(self, b: &[char]) -> String {
        let mut keys = String::with_capacity(b.len() + 2);
        keys.extend(&b[..self.i]);
        keys.extend(&self.edit[..self.edit_len as usize]);
        keys.extend(&b[self.tail_start..]);
        keys
    }
}

fn edits_for_chars(b: &[char], window: usize, earlier: bool) -> Vec<(EditSpec, String, Slip)> {
    let mut at = near_stray_letters(b);
    if !at.contains(&true) {
        let from = b.len().saturating_sub(window);
        if earlier {
            at[..from].fill(true);
        } else {
            at[from..].fill(true);
        }
    }
    edits_at(b, &at)
}

fn edits_at(b: &[char], at: &[bool]) -> Vec<(EditSpec, String, Slip)> {
    let from = at.iter().position(|&x| x).unwrap_or(b.len());
    if from > b.len() {
        return Vec::new();
    }
    romaji::with_active(|table| {
        // Keep the pending romaji as well as the kana before each edit, so a
        // variant only reprocesses the part of the input that could change.
        let mut composer = Composer::new();
        for &ch in &b[..from] {
            composer.push_with(table, ch);
        }
        let mut prefixes = Vec::with_capacity(b.len() - from + 1);
        for &ch in &b[from..] {
            prefixes.push(composer.clone());
            composer.push_with(table, ch);
        }
        prefixes.push(composer.clone());
        composer.flush_with(table);
        let orig_kana = composer.kana();
        let mut variant = Composer::new();
        // A digit can rewrite punctuation already emitted by the composer.
        let reuse_tail = b.iter().all(|ch| ch.is_ascii_alphabetic());
        // An edit cannot remove letters already emitted in its prefix.
        // Likewise a reused suffix must be free of unresolved letters.
        let first_letter = orig_kana
            .bytes()
            .position(|c| c.is_ascii_alphabetic())
            .unwrap_or(orig_kana.len());
        let after_last_letter = orig_kana
            .as_bytes()
            .iter()
            .rposition(u8::is_ascii_alphabetic)
            .map_or(0, |i| i + 1);
        let capacity = (at.iter().filter(|&&active| active).count() * 12).min(512);
        let mut out: Vec<(EditSpec, String, Slip)> = Vec::with_capacity(capacity);
        // Map a word-at-a-time hash of `kana` to its index in `out`, avoiding a second
        // `String` allocation per unique variant.
        let mut seen: HashMap<u64, usize, BuildHasherDefault<IdentityHasher>> =
            HashMap::with_capacity_and_hasher(capacity, Default::default());
        let hash_str = |s: &str| -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            let (blocks, rest) = s.as_bytes().as_chunks::<8>();
            for block in blocks {
                h ^= u64::from_le_bytes(*block);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            for &b in rest {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        };
        let mut add = |i: usize, edit: &[char], tail_start: usize, slip: Slip| {
            if !at[i] {
                return;
            }
            let tail = &b[tail_start..];
            let prefix = &prefixes[i - from];
            let start = prefix.kana().len();
            if reuse_tail && start > first_letter {
                return;
            }
            variant.clone_from(prefix);
            for &ch in edit {
                variant.push_with(table, ch);
            }
            let mut reused = false;
            for (offset, &ch) in tail.iter().enumerate() {
                if reuse_tail {
                    let original = &prefixes[tail_start + offset - from];
                    if variant.pending() == original.pending() {
                        if original.kana().len() < after_last_letter
                            || has_unresolved_romaji(&variant.kana()[start..])
                        {
                            return;
                        }
                        variant.append_resolved(&orig_kana[original.kana().len()..]);
                        reused = true;
                        break;
                    }
                }
                variant.push_with(table, ch);
            }
            if !reused {
                variant.flush_with(table);
            }
            let kana = variant.kana();
            if kana.is_empty() || kana == orig_kana || (!reused && has_unresolved_romaji(kana)) {
                return;
            }
            let mut edit_buf = ['\0'; 2];
            for (dst, &src) in edit_buf.iter_mut().zip(edit.iter()) {
                *dst = src;
            }
            let spec = EditSpec {
                i,
                edit: edit_buf,
                edit_len: edit.len() as u8,
                tail_start,
            };
            let h = hash_str(kana);
            let existing = match seen.entry(h) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(out.len());
                    None
                }
                std::collections::hash_map::Entry::Occupied(hit) if out[*hit.get()].1 == kana => {
                    Some(*hit.get())
                }
                _ => out.iter().position(|(_, s, _)| s == kana),
            };
            if let Some(index) = existing {
                let (prev_spec, _, previous): &mut (EditSpec, String, Slip) = &mut out[index];
                if slip.penalty() < previous.penalty() {
                    *prev_spec = spec;
                    *previous = slip;
                }
            } else {
                out.push((spec, kana.to_owned(), slip));
            }
        };
        // Give a missing n (ん) a chance before the broader search.
        for i in from..=b.len() {
            add(i, &['n'], i, Slip::Missing);
        }
        for i in from..b.len() {
            if !b[i].is_ascii_alphabetic() {
                continue;
            }
            // Extra key.
            let repeated = b.get(i + 1) == Some(&b[i]);
            add(
                i,
                &[],
                i + 1,
                if repeated {
                    Slip::Repeated
                } else if [i.wrapping_sub(1), i + 1]
                    .into_iter()
                    .any(|j| b.get(j).is_some_and(|&key| neighbours(key).contains(b[i])))
                {
                    Slip::BrushedNeighbour
                } else {
                    Slip::Extra
                },
            );
            // Swapped keys.
            if i + 1 < b.len() && b[i] != b[i + 1] {
                add(i, &[b[i + 1], b[i]], i + 2, Slip::Swapped);
            }
            // Neighbouring key.
            for n in neighbours(b[i]).chars() {
                add(i, &[n], i + 1, Slip::Neighbour);
            }
        }
        for i in from..b.len() {
            let ch = b[i];
            if "aiueoy".contains(ch) {
                for onset in "kstmgzdbprfwcjv".chars() {
                    add(i, &[onset], i, Slip::MissingConsonant);
                }
            } else if ch == 'h' {
                for onset in ['s', 'c'] {
                    add(i, &[onset], i, Slip::MissingConsonant);
                }
            } else if ch == 's' {
                add(i, &['t'], i, Slip::MissingConsonant);
                if ch != b.get(i.wrapping_sub(1)).copied().unwrap_or('\0') {
                    add(i, &[ch], i, Slip::MissingConsonant);
                }
            } else if ch.is_ascii_lowercase()
                && ch != 'n'
                && ch != b.get(i.wrapping_sub(1)).copied().unwrap_or('\0')
            {
                add(i, &[ch], i, Slip::MissingConsonant);
            }
        }
        // Other missing keys: vowels, y (yoon) and h (sh/ch).
        for i in from..=b.len() {
            for k in "aiueoyh".chars() {
                add(i, &[k], i, Slip::Missing);
            }
        }
        out
    })
}

/// A suggested correction of the typed romaji.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Correction {
    pub raw: String,
    pub reading: String,
    /// Best conversion of `reading`.
    pub surface: String,
}

pub(crate) fn has_unresolved_romaji(reading: &str) -> bool {
    reading.bytes().any(|c| c.is_ascii_alphabetic())
}

/// The best correction of `raw` if it beats the typed text by more than
/// the edit's penalty (plus `margin`). Stops after `budget`.
pub fn correct(
    conv: &dyn ConverterApi,
    raw: &str,
    margin: i32,
    budget: Duration,
) -> Option<Correction> {
    correct_with_gain(conv, raw, margin, budget).map(|(fix, _)| fix)
}

/// Whether `kana` contains an unnatural romaji slip sequence such as `んお`
/// (from typing `nn` before `o`, e.g. `eiganno`) or `っ` before a voiced/nasal/
/// liquid consonant (e.g. `kare-ddatte` -> `かれーっだって`).
pub(crate) fn has_unnatural_kana(kana: &str) -> bool {
    if kana.contains("んお") {
        return true;
    }
    let mut chars = kana.chars().peekable();
    while let Some(c) = chars.next() {
        if c == 'っ'
            && let Some(&next) = chars.peek()
            && "がぎぐげござじずぜぞだぢづでどばびぶべぼなにぬねのまみむめもらりるれろわをん"
                .contains(next)
        {
            return true;
        }
    }
    false
}

pub(crate) fn correct_with_gain(
    conv: &dyn ConverterApi,
    raw: &str,
    margin: i32,
    budget: Duration,
) -> Option<(Correction, i64)> {
    let typed = romaji::to_hiragana(raw);
    correct_with_typed(conv, raw, &typed, None, margin, budget)
}

pub fn correct_with_spans(
    conv: &dyn ConverterApi,
    raw: &str,
    typed: &str,
    spans: &[(usize, usize)],
    margin: i32,
    budget: Duration,
) -> Option<(Correction, i64)> {
    correct_with_typed(conv, raw, typed, Some(spans), margin, budget)
}

fn correct_with_typed(
    conv: &dyn ConverterApi,
    raw: &str,
    typed: &str,
    precomputed_spans: Option<&[(usize, usize)]>,
    margin: i32,
    budget: Duration,
) -> Option<(Correction, i64)> {
    if typed.is_empty() {
        return None;
    }
    let budget = if !budget.is_zero() && crate::system_load::state().is_low_load() {
        (budget / 2).max(Duration::from_millis(1))
    } else {
        budget
    };
    const RECENT_KEYS: usize = 16;
    let unresolved = has_unresolved_romaji(typed);
    let typed_unnatural = !unresolved && has_unnatural_kana(typed);
    let raw_chars: Vec<char>;
    let mut variants = if unresolved {
        raw_chars = raw.chars().collect();
        edits_for_chars(&raw_chars, RECENT_KEYS, false)
    } else if raw.len() <= RECENT_KEYS {
        // Skip exhaustive variant generation when every step on the best path
        // is already a common word/transition and the kana has no slip pattern.
        let owned_spans;
        let spans = match precomputed_spans {
            Some(spans) => spans,
            None => {
                if typed_unnatural {
                    &[][..]
                } else {
                    owned_spans = conv.suspicious_kana_spans(typed, 3800);
                    &owned_spans
                }
            }
        };
        if !typed_unnatural && spans.is_empty() {
            return None;
        }
        raw_chars = raw.chars().collect();
        if typed_unnatural || spans.is_empty() {
            edits_for_chars(&raw_chars, RECENT_KEYS, false)
        } else {
            let at = near_kana_spans(&raw_chars, spans);
            edits_at(&raw_chars, &at)
        }
    } else {
        // For longer all-kana input, focus on high-cost regions of the Viterbi
        // best path. Clean sentences have no suspicious spans and return
        // immediately instead of burning the full typo budget on fruitless edits.
        let owned_spans;
        let spans = match precomputed_spans {
            Some(spans) => spans,
            None => {
                let min_step_cost = if typed_unnatural {
                    4800
                } else {
                    4800 + (margin - 1000).clamp(0, 600)
                };
                owned_spans = conv.suspicious_kana_spans(typed, min_step_cost);
                &owned_spans
            }
        };
        if spans.is_empty() {
            return None;
        }
        raw_chars = raw.chars().collect();
        let at = near_kana_spans(&raw_chars, spans);
        edits_at(&raw_chars, &at)
    };
    variants.sort_by_key(|v| v.2.penalty());

    let indexed = crate::engine_v2::enabled()
        && !romaji::HAS_CUSTOM.load(std::sync::atomic::Ordering::Acquire)
        && raw.bytes().all(|b| b.is_ascii_lowercase());
    let capacity = variants.len() + usize::from(indexed) * 4;
    let mut penalties = Vec::with_capacity(capacity);
    let mut readings = Vec::with_capacity(capacity);
    let mut min_gains = Vec::with_capacity(capacity);
    for (spec, kana, slip) in &mut variants {
        let prior = if indexed {
            search::prior(&raw_chars, *spec, *slip)
        } else {
            0
        };
        penalties.push(slip.penalty() + prior);
        min_gains.push(i64::from(if typed_unnatural && !has_unnatural_kana(kana) {
            margin.min(1800)
        } else {
            margin
        }));
        readings.push(std::mem::take(kana));
    }
    let mut extra_keys = Vec::new();
    if indexed {
        for (keys, kana, cost) in search::suggestions(raw, typed, unresolved) {
            if let Some(index) = readings.iter().position(|s| s == kana) {
                penalties[index] = penalties[index].min(cost);
            } else {
                extra_keys.push(keys);
                readings.push(kana.to_owned());
                penalties.push(cost);
                min_gains.push(i64::from(margin));
            }
        }
    }
    let (index, gain) = conv.typo_choose(typed, &readings, &penalties, &min_gains, budget)?;
    let raw = if let Some((spec, _, _)) = variants.get(index) {
        spec.materialize(&raw_chars)
    } else {
        extra_keys.get(index - variants.len())?.to_string()
    };
    let reading = readings.swap_remove(index);
    let surface = conv.convert(&reading, &[], 1).into_iter().next()?.surface();
    Some((
        Correction {
            raw,
            reading,
            surface,
        },
        gain,
    ))
}

#[cfg(test)]
#[test]
fn reused_romaji_tails_match_replaying_the_whole_edit() {
    for raw in [
        "kyouhaiitenkidesune",
        "konnnitiha",
        "mattete",
        "a1b2c",
        "ko-hi-",
        "shinnkannsen",
        "kyaxtsu",
    ] {
        for (keys, kana) in variants(raw, 16) {
            assert_eq!(kana, romaji::to_hiragana(&keys), "{raw} -> {keys}");
        }
    }
}

#[test]
fn extra_key_cost_depends_on_both_neighbours() {
    let deletion = |raw: &str| {
        let chars: Vec<_> = raw.chars().collect();
        edits_at(&chars, &vec![true; chars.len() + 1])
            .into_iter()
            .find(|(spec, _, _)| spec.materialize(&chars) == "ka")
            .unwrap()
            .2
    };
    assert_eq!(deletion("kja"), Slip::BrushedNeighbour);
    assert_eq!(deletion("kqa"), Slip::BrushedNeighbour);
    assert_eq!(deletion("kfa"), Slip::Extra);
    assert_eq!(deletion("kka"), Slip::Repeated);
}
