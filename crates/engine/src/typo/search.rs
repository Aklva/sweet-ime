//! Bounded dictionary proposals for the v2 correction pass.
use super::{EditSpec, neighbours, signatures};
include!(concat!(env!("OUT_DIR"), "/typo_index.rs"));

/// Change in log likelihood around an edit. Unchanged bigrams cancel.
/// Only a small prior: a common spelling must not override lattice evidence.
pub(super) fn prior(keys: &[char], edit: EditSpec, slip: super::Slip) -> i32 {
    let key = |ch: char| {
        if ch.is_ascii_lowercase() {
            ch as usize - 'a' as usize
        } else {
            26
        }
    };
    let left = keys.get(edit.i.wrapping_sub(1)).copied().map_or(26, key);
    let right = keys.get(edit.tail_start).copied().map_or(26, key);
    let score = |part: &[char]| {
        let mut prev = left;
        let mut total = 0;
        for &c in part {
            let next = key(c);
            total += i32::from(WEIGHTS[prev][next]);
            prev = next;
        }
        total + i32::from(WEIGHTS[prev][right])
    };
    let diff = score(&keys[edit.i..edit.tail_start]) - score(&edit.edit[..edit.edit_len as usize]);
    // A stray key next to the preceding or following key is more
    // plausible than an arbitrary deletion that shortens a valid word.
    let physical = if slip == super::Slip::Extra {
        let hit = keys[edit.i];
        if [edit.i.wrapping_sub(1), edit.tail_start]
            .into_iter()
            .any(|j| keys.get(j).is_some_and(|&k| neighbours(k).contains(hit)))
        {
            super::EDIT_PENALTY + 450 - slip.penalty()
        } else {
            super::EDIT_PENALTY + 1550 - slip.penalty()
        }
    } else {
        0
    };
    physical + (diff * 2).clamp(-220, 220)
}

fn one_edit(a: &str, b: &str) -> bool {
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if a.len() - b.len() > 3 || a == b {
        return false;
    }
    let i = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count() * 3;
    if a.len() != b.len() {
        return a[i + 3..] == b[i..];
    }
    a[i + 3..] == b[i + 3..]
        || (i + 6 <= a.len()
            && a[i..i + 3] == b[i + 3..i + 6]
            && a[i + 3..i + 6] == b[i..i + 3]
            && a[i + 6..] == b[i + 6..])
}

#[derive(Default)]
struct Search {
    hits: Vec<(u16, u8)>,
    remaining: usize,
}

fn edges(node: u16) -> &'static [(u8, u16)] {
    let (_, first, count) = NODES[node as usize];
    &EDGES[first as usize..first as usize + count as usize]
}

impl Search {
    fn offer(&mut self, id: u16, cost: u8) {
        if let Some((_, old)) = self.hits.iter_mut().find(|(n, _)| *n == id) {
            *old = (*old).min(cost);
        } else if self.hits.len() < 16 {
            self.hits.push((id, cost));
        }
    }

    fn symmetric(&mut self, typed: &str) {
        signatures::each(typed, |key| {
            let start = DELETES.partition_point(|&v| v >> 16 < u64::from(key));
            for &v in DELETES[start..].iter().take(16) {
                if v >> 16 != u64::from(key) {
                    break;
                }
                let id = v as u16;
                if one_edit(typed, WORDS[id as usize].1) {
                    self.offer(id, 6);
                }
            }
        });
    }

    // Follow exact transitions first. Integer weights bound recursion by
    // both edit cost and visited nodes, including insertions at the end.
    fn walk(&mut self, node: u16, input: &[u8], spent: u8, limit: u8) {
        if self.remaining == 0 {
            return;
        }
        // Only insertions and deletions change length. A subtree whose
        // terminal lengths cannot fit the remaining budget is impossible.
        let radius = usize::from((limit - spent) / 3);
        let lo = input.len().saturating_sub(radius);
        let hi = input.len() + radius;
        let allowed = ((1u32 << (hi + 1)) - 1) & (u32::MAX << lo);
        if LENGTHS[node as usize] & allowed == 0 {
            return;
        }
        self.remaining -= 1;
        let next = edges(node);
        if input.is_empty() {
            let id = NODES[node as usize].0;
            if id != u16::MAX && spent > 0 {
                self.offer(id, spent);
            }
        } else if let Some(&(_, child)) = next.iter().find(|&&(k, _)| k == input[0]) {
            self.walk(child, &input[1..], spent, limit);
        }
        if spent + 2 > limit || self.remaining == 0 {
            return;
        }
        if input.len() >= 2
            && input[0] != input[1]
            && let Some(&(_, a)) = next.iter().find(|&&(k, _)| k == input[1])
            && let Some(&(_, b)) = edges(a).iter().find(|&&(k, _)| k == input[0])
        {
            self.walk(b, &input[2..], spent + 2, limit);
        }
        if spent + 3 <= limit && !input.is_empty() {
            self.walk(node, &input[1..], spent + 3, limit);
        }
        for &(k, child) in next {
            if self.remaining == 0 {
                break;
            }
            if let Some((&ch, tail)) = input.split_first()
                && k != ch
            {
                let cost = if neighbours(ch as char).contains(k as char) {
                    2
                } else {
                    5
                };
                if spent + cost <= limit {
                    self.walk(child, tail, spent + cost, limit);
                }
            }
            if spent + 3 <= limit {
                self.walk(child, input, spent + 3, limit);
            }
        }
    }
}

pub(super) fn suggestions(
    raw: &str,
    typed: &str,
    unresolved: bool,
) -> impl Iterator<Item = (&'static str, &'static str, i32)> {
    let mut search = Search {
        remaining: 256,
        ..Default::default()
    };
    if (5..=22).contains(&raw.len()) {
        if !unresolved {
            search.symmetric(typed);
        }
        search.walk(
            0,
            raw.as_bytes(),
            0,
            if unresolved && raw.len() >= 7 { 6 } else { 3 },
        );
    }
    search.hits.into_iter().filter_map(move |(id, cost)| {
        let (keys, kana) = WORDS[id as usize];
        (kana != typed).then_some((
            keys,
            kana,
            match cost {
                2 => 1900,
                3 => 2250,
                4 => 3850,
                5 => 4300,
                _ => 4800,
            },
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deletion_signatures_find_all_single_edit_types() {
        for typed in ["かくに", "かくにんん", "かきにん", "くかにん"] {
            let mut s = Search::default();
            s.symmetric(typed);
            assert!(
                s.hits
                    .iter()
                    .any(|&(id, _)| WORDS[id as usize].1 == "かくにん"),
                "{typed}"
            );
        }
        assert!(!one_edit("かくにん", "かくにん"));
        assert!(!one_edit("かくにん", "かきんに"));
    }
    #[test]
    fn trie_orders_physical_edits_and_bounds_work() {
        for (raw, cost) in [
            ("kakunim", 2),
            ("kakuinn", 2),
            ("kakunn", 3),
            ("kakumim", 4),
        ] {
            let mut s = Search {
                remaining: 256,
                ..Default::default()
            };
            s.walk(0, raw.as_bytes(), 0, 6);
            assert!(
                s.hits
                    .iter()
                    .any(|&(id, d)| WORDS[id as usize].0 == "kakunin" && d == cost),
                "{raw} {:?}",
                s.hits
            );
        }
    }
    #[test]
    fn all_indexed_spellings_replay_and_duplicate_deletes_are_safe() {
        let table = crate::romaji::Table::new(&crate::romaji::default_rules());
        for &(raw, kana) in WORDS {
            assert_eq!(table.to_hiragana(raw), kana);
            assert!(suggestions(raw, kana, false).all(|(_, k, _)| k != kana));
        }
        assert!(
            suggestions("kakumim", "かくみm", true)
                .any(|(keys, kana, _)| keys == "kakunin" && kana == "かくにん")
        );
        assert!(
            suggestions("q".repeat(64).as_str(), "q", true)
                .next()
                .is_none()
        );
    }

    #[test]
    fn model_prefers_common_key_pairs() {
        assert!(WEIGHTS[10][0] > WEIGHTS[10][16]);
        eprintln!(
            "{} words, {} nodes, {} deletion keys",
            WORDS.len(),
            NODES.len(),
            DELETES.len()
        );
    }
}
