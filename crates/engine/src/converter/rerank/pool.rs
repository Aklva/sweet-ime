//! The lattice candidates offered to the reranker: diverse paths,
//! homophone variants and crossovers that keep the user's words.

use crate::converter::{Conversion, Converter, Word};
use std::borrow::Borrow;
use std::rc::Rc;

pub(super) fn words_iter<T: Borrow<Word>>(words: &[T]) -> impl Iterator<Item = (usize, usize, &T)> {
    words.iter().scan(0, |at, word| {
        let start = *at;
        *at += word.borrow().reading.len();
        Some((start, *at, word))
    })
}

/// Words of `c` as (reading start, reading end, word), offsets in bytes.
pub(super) fn spans(c: &Conversion) -> impl Iterator<Item = (usize, usize, &Word)> {
    c.segments
        .iter()
        .flat_map(|s| &s.words)
        .scan(0, |at, word| {
            let start = *at;
            *at += word.reading.len();
            Some((start, *at, word))
        })
}

pub(super) fn word_spans(c: &Conversion) -> Vec<(usize, usize, &str)> {
    spans(c)
        .map(|(start, end, word)| (start, end, word.surface.as_str()))
        .collect()
}

fn raw_word_spans(words: &[Rc<Word>]) -> Vec<(usize, usize, &str)> {
    words_iter(words)
        .map(|(start, end, word)| (start, end, word.surface.as_str()))
        .collect()
}

pub(super) fn has_surface(candidate: &Conversion, mut surface: &str) -> bool {
    for segment in &candidate.segments {
        let Some(rest) = surface.strip_prefix(segment.surface.as_str()) else {
            return false;
        };
        surface = rest;
    }
    surface.is_empty()
}

pub(super) fn personal_spans(c: &Conversion) -> Vec<(usize, usize, &str)> {
    spans(c)
        .filter(|(_, _, word)| word.learned || word.user)
        .map(|(start, end, word)| (start, end, word.surface.as_str()))
        .collect()
}

fn personal_spans_in_words(words: &[Rc<Word>]) -> Vec<(usize, usize, &str)> {
    words_iter(words)
        .filter(|(_, _, word)| word.learned || word.user)
        .map(|(start, end, word)| (start, end, word.surface.as_str()))
        .collect()
}

pub(super) fn keeps_personal_words(c: &Conversion, personal: &[(usize, usize, &str)]) -> bool {
    if personal.is_empty() {
        return true;
    }
    let words = word_spans(c);
    personal.iter().all(|span| words.contains(span))
}

fn keeps_personal_in_words(words: &[Rc<Word>], personal: &[(usize, usize, &str)]) -> bool {
    if personal.is_empty() {
        return true;
    }
    personal.iter().all(|&(ps, pe, psurf)| {
        words_iter(words).any(|(s, e, w)| s == ps && e == pe && w.surface == psurf)
    })
}

/// Alternatives `convert_best` offers the reranker beyond its N-best.
const RERANK_EXTRA: usize = 2;

/// Maximum number of synthesized 2-way crossover candidates combining disjoint
/// single-region alternatives from `diverse`.
const RERANK_CROSSOVER: usize = 3;

type RawCandidate = (i32, String, Vec<Rc<Word>>);

/// Extracts the maximal contiguous byte spans where `words` differs from `best`.
pub(super) fn diff_spans<T: Borrow<Word>>(
    words: &[T],
    best: &[(usize, usize, &str)],
) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (start, end, word) in words_iter(words) {
        if best.contains(&(start, end, word.borrow().surface.as_str())) {
            continue;
        }
        if let Some(last) = out.last_mut()
            && last.1 == start
        {
            last.1 = end;
        } else {
            out.push((start, end));
        }
    }
    out
}

/// Combines disjoint single-region edits onto `base` by taking each
/// edit's words inside its byte span and `base`'s words everywhere else.
/// Returns `None` if any spans overlap or fail to align on word boundaries.
pub(super) fn crossover_multi_words<T: Borrow<Word> + Clone>(
    base: &[T],
    edits: &[(&[T], (usize, usize))],
) -> Option<Vec<T>> {
    if edits.is_empty() {
        return None;
    }
    let mut ordered: Vec<(&[T], (usize, usize))> = edits.to_vec();
    ordered.sort_unstable_by_key(|&(_, (start, _))| start);
    for pair in ordered.windows(2) {
        if pair[0].1.1 > pair[1].1.0 {
            return None;
        }
    }
    let slice_words = |src: &[T], from: usize, to: usize, out: &mut Vec<T>| -> bool {
        if from == to {
            return true;
        }
        let mut pos = from;
        for (start, end, word) in words_iter(src) {
            if end <= from {
                continue;
            }
            if start >= to {
                break;
            }
            if start != pos || end > to {
                return false;
            }
            out.push(word.clone());
            pos = end;
        }
        pos == to
    };
    let total_len: usize = base.iter().map(|w| w.borrow().reading.len()).sum();
    let mut out = Vec::with_capacity(base.len());
    let mut cursor = 0usize;
    for (src, (start, end)) in ordered {
        if !slice_words(base, cursor, start, &mut out) || !slice_words(src, start, end, &mut out) {
            return None;
        }
        cursor = end;
    }
    if !slice_words(base, cursor, total_len, &mut out) {
        return None;
    }
    Some(out)
}

/// Maximum number of alternatives for the same byte span placed in the primary
/// `n` reranker slots before deferring to other regions. When a reading has
/// only one ambiguous span, deferred candidates still fill the remaining slots.
const MAX_PER_REGION: usize = 4;

/// Selects diverse raw candidates from the cost-ordered `pool`: up to `n` best
/// candidates without letting one ambiguous span monopolize all slots, then up
/// to [`RERANK_EXTRA`] cheapest alternatives for uncovered regions, plus
/// cost-ordered disjoint 2-way (and up to one 3-way) crossover candidates.
pub(super) fn diverse_raw(
    conv: &Converter,
    pool: &[RawCandidate],
    n: usize,
    bos_rid: u16,
) -> Vec<RawCandidate> {
    if pool.len() <= 2 {
        return pool.to_vec();
    }
    let base_cost = pool[0].0;
    let best = raw_word_spans(&pool[0].2);
    let personal = personal_spans_in_words(&pool[0].2);
    let (extra_limit, crossover_limit) = if n >= 16 {
        (RERANK_EXTRA * 2, RERANK_CROSSOVER * 2)
    } else {
        (RERANK_EXTRA, RERANK_CROSSOVER)
    };
    type Span = (usize, usize);
    type DeferredCandidate = (usize, Option<Span>, Vec<Span>);
    type SpanEdit = (usize, Span);
    type PairJob = (u8, i32, SpanEdit, SpanEdit);

    let mut picked: Vec<usize> = Vec::with_capacity(n + extra_limit);
    picked.push(0);
    let mut deferred: Vec<DeferredCandidate> = Vec::new();
    let mut region_counts: Vec<(Span, usize)> = Vec::new();
    let mut covered_spans: Vec<Span> = Vec::new();
    let mut single_sources: Vec<(usize, Span, i32)> = Vec::new();

    for (i, (cost, _, words)) in pool.iter().enumerate().skip(1) {
        if picked.len() >= n {
            break;
        }
        if !keeps_personal_in_words(words, &personal) {
            picked.push(i);
            continue;
        }
        let spans = diff_spans(words, &best);
        let single = (spans.len() == 1).then(|| spans[0]);
        if let Some(span) = single {
            if let Some((_, count)) = region_counts.iter_mut().find(|(s, _)| *s == span) {
                if *count >= MAX_PER_REGION {
                    deferred.push((i, single, spans));
                    continue;
                }
                *count += 1;
            } else {
                region_counts.push((span, 1));
            }
            single_sources.push((i, span, (*cost - base_cost).max(0)));
        }
        for &sp in &spans {
            if !covered_spans.contains(&sp) {
                covered_spans.push(sp);
            }
        }
        picked.push(i);
    }
    for (i, single, spans) in deferred {
        if picked.len() >= n {
            break;
        }
        if let Some(span) = single {
            single_sources.push((i, span, (pool[i].0 - base_cost).max(0)));
        }
        for sp in spans {
            if !covered_spans.contains(&sp) {
                covered_spans.push(sp);
            }
        }
        picked.push(i);
    }
    for (i, (cost, _, words)) in pool.iter().enumerate().skip(1) {
        if picked.len() >= n + extra_limit {
            break;
        }
        if picked.contains(&i) || !keeps_personal_in_words(words, &personal) {
            continue;
        }
        let spans = diff_spans(words, &best);
        if spans.is_empty() {
            continue;
        }
        if spans
            .iter()
            .all(|&(rs, re)| !covered_spans.iter().any(|&(a, b)| rs < b && a < re))
        {
            if spans.len() == 1 {
                single_sources.push((i, spans[0], (*cost - base_cost).max(0)));
            }
            for sp in spans {
                covered_spans.push(sp);
            }
            picked.push(i);
        }
    }

    let mut out: Vec<RawCandidate> = picked.iter().map(|&i| pool[i].clone()).collect();
    if single_sources.len() < 2 {
        return out;
    }

    // Group single-region sources by span so the first region's variants cannot
    // exhaust `crossover_limit` before pairs of later regions are considered.
    let mut primary_per_span: Vec<(usize, (usize, usize), i32)> = Vec::new();
    let mut secondary_per_span: Vec<(usize, (usize, usize), i32)> = Vec::new();
    for &(idx, span, delta) in &single_sources {
        if !primary_per_span.iter().any(|&(_, s, _)| s == span) {
            primary_per_span.push((idx, span, delta));
        } else if !secondary_per_span.iter().any(|&(_, s, _)| s == span) {
            secondary_per_span.push((idx, span, delta));
        }
    }

    // Rank disjoint primary-pair combinations by combined cost delta first,
    // followed by primary+secondary pairs if slots remain.
    let mut pair_jobs: Vec<PairJob> = Vec::new();
    for a in 0..primary_per_span.len() {
        for b in (a + 1)..primary_per_span.len() {
            let (ia, ra, da) = primary_per_span[a];
            let (ib, rb, db) = primary_per_span[b];
            if ra.1 <= rb.0 || rb.1 <= ra.0 {
                pair_jobs.push((0, da.saturating_add(db), (ia, ra), (ib, rb)));
            }
        }
    }
    for &(ia, ra, da) in &primary_per_span {
        for &(ib, rb, db) in &secondary_per_span {
            if ra.1 <= rb.0 || rb.1 <= ra.0 {
                pair_jobs.push((1, da.saturating_add(db), (ia, ra), (ib, rb)));
            }
        }
    }
    pair_jobs.sort_by_key(|&(tier, delta, (ia, _), (ib, _))| (tier, delta, ia, ib));

    type Edit<'a> = (&'a [Rc<Word>], Span);
    let mut try_add_crossover = |edits: &[Edit<'_>]| -> bool {
        let Some(words) = crossover_multi_words(&pool[0].2, edits) else {
            return false;
        };
        if !keeps_personal_in_words(&words, &personal) {
            return false;
        }
        let target: String = words.iter().map(|w| w.surface.as_str()).collect();
        if out.iter().any(|(_, s, _)| *s == target) {
            return false;
        }
        if let Some(found) = pool
            .iter()
            .enumerate()
            .skip(1)
            .find(|(idx, (_, s, w))| {
                !picked.contains(idx) && *s == target && keeps_personal_in_words(w, &personal)
            })
            .map(|(idx, _)| idx)
        {
            picked.push(found);
            out.push(pool[found].clone());
            true
        } else {
            let mut cost = 0i32;
            let mut prev_rid = bos_rid;
            for w in &words {
                cost = cost
                    .saturating_add(conv.dict.connection(prev_rid, w.lid))
                    .saturating_add(w.cost);
                prev_rid = w.rid;
            }
            cost = cost.saturating_add(conv.dict.connection(prev_rid, 0));
            out.push((cost, target, words));
            true
        }
    };

    let mut added_crossovers = 0usize;
    for (_, _, (ia, ra), (ib, rb)) in pair_jobs {
        if added_crossovers >= crossover_limit {
            break;
        }
        let edits = [(pool[ia].2.as_slice(), ra), (pool[ib].2.as_slice(), rb)];
        if try_add_crossover(&edits) {
            added_crossovers += 1;
        }
    }

    // When a sentence has 3+ mutually disjoint ambiguous regions, also
    // synthesize the single cheapest 3-way joint combination.
    if primary_per_span.len() >= 3 {
        let mut best_triple: Option<(i32, [SpanEdit; 3])> = None;
        for a in 0..primary_per_span.len() {
            let (ia, ra, da) = primary_per_span[a];
            for b in (a + 1)..primary_per_span.len() {
                let (ib, rb, db) = primary_per_span[b];
                if !(ra.1 <= rb.0 || rb.1 <= ra.0) {
                    continue;
                }
                for &(ic, rc, dc) in &primary_per_span[b + 1..] {
                    if (ra.1 <= rc.0 || rc.1 <= ra.0) && (rb.1 <= rc.0 || rc.1 <= rb.0) {
                        let sum = da.saturating_add(db).saturating_add(dc);
                        if best_triple.is_none_or(|(best_sum, _)| sum < best_sum) {
                            best_triple = Some((sum, [(ia, ra), (ib, rb), (ic, rc)]));
                        }
                    }
                }
            }
        }
        if let Some((_, [(ia, ra), (ib, rb), (ic, rc)])) = best_triple {
            let edits = [
                (pool[ia].2.as_slice(), ra),
                (pool[ib].2.as_slice(), rb),
                (pool[ic].2.as_slice(), rc),
            ];
            let _ = try_add_crossover(&edits);
        }
    }
    out
}

#[cfg(test)]
pub(super) fn diverse(
    conv: &Converter,
    pool: &[Conversion],
    n: usize,
    boundaries: &[usize],
    bos_rid: u16,
) -> Vec<Conversion> {
    let raw: Vec<RawCandidate> = pool
        .iter()
        .map(|c| {
            let words: Vec<_> = c
                .segments
                .iter()
                .flat_map(|s| s.words.iter().cloned().map(Rc::new))
                .collect();
            (c.cost, c.surface(), words)
        })
        .collect();
    diverse_raw(conv, &raw, n, bos_rid)
        .into_iter()
        .map(|(cost, _, words)| Conversion {
            segments: conv.segment(
                words.into_iter().map(Rc::unwrap_or_clone).collect(),
                boundaries,
            ),
            cost,
        })
        .collect()
}

fn homophone_repetitions_in_words(
    words: &[Rc<Word>],
    reading: &str,
    count: usize,
) -> Option<usize> {
    let mut spellings = Vec::new();
    let mut pairs = 0;
    for word in words {
        if word.reading == reading && crate::converter::kanji_homophone(word) {
            pairs += spellings
                .iter()
                .filter(|&&surface| surface == word.surface)
                .count();
            spellings.push(word.surface.as_str());
        }
    }
    (spellings.len() == count).then_some(pairs)
}

pub(super) fn homophone_pool_raw(
    pool: &[RawCandidate],
    ordinary: &mut Vec<RawCandidate>,
    reading: &str,
    count: usize,
) {
    let personal = personal_spans_in_words(&pool[0].2);
    let repetitions = homophone_repetitions_in_words(&pool[0].2, reading, count).unwrap_or(0);
    let mut combinations: Vec<(usize, &RawCandidate)> = pool
        .iter()
        .filter_map(|candidate| {
            let repeats = homophone_repetitions_in_words(&candidate.2, reading, count)?;
            ((repeats < repetitions || (repeats == 0 && repetitions == 0))
                && keeps_personal_in_words(&candidate.2, &personal)
                && !ordinary.iter().any(|(_, s, _)| *s == candidate.1))
            .then_some((repeats, candidate))
        })
        .collect();
    combinations.sort_by_key(|(repeats, candidate)| (*repeats, candidate.0));
    let limit = if count >= 3 { 12 } else { 6 };
    ordinary.extend(
        combinations
            .into_iter()
            .take(limit)
            .map(|(_, candidate)| candidate.clone()),
    );
}
