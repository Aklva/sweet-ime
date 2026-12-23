//! Candidate selection and memoization for neural reranking.

use std::cell::RefCell;
use std::sync::atomic::Ordering::Relaxed;

use super::{Conversion, Converter, Word};

mod cache;
mod pool;
#[cfg(test)]
mod tests;

pub(super) use cache::RerankState;
use pool::{
    crossover_multi_words, diff_spans, diverse_raw, has_surface, homophone_pool_raw,
    keeps_personal_words, personal_spans, spans, word_spans, words_iter,
};

/// Result of an optional combined rerank-and-generate fast path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FastDecision {
    /// Pick candidate `index` from `candidates` and skip `choose` / `generate_spelled`.
    Pick(usize),
    /// Like Pick, with the preferred order of non-anchor candidate indices.
    RankedPick { index: usize, order: Vec<usize> },
    /// Like Generated, with the preferred order of non-anchor candidate indices.
    RankedGenerated { surface: String, order: Vec<usize> },
    /// Use this generated surface directly and skip `choose` / `generate_spelled`.
    Generated(String),
    /// Generation already ran and did not yield a direct winner: fall back to
    /// `choose()`, and skip a redundant `generate_spelled()` if `choose()` keeps
    /// candidate 0.
    FallbackChooseOnly,
    /// Like [`FastDecision::FallbackChooseOnly`], restricted to the subset of
    /// candidate indices (starting with `0`) whose upper bounds were not
    /// eliminated during draft verification.
    FallbackSubset(Vec<usize>),
}

impl FastDecision {
    /// Keep the anchor at index zero and remap a selected index after
    /// applying the order. Ignore duplicate and out-of-range suggestions.
    fn apply_order(self, candidates: &mut [Conversion]) -> Option<Self> {
        let (decision, order) = match self {
            Self::RankedPick { index, order } => (Self::Pick(index), order),
            Self::RankedGenerated { surface, order } => (Self::Generated(surface), order),
            other => return Some(other),
        };
        let mut indices: Vec<_> = (0..candidates.len()).collect();
        let mut to = 1;
        for from in order {
            if let Some(pos) = (to..candidates.len()).find(|&i| indices[i] == from) {
                candidates.swap(to, pos);
                indices.swap(to, pos);
                to += 1;
            }
        }
        match decision {
            Self::Pick(i) => indices.iter().position(|&x| x == i).map(Self::Pick),
            other => Some(other),
        }
    }
}

/// Picks the best whole-sentence candidate (e.g. with a neural LM).
pub trait Reranker: Send + Sync {
    /// How many lattice candidates to offer.
    fn candidates(&self) -> usize {
        5
    }
    /// Candidate count for a reading with the given left context.
    fn candidates_for(&self, _reading: &str, _left_context: &str) -> usize {
        self.candidates()
    }
    /// Whether to offer additional combinations of repeated homophones.
    fn repeated_homophones(&self) -> bool {
        false
    }
    /// Frees memory kept only to speed up the next request, such as cached
    /// prompt state. Called when the input method goes idle.
    fn release_memory(&self) {}
    /// Returns the index of the best candidate, or `None` to keep the
    /// lattice order.
    fn choose(&self, reading: &str, left_context: &str, candidates: &[Conversion])
    -> Option<usize>;
    /// Like [`Reranker::choose`], when the caller will not run
    /// [`Reranker::generate_spelled`] afterward (allows skipping greedy proofs).
    fn choose_without_generate(
        &self,
        reading: &str,
        left_context: &str,
        candidates: &[Conversion],
    ) -> Option<usize> {
        self.choose(reading, left_context, candidates)
    }
    /// False when both fast_decide and generate_spelled always return
    /// None for this reading. Avoid constructing their snapshots in that case.
    fn may_generate(&self, _reading: &str) -> bool {
        true
    }

    /// Optional neural-generated conversion when the lattice candidates look
    /// uncertain (e.g. proper nouns or rare compounds outside the N-best pool).
    fn generate(&self, _reading: &str, _left_context: &str, _best: &Conversion) -> Option<String> {
        None
    }
    /// Like [`Reranker::generate`], with `spelled_cost` giving the lattice
    /// cost of a surface that dictionary words can spell for this reading
    /// (`None` when they cannot), so the generated text can be weighed like
    /// a lattice candidate.
    fn generate_spelled(
        &self,
        reading: &str,
        left_context: &str,
        best: &Conversion,
        _spelled_cost: &dyn Fn(&str) -> Option<i32>,
    ) -> Option<String> {
        self.generate(reading, left_context, best)
    }
    /// Optional candidate count for the initial lattice pool when
    /// [`Reranker::fast_decide`] is expected to handle this reading.
    fn fast_candidates_for(&self, _reading: &str, _left_context: &str) -> Option<usize> {
        None
    }
    /// Request independent prefix joins for the fast pool. A reranker
    /// can opt in when it can score branches against a shared anchor.
    fn join_prefixes(&self, _left_context: &str) -> bool {
        false
    }
    /// Optional combined fast path that can select a candidate or generate a
    /// surface directly before falling back to [`Reranker::choose`] and
    /// [`Reranker::generate_spelled`].
    fn fast_decide(
        &self,
        _reading: &str,
        _left_context: &str,
        _candidates: &[Conversion],
        _spelled_cost: &dyn Fn(&str) -> Option<i32>,
    ) -> Option<FastDecision> {
        None
    }
    /// Given a neural-generated conversion and a candidate that restores one or
    /// more high-cost edits back to the lattice path, returns `true` when the
    /// restored hybrid scores better under the model + lattice objective.
    fn prefer_bridged(
        &self,
        _reading: &str,
        _left_context: &str,
        _generated: &Conversion,
        _restored: &Conversion,
    ) -> bool {
        false
    }
}

/// How many lattice candidates per reranker slot `convert_best` draws its
/// diverse candidates from.
const RERANK_POOL: usize = 6;

impl Converter {
    /// Recombine the neural and dictionary paths only at shared reading
    /// boundaries. Undo one contiguous change at a time so an unrelated
    /// miss need not discard a useful correction elsewhere.
    fn bridge_edits(
        &self,
        res: &mut Vec<Conversion>,
        bos_rid: u16,
        text: &str,
        left_context: &str,
        reranker: &dyn Reranker,
    ) {
        if res.len() < 2 {
            return;
        }
        let base = word_spans(&res[1]);
        let words: Vec<_> = spans(&res[0]).map(|(_, _, w)| w.clone()).collect();
        let edits = diff_spans(&words, &base);
        if !(1..=6).contains(&edits.len()) {
            return;
        }
        let dict: Vec<_> = spans(&res[1]).map(|(_, _, w)| w.clone()).collect();
        let cost_of = |parts: &[Word]| {
            let mut cost = 0i32;
            let mut rid = bos_rid;
            for w in parts {
                cost = cost
                    .saturating_add(self.dict.connection(rid, w.lid))
                    .saturating_add(w.cost);
                rid = w.rid;
            }
            cost.saturating_add(self.dict.connection(rid, 0))
        };
        let joint = cost_of(&words);
        let kanji = |src: &[Word], edit: (usize, usize)| {
            words_iter(src)
                .filter(|(s, e, _)| *s >= edit.0 && *e <= edit.1)
                .flat_map(|(_, _, w)| w.surface.chars())
                .filter(|ch| matches!(ch, '一'..='鿿'))
                .count()
        };
        let dict_single_lexical = |edit: (usize, usize)| {
            let mut iter = words_iter(&dict).filter(|(s, e, _)| *s >= edit.0 && *e <= edit.1);
            let Some((_, _, first)) = iter.next() else {
                return false;
            };
            iter.next().is_none()
                && first.cost < 9000
                && !first
                    .surface
                    .chars()
                    .all(|ch| matches!(ch, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー'))
        };
        if edits.len() == 1 {
            let edit = edits[0];
            let Some(parts) = crossover_multi_words(&words, &[(&dict, edit)]) else {
                return;
            };
            let cost = cost_of(&parts);
            let loss = joint.saturating_sub(cost);
            if loss > 1800
                && (kanji(&words, edit) <= kanji(&dict, edit) || dict_single_lexical(edit))
                && !super::negative_adverb::lacks_negation(text, &res[1])
            {
                let mut gen_scored = res[0].clone();
                gen_scored.cost = joint;
                let mut restored_scored = res[1].clone();
                restored_scored.cost = cost;
                if reranker.prefer_bridged(text, left_context, &gen_scored, &restored_scored) {
                    let c = res.remove(1);
                    res.insert(0, c);
                }
            }
            return;
        }
        let mut added = 0;
        let mut restore = Vec::new();
        for edit in edits {
            let Some(parts) = crossover_multi_words(&words, &[(&dict, edit)]) else {
                continue;
            };
            let cost = cost_of(&parts);
            let loss = joint.saturating_sub(cost);
            // Undo expensive substitutions independently, except when
            // resolving a fragmented kana reading to a more specific spelling
            // (while still protecting single lexicalized dictionary words).
            if loss > 1800
                && (kanji(&words, edit) <= kanji(&dict, edit) || dict_single_lexical(edit))
            {
                restore.push((dict.as_slice(), edit));
            }
            let surface: String = parts.iter().map(|w| w.surface.as_str()).collect();
            if let Some(i) = res.iter().position(|c| has_surface(c, &surface)) {
                if i < 2 + added {
                    continue;
                }
                let c = res.remove(i);
                res.insert(2 + added, c);
            } else {
                let c = Conversion {
                    segments: self.segment(parts, &[]),
                    cost,
                };
                if cost > res[1].cost.saturating_add(4500) {
                    continue;
                }
                res.insert(2 + added, c);
            }
            added += 1;
        }
        if !restore.is_empty()
            && let Some(parts) = crossover_multi_words(&words, &restore)
        {
            let restored_cost = cost_of(&parts);
            let surface: String = parts.iter().map(|w| w.surface.as_str()).collect();
            let existing = res.iter().position(|c| has_surface(c, &surface));
            let restored = existing.map_or_else(
                || Conversion {
                    segments: self.segment(parts, &[]),
                    cost: restored_cost,
                },
                |i| res[i].clone(),
            );
            if !super::negative_adverb::lacks_negation(text, &restored) {
                let mut gen_scored = res[0].clone();
                gen_scored.cost = joint;
                let mut restored_scored = restored.clone();
                restored_scored.cost = restored_cost;
                if reranker.prefer_bridged(text, left_context, &gen_scored, &restored_scored) {
                    if let Some(i) = existing {
                        let c = res.remove(i);
                        res.insert(0, c);
                    } else {
                        res.insert(0, restored);
                    }
                }
            }
        }
    }

    pub fn with_reranker(mut self, r: Box<dyn Reranker>) -> Self {
        self.rerank = RerankState::default();
        self.reranker = Some(r);
        self
    }

    /// Whether neural reranking is available and enabled.
    pub fn has_reranker(&self) -> bool {
        self.reranker.is_some() && self.rerank_on.load(Relaxed)
    }

    /// Whether a reranker is loaded at all (regardless of the switch).
    pub fn reranker_loaded(&self) -> bool {
        self.reranker.is_some()
    }

    /// Converts and collects model log probabilities calculated during conversion.
    pub fn convert_best_with_scores(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
    ) -> (Vec<Conversion>, Vec<(String, f32)>) {
        crate::rerank_scores::capture(|| self.convert_best(text, boundaries, left_context))
    }

    /// Frees the reranker's caches while the input method is idle, such as
    /// when the application loses focus. The next conversion is a little
    /// slower while it rebuilds them.
    pub fn release_memory(&self) {
        *self.last_kana.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.completions.lock().unwrap_or_else(|e| e.into_inner()) =
            super::CompletionCache::default();
        super::lattice::release_scratch();
        self.rerank.clear();
        if let Some(reranker) = &self.reranker {
            reranker.release_memory();
        }
    }

    /// Return dictionary alternatives using the same left context as convert_best.
    pub fn lattice_candidates(&self, text: &str, left_context: &str, n: usize) -> Vec<Conversion> {
        let mut result = self.convert_pool_in_context(text, &[], left_context, n, false);
        widen_conversions_for_context(text, left_context, &mut result);
        result
    }

    /// Best conversion: lattice N-best refined by the reranker if present.
    /// The chosen candidate is first. A reranker can reorder alternatives.
    pub fn convert_best(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
    ) -> Vec<Conversion> {
        self.convert_best_while(text, boundaries, left_context, || true)
    }

    /// Stops obsolete background requests between conversion stages.
    pub(crate) fn convert_best_while(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
        still_needed: impl Fn() -> bool,
    ) -> Vec<Conversion> {
        let mut res = self.convert_best_inner(text, boundaries, left_context, still_needed);
        if crate::engine_v2::enabled() && boundaries.is_empty() && res.len() > 1 {
            reconcile_frame(text, &mut res);
        }
        widen_conversions_for_context(text, left_context, &mut res);
        res
    }

    fn convert_best_inner(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
        still_needed: impl Fn() -> bool,
    ) -> Vec<Conversion> {
        let full_n = self
            .reranker
            .as_ref()
            .filter(|_| self.has_reranker())
            .map_or(1, |r| r.candidates_for(text, left_context).max(1));
        let fast_n = self
            .reranker
            .as_ref()
            .filter(|_| self.has_reranker() && boundaries.is_empty())
            .and_then(|r| r.fast_candidates_for(text, left_context))
            .map(|k| k.max(2).min(full_n))
            .filter(|&k| k <= full_n && super::extras::casual_phrases(text).next().is_none());
        let bos_rid = self.context_bos_state(left_context).0;
        let build_candidates = |target_n: usize, pool_mult: usize| {
            let normal = target_n * pool_mult;
            let expand = self
                .reranker
                .as_ref()
                .is_some_and(|r| r.repeated_homophones());
            let pool =
                self.convert_raw_pool_in_context(text, boundaries, left_context, normal, expand);
            let mut selected =
                diverse_raw(self, &pool[..normal.min(pool.len())], target_n, bos_rid);
            if expand
                && let Some((reading, count)) = pool
                    .first()
                    .and_then(|(_, _, words)| super::lattice::repeated_kanji_in_words(words))
            {
                let reading = reading.to_owned();
                homophone_pool_raw(&pool, &mut selected, &reading, count);
            }
            drop(pool);
            selected
                .into_iter()
                .map(|(cost, _, words)| Conversion {
                    segments: self.segment(
                        words
                            .into_iter()
                            .map(std::rc::Rc::unwrap_or_clone)
                            .collect(),
                        boundaries,
                    ),
                    cost,
                })
                .collect::<Vec<_>>()
        };
        let use_joins = fast_n.is_some_and(|k| k <= 20)
            && !text.contains('ー')
            && self
                .reranker
                .as_ref()
                .is_some_and(|r| r.join_prefixes(left_context));
        let mut used_fast_pool = false;
        let mut res = if let Some(k) = fast_n {
            used_fast_pool = true;
            if !use_joins {
                build_candidates(k, 3)
            } else {
                self.join_drafts(text, left_context, k)
            }
        } else if full_n > 1 {
            build_candidates(full_n, RERANK_POOL)
        } else {
            self.convert_pool_in_context(text, boundaries, left_context, 1, false)
        };
        if !still_needed() {
            return Vec::new();
        }
        if let Some(r) = self.reranker.as_ref().filter(|_| self.has_reranker()) {
            if boundaries.is_empty()
                && res.first().is_some_and(|best| {
                    super::lattice::strong_object_match(&self.dict, left_context, text, best)
                })
                && !res
                    .iter()
                    .flat_map(|c| &c.segments)
                    .flat_map(|s| &s.words)
                    .any(|w| w.learned || w.user)
            {
                return res;
            }
            // After a version number, でたね is usually a release
            // announcement. Keep the lattice's release phrase when present.
            if super::release_phrase::follows_version(text, left_context)
                && res.first().is_some_and(|c| {
                    c.segments
                        .iter()
                        .flat_map(|segment| &segment.words)
                        .any(|word| {
                            word.reading == super::release_phrase::READING
                                && word.surface == super::release_phrase::SURFACE
                        })
                })
            {
                return res;
            }
            let mut skip_generate_if_unchanged = false;
            let may_generate = r.may_generate(text);
            if may_generate
                && boundaries.is_empty()
                && res.len() >= 2
                && personal_spans(&res[0]).is_empty()
                && super::extras::casual_phrases(text).next().is_none()
            {
                let spelled = RefCell::new(None);
                let decision = self.rerank.cached_fast_decide(
                    r.as_ref(),
                    text,
                    left_context,
                    &res,
                    &|surface| {
                        let conversion = self.spell_in_context(text, surface, left_context);
                        let cost = conversion.as_ref().map(|c| c.cost);
                        *spelled.borrow_mut() = Some((surface.to_owned(), conversion));
                        cost
                    },
                    !self.private_mode(),
                );
                if !still_needed() {
                    return Vec::new();
                }
                let decision = decision.and_then(|d| d.apply_order(&mut res));
                match decision {
                    Some(FastDecision::Pick(i))
                        if i < res.len()
                            && (i == 0
                                || !super::negative_adverb::lacks_negation(text, &res[i])) =>
                    {
                        let idx = if self.katakana_on.load(Relaxed) {
                            let key = english_key(&res[i]);
                            res.iter().position(|c| english_key(c) == key).unwrap_or(i)
                        } else {
                            i
                        };
                        if idx > 0 {
                            let c = res.remove(idx);
                            res.insert(0, c);
                        }
                        return res;
                    }
                    Some(FastDecision::Generated(surface)) => {
                        if let Some(i) = res.iter().position(|c| has_surface(c, &surface)) {
                            if i == 0
                                || (!super::negative_adverb::lacks_negation(text, &res[i])
                                    && !self.adds_lone_given_name(&res[i], &res[0])
                                    && !self.replaces_single_kanji_word_with_katakana(
                                        &surface,
                                        Some(&res[i]),
                                        &res[0],
                                    ))
                            {
                                let idx = if self.katakana_on.load(Relaxed) {
                                    let key = english_key(&res[i]);
                                    res.iter().position(|c| english_key(c) == key).unwrap_or(i)
                                } else {
                                    i
                                };
                                if idx > 0 {
                                    let c = res.remove(idx);
                                    res.insert(0, c);
                                }
                                return res;
                            }
                        } else {
                            let conversion = match spelled.into_inner() {
                                Some((scored, conversion)) if scored == surface => conversion,
                                _ => self.spell_in_context(text, &surface, left_context),
                            };
                            let best_cost = res[0].cost;
                            if !conversion
                                .as_ref()
                                .is_some_and(|c| self.adds_lone_given_name(c, &res[0]))
                                && !self.replaces_single_kanji_word_with_katakana(
                                    &surface,
                                    conversion.as_ref(),
                                    &res[0],
                                )
                            {
                                let segments = conversion.map_or_else(
                                    || {
                                        vec![super::Segment {
                                            reading: text.to_string(),
                                            surface: surface.clone(),
                                            words: vec![Word {
                                                reading: text.to_string(),
                                                surface: surface.clone(),
                                                lid: self.noun_pos,
                                                rid: self.noun_pos,
                                                cost: best_cost,
                                                learned: false,
                                                user: false,
                                            }],
                                        }]
                                    },
                                    |c| c.segments,
                                );
                                let generated = Conversion {
                                    segments,
                                    cost: best_cost,
                                };
                                if !super::negative_adverb::lacks_negation(text, &generated) {
                                    let shown = generated.surface();
                                    match res.iter().position(|c| c.surface() == shown) {
                                        Some(i) => {
                                            let listed = res.remove(i);
                                            res.insert(0, listed);
                                        }
                                        None => {
                                            res.insert(0, generated);
                                            self.bridge_edits(
                                                &mut res,
                                                bos_rid,
                                                text,
                                                left_context,
                                                r.as_ref(),
                                            );
                                        }
                                    }
                                    return res;
                                }
                            }
                        }
                        skip_generate_if_unchanged = true;
                    }
                    Some(FastDecision::FallbackChooseOnly) => {
                        skip_generate_if_unchanged = true;
                    }
                    Some(FastDecision::FallbackSubset(indices)) if !used_fast_pool || use_joins => {
                        let valid: Vec<usize> =
                            indices.into_iter().filter(|&idx| idx < res.len()).collect();
                        if valid.len() <= 1 {
                            return res;
                        }
                        let subset: Vec<Conversion> =
                            valid.iter().map(|&idx| res[idx].clone()).collect();
                        if let Some(si) =
                            self.rerank_index_opt(r.as_ref(), text, left_context, &subset, false)
                            && let Some(&orig_i) = valid.get(si)
                            && orig_i > 0
                        {
                            let c = res.remove(orig_i);
                            res.insert(0, c);
                        }
                        return res;
                    }
                    Some(FastDecision::FallbackSubset(_)) => {
                        skip_generate_if_unchanged = true;
                    }
                    _ => {}
                }
            }
            if used_fast_pool {
                res = build_candidates(full_n, RERANK_POOL);
                if !still_needed() {
                    return Vec::new();
                }
            }
            if skip_generate_if_unchanged {
                if let Some(i) = self.rerank_index_opt(r.as_ref(), text, left_context, &res, false)
                    && i > 0
                {
                    let c = res.remove(i);
                    res.insert(0, c);
                }
                return res;
            }
            let can_generate =
                boundaries.is_empty() && super::extras::casual_phrases(text).next().is_none();
            if let Some(i) =
                self.rerank_index_opt(r.as_ref(), text, left_context, &res, can_generate)
                && i > 0
            {
                let c = res.remove(i);
                res.insert(0, c);
            }
            let spelled = RefCell::new(None);
            if may_generate
                && still_needed()
                && can_generate
                && let Some(best) = res.first()
                && let Some(surface) = self.rerank.cached_generate(
                    r.as_ref(),
                    text,
                    left_context,
                    best,
                    &|surface| {
                        let conversion = self.spell_in_context(text, surface, left_context);
                        let cost = conversion.as_ref().map(|c| c.cost);
                        *spelled.borrow_mut() = Some((surface.to_owned(), conversion));
                        cost
                    },
                    !self.private_mode(),
                )
                && !res.iter().any(|c| has_surface(c, &surface))
            {
                // Dictionary words keep their segments for later editing.
                // It keeps the best candidate's cost, as before.
                let conversion = match spelled.into_inner() {
                    Some((scored, conversion)) if scored == surface => conversion,
                    _ => self.spell_in_context(text, &surface, left_context),
                };
                let personal = personal_spans(best);
                if (!personal.is_empty()
                    && !conversion
                        .as_ref()
                        .is_some_and(|c| keeps_personal_words(c, &personal)))
                    || conversion
                        .as_ref()
                        .is_some_and(|c| self.adds_lone_given_name(c, best))
                    || self.replaces_single_kanji_word_with_katakana(
                        &surface,
                        conversion.as_ref(),
                        best,
                    )
                {
                    return res;
                }
                let segments = conversion.map_or_else(
                    || {
                        vec![super::Segment {
                            reading: text.to_string(),
                            surface: surface.clone(),
                            words: vec![Word {
                                reading: text.to_string(),
                                surface: surface.clone(),
                                lid: self.noun_pos,
                                rid: self.noun_pos,
                                cost: best.cost,
                                learned: false,
                                user: false,
                            }],
                        }]
                    },
                    |c| c.segments,
                );
                let generated = Conversion {
                    segments,
                    cost: best.cost,
                };
                if !super::negative_adverb::lacks_negation(text, &generated) {
                    // Dictionary words can show the surface another way
                    // (textー as text-): pick that listed candidate instead.
                    let shown = generated.surface();
                    match res.iter().position(|c| c.surface() == shown) {
                        Some(i) => {
                            let listed = res.remove(i);
                            res.insert(0, listed);
                        }
                        None => {
                            res.insert(0, generated);
                            self.bridge_edits(&mut res, bos_rid, text, left_context, r.as_ref());
                        }
                    }
                }
            }
        }
        res
    }
}

/// Keep a supported homophone when the lowest-cost dictionary path and
/// the model differ on that word alone. Never undo a personal choice,
/// resegment the model output or override its other edits.
fn reconcile_frame(text: &str, candidates: &mut [Conversion]) {
    let Some((index, draft)) = candidates.iter().enumerate().min_by_key(|(_, c)| c.cost) else {
        return;
    };
    if index == 0 || text.len() > 48 || super::lattice::frames::cue("", text).is_none() {
        return;
    }
    let mut changed = false;
    let mut ai = spans(&candidates[0]);
    for (start, end, word) in spans(draft) {
        let Some((a, b, chosen)) = ai.next() else {
            return;
        };
        if (a, b) != (start, end)
            || chosen.reading != word.reading
            || chosen.user
            || chosen.learned
            || word.user
            || word.learned
        {
            return;
        }
        if chosen.surface == word.surface {
            continue;
        }
        let Some((before, rest)) = text.split_at_checked(start) else {
            return;
        };
        if changed
            || !super::lattice::frames::cue(before, rest)
                .is_some_and(|cue| cue.bonus(word.reading.len(), word.surface.as_bytes()) > 0)
        {
            return;
        }
        changed = true;
    }
    if changed && ai.next().is_none() {
        drop(ai);
        candidates[..=index].rotate_right(1);
    }
}

/// Widens ASCII digits in finished candidates when the reading or active
/// context line uses full-width digits exclusively (without literal ASCII digits
/// in `text`), keeping canonical half-width digits during lattice search and
/// neural reranking.
fn widen_conversions_for_context(text: &str, left_context: &str, res: &mut [Conversion]) {
    if res.is_empty() || text.bytes().any(|b| b.is_ascii_digit()) {
        return;
    }
    let ctx_line = super::lattice::active_context_line(left_context);
    let wide = text.chars().any(|c| ('０'..='９').contains(&c))
        || (ctx_line.chars().any(|c| ('０'..='９').contains(&c))
            && !ctx_line.bytes().any(|b| b.is_ascii_digit()))
        || (ctx_line
            .chars()
            .any(|c| matches!(c, 'Ａ'..='Ｚ' | 'ａ'..='ｚ'))
            && !ctx_line.bytes().any(|b| b.is_ascii_alphanumeric()));
    if !wide {
        return;
    }
    let widen_str = |s: &str| -> String {
        let bytes = s.as_bytes();
        let mut out = String::with_capacity(s.len() * 2);
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphanumeric() {
                let start = i;
                let mut has_alpha = false;
                while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                    if bytes[i].is_ascii_alphabetic() {
                        has_alpha = true;
                    }
                    i += 1;
                }
                if has_alpha {
                    out.push_str(&s[start..i]);
                } else {
                    for &b in &bytes[start..i] {
                        out.push(char::from_u32(u32::from(b) + 0xFEE0).unwrap_or(b as char));
                    }
                }
            } else {
                let ch = s[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        out
    };
    for conv in res {
        for seg in &mut conv.segments {
            if seg.words.is_empty() {
                if seg.surface.bytes().any(|b| b.is_ascii_digit()) {
                    seg.surface = widen_str(&seg.surface);
                }
                continue;
            }
            if !seg
                .words
                .iter()
                .any(|w| w.surface.bytes().any(|b| b.is_ascii_digit()))
            {
                if seg.surface.bytes().any(|b| b.is_ascii_digit()) {
                    seg.surface = widen_str(&seg.surface);
                }
                continue;
            }
            let joined: String = seg.words.iter().map(|w| w.surface.as_str()).collect();
            let jbytes = joined.as_bytes();
            let mut widen_byte = vec![false; jbytes.len()];
            let mut i = 0;
            while i < jbytes.len() {
                if jbytes[i].is_ascii_alphanumeric() {
                    let start = i;
                    let mut has_alpha = false;
                    while i < jbytes.len() && jbytes[i].is_ascii_alphanumeric() {
                        if jbytes[i].is_ascii_alphabetic() {
                            has_alpha = true;
                        }
                        i += 1;
                    }
                    if !has_alpha {
                        for flag in &mut widen_byte[start..i] {
                            *flag = true;
                        }
                    }
                } else {
                    i += 1;
                }
            }
            let mut off = 0;
            seg.surface.clear();
            for w in &mut seg.words {
                let wlen = w.surface.len();
                if widen_byte[off..off + wlen].iter().any(|&f| f) {
                    let mut out = String::with_capacity(wlen * 2);
                    for (rel, ch) in w.surface.char_indices() {
                        if widen_byte[off + rel] && ch.is_ascii_digit() {
                            out.push(char::from_u32(u32::from(ch) + 0xFEE0).unwrap_or(ch));
                        } else {
                            out.push(ch);
                        }
                    }
                    w.surface = out;
                }
                seg.surface.push_str(&w.surface);
                off += wlen;
            }
        }
    }
}

impl Converter {
    /// Whether `c` uses a given name that neither follows a family name, nor
    /// sits inside a contiguous kanji compound, nor appears in `best`. Given
    /// names have many readings, so a model generation can read an ordinary
    /// word as one (正典 for ただのり), whereas `spell()` can also decompose a
    /// rare kanji compound (長船首楼型, 凌波性) using a kanji piece tagged as a
    /// given name.
    fn adds_lone_given_name(&self, c: &Conversion, best: &Conversion) -> bool {
        let Some((family, given)) = self.full_name_pos else {
            return false;
        };
        let is_kanji = |ch: char| matches!(ch, '一'..='鿿' | '々');
        let best_spans: Vec<(usize, usize, &Word)> = spans(best).collect();
        let word_spans_c: Vec<(usize, usize, &Word)> = spans(c).collect();
        word_spans_c
            .iter()
            .enumerate()
            .any(|(i, &(g_start, g_end, w))| {
                if w.lid != given || w.rid != given {
                    return false;
                }
                let after_family = i > 0 && word_spans_c[i - 1].2.rid == family;
                let left_is_kanji = i.checked_sub(1).is_some_and(|p| {
                    word_spans_c[p]
                        .2
                        .surface
                        .chars()
                        .next_back()
                        .is_some_and(is_kanji)
                });
                let right_is_kanji = word_spans_c
                    .get(i + 1)
                    .is_some_and(|n| n.2.surface.chars().next().is_some_and(is_kanji));
                // Do not decompose a single lexicalized all-kanji word already in
                // `best` (e.g. 唖娘 -> 忍 + 娘) using a given-name homophone.
                let splits_best_kanji_word = best_spans.iter().any(|&(bs, be, bw)| {
                    bs <= g_start
                        && g_end <= be
                        && (be - bs) > (g_end - g_start)
                        && bw.surface.chars().all(is_kanji)
                });
                // Do not turn a trailing 1-mora kana suffix/particle after a kanji
                // noun (e.g. 北斗ら -> 北斗羅) into a given name.
                let replaces_trailing_kana_suffix = !right_is_kanji
                    && w.reading.chars().count() == 1
                    && best_spans.iter().any(|&(bs, be, bw)| {
                        bs == g_start && be == g_end && bw.surface == w.reading
                    });
                let in_kanji_compound = (left_is_kanji || right_is_kanji)
                    && !splits_best_kanji_word
                    && !replaces_trailing_kana_suffix;
                !after_family
                    && !in_kanji_compound
                    && !best_spans.iter().any(|&(_, _, b)| b.surface == w.surface)
            })
    }

    /// Rejects out-of-pool neural generations that fall back to phonetic
    /// katakana (unspelled, or fragmented into multiple katakana pieces) over a
    /// span where `best` already has a single kanji-containing dictionary word
    /// (such as 暁に船を出だす -> 暁に船をイダス).
    fn replaces_single_kanji_word_with_katakana(
        &self,
        generated_surface: &str,
        spelled: Option<&Conversion>,
        best: &Conversion,
    ) -> bool {
        let is_kanji = |ch: char| matches!(ch, '一'..='鿿' | '々');
        let is_katakana = |ch: char| matches!(ch, 'ァ'..='ヺ' | 'ー');
        let best_surface = best.surface();
        if best_surface == generated_surface {
            return false;
        }
        // Locate the differing character window on `generated_surface` vs `best_surface`.
        let prefix_chars = best_surface
            .chars()
            .zip(generated_surface.chars())
            .take_while(|(a, b)| a == b)
            .count();
        let best_rem: Vec<char> = best_surface.chars().skip(prefix_chars).collect();
        let gen_rem: Vec<char> = generated_surface.chars().skip(prefix_chars).collect();
        let suffix_chars = best_rem
            .iter()
            .rev()
            .zip(gen_rem.iter().rev())
            .take_while(|(a, b)| a == b)
            .count();
        let gen_diff = &gen_rem[..gen_rem.len() - suffix_chars];
        let best_diff = &best_rem[..best_rem.len() - suffix_chars];
        if gen_diff.len() < 2
            || !gen_diff.iter().all(|&c| is_katakana(c))
            || !best_diff.iter().copied().any(is_kanji)
        {
            return false;
        }
        match spelled {
            None => {
                // Unspelled pure-katakana replacement over kanji: check whether
                // `best` covered the differing surface window within a single
                // kanji-containing dictionary word.
                let prefix_bytes: usize = best_surface
                    .chars()
                    .take(prefix_chars)
                    .map(char::len_utf8)
                    .sum();
                let diff_bytes: usize = best_diff.iter().copied().map(char::len_utf8).sum();
                let diff_end = prefix_bytes + diff_bytes;
                let mut cur = 0usize;
                for w in best.segments.iter().flat_map(|s| &s.words) {
                    let next = cur + w.surface.len();
                    if cur <= prefix_bytes && diff_end <= next {
                        return w.cost < 11_500 && w.surface.chars().any(is_kanji);
                    }
                    cur = next;
                }
                false
            }
            Some(c) => {
                // Spelled out-of-pool katakana replacement: reject when `c`
                // replaces a single kanji+okurigana dictionary word in `best`
                // with fragmented katakana pieces or a much costlier katakana
                // homophone (e.g. 暁に船を出だす -> 暁に船をイダス).
                let best_words: Vec<(usize, usize, &Word)> = spans(best).collect();
                let gen_words: Vec<(usize, usize, &Word)> = spans(c).collect();
                best_words.iter().any(|&(bs, be, bw)| {
                    let is_mixed_kanji = bw.surface.chars().any(is_kanji)
                        && bw.surface.chars().any(|ch| matches!(ch, 'ぁ'..='ゖ'));
                    let is_kanji_compound =
                        bw.surface.chars().nth(1).is_some() && bw.surface.chars().all(is_kanji);
                    bw.cost < 11_500 && (is_mixed_kanji || is_kanji_compound) && {
                        let covering: Vec<_> = gen_words
                            .iter()
                            .filter(|&&(gs, ge, _)| gs < be && bs < ge)
                            .collect();
                        let cost_too_high = if is_kanji_compound {
                            c.cost > best.cost.saturating_add(800)
                        } else {
                            covering.len() >= 2 || c.cost > best.cost.saturating_add(1_200)
                        };
                        !covering.is_empty()
                            && cost_too_high
                            && covering.first().is_some_and(|&&(gs, _, _)| gs == bs)
                            && covering.last().is_some_and(|&&(_, ge, _)| ge == be)
                            && covering
                                .iter()
                                .all(|&&(_, _, gw)| gw.surface.chars().all(is_katakana))
                    }
                })
            }
        }
    }

    fn rerank_index_opt(
        &self,
        reranker: &dyn Reranker,
        reading: &str,
        context: &str,
        candidates: &[Conversion],
        allow_generate: bool,
    ) -> Option<usize> {
        if candidates.len() < 2 {
            return None;
        }
        let mut protected = personal_spans(&candidates[0]);
        for (start, phrase, _) in super::extras::casual_phrases(reading) {
            let end = start + phrase.len();
            if spans(&candidates[0])
                .any(|(a, b, word)| a == start && b == end && word.surface == phrase)
            {
                protected.push((start, end, phrase));
            }
        }
        let misused: Vec<_> = candidates
            .iter()
            .map(|candidate| super::negative_adverb::lacks_negation(reading, candidate))
            .collect();
        if protected.is_empty() && !misused[1..].contains(&true) {
            return self.choose_ranked(reranker, reading, context, candidates, allow_generate);
        }
        // The model can improve the rest of the sentence while the words
        // learned or registered by the user and casual phrases stay at their original offsets.
        // It may not switch to the adverb 大して without a negative ending.
        let (indices, eligible): (Vec<_>, Vec<_>) = candidates
            .iter()
            .enumerate()
            .filter(|&(index, candidate)| {
                keeps_personal_words(candidate, &protected) && (index == 0 || !misused[index])
            })
            .map(|(index, candidate)| (index, candidate.clone()))
            .unzip();
        if eligible.len() < 2 {
            return None;
        }
        self.choose_ranked(reranker, reading, context, &eligible, allow_generate)
            .map(|index| indices[index])
    }

    fn choose_ranked(
        &self,
        reranker: &dyn Reranker,
        reading: &str,
        context: &str,
        candidates: &[Conversion],
        allow_generate: bool,
    ) -> Option<usize> {
        if candidates.len() < 2 {
            return None;
        }
        let index = self.rerank.cached_choice(
            reranker,
            reading,
            context,
            candidates,
            allow_generate,
            !self.private_mode(),
        )?;
        let picked = candidates.get(index)?;
        if self.katakana_on.load(Relaxed) {
            // Preserve the lattice choice between spellings like best and ベスト.
            let key = english_key(picked);
            return candidates.iter().position(|c| english_key(c) == key);
        }
        Some(index)
    }
}

/// The surface with each listed English word spelled out, so that a word
/// and its katakana loanword compare equal.
fn english_key(c: &Conversion) -> String {
    let index = crate::english::word_index();
    let mut key = String::new();
    for w in c.segments.iter().flat_map(|s| &s.words) {
        match index.get(&w.reading) {
            Some(word)
                if w.surface.eq_ignore_ascii_case(word)
                    || w.surface
                        .chars()
                        .all(|ch| ('\u{30A1}'..='\u{30FC}').contains(&ch)) =>
            {
                key.push_str(word)
            }
            _ => key.push_str(&w.surface),
        }
    }
    key
}
