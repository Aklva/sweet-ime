//! Conversion entry points: best and N-best conversions, typo scoring,
//! spelling, learning and per-segment candidates.

use std::cmp::Reverse;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::atomic::Ordering::Relaxed;

use crate::converter::extras::Origin;
use crate::converter::{Conversion, Converter, Word};

use super::{
    BOS, CostPrefix, CostReuse, EOS, Lattice, MAX_HOMOPHONE_CANDIDATES, NONE, UNKNOWN_CHAR_COST,
    ascii_hyphens, repeated_kanji_in_words, with_viterbi_scratch,
};

impl Converter {
    /// Returns kana byte ranges `(start, end)` on the Viterbi best path where
    /// `connection(prev, node) + node.wcost >= min_step_cost`, indicating a
    /// likely typo-damaged region.
    pub fn suspicious_kana_spans(&self, text: &str, min_step_cost: i32) -> Vec<(usize, usize)> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.active_context_stats(text, &[], "").is_none() {
            let extras = self.extras_in_context(text, "");
            if let Some((_, _, spans)) =
                self.convert_single_incremental(text, &extras, "", Some(min_step_cost))
            {
                return spans;
            }
        }
        self.with_suspicious_path(text, min_step_cost, |_, _, spans| spans)
            .unwrap_or_default()
    }

    /// Runs a single lattice + Viterbi pass to return both the best conversion
    /// and any high-cost spans along that path.
    pub fn convert_with_suspicious_spans(
        &self,
        text: &str,
        min_step_cost: i32,
    ) -> (Option<Conversion>, Vec<(usize, usize)>) {
        self.convert_with_suspicious_spans_in_context(text, "", min_step_cost)
    }

    /// Like [`convert_with_suspicious_spans`], applying `left_context` to the
    /// lattice in the same single pass.
    pub(crate) fn convert_with_suspicious_spans_in_context(
        &self,
        text: &str,
        left_context: &str,
        min_step_cost: i32,
    ) -> (Option<Conversion>, Vec<(usize, usize)>) {
        if text.is_empty() {
            return (None, Vec::new());
        }
        if self.active_context_stats(text, &[], left_context).is_none() {
            let extras = self.extras_in_context(text, left_context);
            if let Some((words, cost, spans)) =
                self.convert_single_incremental(text, &extras, left_context, Some(min_step_cost))
            {
                let segments = self.segment(words, &[]);
                return (Some(Conversion { segments, cost }), spans);
            }
        }
        self.with_suspicious_path_in_context(
            text,
            left_context,
            min_step_cost,
            |lat, path, spans| {
                let segments = self.segment(self.to_words(lat, text, path), &[]);
                let conversion = Conversion {
                    segments,
                    cost: lat.nodes[EOS as usize].best,
                };
                (Some(conversion), spans)
            },
        )
        .unwrap_or_default()
    }

    /// Finds the best path for `text` and the spans along it whose step
    /// costs at least `min_step_cost`, and passes them to `f` with the lattice.
    fn with_suspicious_path<R>(
        &self,
        text: &str,
        min_step_cost: i32,
        f: impl FnOnce(&Lattice<'_>, &[u32], Vec<(usize, usize)>) -> R,
    ) -> Option<R> {
        self.with_suspicious_path_in_context(text, "", min_step_cost, f)
    }

    fn with_suspicious_path_in_context<R>(
        &self,
        text: &str,
        left_context: &str,
        min_step_cost: i32,
        f: impl FnOnce(&Lattice<'_>, &[u32], Vec<(usize, usize)>) -> R,
    ) -> Option<R> {
        if text.is_empty() {
            return None;
        }
        let extras = self.extras_in_context(text, left_context);
        let mut lat = self.build_lattice_in_context(text, &[], &extras, left_context);
        self.viterbi(&mut lat);
        let path = self.best_path(&lat)?;
        let mut spans = Vec::new();
        let mut prev_rid = lat.nodes[BOS as usize].rid;
        let mut prev_start = 0usize;
        for &id in &path {
            let node = &lat.nodes[id as usize];
            let step = self.dict.connection(prev_rid, node.lid) + node.wcost;
            if step >= min_step_cost {
                spans.push((prev_start, node.end));
            }
            prev_rid = node.rid;
            prev_start = node.start;
        }
        let eos_step = self.dict.connection(prev_rid, lat.nodes[EOS as usize].lid);
        if eos_step >= min_step_cost {
            spans.push((prev_start, text.len()));
        }
        Some(f(&lat, &path, spans))
    }

    /// Scores typo variants against the same history, checking its file once.
    pub(crate) fn score_typos<T>(
        &self,
        evaluate: impl FnOnce(&mut dyn FnMut(&str) -> i32) -> T,
    ) -> T {
        self.score_typos_bounded(|score| evaluate(&mut |text| score(text, i32::MAX)))
    }

    /// Like [`score_typos`], but each call supplies an exclusive `upper_bound`:
    /// any variant with cost `>= upper_bound` may return any value `>= upper_bound`.
    pub(crate) fn score_typos_bounded<T>(
        &self,
        evaluate: impl FnOnce(&mut dyn FnMut(&str, i32) -> i32) -> T,
    ) -> T {
        let mut history =
            (self.learning_enabled() && self.history_active.load(Relaxed)).then(|| self.history());
        if let Some(h) = history.as_mut() {
            h.reload_if_stale();
        }
        // Lock `user_dict` after `history` (matching `learned_extras_into`) and
        // hold it once across every typo variant instead of locking per variant.
        let user_dict = (history.as_ref().is_some_and(|h| !h.is_empty())
            && !self.private_mode()
            && self.user_dict_active.load(Relaxed))
        .then(|| self.user_dict());
        let mut extras = Vec::new();
        let mut hits = Vec::new();
        // The first text scored (what was typed) is the base the variants
        // share a prefix with.
        let mut base: Option<CostPrefix> = None;
        let mut suffix_ready = false;
        let mut keys = Vec::new();
        with_viterbi_scratch(|scratch| {
            let mut lat = std::mem::take(&mut scratch.cost_lattice);
            let mut suffix = std::mem::take(&mut scratch.suffix);
            suffix.reset();
            let res = evaluate(&mut |text, upper_bound| {
                if let Some(h) = history.as_ref() {
                    self.learned_extras_with_user_dict(
                        text,
                        h,
                        user_dict.as_deref(),
                        &mut extras,
                        &mut hits,
                    );
                } else {
                    extras.clear();
                }
                // An unresolved ASCII key prevents suffix reuse. Once a
                // complete kana candidate arrives, retain its exact lattice
                // instead. The caller still compares against the typed cost.
                if let Some(record) = &mut base
                    && record.kana_prefix_len != record.text.len()
                    && !text.is_empty()
                    && text.len() <= 256
                    && text.chars().all(super::is_kana)
                {
                    record.reset(text, &extras);
                    suffix_ready = false;
                    return self.build_and_score_cost_lattice(
                        text,
                        &extras,
                        &mut lat,
                        scratch,
                        CostReuse::Record(record),
                    );
                }
                // The first lattice still holds all its nodes until the
                // second call. Avoid a reverse sweep for standalone costs.
                if let Some(base) = &base
                    && !suffix_ready
                {
                    suffix.record(&self.dict, base, &mut lat);
                    suffix_ready = true;
                }
                let reuse = match &mut base {
                    Some(base) => {
                        let shared = base.shared_len(text, &extras, &mut keys);
                        if let Some(cost) =
                            suffix.score(&self.dict, base, text, shared, &extras, upper_bound)
                        {
                            return cost;
                        }
                        match shared {
                            0 => CostReuse::None,
                            shared => CostReuse::From(base, shared),
                        }
                    }
                    None => {
                        let record = base.insert(CostPrefix::default());
                        record.reset(text, &extras);
                        CostReuse::Record(record)
                    }
                };
                self.build_and_score_cost_lattice(text, &extras, &mut lat, scratch, reuse)
            });
            scratch.cost_lattice = lat;
            scratch.suffix = suffix;
            res
        })
    }

    /// Convert `text` (hiragana) into up to `n` whole-sentence candidates.
    /// `boundaries` are byte offsets that segments must break at (user-resized
    /// bunsetsu); pass `&[]` for automatic segmentation.
    pub fn convert(&self, text: &str, boundaries: &[usize], n: usize) -> Vec<Conversion> {
        self.convert_pool_in_context(text, boundaries, "", n, false)
    }

    pub(in crate::converter) fn convert_pool_in_context(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
        n: usize,
        expand_homophones: bool,
    ) -> Vec<Conversion> {
        if text.is_empty() {
            return Vec::new();
        }
        let single = n == 1
            && boundaries.is_empty()
            && self
                .active_context_stats(text, boundaries, left_context)
                .is_none();
        let dynamic = self.mutable_extras(text);
        // ASCII spellings depend on the keys typed in this composition.
        // Cache only pure kana, with no learned, user or external edges.
        let cacheable = single
            && left_context.is_empty()
            && dynamic.is_empty()
            && text.len() <= 96
            && !self.private_mode()
            && text.chars().all(super::is_kana);
        let english = self.english_words_enabled();
        if cacheable
            && let Ok(last) = self.last_kana.try_lock()
            && let Some((reading, enabled, best)) = last.as_ref()
            && *enabled == english
            && reading == text
        {
            return vec![best.clone()];
        }
        let mut extras = self.append_system_extras(text, left_context, dynamic);
        if n > 1 && boundaries.is_empty() {
            self.traditional_extras(text, &mut extras);
            self.contracted_counter_extras(text, &mut extras);
        }

        if single
            && let Some((words, cost, _)) =
                self.convert_single_incremental(text, &extras, left_context, None)
        {
            let segments = self.segment(words, boundaries);
            let best = Conversion { segments, cost };
            if cacheable
                && let Ok(mut last) = self.last_kana.try_lock()
                && !self.private_mode()
                && english == self.english_words_enabled()
            {
                *last = Some((text.to_owned(), english, best.clone()));
            }
            return vec![best];
        }
        let mut lat = self.build_for_search(text, boundaries, &extras, left_context, n == 1);
        self.viterbi(&mut lat);
        if n == 1 {
            let Some(path) = self.best_path(&lat) else {
                return Vec::new();
            };
            let segments = self.segment(self.to_words(&lat, text, &path), boundaries);
            return vec![Conversion {
                segments,
                cost: lat.nodes[EOS as usize].best,
            }];
        }
        let initial_cap = n.min(MAX_HOMOPHONE_CANDIDATES);
        let mut seen = HashSet::with_capacity(initial_cap);
        let mut res = Vec::with_capacity(initial_cap);
        let mut limit = n;
        let maximum = if expand_homophones {
            n.max(MAX_HOMOPHONE_CANDIDATES)
        } else {
            n
        };
        let mut surface_buf = String::with_capacity(text.len());
        let text_has_prolonged = text.contains('ー');
        let mut index = 0usize;
        self.for_each_nbest_path(&lat, maximum.saturating_mul(3), |cost, path| {
            if index >= limit.saturating_mul(3) {
                return false;
            }
            index += 1;
            // Fast path: assemble the raw surface into a reusable buffer and
            // skip duplicate paths before allocating `Word`s and running
            // `to_words()`. Only fall back when the path could be rewritten by
            // `ascii_hyphens` (contains both `ー` and an ASCII byte).
            surface_buf.clear();
            for &id in path {
                let nd = &lat.nodes[id as usize];
                surface_buf.push_str(
                    std::str::from_utf8(nd.surface_bytes)
                        .unwrap_or_else(|_| &text[nd.start..nd.end]),
                );
            }
            let maybe_ascii_hyphen = text_has_prolonged
                && surface_buf.contains('ー')
                && surface_buf.bytes().any(|b| b.is_ascii_alphanumeric());
            let words = if maybe_ascii_hyphen {
                // Compare candidates after applying the displayed hyphens.
                let mut words = self.to_words(&lat, text, path);
                ascii_hyphens(&mut words);
                surface_buf.clear();
                for word in &words {
                    surface_buf.push_str(&word.surface);
                }
                Some(words)
            } else {
                None
            };
            if !seen.contains(&surface_buf) {
                seen.insert(surface_buf.clone());
                let words = words.unwrap_or_else(|| self.to_words(&lat, text, path));
                let segments = self.segment(words, boundaries);
                let candidate = Conversion { segments, cost };
                if expand_homophones
                    && res.is_empty()
                    && let Some((_, occurrences)) = candidate.repeated_kanji_reading()
                {
                    let chars = text.chars().count();
                    if (occurrences >= 3 && chars <= 40) || chars <= 24 {
                        // Several occurrences can require several simultaneous replacements.
                        limit = limit.max(if occurrences >= 4 {
                            MAX_HOMOPHONE_CANDIDATES
                        } else {
                            64
                        });
                    }
                }
                res.push(candidate);
                if res.len() >= limit {
                    return false;
                }
            }
            true
        });
        res
    }

    /// Build drafts around independent joins on the dictionary spine. Each
    /// alternative arrives at the join via its own optimal prefix and shares
    /// the suffix. A cheap ambiguity early in a sentence cannot multiply the
    /// work at later joins. The language model can still propose joint edits.
    pub(in crate::converter) fn join_drafts(
        &self,
        text: &str,
        left_context: &str,
        limit: usize,
    ) -> Vec<Conversion> {
        let extras = self.extras_in_context(text, left_context);
        let mut lat = self.build_lattice_in_context(text, &[], &extras, left_context);
        self.viterbi(&mut lat);
        let Some(spine) = self.best_path(&lat) else {
            return Vec::new();
        };
        let best_cost = lat.nodes[EOS as usize].best;
        let mut edges = Vec::new();
        for (join, &winner) in spine.iter().enumerate() {
            let next = spine.get(join + 1).copied().unwrap_or(EOS);
            let node = &lat.nodes[next as usize];
            for id in lat.ends_at(node.start) {
                let prev = &lat.nodes[id as usize];
                if id == winner || prev.best == i32::MAX {
                    continue;
                }
                let cost = prev
                    .best
                    .saturating_add(self.dict.connection(prev.rid, node.lid))
                    .saturating_add(node.wcost);
                let delta = cost.saturating_sub(node.best);
                if delta <= 3200 {
                    edges.push((delta, join, Reverse(id)));
                }
            }
        }
        edges.sort_unstable();
        let mut out = Vec::with_capacity(limit);
        let mut seen = Vec::with_capacity(limit);
        let mut path = Vec::with_capacity(spine.len());
        let mut surface = String::with_capacity(text.len());
        let mut add = |path: &[u32], cost| {
            surface.clear();
            for &id in path {
                surface.push_str(lat.nodes[id as usize].surface());
            }
            if seen.contains(&surface) {
                return false;
            }
            let segments = self.segment(self.to_words(&lat, text, path), &[]);
            seen.push(surface.clone());
            out.push(Conversion { segments, cost });
            seen.len() >= limit
        };
        if add(&spine, best_cost) {
            return out;
        }
        for (delta, join, Reverse(mut id)) in edges.into_iter().take(limit * 4) {
            path.clear();
            while id != BOS {
                path.push(id);
                id = lat.nodes[id as usize].best_prev;
            }
            path.reverse();
            path.extend_from_slice(&spine[join + 1..]);
            if add(&path, best_cost.saturating_add(delta)) {
                break;
            }
        }
        out
    }

    /// Like [`Converter::convert_pool_in_context`], returning unsegmented
    /// `(cost, surface, words)` candidates so `diverse()` can filter a large
    /// reranker pool before allocating bunsetsu [`Segment`]s for discarded items.
    pub(in crate::converter) fn convert_raw_pool_in_context(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
        n: usize,
        expand_homophones: bool,
    ) -> Vec<(i32, String, Vec<Rc<Word>>)> {
        if text.is_empty() || n == 0 {
            return Vec::new();
        }
        let extras = self.extras_in_context(text, left_context);
        let mut lat = self.build_lattice_in_context(text, boundaries, &extras, left_context);
        self.viterbi(&mut lat);
        if n == 1 {
            let Some(path) = self.best_path(&lat) else {
                return Vec::new();
            };
            let mut words = self.to_words(&lat, text, &path);
            ascii_hyphens(&mut words);
            let surface: String = words.iter().map(|w| w.surface.as_str()).collect();
            return vec![(
                lat.nodes[EOS as usize].best,
                surface,
                words.into_iter().map(Rc::new).collect(),
            )];
        }
        let initial_cap = n.min(MAX_HOMOPHONE_CANDIDATES);
        // Small draft pools fit in a linear scan. Compare against the stored
        // surfaces directly to avoid a second String allocation and two hashes.
        let mut seen = (n > 24).then(|| HashSet::with_capacity(initial_cap));
        let mut res: Vec<(i32, String, Vec<Rc<Word>>)> = Vec::with_capacity(initial_cap);
        let mut limit = n;
        let maximum = if expand_homophones {
            n.max(MAX_HOMOPHONE_CANDIDATES)
        } else {
            n
        };
        let mut surface_buf = String::with_capacity(text.len());
        let text_has_prolonged = text.contains('ー');
        // Paths in the reranking pool commonly differ by just one word.
        // Share node strings until the final candidates have been selected.
        let mut cached = vec![None::<Rc<Word>>; lat.nodes.len()];
        let mut index = 0usize;
        self.for_each_nbest_path(&lat, maximum.saturating_mul(3), |cost, path| {
            if index >= limit.saturating_mul(3) {
                return false;
            }
            index += 1;
            surface_buf.clear();
            for &id in path {
                let nd = &lat.nodes[id as usize];
                surface_buf.push_str(
                    std::str::from_utf8(nd.surface_bytes)
                        .unwrap_or_else(|_| &text[nd.start..nd.end]),
                );
            }
            let maybe_ascii_hyphen = text_has_prolonged
                && surface_buf.contains('ー')
                && surface_buf.bytes().any(|b| b.is_ascii_alphanumeric());
            let duplicate = |s: &str| match &seen {
                Some(set) => set.contains(s),
                None => res.iter().any(|(_, surface, _)| surface == s),
            };
            let (words, surface) = if maybe_ascii_hyphen {
                let mut words = self.to_words(&lat, text, path);
                ascii_hyphens(&mut words);
                let surface: String = words.iter().map(|w| w.surface.as_str()).collect();
                if duplicate(&surface) {
                    return true;
                }
                (words.into_iter().map(Rc::new).collect(), surface)
            } else {
                if duplicate(&surface_buf) {
                    return true;
                }
                let mut words = Vec::with_capacity(path.len());
                for &id in path {
                    let slot = &mut cached[id as usize];
                    if let Some(word) = slot.as_ref() {
                        words.push(Rc::clone(word));
                        continue;
                    }
                    let word = lat.nodes[id as usize].to_word(text);
                    if let Some(parts) = self.split_motion_compound(&word) {
                        words.extend(parts.into_iter().map(Rc::new));
                    } else {
                        words.push(Rc::clone(slot.insert(Rc::new(word))));
                    }
                }
                (words, surface_buf.clone())
            };
            if seen.as_mut().is_none_or(|set| set.insert(surface.clone())) {
                if expand_homophones
                    && res.is_empty()
                    && let Some((_, occurrences)) = repeated_kanji_in_words(&words)
                {
                    let chars = text.chars().count();
                    if (occurrences >= 3 && chars <= 40) || chars <= 24 {
                        limit = limit.max(if occurrences >= 4 {
                            MAX_HOMOPHONE_CANDIDATES
                        } else {
                            64
                        });
                    }
                }
                if limit > 24 && seen.is_none() {
                    // Repeated homophones can expand a small initial pool.
                    let mut set = HashSet::with_capacity(limit);
                    set.insert(surface.clone());
                    seen = Some(set);
                }
                res.push((cost, surface, words));
                if res.len() >= limit {
                    return false;
                }
            }
            true
        });
        res
    }

    /// The cheapest lattice path for `text` whose words spell `surface`, or
    /// `None` when no path does. Matches ASCII digits in lattice nodes against
    /// full-width digits in `surface` while preserving `surface`'s exact text.
    #[cfg(test)]
    pub(in crate::converter) fn spell(&self, text: &str, surface: &str) -> Option<Conversion> {
        self.spell_in_context(text, surface, "")
    }

    pub(in crate::converter) fn spell_in_context(
        &self,
        text: &str,
        surface: &str,
        left_context: &str,
    ) -> Option<Conversion> {
        if text.is_empty() || surface.is_empty() {
            return None;
        }
        let extras = self.extras_in_context(text, left_context);
        let lat = self.build_lattice_in_context(text, &[], &extras, left_context);
        // A state is a node and the length of `surface` spelled through it.
        let mut best: std::collections::HashMap<(u32, usize), (i32, (u32, usize))> =
            std::collections::HashMap::with_capacity(text.len() * 2);
        let mut ending: Vec<Vec<(u32, usize)>> = vec![Vec::new(); text.len() + 1];
        best.insert((BOS, 0), (0, (NONE, 0)));
        ending[0].push((BOS, 0));
        let mut end: Option<(i32, (u32, usize))> = None;
        for pos in 0..=text.len() {
            for (prev, spelled) in std::mem::take(&mut ending[pos]) {
                let cost = best[&(prev, spelled)].0;
                let rid = lat.nodes[prev as usize].rid;
                if pos == text.len() {
                    if spelled == surface.len() {
                        let c = cost
                            .saturating_add(self.dict.connection(rid, lat.nodes[EOS as usize].lid));
                        if end.is_none_or(|(e, _)| c < e) {
                            end = Some((c, (prev, spelled)));
                        }
                    }
                    continue;
                }
                for node_id in lat.begin_head[pos].ids(&lat.extra_links) {
                    let node = &lat.nodes[node_id as usize];
                    let node_surface = node.surface();
                    if node.end <= node.start || node_surface.is_empty() {
                        continue;
                    }
                    let Some(matched_len) = match_surface_prefix(&surface[spelled..], node_surface)
                    else {
                        continue;
                    };
                    let key = (node_id, spelled + matched_len);
                    let c = cost
                        .saturating_add(self.dict.connection(rid, node.lid))
                        .saturating_add(node.wcost);
                    match best.entry(key) {
                        std::collections::hash_map::Entry::Occupied(mut e) => {
                            if c < e.get().0 {
                                e.insert((c, (prev, spelled)));
                            }
                        }
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert((c, (prev, spelled)));
                            ending[node.end].push(key);
                        }
                    }
                }
            }
        }
        let (cost, mut back) = end?;
        let mut path = Vec::new();
        while back.0 != BOS {
            let prev = best[&back].1;
            path.push((back.0, prev.1, back.1));
            back = prev;
        }
        path.reverse();
        let mut words = Vec::with_capacity(path.len());
        for (i, s_start, s_end) in path {
            let n = &lat.nodes[i as usize];
            let word = Word {
                reading: text[n.start..n.end].to_string(),
                surface: surface[s_start..s_end].to_string(),
                lid: n.lid,
                rid: n.rid,
                cost: n.wcost,
                learned: n.origin == Some(Origin::Learned),
                user: n.origin == Some(Origin::User),
            };
            if let Some(parts) = self.split_motion_compound(&word) {
                words.extend(parts);
            } else {
                words.push(word);
            }
        }
        let segments = self.segment(words, &[]);
        Some(Conversion { segments, cost })
    }

    /// Remembers that the user chose `surface` for `reading`.
    /// The typo cost of `reading`, for callers that cannot pass the closure
    /// used by [`Converter::score_typos`] across a process boundary.
    pub fn typo_cost(&self, reading: &str) -> i32 {
        self.score_typos(|cost| cost(reading))
    }

    pub fn learn(&self, reading: &str, surface: &str) {
        if reading == surface
            || !self.learning_enabled()
            || crate::special::is_ephemeral_candidate(reading, surface)
        {
            return; // plain hiragana or ephemeral date/time/calc needs no learning
        }
        // Left/right POS ids: from a lattice path producing exactly this
        // surface, else a dictionary entry, else the unknown-word id.
        let (mut lid, mut rid) = (self.dict.unknown_id(), self.dict.unknown_id());
        let mut lat = self.build_lattice(reading, &[], &[]);
        self.viterbi(&mut lat);
        let mut found = false;
        self.for_each_nbest_path(&lat, 30, |_, path| {
            if !path.is_empty() && lat.path_matches_surface(path, surface) {
                lid = lat.nodes[path[0] as usize].lid;
                rid = lat.nodes[*path.last().unwrap() as usize].rid;
                found = true;
                return false;
            }
            true
        });
        if !found
            && let Some(e) = self
                .dict
                .lookup_entries(reading)
                .find(|e| e.surface == surface)
        {
            lid = e.lid;
            rid = e.rid;
        }
        self.history_active.store(true, Relaxed);
        self.history().learn(reading, surface, lid, rid);
    }

    /// Candidate surfaces for a single bunsetsu reading, best first.
    pub fn segment_candidates(&self, reading: &str, n: usize) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        let mut add = |s: String, out: &mut Vec<String>| {
            if !s.is_empty() && seen.insert(s.clone()) {
                out.push(s);
            }
        };
        // Learned surfaces for this exact reading come first (most recent first).
        if self.learning_enabled() && self.history_active.load(Relaxed) {
            for e in self.history().lookup(reading) {
                add(e.surface.clone(), &mut out);
            }
        }
        // Then user dictionary words for exactly this reading.
        let mut extras = Vec::new();
        self.user_extras(reading, &mut extras);
        for x in extras
            .iter()
            .filter(|x| x.start == 0 && x.end == reading.len())
        {
            add(x.surface.clone(), &mut out);
        }
        // Abbreviations are offered only for their exact reading.
        for surface in self.abbreviations(reading) {
            add(surface, &mut out);
        }
        self.external_extras(reading, &mut extras);
        // A name written both ways: katakana, then English (エヌビディア, NVIDIA).
        if let Some((katakana, spelling)) = crate::english::katakana_name(reading) {
            add(katakana.to_string(), &mut out);
            add(spelling.to_string(), &mut out);
        }
        self.number_extras(reading, &mut extras);
        self.spelling_extras(reading, &mut extras);
        self.long_vowel_extras(reading, &mut extras);
        if n > 1 {
            self.traditional_extras(reading, &mut extras);
            self.contracted_counter_extras(reading, &mut extras);
        }
        let mut lat = self.build_lattice(reading, &[], &extras);
        self.viterbi(&mut lat);
        self.for_each_nbest_path(&lat, n.saturating_mul(2), |_, path| {
            // Drop paths that fall back to single unknown characters
            // (e.g. "き者"); the plain hiragana candidate covers them.
            if path
                .iter()
                .any(|&i| lat.nodes[i as usize].wcost == UNKNOWN_CHAR_COST)
            {
                return true;
            }
            let s: String = lat.path_surface(path);
            add(s, &mut out);
            out.len() < n
        });
        add(crate::romaji::to_katakana(reading), &mut out);
        if !reading.is_empty() {
            let target = 6.min(out.len());
            match out.iter().position(|s| s == reading) {
                Some(idx) if idx >= 9 => {
                    let plain = out.remove(idx);
                    out.insert(target, plain);
                }
                None => out.insert(target, reading.to_string()),
                _ => {}
            }
        }
        if self.english_words_enabled() {
            loanword_spellings(reading, &mut out);
        }
        out
    }

    /// Adds exact dictionary matches that did not make the ranked lattice list.
    pub fn append_exact_candidates(&self, reading: &str, candidates: &mut Vec<String>) {
        let mut seen: HashSet<_> = candidates.iter().map(String::as_str).collect();
        let missing: Vec<_> = self
            .dict
            .lookup_entries(reading)
            .filter(|entry| !entry.surface.is_empty() && seen.insert(entry.surface))
            .map(|entry| entry.surface.to_owned())
            .collect();
        candidates.extend(missing);
    }
}

/// Puts the English word right after a common katakana loanword among the
/// candidates (テスト, test), also before trailing hiragana such as a
/// particle (テストを, testを). Where the katakana ranks does not change.
fn loanword_spellings(reading: &str, out: &mut Vec<String>) {
    let ends = std::iter::once(reading.len()).chain(
        reading
            .char_indices()
            .rev()
            .map(|(i, _)| i)
            .filter(|&i| i > 0),
    );
    for at in ends {
        let (head, tail) = reading.split_at(at);
        if !tail.chars().all(|c| matches!(c, 'ぁ'..='ゖ')) {
            // Only hiragana can follow the loanword.
            return;
        }
        let mut spellings = crate::english::loanword_spellings(head).peekable();
        if spellings.peek().is_none() {
            continue;
        }
        let katakana = format!("{}{tail}", crate::romaji::to_katakana(head));
        let Some(mut pos) = out.iter().position(|s| *s == katakana) else {
            return;
        };
        for spelling in spellings {
            let text = format!("{spelling}{tail}");
            if !out.contains(&text) {
                pos += 1;
                out.insert(pos, text);
            }
        }
        return;
    }
}

/// Matches `node` at the start of `target`, treating ASCII digits in `node`
/// as equivalent to full-width digits in `target`. Returns the matched byte
/// length in `target`.
fn match_surface_prefix(target: &str, node: &str) -> Option<usize> {
    if target.starts_with(node) {
        return Some(node.len());
    }
    if !node.bytes().any(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut t_chars = target.char_indices();
    let mut matched = 0;
    for nc in node.chars() {
        let (idx, tc) = t_chars.next()?;
        let digit_eq = nc.is_ascii_digit() && u32::from(tc) == u32::from(nc) + 0xFEE0;
        if tc != nc && !digit_eq {
            return None;
        }
        matched = idx + tc.len_utf8();
    }
    Some(matched)
}
