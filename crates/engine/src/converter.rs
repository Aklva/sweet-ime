//! Kana-to-kanji conversion, predictions, and user vocabulary.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use serde::{Deserialize, Serialize};

use crate::dict::{Dictionary, PosClass};
use crate::learning::UserHistory;
use crate::user_dict::UserDictionary;

mod context_stats;
mod extras;
mod lattice;
mod negative_adverb;
mod release_phrase;
mod rerank;
mod traditional;

use rerank::RerankState;
pub use rerank::{FastDecision, Reranker};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Word {
    pub reading: String,
    pub surface: String,
    pub lid: u16,
    pub rid: u16,
    pub cost: i32,
    /// Came from the user's learning history.
    pub learned: bool,
    /// Came from the user dictionary.
    pub user: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Segment {
    pub reading: String,
    pub surface: String,
    pub words: Vec<Word>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Conversion {
    pub segments: Vec<Segment>,
    pub cost: i32,
}

impl Conversion {
    pub fn surface(&self) -> String {
        self.segments.iter().map(|s| s.surface.as_str()).collect()
    }

    /// Number of words taken from the user's learning history.
    pub fn learned_words(&self) -> usize {
        self.segments
            .iter()
            .flat_map(|s| &s.words)
            .filter(|w| w.learned)
            .count()
    }

    /// Number of words taken from the user dictionary.
    pub fn user_words(&self) -> usize {
        self.segments
            .iter()
            .flat_map(|s| &s.words)
            .filter(|w| w.user)
            .count()
    }

    /// A reading used by more than one kanji word in this conversion.
    pub fn repeated_kanji_reading(&self) -> Option<(&str, usize)> {
        let words = self.segments.iter().flat_map(|segment| &segment.words);
        let mut readings = Vec::new();
        for word in words.filter(|word| kanji_homophone(word)) {
            if let Some((_, count)) = readings
                .iter_mut()
                .find(|(r, _)| *r == word.reading.as_str())
            {
                *count += 1;
            } else {
                readings.push((word.reading.as_str(), 1));
            }
        }
        readings
            .into_iter()
            .filter(|(_, count)| *count >= 2)
            .max_by_key(|(_, count)| *count)
    }

    /// Number of pairs that use the same spelling for a repeated reading.
    /// A candidate must keep the number of separately converted occurrences.
    pub fn homophone_repetitions(&self, reading: &str, count: usize) -> Option<usize> {
        let mut spellings = Vec::new();
        let mut pairs = 0;
        for word in self.segments.iter().flat_map(|segment| &segment.words) {
            if word.reading == reading && kanji_homophone(word) {
                pairs += spellings
                    .iter()
                    .filter(|&&surface| surface == word.surface)
                    .count();
                spellings.push(word.surface.as_str());
            }
        }
        (spellings.len() == count).then_some(pairs)
    }
}

fn kanji_homophone(word: &Word) -> bool {
    word.reading.len() >= 6
        && word
            .reading
            .chars()
            .all(|c| matches!(c, 'ぁ'..='ゖ' | 'ー'))
        && !word.surface.is_empty()
        && word.surface.chars().all(|c| matches!(c, '一'..='鿿'))
        && !word
            .surface
            .chars()
            .all(|c| "〇一二三四五六七八九十百千万億兆".contains(c))
}

/// The conversion API shared by the in-process converter and the v2.0.0
/// remote core client. Keep this small: everything here is a wire method.
pub trait ConverterApi: Send + Sync {
    fn convert(&self, text: &str, boundaries: &[usize], n: usize) -> Vec<Conversion>;
    fn convert_best(&self, text: &str, boundaries: &[usize], left_context: &str)
    -> Vec<Conversion>;
    fn convert_best_while(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
        still_needed: &dyn Fn() -> bool,
    ) -> Vec<Conversion>;
    fn bunsetsu(&self, c: &Conversion) -> Vec<Segment>;
    fn segment_candidates(&self, reading: &str, n: usize) -> Vec<String>;
    fn append_exact_candidates(&self, reading: &str, candidates: &mut Vec<String>);
    fn convert_with_suspicious_spans(
        &self,
        text: &str,
        min_step_cost: i32,
    ) -> (Option<Conversion>, Vec<(usize, usize)>);
    /// Like [`convert_with_suspicious_spans`], applying `left_context` to the
    /// lattice when supported. Returns `(conversion, spans, applied_context)`.
    fn convert_with_suspicious_spans_in_context(
        &self,
        text: &str,
        left_context: &str,
        min_step_cost: i32,
    ) -> (Option<Conversion>, Vec<(usize, usize)>, bool) {
        let (conversion, spans) = self.convert_with_suspicious_spans(text, min_step_cost);
        (conversion, spans, left_context.is_empty())
    }
    fn predict_with_conversion(
        &self,
        text: &str,
        n: usize,
        best: Option<&Conversion>,
        min_tail_chars: usize,
    ) -> Vec<String>;
    fn abbreviations(&self, reading: &str) -> Vec<String>;
    fn english_words_enabled(&self) -> bool;
    fn loanword_for(&self, word: &str) -> Option<String>;
    fn note_typed_word(&self, reading: &str, word: &str);
    fn typo_cost(&self, reading: &str) -> i32;
    fn typo_costs(&self, readings: &[String]) -> Vec<i32>;
    fn typo_choose(
        &self,
        typed: &str,
        readings: &[String],
        penalties: &[i32],
        min_gains: &[i64],
        budget: std::time::Duration,
    ) -> Option<(usize, i64)>;
    fn suspicious_kana_spans(&self, text: &str, min_step_cost: i32) -> Vec<(usize, usize)>;
    fn learn(&self, reading: &str, surface: &str);
    fn apply_options(&self, options: &crate::Options) {
        let _ = options;
    }
    fn has_reranker(&self) -> bool {
        false
    }
    fn release_memory(&self) {}
}

pub struct Converter {
    stats: Option<Box<context_stats::ContextStats>>,
    dict: Dictionary,
    kana_index: crate::dict::KanaIndex,
    reranker: Option<Box<dyn Reranker>>,
    history: Mutex<UserHistory>,
    user_dict: Mutex<UserDictionary>,
    /// External dictionaries, opened when a conversion first needs them.
    external: Mutex<crate::external_dict::ExternalDictionaries>,
    /// POS ids for numbers in kanji and in Arabic digits, when the
    /// dictionary records POS features.
    number_pos: Option<(u16, u16)>,
    /// Cached POS id for `名詞,一般,*,*,*,*,*` (falls back to `unknown_id`).
    noun_pos: u16,
    /// Cached POS id for `助詞,接続助詞,*,*,*,*,て` (`0` if absent).
    te_pos: u16,
    /// Cached POS id for a sokuon `連用タ接続` stem (`0` if absent).
    sokuon_ta_pos: u16,
    /// Cached `(lid, rid)` for the case particle `に` (`助詞,格助詞,*`).
    ni_kakujoshi: Option<(u16, u16)>,
    /// Cached `(lengthened_reading, lid, rid, cost)` for colloquial lengthened
    /// sentence-ending particles (`わぁ`, `さー`, `さぁ`, ...).
    ending_particles: Vec<(&'static str, u16, u16, i16)>,
    /// Cached POS ids for the release-announcement phrase (`でたね`).
    release_phrase_pos: Option<(u16, u16)>,
    /// Cached POS ids for `(family_name, given_name)` to filter full-name predictions.
    full_name_pos: Option<(u16, u16)>,
    /// Cached POS ids for user dictionary POS features (avoids linear `pos_id` scans).
    user_pos_ids: Vec<(&'static str, u16)>,
    /// Runtime switches (see [`Converter::configure`]).
    rerank_on: AtomicBool,
    learning_on: AtomicBool,
    /// Private mode: no learned words and no user dictionary entries.
    private_mode_on: AtomicBool,
    english_on: AtomicBool,
    katakana_on: AtomicBool,
    /// Recent reranker decisions: (reading, left context, candidates) -> index.
    rerank: RerankState,
    /// Words typed by their spelling in the current compositions, as
    /// (reading, spelling), newest last (see [`Converter::note_typed_word`]).
    typed: Mutex<Vec<(String, String)>>,
}

/// How many typed words [`Converter::note_typed_word`] keeps.
const TYPED_WORDS: usize = 16;

impl ConverterApi for Converter {
    fn convert(&self, text: &str, boundaries: &[usize], n: usize) -> Vec<Conversion> {
        Converter::convert(self, text, boundaries, n)
    }

    fn convert_best(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
    ) -> Vec<Conversion> {
        Converter::convert_best(self, text, boundaries, left_context)
    }

    fn convert_best_while(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
        still_needed: &dyn Fn() -> bool,
    ) -> Vec<Conversion> {
        Converter::convert_best_while(self, text, boundaries, left_context, still_needed)
    }

    fn bunsetsu(&self, c: &Conversion) -> Vec<Segment> {
        Converter::bunsetsu(self, c)
    }

    fn segment_candidates(&self, reading: &str, n: usize) -> Vec<String> {
        Converter::segment_candidates(self, reading, n)
    }

    fn append_exact_candidates(&self, reading: &str, candidates: &mut Vec<String>) {
        Converter::append_exact_candidates(self, reading, candidates);
    }

    fn convert_with_suspicious_spans(
        &self,
        text: &str,
        min_step_cost: i32,
    ) -> (Option<Conversion>, Vec<(usize, usize)>) {
        Converter::convert_with_suspicious_spans(self, text, min_step_cost)
    }

    fn convert_with_suspicious_spans_in_context(
        &self,
        text: &str,
        left_context: &str,
        min_step_cost: i32,
    ) -> (Option<Conversion>, Vec<(usize, usize)>, bool) {
        let (conversion, spans) = Converter::convert_with_suspicious_spans_in_context(
            self,
            text,
            left_context,
            min_step_cost,
        );
        (conversion, spans, true)
    }

    fn predict_with_conversion(
        &self,
        text: &str,
        n: usize,
        best: Option<&Conversion>,
        min_tail_chars: usize,
    ) -> Vec<String> {
        Converter::predict_with_conversion(self, text, n, best, min_tail_chars)
    }

    fn abbreviations(&self, reading: &str) -> Vec<String> {
        Converter::abbreviations(self, reading)
    }

    fn english_words_enabled(&self) -> bool {
        Converter::english_words_enabled(self)
    }

    fn loanword_for(&self, word: &str) -> Option<String> {
        Converter::loanword_for(self, word)
    }

    fn note_typed_word(&self, reading: &str, word: &str) {
        Converter::note_typed_word(self, reading, word);
    }

    fn typo_cost(&self, reading: &str) -> i32 {
        Converter::typo_cost(self, reading)
    }

    fn typo_costs(&self, readings: &[String]) -> Vec<i32> {
        self.typo_costs_within(readings, std::time::Duration::ZERO)
    }

    fn typo_choose(
        &self,
        typed: &str,
        readings: &[String],
        penalties: &[i32],
        min_gains: &[i64],
        budget: std::time::Duration,
    ) -> Option<(usize, i64)> {
        let deadline = (!budget.is_zero()).then(|| std::time::Instant::now() + budget);
        self.score_typos(|cost| {
            let base = cost(typed);
            let mut best = None;
            let mut best_gain = i64::MIN;
            for (index, reading) in readings.iter().enumerate() {
                if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                    break;
                }
                let gain = i64::from(base)
                    - i64::from(cost(reading))
                    - i64::from(penalties.get(index).copied().unwrap_or(0));
                if gain > min_gains.get(index).copied().unwrap_or(i64::MAX) && gain > best_gain {
                    best_gain = gain;
                    best = Some((index, gain));
                }
            }
            best
        })
    }

    fn suspicious_kana_spans(&self, text: &str, min_step_cost: i32) -> Vec<(usize, usize)> {
        Converter::suspicious_kana_spans(self, text, min_step_cost)
    }

    fn learn(&self, reading: &str, surface: &str) {
        Converter::learn(self, reading, surface);
    }

    fn apply_options(&self, options: &crate::Options) {
        Converter::apply_options(self, options);
    }

    fn has_reranker(&self) -> bool {
        Converter::has_reranker(self)
    }

    fn release_memory(&self) {
        Converter::release_memory(self);
    }
}

impl Converter {
    pub fn new(dict: Dictionary) -> Self {
        let number_pos = dict
            .pos_id("名詞,数,*,*,*,*,*")
            .zip(dict.pos_id("名詞,数,アラビア数字,*,*,*,*"));
        let noun_pos = dict
            .pos_id("名詞,一般,*,*,*,*,*")
            .unwrap_or_else(|| dict.unknown_id());
        let te_pos = dict.pos_id("助詞,接続助詞,*,*,*,*,て").unwrap_or(0);
        let sokuon_ta_pos = (0..dict.pos_count())
            .find(|&i| {
                dict.feature(i as u16)
                    .is_some_and(|f| f.starts_with("動詞,自立,") && f.contains(",連用タ接続,"))
            })
            .map_or(0, |i| i as u16);
        let ni_kakujoshi = dict
            .lookup_entries("に")
            .find(|e| {
                e.surface == "に" && (dict.pos_meta_bits(e.lid) & crate::dict::META_KAKUJOSHI) != 0
            })
            .map(|e| (e.lid, e.rid));
        let mut ending_particles = Vec::new();
        for (lengthened, base) in [
            ("わぁ", "わ"),
            ("さぁ", "さ"),
            ("さー", "さ"),
            ("なぁ", "な"),
            ("ねぇ", "ね"),
            ("よぉ", "よ"),
            ("ぞぉ", "ぞ"),
            ("ぜぇ", "ぜ"),
        ] {
            if let Some(e) = dict
                .lookup_entries(base)
                .filter(|e| {
                    e.surface == base
                        && dict
                            .feature(e.lid)
                            .is_some_and(|f| f.starts_with("助詞,終助詞,"))
                })
                .min_by_key(|e| e.cost)
            {
                ending_particles.push((lengthened, e.lid, e.rid, e.cost));
            }
        }
        let release_phrase_pos = dict
            .pos_id("動詞,自立,*,*,一段,連用形,出る")
            .zip(dict.pos_id("助詞,終助詞,*,*,*,*,ね"));
        let full_name_pos = dict
            .pos_id("名詞,固有名詞,人名,姓,*,*,*")
            .zip(dict.pos_id("名詞,固有名詞,人名,名,*,*,*"));
        let unknown = dict.unknown_id();
        let mut user_pos_ids: Vec<(&'static str, u16)> = Vec::new();
        for &(_, feature) in crate::user_dict::POS {
            if !feature.is_empty() && !user_pos_ids.iter().any(|&(f, _)| f == feature) {
                let id = dict.pos_id(feature).unwrap_or(unknown);
                user_pos_ids.push((feature, id));
            }
        }
        Self {
            dict,
            stats: None,
            kana_index: Default::default(),
            reranker: None,
            history: Mutex::new(UserHistory::new()),
            user_dict: Mutex::new(UserDictionary::new()),
            external: Mutex::default(),
            number_pos,
            noun_pos,
            te_pos,
            sokuon_ta_pos,
            ni_kakujoshi,
            ending_particles,
            release_phrase_pos,
            full_name_pos,
            user_pos_ids,
            rerank_on: AtomicBool::new(true),
            learning_on: AtomicBool::new(true),
            private_mode_on: AtomicBool::new(false),
            english_on: AtomicBool::new(true),
            katakana_on: AtomicBool::new(true),
            rerank: RerankState::default(),
            typed: Mutex::new(Vec::new()),
        }
    }

    /// Remembers that `reading` was typed as the keys `word` ("systemctl"
    /// reads sysてmctl), so conversions place the word there. Only a few
    /// recent words are kept; committing one learns it for good.
    pub fn note_typed_word(&self, reading: &str, word: &str) {
        if self.private_mode() || reading.is_empty() || word.is_empty() {
            return;
        }
        let mut typed = self.typed.lock().unwrap_or_else(|e| e.into_inner());
        typed.retain(|(r, _)| r != reading);
        typed.push((reading.to_string(), word.to_string()));
        if typed.len() > TYPED_WORDS {
            typed.remove(0);
        }
    }

    pub fn with_history(self, h: UserHistory) -> Self {
        *self.history.lock().unwrap_or_else(|e| e.into_inner()) = h;
        self
    }

    fn history(&self) -> std::sync::MutexGuard<'_, UserHistory> {
        self.history.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn with_user_dict(self, d: UserDictionary) -> Self {
        *self.user_dict.lock().unwrap_or_else(|e| e.into_inner()) = d;
        self
    }

    pub fn with_external_dictionaries(self, d: crate::external_dict::ExternalDictionaries) -> Self {
        *self.external.lock().unwrap_or_else(|e| e.into_inner()) = d;
        self
    }

    /// The external dictionaries, opened on first use and re-opened when
    /// their folder or settings changed.
    pub(crate) fn external(
        &self,
    ) -> std::sync::MutexGuard<'_, crate::external_dict::ExternalDictionaries> {
        let mut d = self.external.lock().unwrap_or_else(|e| e.into_inner());
        d.refresh(&self.dict);
        d
    }

    /// The names and word counts of the external dictionaries in use.
    pub fn external_dictionaries(&self) -> Vec<(String, usize)> {
        self.external()
            .dicts()
            .iter()
            .map(|d| (d.name().to_owned(), d.word_count()))
            .collect()
    }

    /// The user dictionary, re-read if its file changed (checked at most
    /// every [`crate::user_file::RECHECK_AFTER`]).
    fn user_dict(&self) -> std::sync::MutexGuard<'_, UserDictionary> {
        let mut d = self.user_dict.lock().unwrap_or_else(|e| e.into_inner());
        d.reload_if_stale();
        d
    }

    pub fn set_english_words(&self, on: bool, katakana: bool) {
        self.english_on.store(on, Relaxed);
        self.katakana_on.store(katakana, Relaxed);
    }

    pub fn english_words_enabled(&self) -> bool {
        self.english_on.load(Relaxed)
    }

    pub fn forget(&self, reading: &str, surface: &str) {
        self.history().forget(reading, surface);
    }

    /// Turns neural reranking and user learning on or off.
    pub fn configure(&self, rerank: bool, learning: bool) {
        self.rerank_on.store(rerank, Relaxed);
        self.learning_on.store(learning, Relaxed);
    }

    /// Applies the conversion settings used by all input frontends.
    pub fn apply_options(&self, options: &crate::Options) {
        let was_private = self.private_mode_on.swap(options.private_mode, Relaxed);
        self.configure(options.neural, options.learning && !options.private_mode);
        self.set_english_words(options.english_words, options.english_katakana);
        crate::system_load::set_enabled(options.auto_low_load);
        if options.private_mode || was_private != options.private_mode {
            self.typed.lock().unwrap_or_else(|e| e.into_inner()).clear();
            self.release_memory();
        }
    }

    /// User dictionary abbreviations whose reading is exactly `reading`
    /// (ありがとうございます。 for あり), in dictionary order.
    pub fn abbreviations(&self, reading: &str) -> Vec<String> {
        if self.private_mode() {
            return Vec::new();
        }
        self.user_dict()
            .lookup(reading)
            .filter(|w| crate::user_dict::is_abbreviation(&w.pos))
            .map(|w| w.surface.clone())
            .collect()
    }

    /// Whether learned words and the user dictionary are ignored. Set by
    /// [`Converter::apply_options`] from [`crate::Options::private_mode`].
    pub fn private_mode(&self) -> bool {
        self.private_mode_on.load(Relaxed)
    }

    fn learning_enabled(&self) -> bool {
        self.learning_on.load(Relaxed) && !self.private_mode()
    }

    pub fn dictionary(&self) -> &Dictionary {
        &self.dict
    }

    /// Completions for a reading prefix: learned words first, then
    /// dictionary words with a longer reading, ranked by cost with a penalty
    /// for each extra character.
    pub fn predict(&self, prefix: &str, n: usize) -> Vec<String> {
        self.predict_after(prefix, n, None)
    }

    fn predict_after(&self, prefix: &str, n: usize, previous: Option<u16>) -> Vec<String> {
        if n == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(n);
        let push_unique = |s: &str, out: &mut Vec<String>| {
            if !out.iter().any(|existing| existing == s) {
                out.push(s.to_owned());
            }
        };
        if self.learning_enabled() {
            let h = self.history();
            for (_, e) in h.predictive(prefix) {
                if out.len() >= n {
                    break;
                }
                push_unique(&e.surface, &mut out);
            }
        }
        // Then user dictionary words, including an exact reading (words
        // registered as suggestion-only appear nowhere else).
        if !prefix.is_empty() && !self.private_mode() && out.len() < n {
            for w in self.user_dict().predictive(prefix) {
                if out.len() >= n {
                    break;
                }
                push_unique(&w.surface, &mut out);
            }
        }
        // Then external dictionary words, which the system dictionary's
        // predictions below would not include.
        if !prefix.is_empty() && !self.private_mode() && out.len() < n {
            let external = self.external();
            for d in external.dicts() {
                for surface in d.predictive(prefix, n) {
                    if out.len() >= n {
                        break;
                    }
                    push_unique(&surface, &mut out);
                }
            }
        }
        if out.len() >= n {
            return out;
        }
        let need = n - out.len();
        // Full names (a family name joined to a given name) are seldom what
        // a prefix means and read like other words: ほしいな would suggest
        // 星井七瀬. Learned and user words above still predict them.
        let full_name_pos = self.full_name_pos;
        let conn_row = previous.and_then(|rid| self.dict.connection_row_le(rid));
        let mut top: Vec<(i32, usize, &str)> = Vec::with_capacity(need + 1);
        let mut order = 0usize;
        self.dict
            .for_each_completion_lazy(prefix, 3000, |extra_chars, e| {
                let extra_penalty = 700 * extra_chars as i32;
                if extra_penalty == 0 {
                    return false;
                }
                let base_score = i32::from(e.cost) + extra_penalty;
                if full_name_pos == Some((e.lid, e.rid)) {
                    return true;
                }
                let connection = match (conn_row, previous) {
                    (Some(row), _) => i32::from(row[e.lid as usize]),
                    (None, Some(rid)) => self.dict.connection(rid, e.lid),
                    (None, None) => 0,
                };
                let score = base_score + connection;
                if top.len() == need && score >= top[need - 1].0 {
                    // Entries per reading are sorted by cost ascending; with no
                    // connection cost, no later homophone can beat `top[need - 1]`.
                    return previous.is_some();
                }
                let Some(surface) = e.surface() else {
                    return true;
                };
                if out.iter().any(|existing| existing == surface) {
                    return true;
                }
                let cur_order = order;
                order += 1;
                if let Some(existing) = top.iter_mut().find(|x| x.2 == surface) {
                    if (score, cur_order) < (existing.0, existing.1) {
                        existing.0 = score;
                        existing.1 = cur_order;
                        top.sort_unstable_by_key(|&(s, o, _)| (s, o));
                    }
                } else {
                    top.push((score, cur_order, surface));
                    top.sort_unstable_by_key(|&(s, o, _)| (s, o));
                    top.truncate(need);
                }
                true
            });
        for (_, _, surface) in top {
            out.push(surface.to_owned());
        }
        out
    }

    /// Suggestions for text being typed: completions of the whole reading,
    /// then completions at the end of the best conversion. The unfinished
    /// word can span a boundary in the provisional conversion.
    pub fn predict_sentence(&self, text: &str, n: usize) -> Vec<String> {
        self.predict_with_conversion(text, n, None, 2)
    }

    pub fn predict_with_conversion(
        &self,
        text: &str,
        n: usize,
        best: Option<&Conversion>,
        min_tail_chars: usize,
    ) -> Vec<String> {
        let mut out = self.predict(text, n);
        if out.len() >= n {
            return out;
        }
        let computed;
        let best = if best.is_some() {
            best
        } else {
            computed = self.convert(text, &[], 1);
            computed.first()
        };
        let Some((last, head)) = best.and_then(|conv| conv.segments.split_last()) else {
            return out;
        };
        let mut surface: String = head.iter().map(|s| s.surface.as_str()).collect();
        let previous = head
            .last()
            .and_then(|segment| segment.words.last())
            .map(|word| word.rid);
        // Try a longer prefix first. For example the provisional
        // ライブラリー | おブル can complete as LibraryOfRuina.
        if let Some((penultimate, earlier)) =
            head.split_last().filter(|(_, earlier)| !earlier.is_empty())
        {
            let prefix = format!("{}{}", penultimate.reading, last.reading);
            if prefix.chars().count() >= 4 {
                Self::append_predictions(
                    &mut out,
                    self.predict_after(
                        &prefix,
                        n,
                        earlier.last().and_then(|s| s.words.last()).map(|w| w.rid),
                    ),
                    &surface[..surface.len() - penultimate.surface.len()],
                    n,
                );
            }
        }
        let min_tail = min_tail_chars.max(1);
        if !head.is_empty() && out.len() < n && last.reading.chars().count() >= min_tail {
            Self::append_predictions(
                &mut out,
                self.predict_after(&last.reading, n, previous),
                &surface,
                n,
            );
        }
        // If no completion fits the bunsetsu, a noun in it may already
        // be complete (お返事 | あり). Leave verb inflections intact: a noun
        // followed by する (作成 | した, 連絡 | します) is a verb, and the rest
        // is its inflection rather than the start of another word.
        let mut tail = last.reading.as_str();
        for (i, word) in last.words.iter().enumerate() {
            if !out.is_empty() {
                break;
            }
            let Some(rest) = tail.get(word.reading.len()..) else {
                break;
            };
            tail = rest;
            surface.push_str(&word.surface);
            if tail.chars().count() < min_tail {
                break;
            }
            if last
                .words
                .get(i + 1)
                .is_some_and(|next| is_suru_form(&next.surface))
            {
                break;
            }
            if self.dict.pos_class(word.rid) == PosClass::Noun {
                Self::append_predictions(
                    &mut out,
                    self.predict_after(tail, n, Some(word.rid)),
                    &surface,
                    n,
                );
            }
        }
        out
    }

    /// Scores `readings` until `budget` elapses (or all readings when
    /// `budget` is zero), returning the prefix of costs computed in time.
    pub fn typo_costs_within(&self, readings: &[String], budget: std::time::Duration) -> Vec<i32> {
        let deadline = (!budget.is_zero()).then(|| std::time::Instant::now() + budget);
        self.score_typos(|cost| {
            let mut out = Vec::with_capacity(readings.len());
            for (index, reading) in readings.iter().enumerate() {
                if index > 0 && deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                    break;
                }
                out.push(cost(reading));
            }
            out
        })
    }

    fn append_predictions(out: &mut Vec<String>, predictions: Vec<String>, head: &str, n: usize) {
        for prediction in predictions {
            if out.len() >= n {
                break;
            }
            let full = format!("{head}{prediction}");
            if !out.contains(&full) {
                out.push(full);
            }
        }
    }
}

/// Whether `surface` is a form of する written in kana, which turns the noun
/// before it into a verb.
fn is_suru_form(surface: &str) -> bool {
    matches!(
        surface,
        "し" | "さ" | "す" | "せ" | "する" | "すれ" | "しろ" | "せよ"
    )
}
