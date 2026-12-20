//! Explicit conversion, including segment resizing and candidate selection.

use std::time::Duration;

use super::{
    Composing, KANA_TYPO_MARGIN, Key, MIN_KANA_TYPO_KEYS, Session, explicit_spelling_overrides,
    transliteration_stages,
};
use crate::{Conversion, ConverterApi, english, romaji, special, typo, width};

const TYPO_CONVERSION_BUDGET: Duration = Duration::from_millis(12);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SegmentSource {
    Conversion,
    Calculation,
    PredictionOnly,
    PredictionWithLiveSegment { start: usize },
}

pub(super) struct SegState {
    pub(super) reading: String,
    pub(super) cands: Vec<String>,
    /// Whether `cands` beyond the first entry have been expanded.
    pub(super) expanded: bool,
    pub(super) selected: usize,
    pub(super) source: SegmentSource,
    pub(super) cloud: std::ops::Range<usize>,
}

pub(super) struct Converting {
    pub(super) segs: Vec<SegState>,
    pub(super) focus: usize,
    pub(super) window: bool,
    pub(super) corrected: bool,
    /// The transliteration key (F6-F10, [`Key::KanaCycle`]) just pressed
    /// and the stage it showed, so pressing it again shows the next one.
    pub(super) step: Option<(Key, usize)>,
}

impl Converting {
    fn reading(&self) -> String {
        self.segs.iter().map(|s| s.reading.as_str()).collect()
    }
}

impl Session {
    /// The reading to send on a desktop Space key that starts conversion.
    pub fn simeji_conversion_reading(&self, key: Key) -> Option<String> {
        if key != Key::Space
            || self.is_converting()
            || self.comp.live_typo.is_some()
            || !self.options.cloud_candidates()
            || self.is_restricted()
        {
            return None;
        }
        self.simeji_reading()
    }

    pub fn request_simeji(
        &mut self,
        reading: String,
        ready: impl FnOnce(crate::simeji::Response) + Send + 'static,
    ) -> bool {
        if let Some(cv) = &self.conv
            && self.simeji_request.is_none()
            && cv.segs.len() == 1
            && cv.segs[0].reading == reading
            && self.options.cloud_candidates()
            && !self.is_restricted()
        {
            let sources = crate::simeji::Sources {
                google: self.options.google_cloud,
                simeji: self.options.simeji_cloud,
            };
            self.simeji_request = crate::simeji::submit(reading, sources, ready);
            return self.simeji_request.is_some();
        }
        false
    }

    pub fn apply_simeji(
        &mut self,
        conv: &dyn ConverterApi,
        response: crate::simeji::Response,
    ) -> bool {
        let _punctuation = self.punctuation_scope();
        if self.simeji_request != Some(response.id) {
            return false;
        }
        self.cancel_simeji();
        if !self.options.cloud_candidates() || self.is_restricted() || response.items.is_empty() {
            return false;
        }
        let Some(cv) = self.expand(conv) else {
            return false;
        };
        let segment = &mut cv.segs[cv.focus];
        let start = segment.cands.len();
        for item in response.items {
            if !segment.cands.contains(&item) {
                segment.cands.push(item);
            }
        }
        segment.cloud = start..segment.cands.len();
        cv.window && !segment.cloud.is_empty()
    }

    /// Symbols, dates, emoji and kaomoji for a segment reading.
    fn special_candidates(&self, reading: &str) -> Vec<String> {
        let mut v = width_variant_candidates(reading);
        for &symbol in special::symbol_candidates(reading) {
            if !v.iter().any(|s| s == symbol) {
                v.push(symbol.to_owned());
            }
        }
        if self.options.dates {
            v.extend(special::date_candidates(reading, special::DateTime::now()));
        }
        if self.options.emoji {
            v.extend(special::emoji_shortcode(reading).map(str::to_owned));
            v.extend(special::emoji_candidates(reading));
        }
        v
    }

    /// Convert the text between fixed spans (emoji shortcodes or literal ASCII).
    pub(super) fn convert_around_spans(
        conv: &dyn ConverterApi,
        kana: &str,
        spans: &[(usize, usize, &str)],
        mut left: String,
    ) -> Vec<SegState> {
        let mut segs = Vec::new();
        let convert = |part: &str, left: &mut String, segs: &mut Vec<SegState>| {
            let result = conv.convert_best(part, &[], left);
            let bunsetsu = result.first().map(|best| Conversion {
                segments: conv.bunsetsu(best),
                cost: best.cost,
            });
            for seg in segs_from(bunsetsu.as_ref(), part) {
                left.push_str(&seg.cands[0]);
                segs.push(seg);
            }
        };
        let mut done = 0;
        for &(start, end, surface) in spans {
            if done < start {
                convert(&kana[done..start], &mut left, &mut segs);
            }
            let reading = &kana[start..end];
            segs.push(SegState {
                reading: reading.to_owned(),
                cands: if surface == reading {
                    vec![reading.to_owned()]
                } else {
                    vec![surface.to_owned(), reading.to_owned()]
                },
                expanded: false,
                selected: 0,
                source: SegmentSource::Conversion,
                cloud: 0..0,
            });
            left.push_str(surface);
            done = end;
        }
        if done < kana.len() {
            convert(&kana[done..], &mut left, &mut segs);
        }
        segs
    }

    pub(super) fn start_conversion(&mut self, conv: &dyn ConverterApi) {
        let kana = self.comp.kana();
        if self.options.calculator {
            let cands = special::calculator_candidates(&kana);
            if !cands.is_empty() {
                self.conv = Some(Converting {
                    segs: vec![SegState {
                        reading: kana,
                        cands,
                        expanded: true,
                        selected: 0,
                        source: SegmentSource::Calculation,
                        cloud: 0..0,
                    }],
                    focus: 0,
                    window: false,
                    corrected: false,
                    step: None,
                });
                return;
            }
        }
        let spans = if self.comp.mixed {
            Composing::literal_spans(&kana)
        } else if self.options.emoji {
            special::emoji_shortcode_spans(&kana)
        } else {
            Vec::new()
        };
        if !spans.is_empty() {
            let segs = Self::convert_around_spans(conv, &kana, &spans, self.left_context.clone());
            self.conv = Some(Converting {
                segs,
                focus: 0,
                window: false,
                corrected: false,
                step: None,
            });
            return;
        }
        // Space on exactly an abbreviation's reading (あり) converts to it
        // first. The lattice leaves abbreviations out, so live conversion
        // and longer readings (ありだと) are not taken over.
        let abbreviations = conv.abbreviations(&kana);
        if !abbreviations.is_empty() {
            let mut cands = abbreviations;
            if let Some(best) = conv.convert_best(&kana, &[], &self.left_context).first() {
                let best = best.surface();
                if !cands.contains(&best) {
                    cands.push(best);
                }
            }
            self.conv = Some(Converting {
                segs: vec![SegState {
                    reading: kana,
                    cands,
                    expanded: false,
                    selected: 0,
                    source: SegmentSource::Conversion,
                    cloud: 0..0,
                }],
                focus: 0,
                window: false,
                corrected: false,
                step: None,
            });
            return;
        }
        if let Some(candidates) = self.comp.bundled_candidates(&kana) {
            self.conv = Some(Converting {
                segs: vec![SegState {
                    reading: kana,
                    cands: candidates,
                    expanded: false,
                    selected: 0,
                    source: SegmentSource::Conversion,
                    cloud: 0..0,
                }],
                focus: 0,
                window: false,
                corrected: false,
                step: None,
            });
            return;
        }
        let listed = self.options.english_words && conv.english_words_enabled();
        let words = english::covers_letters(&kana, listed);
        let live_reading = self.comp.live_typo.as_ref().map(super::LiveTypo::kana);
        let unresolved = typo::has_unresolved_romaji(&kana);
        let correction = if live_reading.is_none() && !self.comp.live_off && !words {
            // Valid kana needs more context and a stronger score difference.
            // After Escape, let the user convert that reading as typed.
            self.comp
                .typo_input(&kana)
                .filter(|raw| unresolved || raw.len() >= MIN_KANA_TYPO_KEYS)
                .and_then(|raw| {
                    let margin = if unresolved { 0 } else { KANA_TYPO_MARGIN };
                    typo::correct(conv, raw, margin, TYPO_CONVERSION_BUDGET)
                })
        } else {
            None
        };
        let explicit_spelling = correction
            .as_ref()
            .is_some_and(|fix| explicit_spelling_overrides(conv, &kana, &fix.reading));
        let correction = correction.filter(|_| !explicit_spelling);
        let corrected = live_reading.is_some() || correction.is_some();
        if !explicit_spelling
            && unresolved
            && let Some(word) = self.comp.english(&kana, corrected, listed)
        {
            // Keys that are not romaji: the word as typed, capitalized,
            // then the kana reading's conversion.
            let mut cands: Vec<String> = conv
                .loanword_for(&word)
                .into_iter()
                .chain([word.clone()])
                .collect();
            let mut chars = word.chars();
            let capitalized: String = chars
                .next()
                .map(|c| c.to_ascii_uppercase())
                .into_iter()
                .chain(chars)
                .collect();
            let kana_text = conv
                .convert_best(&kana, &[], &self.left_context)
                .first()
                .map(|r| r.surface());
            for c in std::iter::once(capitalized).chain(kana_text) {
                if !cands.contains(&c) {
                    cands.push(c);
                }
            }
            self.conv = Some(Converting {
                segs: vec![SegState {
                    reading: kana,
                    cands,
                    expanded: false,
                    selected: 0,
                    source: SegmentSource::Conversion,
                    cloud: 0..0,
                }],
                focus: 0,
                window: false,
                corrected: false,
                step: None,
            });
            return;
        }
        let reading = live_reading
            .as_deref()
            .or(correction.as_ref().map(|fix| fix.reading.as_str()))
            .unwrap_or(&kana);
        let result = conv.convert_best(reading, &[], &self.left_context);
        let bunsetsu = result.first().map(|best| Conversion {
            segments: conv.bunsetsu(best),
            cost: best.cost,
        });
        let mut segs = segs_from(bunsetsu.as_ref(), reading);
        // A special reading (えがお) stays one segment so its candidates show.
        if segs.len() > 1 && !self.special_candidates(reading).is_empty() {
            let first = conv
                .segment_candidates(reading, 1)
                .into_iter()
                .next()
                .unwrap_or_else(|| reading.to_string());
            segs = vec![SegState {
                reading: reading.to_string(),
                cands: vec![first],
                expanded: false,
                selected: 0,
                source: SegmentSource::Conversion,
                cloud: 0..0,
            }];
        }
        self.conv = Some(Converting {
            segs,
            focus: 0,
            window: false,
            corrected,
            step: None,
        });
    }

    /// Fills in the focused segment's full candidate list once, and returns
    /// the conversion (`None` when not converting).
    pub(super) fn expand(&mut self, conv: &dyn ConverterApi) -> Option<&mut Converting> {
        let cv = self.conv.as_ref()?;
        let reading = &cv.segs[cv.focus].reading;
        let (special, romaji) = if cv.segs[cv.focus].expanded {
            (Vec::new(), Vec::new())
        } else {
            (
                self.special_candidates(reading),
                self.romaji_candidates(reading),
            )
        };
        let page_size = self.page_size.max(1);
        let cv = self.conv.as_mut()?;
        let s = &mut cv.segs[cv.focus];
        if s.expanded {
            return Some(cv);
        }
        s.expanded = true;
        let mut at = 1.min(s.cands.len());
        for c in special {
            if !s.cands.contains(&c) {
                // Keep the selection on the same candidate: F6-F10 can select
                // an appended transliteration before the list is expanded.
                if at > 0 && s.selected >= at {
                    s.selected += 1;
                }
                s.cands.insert(at, c);
                at += 1;
            }
        }
        for c in conv.segment_candidates(&s.reading, 40) {
            if !s.cands.contains(&c) {
                s.cands.push(c);
            }
        }
        let half_kata = width::to_half_katakana(&romaji::to_katakana(&s.reading));
        if !s.cands.contains(&half_kata) {
            s.cands.push(half_kata);
        }
        conv.append_exact_candidates(&s.reading, &mut s.cands);
        for c in romaji {
            if !s.cands.contains(&c) {
                s.cands.push(c);
            }
        }
        // Keep the plain reading reachable on page 1 even when many homophones
        // or special candidates precede it.
        if !s.reading.is_empty() {
            let target = (page_size - 1).min(6).min(s.cands.len());
            match s.cands.iter().position(|c| c == &s.reading) {
                Some(idx) if idx >= page_size => {
                    let plain = s.cands.remove(idx);
                    s.cands.insert(target, plain);
                    s.selected = if s.selected == idx {
                        target
                    } else if (target..idx).contains(&s.selected) {
                        s.selected + 1
                    } else {
                        s.selected
                    };
                }
                None => {
                    s.cands.insert(target, s.reading.clone());
                    if s.selected >= target {
                        s.selected += 1;
                    }
                }
                _ => {}
            }
        }
        Some(cv)
    }

    /// The typed keys as written, in upper case and capitalized, then the
    /// same in full width (konnnitiwa, KONNNITIWA, Konnnitiwa, ｋｏｎｎｎｉｔｉｗａ,
    /// ...), when `reading` is the whole composition and the keys spell it.
    fn romaji_candidates(&self, reading: &str) -> Vec<String> {
        let raw = &self.comp.raw;
        if !self.comp.raw_spells(reading)
            || !raw.bytes().all(|b| b.is_ascii_graphic())
            || !raw.bytes().any(|b| b.is_ascii_alphabetic())
        {
            return Vec::new();
        }
        let mut capitalized = raw.to_ascii_lowercase();
        if let Some(first) = capitalized.get_mut(..1) {
            first.make_ascii_uppercase();
        }
        let half = [
            raw.clone(),
            raw.to_ascii_lowercase(),
            raw.to_ascii_uppercase(),
            capitalized,
        ];
        let full = half.clone().map(|s| width::to_full_ascii(&s));
        let mut out: Vec<String> = Vec::new();
        for s in half.into_iter().chain(full) {
            if !out.contains(&s) {
                out.push(s);
            }
        }
        out
    }

    pub(super) fn commit_conversion(&mut self, conv: &dyn ConverterApi) {
        if let Some(cv) = self.conv.take() {
            for s in &cv.segs {
                let surface = &s.cands[s.selected];
                // Learn explicit choices (anything but the first suggestion),
                // and English words not on the word list ("nginx", or a word
                // fixed with F10), so they convert inside sentences next time.
                let new_word = self.options.english_words
                    && english::typed_word(&s.reading, surface)
                    && !english::is_spelling(&s.reading, surface);
                if !s.cloud.contains(&s.selected) {
                    if s.source != SegmentSource::Conversion {
                        self.learn_selected_typo(conv, surface);
                    } else if (s.selected != 0 || new_word) && !self.is_restricted() {
                        conv.learn(&s.reading, surface);
                    }
                }
                self.commit.push_str(surface);
            }
        }
        self.comp = Composing::default();
    }

    fn delete_last_segment(&mut self) {
        let Some(mut cv) = self.conv.take() else {
            return;
        };
        let Some(last) = cv.segs.pop() else {
            return;
        };
        match last.source {
            SegmentSource::PredictionOnly => return,
            SegmentSource::PredictionWithLiveSegment { start } => {
                let prefix = self
                    .comp
                    .kept_live_prefix(&last.reading, start, cv.corrected);
                if let Some(prefix) = prefix {
                    self.comp = prefix;
                }
                return;
            }
            SegmentSource::Conversion | SegmentSource::Calculation => {}
        }
        if cv.segs.is_empty() {
            self.comp = Composing::default();
            return;
        }

        let mut reading = cv.reading();
        let start = reading.len();
        reading.push_str(&last.reading);
        self.comp = self.comp.reading_prefix(&reading, start);
        cv.focus = cv.focus.min(cv.segs.len() - 1);
        cv.window = false;
        cv.corrected = false;
        self.conv = Some(cv);
    }

    fn resize(&mut self, conv: &dyn ConverterApi, delta: isize) {
        let Some(cv) = &self.conv else {
            return;
        };
        let focus = cv.focus;
        let kana = cv.reading();
        let mut bounds = Vec::new();
        let mut pos = 0;
        for s in &cv.segs[..focus] {
            pos += s.reading.len();
            bounds.push(pos);
        }
        let start = pos;
        let cur = &cv.segs[focus].reading;
        let cur_chars = cur.chars().count() as isize;
        let total_after = kana[start..].chars().count() as isize;
        // `clamp` panics when min > max, so an empty last segment must not
        // make the upper bound 0.
        let new_len = (cur_chars + delta).clamp(1, total_after.max(1)) as usize;
        if new_len as isize == cur_chars {
            return;
        }
        let mut end = start
            + kana[start..]
                .char_indices()
                .nth(new_len)
                .map(|(i, _)| i)
                .unwrap_or(kana.len() - start);
        // A boundary never splits an emoji shortcode: it moves past the
        // shortcode when extending and before it when shrinking.
        if self.options.emoji
            && let Some(&(s, e, _)) = special::emoji_shortcode_spans(&kana)
                .iter()
                .find(|&&(s, e, _)| s < end && end < e)
        {
            end = if delta > 0 || s <= start { e } else { s };
        }
        if end - start == cur.len() {
            return;
        }
        // Keep the end even at the end of the text: without it the converter
        // splits everything after the last boundary again.
        bounds.push(end);
        let result = if !self.left_context.is_empty() && !conv.has_reranker() {
            conv.convert_best(&kana, &bounds, &self.left_context)
        } else {
            conv.convert(&kana, &bounds, 1)
        };
        let mut segs = segs_from(result.first(), &kana);
        // Keep the user's choices for the untouched leading segments.
        let Some(old) = self.conv.take() else {
            return;
        };
        for (i, o) in old.segs.into_iter().enumerate().take(focus) {
            if i < segs.len() && segs[i].reading == o.reading {
                segs[i] = o;
            }
        }
        if self.options.emoji {
            // Emoji shortcodes stay segments of their own after the focused
            // one, and a focused segment that is one shows the emoji first.
            let after = (focus + 1).min(segs.len());
            let rest: String = segs[after..].iter().map(|s| s.reading.as_str()).collect();
            let spans = special::emoji_shortcode_spans(&rest);
            if !spans.is_empty() {
                segs.truncate(after);
                let mut left = self.left_context.clone();
                for s in &segs {
                    left.push_str(&s.cands[s.selected]);
                }
                segs.extend(Self::convert_around_spans(conv, &rest, &spans, left));
            }
            let focus = focus.min(segs.len().saturating_sub(1));
            if let Some(s) = segs.get_mut(focus)
                && let Some(emoji) = special::emoji_shortcode(&s.reading)
            {
                s.cands = vec![emoji.to_owned(), s.reading.clone()];
            }
            self.conv = Some(Converting {
                segs,
                focus,
                window: false,
                corrected: old.corrected,
                step: None,
            });
            return;
        }
        let focus = focus.min(segs.len().saturating_sub(1));
        self.conv = Some(Converting {
            segs,
            focus,
            window: false,
            corrected: old.corrected,
            step: None,
        });
    }

    pub(super) fn handle_converting(&mut self, conv: &dyn ConverterApi, key: Key) -> bool {
        let Some(cv) = self.conv.as_mut() else {
            return false;
        };
        let window = cv.window;
        // Any other key ends a run of transliteration key presses.
        let step = cv.step.take();
        match key {
            Key::KanaVariant | Key::KanaForm(_) => false,
            Key::Char(c) if window && ('1'..='9').contains(&c) => {
                if let Some(list) = self.candidates() {
                    self.choose(conv, list.page_start() + (c as usize - '1' as usize));
                }
                true
            }
            Key::Char(c) if !c.is_control() => {
                self.commit_conversion(conv);
                self.handle_composing(conv, key, true)
            }
            Key::Space | Key::Down | Key::Tab => {
                let Some(cv) = self.expand(conv) else {
                    return false;
                };
                let s = &mut cv.segs[cv.focus];
                if cv.window {
                    s.selected = (s.selected + 1) % s.cands.len();
                } else {
                    cv.window = true;
                    if s.cands.len() > 1 {
                        s.selected = (s.selected + 1) % s.cands.len();
                    }
                }
                true
            }
            Key::Up => {
                let Some(cv) = self.expand(conv) else {
                    return false;
                };
                let s = &mut cv.segs[cv.focus];
                cv.window = true;
                s.selected = (s.selected + s.cands.len() - 1) % s.cands.len();
                true
            }
            Key::PageDown | Key::PageUp if window => {
                let ps = self.page_size.max(1);
                let s = &mut cv.segs[cv.focus];
                let n = s.cands.len();
                s.selected = if key == Key::PageDown {
                    (s.selected / ps * ps + ps).min(n - 1)
                } else {
                    (s.selected / ps * ps).saturating_sub(ps)
                };
                true
            }
            Key::Enter => {
                self.commit_conversion(conv);
                true
            }
            Key::Escape if window => {
                cv.window = false;
                true
            }
            Key::Escape | Key::Backspace => {
                if cv.corrected {
                    self.comp.live_off = true;
                } else if !self.comp.after.is_empty() || self.comp.composer.pending().is_empty() {
                    // Return to the end after a midword edit. At the end, keep
                    // pending keys editable instead of flushing n to ん.
                    self.comp.before = cv.reading();
                    self.comp.after.clear();
                    self.comp.composer.clear();
                }
                self.conv = None;
                true
            }
            Key::Left | Key::Right => {
                cv.window = false;
                if key == Key::Left {
                    cv.focus = cv.focus.checked_sub(1).unwrap_or(cv.segs.len() - 1);
                } else {
                    cv.focus = (cv.focus + 1) % cv.segs.len();
                }
                true
            }
            Key::Home => {
                cv.focus = 0;
                cv.window = false;
                true
            }
            Key::End => {
                cv.focus = cv.segs.len() - 1;
                cv.window = false;
                true
            }
            Key::DeleteSegment => {
                self.delete_last_segment();
                true
            }
            Key::ShrinkSegment => {
                self.resize(conv, -1);
                true
            }
            Key::ExtendSegment => {
                self.resize(conv, 1);
                true
            }
            Key::ToHiragana
            | Key::ToKatakana
            | Key::ToHalfKatakana
            | Key::ToFullAscii
            | Key::ToHalfAscii
            | Key::KanaCycle => {
                let raw = self.comp.raw.clone();
                let stepwise = self.options.stepwise_transliteration;
                let single = cv.segs.len() == 1;
                let kana = cv.reading();
                let start: usize = cv.segs[..cv.focus].iter().map(|s| s.reading.len()).sum();
                let s = &mut cv.segs[cv.focus];
                let mut stages =
                    if single && cv.corrected && matches!(key, Key::ToFullAscii | Key::ToHalfAscii)
                    {
                        transliteration_stages(key, &self.comp.kana(), &raw, stepwise)
                    } else {
                        let end = start + s.reading.len();
                        let raw = raw_for_span(&raw, &kana, start, end);
                        transliteration_stages(key, &s.reading, raw, stepwise)
                    };
                // The same key again moves on to its next stage.
                let stage = match step {
                    Some((last, n)) if last == key => (n + 1) % stages.len(),
                    // The kana cycle goes on from the form shown now
                    // (katakana to half-width katakana).
                    _ if key == Key::KanaCycle => stages
                        .iter()
                        .position(|t| *t == s.cands[s.selected])
                        .map_or(0, |i| (i + 1) % stages.len()),
                    _ => 0,
                };
                let text = stages.swap_remove(stage);
                if let Some(i) = s.cands.iter().position(|c| *c == text) {
                    s.selected = i;
                } else {
                    s.cands.push(text);
                    s.selected = s.cands.len() - 1;
                }
                cv.window = false;
                cv.step = Some((key, stage));
                true
            }
            _ => true,
        }
    }
}

impl Composing {
    pub(super) fn reading_prefix(&self, reading: &str, start: usize) -> Self {
        if start == 0 {
            return Self::default();
        }

        let mut kept = Composing {
            private: self.private,
            mixed: self.mixed,
            raw: raw_for_span(&self.raw, reading, 0, start).to_owned(),
            ..Default::default()
        };
        kept.composer.push_str(&kept.raw);
        if kept.composer.kana() != &reading[..start] || !kept.composer.pending().is_empty() {
            kept.composer.clear();
            kept.before = reading[..start].to_owned();
        }
        kept
    }
}

/// The keys typed for `kana[start..end]`, or an empty string unless `raw`
/// spells all of `kana` and splits into keys for the text before, inside
/// and after that span.
fn raw_for_span<'a>(raw: &'a str, kana: &str, start: usize, end: usize) -> &'a str {
    if romaji::to_hiragana(raw) != kana {
        return "";
    }
    let cuts = || raw.char_indices().map(|(i, _)| i).chain([raw.len()]);
    let spells = |keys: &str, text: &str| romaji::to_hiragana(keys) == text;
    let Some(i) =
        cuts().find(|&i| spells(&raw[..i], &kana[..start]) && spells(&raw[i..], &kana[start..]))
    else {
        return "";
    };
    cuts()
        .filter(|&j| j >= i)
        .find(|&j| spells(&raw[i..j], &kana[start..end]) && spells(&raw[j..], &kana[end..]))
        .map_or("", |j| &raw[i..j])
}

fn is_symbol_or_width_char(c: char) -> bool {
    c.is_ascii_punctuation()
        || c.is_ascii_digit()
        || matches!(
            c,
            '\u{FF01}'
                ..='\u{FF5E}'
                    | '￥'
                    | '’'
                    | '”'
                    | '‘'
                    | '〜'
                    | '・'
                    | 'ー'
                    | '、'
                    | '。'
                    | '「'
                    | '」'
        )
}

fn to_japanese_full_symbol(c: char) -> char {
    match c {
        '\\' => '￥',
        '\'' => '’',
        '"' => '”',
        '`' => '‘',
        '~' => '〜',
        '/' => '・',
        '-' => 'ー',
        '[' => '「',
        ']' => '」',
        '!'..='~' => char::from_u32(c as u32 - 0x21 + 0xFF01).unwrap_or(c),
        _ => c,
    }
}

fn to_half_symbol_char(c: char) -> char {
    match c {
        '￥' => '\\',
        '’' => '\'',
        '”' => '"',
        '‘' => '`',
        '〜' => '~',
        '・' => '/',
        'ー' => '-',
        '「' => '[',
        '」' => ']',
        '、' => ',',
        '。' => '.',
        _ => width::half_ascii_char(c),
    }
}

/// Full-width and half-width counterparts for symbol readings, so Space
/// conversion always offers both widths regardless of `halfwidth_symbols`.
fn width_variant_candidates(reading: &str) -> Vec<String> {
    if reading.is_empty()
        || !reading.chars().all(is_symbol_or_width_char)
        || reading.chars().all(|c| c.is_ascii_digit())
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut push_unique = |s: String| {
        if s != reading && !out.contains(&s) {
            out.push(s);
        }
    };
    let jp_full: String = reading.chars().map(to_japanese_full_symbol).collect();
    push_unique(jp_full);
    let ascii_full = width::to_full_ascii(reading);
    push_unique(ascii_full);
    let half: String = reading.chars().map(to_half_symbol_char).collect();
    push_unique(half);
    out
}

fn segs_from(conv: Option<&Conversion>, kana: &str) -> Vec<SegState> {
    match conv {
        Some(c) if !c.segments.is_empty() => c
            .segments
            .iter()
            .map(|s| SegState {
                reading: s.reading.clone(),
                cands: vec![s.surface.clone()],
                expanded: false,
                selected: 0,
                source: SegmentSource::Conversion,
                cloud: 0..0,
            })
            .collect(),
        _ => vec![SegState {
            reading: kana.into(),
            cands: vec![kana.into()],
            expanded: false,
            selected: 0,
            source: SegmentSource::Conversion,
            cloud: 0..0,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::raw_for_span;

    #[test]
    fn raw_for_span_splits_the_keys_at_segment_boundaries() {
        let kana = "きょうはてんき";
        let split = kana.find('て').unwrap();
        assert_eq!(raw_for_span("kyouhatenki", kana, 0, split), "kyouha");
        assert_eq!(
            raw_for_span("kyouhatenki", kana, split, kana.len()),
            "tenki"
        );
        assert_eq!(
            raw_for_span("kyouhatenki", kana, 0, kana.len()),
            "kyouhatenki"
        );
        // A doubled consonant and a final n belong to the kana they spell.
        let kana = "がっこうかん";
        let split = kana.find('か').unwrap();
        assert_eq!(raw_for_span("gakkoukan", kana, 0, split), "gakkou");
        assert_eq!(raw_for_span("gakkoukann", kana, split, kana.len()), "kann");
        // A boundary inside the keys of っ has no clean split.
        let split = kana.find('こ').unwrap();
        assert_eq!(raw_for_span("gakkoukan", kana, 0, split), "");
        // Keys that do not spell the reading (typo correction) give none.
        assert_eq!(raw_for_span("kyouhatenji", "きょうはてんき", 0, 3), "");
    }
}
