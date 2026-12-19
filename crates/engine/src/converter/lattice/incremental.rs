//! Incremental prefix-persistent single-best lattice for live conversion.
//!
//! When typing or editing kana incrementally (e.g. live conversion on every
//! keystroke), dictionary entries and Viterbi DP states strictly inside the
//! unchanged safe prefix do not change. Reusing them turns per-keystroke
//! lattice construction and scoring from O(L) into O(1) amortized while
//! preserving bit-exact results with a full rebuild.

use crate::dict::{META_NOUN_SUFFIX, PosClass};

use super::super::extras::{Extra, Origin};
use super::super::{Converter, Word};
use super::{
    BOS, NONE, UNKNOWN_CHAR_COST, UNKNOWN_RUN_COST, ViterbiScratch, active_context_line,
    bos_particle_penalty, context_bonus, is_kana, standalone_penalty, with_viterbi_scratch,
};

const MAX_CACHED_TEXT_BYTES: usize = 512;
const MAX_CACHED_LIVE_NODES: usize = 8192;
/// Maximum byte lookahead of `after.starts_with(...)` rules in `context.rs`
/// (`reading` up to 18B + `after` up to 15B) and `ka_suffix_penalty`.
const MAX_AFTER_LOOKAHEAD: usize = 33;

/// True only if a node starting at `pos` in `text` has a cost adjustment that
/// inspects characters AFTER the node's own reading (`after.starts_with(...)`,
/// `ka_suffix_penalty`, or `starts_with_nimodo`), AND its lookahead window can
/// reach across `safe`.
#[inline]
fn is_after_sensitive_for_safe(text: &str, pos: usize, safe: usize) -> bool {
    let rest = &text[pos..];
    let Some(c) = rest.chars().next() else {
        return false;
    };
    let rem = safe.saturating_sub(pos);
    // `ka_suffix_penalty`: `か` + `のように/のような/のようで` (max 15 bytes total).
    if c == 'か' && rem <= 15 && (rest.len() == 3 || rest[3..].starts_with('の')) {
        return true;
    }
    // `starts_with_nimodo`: `にもど` (9 bytes).
    if pos > 0 && c == 'に' && rem <= 9 && (rest.starts_with("にも") || rest == "に") {
        return true;
    }
    // Only the specific readings in `context.rs` that inspect `after`:
    match c {
        'い' => {
            (rem <= 21 && (rest.starts_with("いち") || rest == "い"))
                || (rem <= 27 && (rest.starts_with("いじ") || rest == "い"))
        }
        'し' => {
            (rem <= 21 && (rest.starts_with("しん") || rest == "し"))
                || (rem <= 24 && (rest.starts_with("しよ") || rest == "し"))
                || (rem <= 27 && (rest.starts_with("しゅ") || rest == "し"))
        }
        'け' => rem <= 24 && (rest.starts_with("けん") || rest == "け"),
        'も' => rem <= 15 && (rest.starts_with("もと") || rest == "も"),
        'か' => {
            (rem <= 18 && (rest.starts_with("かみ") || rest.starts_with("かぜ") || rest == "か"))
                || (rem <= 30 && (rest.starts_with("かん") || rest == "か"))
        }
        'は' => rem <= 18 && (rest.starts_with("はし") || rest == "は"),
        'き' => {
            (rem <= 24 && (rest.starts_with("きか") || rest == "き"))
                || (rem <= 27 && (rest.starts_with("きょ") || rest == "き"))
        }
        'こ' => rem <= 24 && (rest.starts_with("こう") || rest == "こ"),
        'じ' => {
            (rem <= 18 && (rest.starts_with("じむ") || rest == "じ"))
                || (rem <= 24 && (rest.starts_with("じし") || rest == "じ"))
                || (rem <= 12 && rest.starts_with("じを"))
        }
        'ほ' => rem <= 27 && (rest.starts_with("ほう") || rest == "ほ"),
        'せ' => {
            (rem <= 27 && (rest.starts_with("せいど") || rest == "せ" || rest == "せい"))
                || (rem <= 18 && (rest.starts_with("せいさ") || rest == "せ" || rest == "せい"))
        }
        _ => false,
    }
}

/// Result of an incremental single-best conversion: `(words, total_cost, suspicious_spans)`.
pub(super) type IncrementalResult = (Vec<Word>, i32, Vec<(usize, usize)>);

#[derive(Clone, Copy)]
struct CachedNode {
    start: u16,
    end: u16,
    lid: u16,
    rid: u16,
    wcost: i32,
    best: i32,
    best_prev: u32,
    /// Exact tie-break key monotonically equivalent to full `build_for_search` node id.
    order: u32,
    surf_off: u32,
    surf_len: u16,
    // Dictionary offsets are valid only while dict_id matches. Other
    // surfaces (extras, unknowns and counter variants) live in surf_buf.
    in_dictionary: bool,
    origin: Option<Origin>,
}

#[derive(Clone, PartialEq, Eq)]
struct CachedExtraKey {
    start: usize,
    end: usize,
    lid: u16,
    rid: u16,
    wcost: i32,
    origin: Origin,
    surface: String,
}

#[derive(Default)]
pub(super) struct LivePrefixCache {
    dict_id: u64,
    bos_state: (u16, bool, bool),
    emit_arabic_counters: bool,
    active_ctx: String,
    text: String,
    kana_prefix_len: usize,
    trailing_vowel_start: usize,
    had_final_ka_penalty: bool,
    /// True when `nodes` are appended in strictly non-decreasing `end` order
    /// (always true for 1-char typing), enabling O(1) truncation on Backspace.
    ordered_by_end: bool,
    /// For each byte offset `pos <= text.len()` when `ordered_by_end` is true,
    /// `(nodes.len(), surf_buf.len())` containing all nodes with `end <= pos`.
    node_watermarks: Vec<(u32, u32)>,
    nodes: Vec<CachedNode>,
    surf_buf: Vec<u8>,
    /// For each byte offset `pos < text.len()`, where the FST prefix walk stopped.
    stops: Vec<u32>,
    /// Deduplicated predecessor frontier `(rid, best_cost, best_node_id, best_order)`
    /// ending at each byte position `pos` (`preds[offsets[pos]..offsets[pos + 1]]`).
    preds_offsets: Vec<u32>,
    preds: Vec<(u16, i32, u32, u32)>,
    extras: Vec<CachedExtraKey>,
    // Reusable per-step scratch buffers for incremental scoring.
    new_end_head: Vec<u32>,
    // Nodes sharing a start and end (homophones) form one contiguous run.
    end_runs: Vec<(u32, u32, u32)>,
    cur_extras: Vec<CachedExtraKey>,
}

impl LivePrefixCache {
    pub(super) fn trim(&mut self) {
        if self.nodes.capacity() > MAX_CACHED_LIVE_NODES {
            self.clear();
            self.nodes.shrink_to(1024);
            self.surf_buf.shrink_to(4096);
            self.preds.shrink_to(1024);
            self.preds_offsets.shrink_to(256);
        }
    }

    fn clear(&mut self) {
        self.text.clear();
        self.kana_prefix_len = 0;
        self.trailing_vowel_start = 0;
        self.had_final_ka_penalty = false;
        self.ordered_by_end = false;
        self.node_watermarks.clear();
        self.nodes.clear();
        self.surf_buf.clear();
        self.stops.clear();
        self.preds_offsets.clear();
        self.preds.clear();
        self.extras.clear();
    }

    #[inline]
    fn preds_at(&self, pos: usize) -> &[(u16, i32, u32, u32)] {
        let s = self.preds_offsets[pos] as usize;
        let e = self.preds_offsets[pos + 1] as usize;
        &self.preds[s..e]
    }

    #[inline]
    fn node_surface(&self, n: &CachedNode) -> &[u8] {
        let s = n.surf_off as usize;
        &self.surf_buf[s..s + n.surf_len as usize]
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_node(
        &mut self,
        start: usize,
        end: usize,
        lid: u16,
        rid: u16,
        wcost: i32,
        order: u32,
        surface_bytes: &[u8],
        origin: Option<Origin>,
    ) -> u32 {
        let id = self.nodes.len() as u32;
        let surf_off = self.surf_buf.len() as u32;
        let surf_len = surface_bytes.len().min(u16::MAX as usize) as u16;
        self.surf_buf
            .extend_from_slice(&surface_bytes[..surf_len as usize]);
        self.nodes.push(CachedNode {
            start: start as u16,
            end: end as u16,
            lid,
            rid,
            wcost,
            best: i32::MAX,
            best_prev: NONE,
            order,
            surf_off,
            surf_len,
            in_dictionary: false,
            origin,
        });
        id
    }
}

// Ties only compare nodes ending at the same boundary. The 512-byte
// input limit leaves room for a 16-bit entry index, an unknown-word
// marker and a high bit separating extra words from dictionary entries.
const _: () = assert!(MAX_CACHED_TEXT_BYTES < (1 << 14));
#[inline]
fn dict_order(start: usize, entry_idx: usize) -> u32 {
    ((start as u32) << 17) | (entry_idx as u32 & 0xffff)
}

#[inline]
fn unk_order(start: usize) -> u32 {
    ((start as u32) << 17) | 0x10000
}

#[inline]
fn extra_order(idx: usize) -> u32 {
    (1u32 << 31) | idx as u32
}

#[inline]
fn has_context_rule_at(before: &str, c: char, rest: &str) -> bool {
    match c {
        'え' => rest.starts_with("えん"),
        'お' => before.ends_with('を'),
        'か' => {
            rest.starts_with("かみ")
                || rest.starts_with("かぜ")
                || rest.starts_with("かいせつ")
                || rest.starts_with("かんじ")
        }
        'は' => rest.starts_with("はし") || rest.starts_with("はか"),
        'わ' => rest.starts_with("わた"),
        'つ' => rest.starts_with("つく") || rest.starts_with("つい"),
        'い' => {
            rest.starts_with("いれ") || rest.starts_with("いじょう") || rest.starts_with("いち")
        }
        'き' => {
            before.ends_with(['が', 'も', 'は', 'を'])
                || rest.starts_with("きかい")
                || rest.starts_with("きょうかい")
        }
        'ま' => rest.starts_with("まんしゃ"),
        'こ' => rest.starts_with("こうざ") || rest.starts_with("こたえ"),
        'し' => {
            rest.starts_with("しよう")
                || rest.starts_with("しゅうしゅう")
                || rest.starts_with("しんにん")
        }
        'せ' => {
            rest.starts_with("せいど")
                || rest.starts_with("せいさん")
                || rest.starts_with("せいかく")
        }
        'け' => rest.starts_with("けんとう"),
        'ほ' => rest.starts_with("ほうてい"),
        'も' => rest.starts_with("もと"),
        'ふ' | 'や' => before.ends_with('が'),
        'と' => before.ends_with('を'),
        'じ' => before.ends_with('い') || rest.starts_with("じしん") || rest.starts_with("じむ"),
        _ => false,
    }
}

#[inline]
fn is_bos_particle_char(s: &str) -> bool {
    matches!(
        s,
        "は" | "が" | "を" | "に" | "の" | "へ" | "で" | "も" | "て" | "と" | "や"
    )
}

#[inline]
fn trailing_vowel_start(text: &str) -> usize {
    text.chars()
        .next_back()
        .filter(|c| matches!(c, 'あ' | 'い' | 'う' | 'え' | 'お'))
        .map_or(text.len(), |c| text.trim_end_matches(c).len())
}

#[inline]
fn leading_kana_len(text: &str) -> usize {
    text.char_indices()
        .find(|&(_, c)| !is_kana(c))
        .map_or(text.len(), |(i, _)| i)
}

impl Converter {
    /// Runs single-best Viterbi conversion (`boundaries = &[]`, `stats = None`)
    /// reusing the thread-local incremental prefix lattice when possible.
    ///
    /// Returns `(words, total_cost, suspicious_spans)` identical to a full
    /// `build_for_search(..., single = true)` + `viterbi` + `best_path`.
    pub(super) fn convert_single_incremental(
        &self,
        text: &str,
        extras: &[Extra],
        left_context: &str,
        min_step_cost: Option<i32>,
    ) -> Option<IncrementalResult> {
        if text.is_empty() || text.len() > MAX_CACHED_TEXT_BYTES || extras.len() > i32::MAX as usize
        {
            return None;
        }
        let bos_state = self.context_bos_state(left_context);
        let (bos_rid, penalize_bos_particle, penalize_bos_aux) = bos_state;
        let active_ctx = active_context_line(left_context);
        let dict_id = self.dict.identity();
        let emit_arabic_counters = self.number_pos.is_some();
        let cur_kana_len = leading_kana_len(text);
        let cur_trailing_vowel = trailing_vowel_start(text);
        let is_shi_input = text == "し";
        let penalize_final_ka_suffix = self.should_penalize_final_ka_suffix(text);

        with_viterbi_scratch(|scratch| {
            let mut cache = std::mem::take(&mut scratch.live_cache);
            let res = self.run_incremental_in_cache(
                &mut cache,
                scratch,
                text,
                extras,
                left_context,
                active_ctx,
                dict_id,
                bos_state,
                bos_rid,
                penalize_bos_particle,
                penalize_bos_aux,
                emit_arabic_counters,
                cur_kana_len,
                cur_trailing_vowel,
                is_shi_input,
                penalize_final_ka_suffix,
                min_step_cost,
            );
            scratch.live_cache = cache;
            res
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_incremental_in_cache(
        &self,
        cache: &mut LivePrefixCache,
        scratch: &mut ViterbiScratch,
        text: &str,
        extras: &[Extra],
        left_context: &str,
        active_ctx: &str,
        dict_id: u64,
        bos_state: (u16, bool, bool),
        bos_rid: u16,
        penalize_bos_particle: bool,
        penalize_bos_aux: bool,
        emit_arabic_counters: bool,
        cur_kana_len: usize,
        cur_trailing_vowel: usize,
        is_shi_input: bool,
        penalize_final_ka_suffix: bool,
        min_step_cost: Option<i32>,
    ) -> Option<IncrementalResult> {
        let len = text.len();
        let unk = self.dict.unknown_id();

        // Precompute current extras with their exact adjusted wcost.
        cache.cur_extras.clear();
        for x in extras {
            if x.end > x.start {
                let wcost = x.cost.saturating_add(if x.origin == Origin::Learned {
                    standalone_penalty(text, &x.surface).saturating_sub(context_bonus(
                        left_context,
                        &text[..x.start],
                        &text[x.start..x.end],
                        &text[x.end..],
                        &x.surface,
                    ))
                } else {
                    0
                });
                cache.cur_extras.push(CachedExtraKey {
                    start: x.start,
                    end: x.end,
                    lid: x.lid,
                    rid: x.rid,
                    wcost,
                    origin: x.origin,
                    surface: x.surface.clone(),
                });
            }
        }

        // Determine maximal safe reusable prefix byte offset `safe`.
        let mut safe = 0usize;
        let bos_particle_transition = (cache.text.len() == 3 || len == 3)
            && cache.text.len() != len
            && penalize_bos_particle
            && (cache.text.get(..3).is_some_and(is_bos_particle_char)
                || text.get(..3).is_some_and(is_bos_particle_char));
        let same_env = cache.dict_id == dict_id
            && cache.bos_state == bos_state
            && cache.emit_arabic_counters == emit_arabic_counters
            && cache.active_ctx == active_ctx
            && !cache.text.is_empty()
            && cache.text != "し"
            && !is_shi_input
            && !bos_particle_transition
            && cache.nodes.len() <= MAX_CACHED_LIVE_NODES;

        if same_env {
            let mut shared = 0usize;
            for (a, b) in cache.text.chars().zip(text.chars()) {
                if a != b {
                    break;
                }
                shared += a.len_utf8();
            }
            if shared == cache.text.len() && shared == len && cache.extras == cache.cur_extras {
                // Exact hit (e.g. `convert_with_suspicious_spans` followed by `convert`)!
                return self.extract_incremental_result(cache, text, min_step_cost);
            }
            // A non-kana run can cross `shared` only if `cache.text[..shared]` ends
            // in non-kana AND either suffix after `shared` starts in non-kana.
            safe = shared;
            let suffix_starts_non_kana = cache.text[safe..]
                .chars()
                .next()
                .is_some_and(|c| !is_kana(c))
                || text[safe..].chars().next().is_some_and(|c| !is_kana(c));
            if suffix_starts_non_kana {
                while safe > 0 {
                    let prev_c = text[..safe].chars().next_back().unwrap();
                    if is_kana(prev_c) {
                        break;
                    }
                    safe -= prev_c.len_utf8();
                }
            }
            // Also guard against a Spelling extra splitting a non-kana run inside `safe`.
            if safe > 0 && !text[..safe].chars().all(is_kana) {
                let old_spells = cache
                    .extras
                    .iter()
                    .any(|e| e.origin == Origin::Spelling && e.start < safe);
                let new_spells = cache
                    .cur_extras
                    .iter()
                    .any(|e| e.origin == Origin::Spelling && e.start < safe);
                if old_spells || new_spells {
                    safe = safe.min(cache.kana_prefix_len.min(cur_kana_len));
                }
            }
            safe = safe.min(cache.trailing_vowel_start).min(cur_trailing_vowel);
            if cache.had_final_ka_penalty {
                safe = safe.min(cache.text.len().saturating_sub('か'.len_utf8()));
            }
            if penalize_final_ka_suffix {
                safe = safe.min(len.saturating_sub('か'.len_utf8()));
            }
            // Back off before any right-context-sensitive position near `safe`.
            if safe > 0 {
                let win_start = safe.saturating_sub(MAX_AFTER_LOOKAHEAD);
                let mut check = win_start;
                while check < safe && !text.is_char_boundary(check) {
                    check += 1;
                }
                while check < safe {
                    let old_sens = is_after_sensitive_for_safe(&cache.text, check, safe);
                    let new_sens = is_after_sensitive_for_safe(text, check, safe);
                    if old_sens || new_sens {
                        safe = check;
                        break;
                    }
                    check += text[check..].chars().next().map_or(1, char::len_utf8);
                }
            }
            // Also guard partial "に" / "にも" right before `safe` for `starts_with_nimodo`.
            if safe > 0 {
                let prefix = &text[..safe];
                if prefix.ends_with("にも") {
                    safe -= "にも".len();
                } else if prefix.ends_with('に') {
                    safe -= 'に'.len_utf8();
                }
            }
            // Verify extras ending within `safe` match identically (including order!).
            if safe > 0 {
                let old_in = cache.extras.iter().filter(|e| e.end <= safe);
                let new_in = cache.cur_extras.iter().filter(|e| e.end <= safe);
                if !old_in.eq(new_in) {
                    safe = 0;
                }
            }
            // If we need to roll back (`safe < cache.text.len()`), we can only
            // truncate in O(1) when `cache.ordered_by_end` is true.
            if safe < cache.text.len() {
                if cache.ordered_by_end && safe < cache.node_watermarks.len() {
                    let (n_nodes, n_surf) = cache.node_watermarks[safe];
                    cache.nodes.truncate(n_nodes as usize);
                    cache.surf_buf.truncate(n_surf as usize);
                    cache.node_watermarks.truncate(safe + 1);
                    cache.preds_offsets.truncate(safe + 2);
                    let pred_len = *cache.preds_offsets.last().unwrap_or(&0) as usize;
                    cache.preds.truncate(pred_len);
                    cache.stops.truncate(safe);
                    for s in &mut cache.stops {
                        if *s as usize > safe {
                            *s = safe as u32;
                        }
                    }
                } else {
                    safe = 0;
                }
            }
        }

        if safe == 0 {
            // Fresh build into cache.
            cache.clear();
            cache.dict_id = dict_id;
            cache.bos_state = bos_state;
            cache.emit_arabic_counters = emit_arabic_counters;
            cache.active_ctx.clear();
            cache.active_ctx.push_str(active_ctx);
            cache.ordered_by_end = len <= 3 || text.chars().count() == 1;
            // Push BOS (id = 0)
            cache.nodes.push(CachedNode {
                start: 0,
                end: 0,
                lid: 0,
                rid: bos_rid,
                wcost: 0,
                best: 0,
                best_prev: NONE,
                order: 0,
                surf_off: 0,
                surf_len: 0,
                in_dictionary: false,
                origin: None,
            });
            cache.node_watermarks.push((1, 0));
            cache.preds_offsets.push(0);
            cache.preds.push((bos_rid, 0, BOS, 0));
            cache.preds_offsets.push(1);
        }

        let new_nodes_start = cache.nodes.len();
        let added_chars = text[safe..].chars().count();
        // Keep `ordered_by_end` true whenever at most one character is appended
        // after `safe` (all new non-extra nodes end at `len`), so Backspace and
        // edit-tail continue to roll back in O(1).
        if safe > 0 && added_chars > 1 {
            cache.ordered_by_end = false;
        }

        if safe == 0 {
            let estimate = (added_chars * 16).min(1024);
            cache.nodes.reserve(estimate);
            cache.preds.reserve(estimate / 2);
            cache.preds_offsets.reserve(len);
        }
        cache.stops.resize(len, 0);

        // Only identical spans and both POS IDs are interchangeable. A
        // collision just leaves more edges for Viterbi to evaluate.
        let mut cheapest = [0usize; 128];
        let mut seen_counters: Vec<(usize, &'static str)> = Vec::new();
        let mut pos = 0usize;
        while pos < len {
            let rest = &text[pos..];
            let c = rest.chars().next().unwrap();
            if !is_kana(c) {
                let run: usize = rest
                    .char_indices()
                    .find(|&(_, ch)| is_kana(ch))
                    .map(|(i, _)| i)
                    .unwrap_or(rest.len());
                let e = pos + run;
                if e > safe {
                    let num_id = self
                        .number_pos
                        .filter(|_| {
                            text[pos..e]
                                .chars()
                                .all(|ch| ch.is_ascii_digit() || ('０'..='９').contains(&ch))
                        })
                        .map_or(unk, |(_, arabic_id)| arabic_id);
                    let (lid, rid, wcost) = self.punctuation_cost(&text[pos..e]).unwrap_or((
                        num_id,
                        num_id,
                        UNKNOWN_RUN_COST,
                    ));
                    cache.push_node(
                        pos,
                        e,
                        lid,
                        rid,
                        wcost,
                        dict_order(pos, 0),
                        &text.as_bytes()[pos..e],
                        None,
                    );
                }
                let next_pos = extras
                    .iter()
                    .filter(|x| {
                        x.origin == Origin::Spelling
                            && pos < x.end
                            && x.end < e
                            && text[x.end..].starts_with([
                                '、', '。', '，', '．', '！', '？', '「', '」', '・', '…', '～',
                                ',', '.', '!', '?', ':', ';', '(', ')', '（', '）',
                            ])
                    })
                    .map(|x| x.end)
                    .min()
                    .unwrap_or(e);
                pos = next_pos;
                continue;
            }

            let cl = c.len_utf8();
            // Skip FST walk completely for `pos < safe` when previous FST search
            // already terminated before `safe`!
            let skip_opt = if pos < safe {
                ((cache.stops[pos] as usize) >= safe).then_some(safe - pos)
            } else {
                Some(0)
            };

            if let Some(skip) = skip_opt {
                seen_counters.clear();
                let repeated_vowel = pos >= cur_trailing_vowel && rest.len() >= 3 * cl;
                let starts_with_nimodo = pos > 0 && rest.starts_with("にもど");
                let ka_suffix_penalty = if c == 'か' {
                    let after_ka = &rest[cl..];
                    if after_ka.starts_with("のように")
                        || after_ka.starts_with("のような")
                        || after_ka.starts_with("のようで")
                    {
                        1_600
                    } else if penalize_final_ka_suffix && pos + cl == len {
                        1_400
                    } else {
                        0
                    }
                } else {
                    0
                };
                let before = if pos == 0 { active_ctx } else { &text[..pos] };
                let has_context_rule = has_context_rule_at(before, c, rest);
                let compact = !has_context_rule
                    && !is_shi_input
                    && !repeated_vowel
                    && ka_suffix_penalty == 0
                    && !(pos == 0
                        && penalize_bos_particle
                        && bos_particle_penalty(
                            &rest[..cl],
                            text,
                            &rest[..cl],
                            PosClass::Functional,
                        ) != 0);
                let mut cur_len = 0usize;
                let mut entry_idx = 0usize;
                let read = self.dict.common_prefix_indexed_after(
                    rest,
                    skip,
                    compact.then_some(&self.kana_index),
                    |l, e| {
                        if l != cur_len {
                            cur_len = l;
                            entry_idx = 0;
                        }
                        if starts_with_nimodo
                            && l >= "にもど".len()
                            && e.surface_bytes().starts_with("に戻".as_bytes())
                        {
                            return;
                        }
                        let mut wcost = i32::from(e.cost);
                        if has_context_rule {
                            let Some(surface) = e.surface() else {
                                return;
                            };
                            wcost -= context_bonus(
                                left_context,
                                &text[..pos],
                                &rest[..l],
                                &rest[l..],
                                surface,
                            );
                        }
                        if is_shi_input && e.surface_bytes() == "死".as_bytes() {
                            wcost += 4_000;
                        }
                        if repeated_vowel && l == cl {
                            let Some(surface) = e.surface() else {
                                return;
                            };
                            if !surface.chars().all(is_kana) {
                                wcost += 1_200;
                            }
                        }
                        if ka_suffix_penalty > 0
                            && l == cl
                            && (self.dict.pos_meta_bits(e.lid) & META_NOUN_SUFFIX) != 0
                            && e.surface_bytes() == "化".as_bytes()
                        {
                            wcost += ka_suffix_penalty;
                        }
                        if pos == 0 {
                            if penalize_bos_particle
                                && l == 3
                                && l < len
                                && self.dict.pos_class(e.lid) == PosClass::Functional
                                && e.surface_bytes() == &rest.as_bytes()[..3]
                                && let Some(surface) = e.surface()
                            {
                                wcost += bos_particle_penalty(
                                    &rest[..3],
                                    text,
                                    surface,
                                    PosClass::Functional,
                                );
                            }
                            if penalize_bos_aux && self.dict.is_bos_auxiliary(e.lid) {
                                wcost += 2_000;
                            }
                        }
                        let end = pos + l;
                        // Only the winning path needs the spelling. Avoid
                        // copying every homophone into the scratch buffer.
                        let node = CachedNode {
                            start: pos as u16,
                            end: end as u16,
                            lid: e.lid,
                            rid: e.rid,
                            wcost,
                            best: i32::MAX,
                            best_prev: NONE,
                            order: dict_order(pos, entry_idx),
                            surf_off: e.surface_offset,
                            surf_len: e.surface_len() as u16,
                            in_dictionary: true,
                            origin: None,
                        };
                        // Compare adjusted costs only. Preserve non-positive
                        // edges for saturation ties and still emit counters
                        // even when their original spelling is dominated.
                        if wcost > 0 {
                            let slot = &mut cheapest
                                [((e.lid as usize * 31) ^ (e.rid as usize * 7 + l)) & 127];
                            let old = &mut cache.nodes[*slot];
                            if old.start == node.start
                                && old.end == node.end
                                && old.lid == node.lid
                                && old.rid == node.rid
                            {
                                if wcost < old.wcost
                                    || (wcost == old.wcost && node.order > old.order)
                                {
                                    *old = node;
                                }
                            } else {
                                *slot = cache.nodes.len();
                                cache.nodes.push(node);
                            }
                        } else {
                            cache.nodes.push(node);
                        }
                        entry_idx += 1;
                        if emit_arabic_counters
                            && (6..=9).contains(&e.surface_len())
                            && matches!(e.surface_bytes().first(), Some(0xe4 | 0xe5))
                            && let Some(surface) = e.surface()
                            && let Some(arabic) = Self::counter_variant(surface)
                            && !seen_counters.contains(&(end, arabic))
                        {
                            seen_counters.push((end, arabic));
                            cache.push_node(
                                pos,
                                end,
                                e.lid,
                                e.rid,
                                i32::from(e.cost) + super::super::extras::NUMBER_ARABIC_EXTRA,
                                dict_order(pos, entry_idx),
                                arabic.as_bytes(),
                                Some(Origin::Number),
                            );
                            entry_idx += 1;
                        }
                    },
                );
                cache.stops[pos] = (pos + read) as u32;
            }
            if pos + cl > safe {
                cache.push_node(
                    pos,
                    pos + cl,
                    unk,
                    unk,
                    UNKNOWN_CHAR_COST,
                    unk_order(pos),
                    &text.as_bytes()[pos..pos + cl],
                    None,
                );
            }
            pos += cl;
        }

        let extra_start = cache.nodes.len();
        // Append extras with `end > safe`.
        let cur_extras_len = cache.cur_extras.len();
        for idx in 0..cur_extras_len {
            if cache.cur_extras[idx].end > safe {
                let start = cache.cur_extras[idx].start;
                let end = cache.cur_extras[idx].end;
                let lid = cache.cur_extras[idx].lid;
                let rid = cache.cur_extras[idx].rid;
                let wcost = cache.cur_extras[idx].wcost;
                let origin = cache.cur_extras[idx].origin;
                let surf_off = cache.surf_buf.len() as u32;
                let surf_bytes = cache.cur_extras[idx].surface.as_bytes();
                let surf_len = surf_bytes.len().min(u16::MAX as usize) as u16;
                cache
                    .surf_buf
                    .extend_from_slice(&surf_bytes[..surf_len as usize]);
                cache.nodes.push(CachedNode {
                    start: start as u16,
                    end: end as u16,
                    lid,
                    rid,
                    wcost,
                    best: i32::MAX,
                    best_prev: NONE,
                    order: extra_order(idx),
                    surf_off,
                    surf_len,
                    in_dictionary: false,
                    origin: Some(origin),
                });
                if end < len {
                    cache.ordered_by_end = false;
                }
            }
        }

        // Dictionary nodes are already ordered by start. Merge this run with
        // the much smaller run of extras as we sweep left to right. Node IDs
        // are assigned before scoring, and ties use the original order key.
        cache.nodes[extra_start..].sort_unstable_by_key(|n| (n.start, n.order));
        let mut dict_cursor = new_nodes_start;
        let mut extra_cursor = extra_start;
        // Index a whole run at a time instead of linking each homophone.
        cache.new_end_head.clear();
        cache.new_end_head.resize(len + 1, NONE);
        cache.end_runs.clear();
        cache.end_runs.reserve(added_chars * 4);
        let mut min_new_start = len;
        let mut first = new_nodes_start;
        while first < cache.nodes.len() {
            let node = &cache.nodes[first];
            min_new_start = min_new_start.min(node.start as usize);
            let end = node.end as usize;
            let mut limit = first + 1;
            while limit < cache.nodes.len() && cache.nodes[limit].end == node.end {
                min_new_start = min_new_start.min(cache.nodes[limit].start as usize);
                limit += 1;
            }
            let head = &mut cache.new_end_head[end];
            cache.end_runs.push((first as u32, limit as u32, *head));
            *head = (cache.end_runs.len() - 1) as u32;
            first = limit;
        }

        // Run incremental Viterbi from `min_new_start`..=len.
        // For `pos <= safe`, `cache.preds_at(pos)` is ALREADY computed and reused!
        // Deduplication finishes before successor scoring starts. Share one
        // POS table, with distinct tags so the two passes cannot alias.
        let first_tag = scratch.prepare_incoming(self.dict.pos_count(), 2 * (len + 1));
        let ViterbiScratch {
            incoming,
            successors,
            ..
        } = scratch;

        // Ensure `preds_offsets` covers positions `safe + 1 ..= len`.
        for pos in min_new_start..=len {
            let pred_tag = first_tag + 2 * pos as u32;
            let tag = pred_tag + 1;
            if pos > safe {
                // Collect deduplicated predecessor frontier ending at `pos`.
                let mut local = cache.new_end_head[pos];
                while local != NONE {
                    let (begin, end, next) = cache.end_runs[local as usize];
                    for id in (begin..end).rev() {
                        let prev = &cache.nodes[id as usize];
                        if prev.best != i32::MAX {
                            let entry = &mut incoming[prev.rid as usize];
                            if entry.0 == pred_tag {
                                let pred = &mut cache.preds[entry.2 as usize];
                                if prev.best < pred.1
                                    || (prev.best == pred.1 && prev.order > pred.3)
                                {
                                    pred.1 = prev.best;
                                    pred.2 = id;
                                    pred.3 = prev.order;
                                }
                            } else {
                                *entry = (pred_tag, 0, cache.preds.len() as u32);
                                cache.preds.push((prev.rid, prev.best, id, prev.order));
                            }
                        }
                    }
                    local = next;
                }

                cache.preds_offsets.push(cache.preds.len() as u32);
            }

            let dict_begin = dict_cursor;
            let extra_begin = extra_cursor;
            while dict_cursor < extra_start && cache.nodes[dict_cursor].start as usize == pos {
                dict_cursor += 1;
            }
            while extra_cursor < cache.nodes.len()
                && cache.nodes[extra_cursor].start as usize == pos
            {
                extra_cursor += 1;
            }
            if dict_begin == dict_cursor && extra_begin == extra_cursor {
                continue;
            }
            let starts = dict_begin..dict_cursor;
            let extra_starts = extra_begin..extra_cursor;
            let p_start = cache.preds_offsets[pos] as usize;
            let p_end = cache.preds_offsets[pos + 1] as usize;
            if p_start == p_end {
                continue;
            }
            let preds = &cache.preds[p_start..p_end];

            if let &[(rid, cost, prev_id, _)] = preds
                && let Some(row) = self.dict.connection_row_le(rid)
            {
                let (dict, extras) = cache.nodes.split_at_mut(extra_begin);
                for node in dict[starts]
                    .iter_mut()
                    .chain(&mut extras[..extra_cursor - extra_begin])
                {
                    let best = cost.saturating_add(i32::from(row[node.lid as usize]));
                    node.best = if best == i32::MAX {
                        best
                    } else {
                        best.saturating_add(node.wcost)
                    };
                    node.best_prev = prev_id;
                }
                continue;
            }

            successors.clear();
            for node in cache.nodes[starts.clone()]
                .iter()
                .chain(&cache.nodes[extra_starts])
            {
                let lid = node.lid;
                let entry = &mut incoming[lid as usize];
                if entry.0 != tag {
                    *entry = (tag, i32::MAX, NONE);
                    successors.push(lid);
                }
            }

            // Seed every successor from the cheapest predecessor. Its worst
            // actual outgoing cost bounds all remaining winning transitions.
            let mut ceiling = i32::MAX;
            let mut seed = NONE;
            if preds.len() >= 4
                && successors.len() >= 3
                && let Some(&(rid, cost, id, _)) = preds.iter().min_by_key(|p| p.1)
                && let Some(row) = self.dict.connection_row_le(rid)
            {
                seed = id;
                ceiling = i32::MIN;
                for &lid in successors.iter() {
                    let c = cost.saturating_add(i32::from(row[lid as usize]));
                    incoming[lid as usize] = (tag, c, id);
                    ceiling = ceiling.max(c);
                }
            }
            let min_conn = self.dict.global_min_connection();
            for &(rid, cost, prev_id, prev_order) in preds {
                if prev_id == seed || cost.saturating_add(min_conn) > ceiling {
                    continue;
                }
                if let Some(row) = self.dict.connection_row_le(rid) {
                    for &lid in successors.iter() {
                        let c = cost.saturating_add(i32::from(row[lid as usize]));
                        let entry = &mut incoming[lid as usize];
                        if c < entry.1
                            || (c == entry.1
                                && (entry.2 == NONE
                                    || prev_order > cache.nodes[entry.2 as usize].order))
                        {
                            entry.1 = c;
                            entry.2 = prev_id;
                        }
                    }
                } else {
                    for &lid in successors.iter() {
                        let c = cost.saturating_add(self.dict.connection(rid, lid));
                        let entry = &mut incoming[lid as usize];
                        if c < entry.1
                            || (c == entry.1
                                && (entry.2 == NONE
                                    || prev_order > cache.nodes[entry.2 as usize].order))
                        {
                            entry.1 = c;
                            entry.2 = prev_id;
                        }
                    }
                }
            }

            let (dict, extras) = cache.nodes.split_at_mut(extra_begin);
            for node in dict[starts]
                .iter_mut()
                .chain(&mut extras[..extra_cursor - extra_begin])
            {
                let (_, best, prev_id) = incoming[node.lid as usize];
                node.best = if best == i32::MAX {
                    i32::MAX
                } else {
                    best.saturating_add(node.wcost)
                };
                node.best_prev = prev_id;
            }
        }

        // Fill missing `preds_offsets` entries if `min_new_start > safe + 1`.
        while cache.preds_offsets.len() < len + 2 {
            cache.preds_offsets.push(cache.preds.len() as u32);
        }

        // Update cache metadata.
        cache.text.clear();
        cache.text.push_str(text);
        cache.kana_prefix_len = cur_kana_len;
        cache.trailing_vowel_start = cur_trailing_vowel;
        cache.had_final_ka_penalty = penalize_final_ka_suffix;
        std::mem::swap(&mut cache.extras, &mut cache.cur_extras);
        if cache.ordered_by_end {
            cache.node_watermarks.resize(len + 1, (0, 0));
            cache.node_watermarks[len] = (cache.nodes.len() as u32, cache.surf_buf.len() as u32);
        }

        self.extract_incremental_result(cache, text, min_step_cost)
    }

    fn extract_incremental_result(
        &self,
        cache: &LivePrefixCache,
        text: &str,
        min_step_cost: Option<i32>,
    ) -> Option<IncrementalResult> {
        let len = text.len();
        let preds = cache.preds_at(len);
        let mut eos_best = i32::MAX;
        let mut eos_prev = NONE;
        let mut eos_order = 0u32;
        for &(rid, cost, prev_id, prev_order) in preds {
            let c = cost.saturating_add(self.dict.connection(rid, 0));
            if c < eos_best || (c == eos_best && (eos_prev == NONE || prev_order > eos_order)) {
                eos_best = c;
                eos_prev = prev_id;
                eos_order = prev_order;
            }
        }
        if eos_best == i32::MAX || eos_prev == NONE {
            return None;
        }
        let mut path = Vec::with_capacity(16);
        let mut cur = eos_prev;
        while cur != BOS {
            if cur == NONE {
                return None;
            }
            path.push(cur);
            cur = cache.nodes[cur as usize].best_prev;
        }
        path.reverse();

        let mut spans = Vec::new();
        if let Some(min_step) = min_step_cost {
            let mut prev_rid = cache.nodes[BOS as usize].rid;
            let mut prev_start = 0usize;
            for &id in &path {
                let node = &cache.nodes[id as usize];
                let step = self.dict.connection(prev_rid, node.lid) + node.wcost;
                if step >= min_step {
                    spans.push((prev_start, node.end as usize));
                }
                prev_rid = node.rid;
                prev_start = node.start as usize;
            }
            let eos_step = self.dict.connection(prev_rid, 0);
            if eos_step >= min_step {
                spans.push((prev_start, len));
            }
        }

        let mut words = Vec::with_capacity(path.len());
        for &id in &path {
            let n = &cache.nodes[id as usize];
            let s = n.start as usize;
            let e = n.end as usize;
            let bytes = if n.in_dictionary {
                self.dict.indexed_surface(n.surf_off, n.surf_len)
            } else {
                cache.node_surface(n)
            };
            let surface_str = std::str::from_utf8(bytes).unwrap_or(&text[s..e]);
            let word = Word {
                reading: text[s..e].to_string(),
                surface: surface_str.to_string(),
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

        Some((words, eos_best, spans))
    }
}
