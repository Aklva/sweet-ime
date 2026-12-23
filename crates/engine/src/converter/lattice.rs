//! Lattice construction, Viterbi and N-best search.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::dict::{META_KEIYODOSHI_GOKAN, META_NOUN_SUFFIX, PosClass};

use super::extras::{Extra, Origin};
use super::{Converter, Word};

mod context;
mod convert;
mod cube;
pub(super) mod frames;
mod incremental;
mod phrases;
mod shared_bytes;
mod suffix;
#[cfg(test)]
mod tests;

pub(super) use context::active_context_line;
use context::context_bonus;

/// For an isolated verb after an explicit object, preserve a strong lexical
/// match. Longer clauses still need the reranker's wider context.
pub(super) fn strong_object_match(
    dict: &crate::Dictionary,
    context: &str,
    text: &str,
    best: &super::Conversion,
) -> bool {
    let (particle, verb) = match text.strip_prefix('を') {
        Some(rest) => ("を", rest),
        None if context.ends_with('を') => ("", text),
        _ => return false,
    };
    if context.is_empty() || verb.len() > "はかる".len() {
        return false;
    }
    let mut words = best.segments.iter().flat_map(|s| &s.words);
    if !particle.is_empty()
        && !words
            .next()
            .is_some_and(|w| w.surface == particle && w.reading == particle)
    {
        return false;
    }
    words.next().is_some_and(|w| {
        !w.learned
            && !w.user
            && dict.pos_meta_bits(w.lid) & crate::dict::META_DOUSHI != 0
            && w.reading == verb
            && words.next().is_none()
            && context_bonus(context, particle, verb, "", &w.surface) >= 2000
    })
}

#[inline]
fn has_context_rule_at(before: &str, c: char, rest: &str) -> bool {
    match c {
        'え' => rest.starts_with("えん"),
        'お' => before.ends_with('を') || (before.ends_with('と') && rest.starts_with("おす")),
        'か' => {
            before.ends_with('を')
                || rest.starts_with("かえ")
                || rest.starts_with("かみ")
                || rest.starts_with("かぜ")
                || rest.starts_with("かいせつ")
                || rest.starts_with("かんじ")
        }
        'あ' => rest.starts_with("あやま") || rest.starts_with("あらいながらも"),
        'て' => rest.starts_with("ていおん"),
        'は' => rest.starts_with("はし") || rest.starts_with("はか"),
        'わ' => rest.starts_with("わた"),
        'つ' => rest.starts_with("つく") || rest.starts_with("つい"),
        'い' => {
            rest.starts_with("いかなけれ")
                || rest.starts_with("いれ")
                || rest.starts_with("いじょう")
                || rest.starts_with("いち")
        }
        'き' => {
            before.ends_with(['が', 'も', 'は', 'を'])
                || rest.starts_with("きかい")
                || rest.starts_with("きょうかい")
                || rest.starts_with("きょうきゅうりょうび")
        }
        'ま' => rest.starts_with("まんしゃ"),
        'こ' => {
            rest.starts_with("こうせい") || rest.starts_with("こうざ") || rest.starts_with("こたえ")
        }
        'し' => {
            rest.starts_with("しよう")
                || rest.starts_with("しゅうしゅう")
                || rest.starts_with("しんにん")
        }
        'せ' => {
            rest.starts_with("せんたく")
                || rest.starts_with("せいど")
                || rest.starts_with("せいさん")
                || rest.starts_with("せいかく")
        }
        'け' => rest.starts_with("けんとう"),
        'ほ' => {
            rest.starts_with("ほうてい") || (before.ends_with('の') && rest.starts_with("ほう"))
        }
        'に' => rest.starts_with("にお") && !before.is_empty(),
        'ね' => rest.starts_with("ねんのため"),
        'た' => rest.starts_with("たちきえ") || (rest == "たな" && before.is_empty()),
        'だ' => rest.starts_with("だい") && !before.is_empty(),
        'く' => rest.starts_with("くるわぁ"),
        'も' => rest.starts_with("もと"),
        'ふ' => before.ends_with('が'),
        'や' => before.ends_with('が') || rest.starts_with("やまは"),
        'と' => before.ends_with('を'),
        'じ' => before.ends_with('い') || rest.starts_with("じしん") || rest.starts_with("じむ"),
        _ => false,
    }
}

#[inline]
pub(super) fn is_bos_symbol_counter(surface_bytes: &[u8]) -> bool {
    matches!(surface_bytes, b"%" | b"\xef\xbc\x85" | b"\xe2\x84\x83")
}

/// Trim equal UTF-16 prefix and suffix, returning only the differing slices.
pub(super) fn trimmed_diff<'a>(old: &'a [u16], new: &'a [u16]) -> (&'a [u16], &'a [u16]) {
    let prefix = old
        .iter()
        .zip(new.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let old_rem = &old[prefix..];
    let new_rem = &new[prefix..];
    let suffix = old_rem
        .iter()
        .rev()
        .zip(new_rem.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    (
        &old_rem[..old_rem.len() - suffix],
        &new_rem[..new_rem.len() - suffix],
    )
}

/// True iff both differing spans (after trimming equal UTF-16 prefix and
/// suffix) contain at least one CJK unified ideograph. Rejects pure
/// kanji-to-hiragana orthography drift (e.g. お疲れ様 vs お疲れさま, ほど vs 程).
pub(super) fn diff_has_kanji(old: &[u16], new: &[u16]) -> bool {
    let (old_diff, new_diff) = trimmed_diff(old, new);
    let is_kanji = |c: &u16| (0x4e00..=0x9fff).contains(c);
    old_diff.iter().any(is_kanji) && new_diff.iter().any(is_kanji)
}

const NONE: u32 = u32::MAX;

thread_local! {
    static VITERBI_SCRATCH: RefCell<ViterbiScratch> = RefCell::new(ViterbiScratch::new(0));
}

pub(super) fn release_scratch() {
    VITERBI_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            *scratch = ViterbiScratch::new(0);
        }
    });
}

fn with_viterbi_scratch<T>(f: impl FnOnce(&mut ViterbiScratch) -> T) -> T {
    VITERBI_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            let res = f(&mut scratch);
            scratch.trim();
            res
        } else {
            let mut scratch = ViterbiScratch::new(0);
            f(&mut scratch)
        }
    })
}

/// Cost of a single-character unknown word (hiragana passthrough).
const UNKNOWN_CHAR_COST: i32 = 12_000;
/// Cost of a run of non-kana characters (ASCII, digits, symbols).
const UNKNOWN_RUN_COST: i32 = 4_000;
const MAX_HOMOPHONE_CANDIDATES: usize = 240;

#[derive(Clone, Copy)]
struct Node<'a> {
    start: usize,
    end: usize,
    lid: u16,
    rid: u16,
    wcost: i32,
    surface_bytes: &'a [u8],
    /// Best cost from BOS through this node (inclusive).
    best: i32,
    /// Predecessor node id achieving `best` (tie-broken to match `ends_at`).
    best_prev: u32,
    origin: Option<Origin>,
    hinted: bool,
}

impl<'a> Node<'a> {
    fn to_word(self, text: &str) -> Word {
        let surface_str =
            std::str::from_utf8(self.surface_bytes).unwrap_or(&text[self.start..self.end]);
        Word {
            reading: text[self.start..self.end].to_string(),
            surface: surface_str.to_string(),
            lid: self.lid,
            rid: self.rid,
            cost: self.wcost,
            learned: self.origin == Some(Origin::Learned),
            user: self.origin == Some(Origin::User),
        }
    }

    #[inline]
    fn surface(&self) -> &'a str {
        std::str::from_utf8(self.surface_bytes).unwrap_or("")
    }
}

const MAX_CACHED_NODES: usize = 1024;

// Dictionary nodes with the same start form one contiguous run. Only
// additional words appended after the dictionary pass need linked storage.
#[derive(Clone, Copy)]
struct Starts {
    first: u32,
    limit: u32,
    extra: u32,
}

impl Starts {
    fn run(first: u32, limit: u32) -> Self {
        Self {
            first,
            limit,
            extra: NONE,
        }
    }

    fn is_empty(self) -> bool {
        self.limit == self.first && self.extra == NONE
    }

    // Preserve reverse insertion order for equal-cost spellings.
    #[inline]
    fn ids(self, extras: &[(u32, u32)]) -> impl Iterator<Item = u32> {
        let mut next = self.extra;
        std::iter::from_fn(move || {
            let &(id, link) = extras.get(next as usize)?;
            next = link;
            Some(id)
        })
        .chain((self.first..self.limit).rev())
    }
}

struct Lattice<'a> {
    /// First byte offset whose outgoing nodes need their best costs recomputed.
    dirty_from: usize,
    nodes: Vec<Node<'a>>,
    /// Intrusive singly-linked lists of node indices ending at each byte position
    /// (stored in reverse insertion order).
    end_head: Vec<u32>,
    end_next: Vec<u32>,
    begin_head: Vec<Starts>,
    extra_links: Vec<(u32, u32)>,
}

impl Lattice<'_> {
    fn path_matches_surface(&self, path: &[u32], target: &str) -> bool {
        let mut rest = target;
        for &id in path {
            let Some(after) = rest.strip_prefix(self.nodes[id as usize].surface()) else {
                return false;
            };
            rest = after;
        }
        rest.is_empty()
    }

    fn path_surface(&self, path: &[u32]) -> String {
        let cap: usize = path
            .iter()
            .map(|&i| self.nodes[i as usize].surface_bytes.len())
            .sum();
        let mut out = String::with_capacity(cap);
        for &i in path {
            out.push_str(self.nodes[i as usize].surface());
        }
        out
    }

    #[inline]
    fn ends_at(&self, pos: usize) -> ListIter<'_> {
        ListIter {
            cur: self.end_head[pos],
            next: &self.end_next,
        }
    }
}

impl Drop for Lattice<'_> {
    fn drop(&mut self) {
        let end_head = std::mem::take(&mut self.end_head);
        let end_next = std::mem::take(&mut self.end_next);
        let begin_head = std::mem::take(&mut self.begin_head);
        let extra_links = std::mem::take(&mut self.extra_links);
        let _ = VITERBI_SCRATCH.try_with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                if self.nodes.capacity() <= MAX_CACHED_NODES
                    && self.nodes.capacity() > scratch.lat_nodes.capacity()
                {
                    let mut nodes = std::mem::take(&mut self.nodes);
                    nodes.clear();
                    // SAFETY: the empty allocation contains no borrowed surfaces.
                    // Node's layout is independent of its lifetime.
                    scratch.lat_nodes =
                        unsafe { std::mem::transmute::<Vec<Node<'_>>, Vec<Node<'static>>>(nodes) };
                }
                if end_head.capacity() <= 2048
                    && end_head.capacity() > scratch.lat_end_head.capacity()
                {
                    scratch.lat_end_head = end_head;
                }
                if end_next.capacity() <= 4096
                    && end_next.capacity() > scratch.lat_end_next.capacity()
                {
                    scratch.lat_end_next = end_next;
                }
                if begin_head.capacity() <= 2048
                    && begin_head.capacity() > scratch.lat_begin_head.capacity()
                {
                    scratch.lat_begin_head = begin_head;
                }
                if extra_links.capacity() <= 4096
                    && extra_links.capacity() > scratch.lat_extra_links.capacity()
                {
                    scratch.lat_extra_links = extra_links;
                }
            }
        });
    }
}

struct ListIter<'a> {
    cur: u32,
    next: &'a [u32],
}

impl Iterator for ListIter<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        if self.cur == NONE {
            return None;
        }
        let id = self.cur;
        self.cur = self.next[id as usize];
        Some(id)
    }
}

/// Compact, reusable lattice for cost-only Viterbi scoring (used by typo correction).
#[derive(Clone, Copy)]
struct CostNode {
    lid: u16,
    rid: u16,
    wcost: i32,
    best: i32,
}

#[derive(Default)]
struct CostLattice {
    nodes: Vec<CostNode>,
    end_head: Vec<u32>,
    end_next: Vec<u32>,
    begin_head: Vec<u32>,
    begin_next: Vec<u32>,
}

impl CostLattice {
    fn reset(&mut self, len: usize) {
        self.nodes.clear();
        self.end_next.clear();
        self.begin_next.clear();
        self.end_head.clear();
        self.end_head.resize(len + 1, NONE);
        self.begin_head.clear();
        self.begin_head.resize(len + 1, NONE);
    }

    #[inline]
    fn push(&mut self, start: usize, end: usize, lid: u16, rid: u16, wcost: i32) {
        let id = self.nodes.len() as u32;
        self.nodes.push(CostNode {
            lid,
            rid,
            wcost,
            best: i32::MAX,
        });
        self.end_next.push(self.end_head[end]);
        self.end_head[end] = id;
        self.begin_next.push(self.begin_head[start]);
        self.begin_head[start] = id;
    }
}

const BOS: u32 = 0;
const EOS: u32 = 1;

/// Pushed cost of an extra word in `text`, as `build_lattice` scores it.
fn extra_cost(text: &str, x: &Extra) -> i32 {
    x.cost
        + if x.origin == Origin::Learned {
            standalone_penalty(text, &x.surface)
                - context_bonus(
                    "",
                    &text[..x.start],
                    &text[x.start..x.end],
                    &text[x.end..],
                    &x.surface,
                )
        } else {
            0
        }
}

/// How `build_and_score_cost_lattice` uses a [`CostPrefix`].
enum CostReuse<'a> {
    None,
    /// Save the scored text's state.
    Record(&'a mut CostPrefix),
    /// Start from a saved state shared for this many leading bytes.
    From(&'a CostPrefix, usize),
}

/// Viterbi state of a scored all-kana text, kept so that texts sharing a
/// prefix with it (typo variants) only score from where they differ.
///
/// The nodes that end at or before the shared prefix's end are the same in
/// both texts: a dictionary match there only reads shared characters. So
/// are their best costs, which only depend on nodes ending earlier. What a
/// variant needs from that part is, for each position, the right ids and
/// best costs of the nodes ending there.
#[derive(Default)]
struct CostPrefix {
    text: String,
    /// Byte length of the leading all-kana prefix of `text`.
    kana_prefix_len: usize,
    /// Extras as pushed (start, end, lid, rid, cost), sorted.
    extras: Vec<(usize, usize, u16, u16, i32)>,
    /// `preds[offsets[pos]..offsets[pos + 1]]`: (rid, best) of the nodes
    /// ending at `pos`, one entry per right id.
    offsets: Vec<u32>,
    preds: Vec<(u16, i32)>,
    /// For each position, where the dictionary search from there stopped
    /// (see `Dictionary::common_prefix_costs_after`).
    stops: Vec<u32>,
}

impl CostPrefix {
    fn reset(&mut self, text: &str, extras: &[Extra]) {
        self.text.clear();
        self.text.push_str(text);
        self.kana_prefix_len = text
            .char_indices()
            .find(|&(_, c)| !is_kana(c))
            .map_or(text.len(), |(i, _)| i);
        self.extras.clear();
        self.extras.extend(
            extras
                .iter()
                .map(|x| (x.start, x.end, x.lid, x.rid, extra_cost(text, x))),
        );
        self.extras.sort_unstable();
        self.offsets.clear();
        self.offsets.push(0);
        self.preds.clear();
        self.stops.clear();
        self.stops.resize(text.len(), 0);
    }

    fn preds_at(&self, pos: usize) -> &[(u16, i32)] {
        &self.preds[self.offsets[pos] as usize..self.offsets[pos + 1] as usize]
    }

    /// How many leading bytes of `text` can reuse this state (0 for none).
    fn shared_len(
        &self,
        text: &str,
        extras: &[Extra],
        scratch: &mut Vec<(usize, usize, u16, u16, i32)>,
    ) -> usize {
        if self.offsets.len() != self.text.len() + 2 {
            return 0;
        }
        let a = self.text.as_bytes();
        let b = text.as_bytes();
        let cap = a.len().min(b.len()).min(self.kana_prefix_len);
        let mut shared = shared_bytes::common::<false>(&a[..cap], &b[..cap]);
        while shared > 0 && !self.text.is_char_boundary(shared) {
            shared -= 1;
        }
        // A run of other characters is one node up to the next kana, so it
        // may reach past the shared part. Restrict reuse to the leading
        // all-kana prefix so neither string can have a non-kana run crossing
        // `shared`.
        if shared == 0 {
            return 0;
        }
        if self.extras.is_empty() && extras.is_empty() {
            return shared;
        }
        scratch.clear();
        scratch.extend(
            extras
                .iter()
                .filter(|x| x.end <= shared)
                .map(|x| (x.start, x.end, x.lid, x.rid, extra_cost(text, x))),
        );
        scratch.sort_unstable();
        let mine = self.extras.iter().filter(|x| x.1 <= shared);
        if !mine.eq(scratch.iter()) {
            return 0;
        }
        shared
    }
}

#[derive(Default)]
struct WeighScratch {
    orig_wcosts: Vec<i32>,
    orig_best: Vec<i32>,
    line: Vec<u16>,
    line_kanji: Vec<u16>,
    offsets: Vec<usize>,
    temp: Vec<u16>,
    temp_kanji: Vec<u16>,
    changes: Vec<(u32, i32)>,
    branch: Vec<u32>,
    saved: Vec<(u32, i32)>,
}

impl WeighScratch {
    fn trim(&mut self) {
        if self.orig_wcosts.capacity() > 4096 {
            self.orig_wcosts.clear();
            self.orig_wcosts.shrink_to(1024);
            self.orig_best.clear();
            self.orig_best.shrink_to(1024);
        }
        if self.line.capacity() > 1024 {
            self.line.clear();
            self.line.shrink_to(256);
            self.line_kanji.clear();
            self.line_kanji.shrink_to(256);
        }
        if self.offsets.capacity() > 512 {
            self.offsets.clear();
            self.offsets.shrink_to(128);
        }
        if self.temp.capacity() > 256 {
            self.temp.clear();
            self.temp.shrink_to(64);
            self.temp_kanji.clear();
            self.temp_kanji.shrink_to(64);
        }
        if self.changes.capacity() > 512 {
            self.changes.clear();
            self.changes.shrink_to(64);
        }
        if self.saved.capacity() > 512 {
            self.saved.clear();
            self.saved.shrink_to(64);
        }
        if self.branch.capacity() > 64 {
            self.branch.clear();
            self.branch.shrink_to(16);
        }
    }
}

struct ViterbiScratch {
    incoming: Vec<(u32, i32, u32)>,
    // Validate stale indices against the current list. One entry per
    // distinct u16 rid means every valid index fits in u16.
    outgoing: Vec<u16>,
    predecessors: Vec<(u16, i32, u32)>,
    cost_predecessors: Vec<(u16, i32)>,
    successors: Vec<u16>,
    cost_lattice: CostLattice,
    suffix: suffix::Suffix,
    live_cache: incremental::LivePrefixCache,
    weigh: WeighScratch,
    cube: cube::CubeScratch,
    lat_nodes: Vec<Node<'static>>,
    lat_end_head: Vec<u32>,
    lat_end_next: Vec<u32>,
    lat_begin_head: Vec<Starts>,
    lat_extra_links: Vec<(u32, u32)>,
    astar_arena: Vec<(u32, u32)>,
    deferred: Vec<Reverse<i64>>,
    astar_heap: BinaryHeap<Reverse<i64>>,
    path_buf: Vec<u32>,
    next_tag: u32,
}

impl ViterbiScratch {
    fn new(pos_count: usize) -> Self {
        Self {
            incoming: vec![(u32::MAX, i32::MAX, NONE); pos_count],
            outgoing: vec![0; pos_count],
            predecessors: Vec::new(),
            cost_predecessors: Vec::new(),
            successors: Vec::new(),
            cost_lattice: CostLattice::default(),
            suffix: suffix::Suffix::default(),
            live_cache: incremental::LivePrefixCache::default(),
            weigh: WeighScratch::default(),
            cube: cube::CubeScratch::default(),
            lat_nodes: Vec::new(),
            lat_end_head: Vec::new(),
            lat_end_next: Vec::new(),
            lat_begin_head: Vec::new(),
            lat_extra_links: Vec::new(),
            astar_arena: Vec::new(),
            deferred: Vec::new(),
            astar_heap: BinaryHeap::new(),
            path_buf: Vec::new(),
            next_tag: 0,
        }
    }

    fn trim(&mut self) {
        if self.predecessors.capacity() > 512 {
            self.predecessors.clear();
            self.predecessors.shrink_to(256);
        }
        if self.cost_predecessors.capacity() > 512 {
            self.cost_predecessors.clear();
            self.cost_predecessors.shrink_to(256);
        }
        if self.successors.capacity() > 512 {
            self.successors.clear();
            self.successors.shrink_to(256);
        }
        if self.astar_arena.capacity() > 4096 {
            self.astar_arena.clear();
            self.astar_arena.shrink_to(1024);
        }
        if self.deferred.capacity() > 4096 {
            self.deferred.clear();
            self.deferred.shrink_to(1024);
        }
        if self.astar_heap.capacity() > 4096 {
            self.astar_heap.clear();
            self.astar_heap.shrink_to(1024);
        }
        if self.path_buf.capacity() > 256 {
            self.path_buf.clear();
            self.path_buf.shrink_to(64);
        }
        if self.cost_lattice.nodes.capacity() > 2048 {
            self.cost_lattice.nodes.clear();
            self.cost_lattice.nodes.shrink_to(1024);
            self.cost_lattice.end_next.clear();
            self.cost_lattice.end_next.shrink_to(1024);
            self.cost_lattice.begin_next.clear();
            self.cost_lattice.begin_next.shrink_to(1024);
        }
        if self.cost_lattice.end_head.capacity() > 512 {
            self.cost_lattice.end_head.clear();
            self.cost_lattice.end_head.shrink_to(256);
            self.cost_lattice.begin_head.clear();
            self.cost_lattice.begin_head.shrink_to(256);
        }
        self.live_cache.trim();
        self.weigh.trim();
        self.cube.trim();
    }

    fn prepare(&mut self, pos_count: usize, span: usize) -> u32 {
        if self.outgoing.len() < pos_count {
            self.outgoing.resize(pos_count, 0);
        }
        self.prepare_incoming(pos_count, span)
    }

    fn prepare_incoming(&mut self, pos_count: usize, span: usize) -> u32 {
        if self.incoming.len() < pos_count {
            self.incoming.resize(pos_count, (u32::MAX, i32::MAX, NONE));
        }
        let span_u32 = u32::try_from(span).unwrap_or(u32::MAX);
        if self
            .next_tag
            .checked_add(span_u32)
            .is_none_or(|end| end == u32::MAX)
        {
            self.incoming.fill((u32::MAX, i32::MAX, NONE));
            self.next_tag = 0;
        }
        let first_tag = self.next_tag;
        self.next_tag += span_u32;
        first_tag
    }
}

fn is_kana(c: char) -> bool {
    matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー' | 'ゝ' | 'ゞ' | 'ｦ'..='ﾟ')
}

fn standalone_penalty(input: &str, surface: &str) -> i32 {
    // A single typed し is usually a fragment. Learning should still be
    // able to prefer 死 in longer readings, where there is more context.
    if input == "し" && surface == "死" {
        4_000
    } else {
        0
    }
}

/// Discourages splitting a word at BOS into a bare 1-char particle plus the
/// rest (e.g. はいか -> は|以下 instead of 配下). When the user actually meant
/// a leading particle after committed text, it remains in the N-best pool for
/// the neural reranker to pick using left context.
/// Auxiliary verbs and adjectives (the くる of 持ってくる) follow another word,
/// but Mozc connects them to the sentence start more cheaply than the main
/// verb, so くるじゃん stayed in kana instead of 来るじゃん.
fn bos_particle_penalty(reading: &str, text: &str, surface: &str, class: PosClass) -> i32 {
    if reading.len() < text.len()
        && class == PosClass::Functional
        && surface == reading
        && matches!(
            surface,
            "は" | "が" | "を" | "に" | "の" | "へ" | "で" | "も" | "て" | "と" | "や"
        )
    {
        2_000
    } else {
        0
    }
}

impl Converter {
    /// Use punctuation's dictionary connections while preserving the typed glyph.
    fn punctuation_cost(&self, literal: &str) -> Option<(u16, u16, i32)> {
        let key = match literal {
            "！" => "!",
            "？" => "?",
            "，" => "、",
            "．" => "。",
            "、" | "。" | "「" | "」" | "!" | "?" => literal,
            _ => return None,
        };
        self.dict
            .lookup_entries(key)
            .filter(|entry| entry.surface == key)
            .min_by_key(|entry| entry.cost)
            .map(|entry| (entry.lid, entry.rid, i32::from(entry.cost)))
    }

    /// Returns `(bos_rid, apply_bos_particle_penalty, apply_bos_aux_penalty)`
    /// for `left_context`.
    pub(super) fn context_bos_state(&self, left_context: &str) -> (u16, bool, bool) {
        let trimmed = active_context_line(left_context).trim_end();
        let Some(last) = trimmed.chars().next_back() else {
            return (0, true, true);
        };
        // After a noun, katakana word, number, alphanumeric identifier, or
        // closing bracket, a leading case/topic particle (e.g. 67歳 + の男性方,
        // 成功 + を収めた, （昭和45年） + に侵入) is natural, so do not add the
        // +2000 BOS particle penalty. Keep BOS rid = 0 so Mozc's connection
        // matrix does not prefer noun suffixes (e.g. 強 over 今日) for the
        // next independent phrase.
        if matches!(
            last,
            '一'..='鿿'
                | '々'
                | 'ァ'..='ヺ'
                | 'ー'
                | '0'..='9'
                | '０'..='９'
                | 'A'..='Z'
                | 'a'..='z'
                | 'Ａ'..='Ｚ'
                | 'ａ'..='ｚ'
                | '」'
                | '』'
                | '）'
                | ')'
                | ']'
                | '】'
                | '》'
                | '〉'
                | '”'
                | '’'
        ) {
            return (0, false, true);
        }
        // After て (te-form), auxiliary verbs such as いる/くる/みる/おく/しまう
        // connect naturally from 助詞,接続助詞 without a BOS auxiliary penalty.
        if last == 'て' {
            return (self.te_pos, true, false);
        }
        if last == 'っ' {
            return (self.sokuon_ta_pos, true, false);
        }
        if last == 'で' {
            return (0, true, false);
        }
        (0, true, true)
    }

    fn build_lattice<'a>(
        &'a self,
        text: &'a str,
        boundaries: &[usize],
        extras: &'a [Extra],
    ) -> Lattice<'a> {
        self.build_lattice_in_context(text, boundaries, extras, "")
    }

    fn build_lattice_in_context<'a>(
        &'a self,
        text: &'a str,
        boundaries: &[usize],
        extras: &'a [Extra],
        left_context: &str,
    ) -> Lattice<'a> {
        self.build_for_search(text, boundaries, extras, left_context, false)
    }

    pub(super) fn should_penalize_final_ka_suffix(&self, text: &str) -> bool {
        let len = text.len();
        len >= 9 && text.ends_with('か') && {
            let stem = &text[..len - 'か'.len_utf8()];
            let has_lexical_ka = self
                .dict
                .lookup_entries(text)
                .any(|e| e.surface.ends_with('化'));
            if has_lexical_ka {
                false
            } else {
                let mut min_keiyodoshi = i16::MAX;
                let mut min_other = i16::MAX;
                for e in self.dict.lookup_entries(stem) {
                    if (self.dict.pos_meta_bits(e.rid) & META_KEIYODOSHI_GOKAN) != 0 {
                        min_keiyodoshi = min_keiyodoshi.min(e.cost);
                    } else {
                        min_other = min_other.min(e.cost);
                    }
                }
                min_keiyodoshi < i16::MAX && min_other > min_keiyodoshi.saturating_add(400)
            }
        }
    }

    pub(super) fn active_context_stats(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
    ) -> Option<&super::context_stats::ContextStats> {
        self.stats.as_deref().filter(|_| {
            if !boundaries.is_empty() || text.len() > 1024 {
                return false;
            }
            // A short homophone still has a usable history when the
            // preceding composition was already committed.
            text.chars().nth(7).is_some()
                || (text.chars().nth(1).is_some()
                    && active_context_line(left_context)
                        .chars()
                        .rev()
                        .take(16)
                        .any(|c| matches!(c, '一'..='鿿')))
        })
    }

    fn build_for_search<'a>(
        &'a self,
        text: &'a str,
        boundaries: &[usize],
        extras: &'a [Extra],
        left_context: &str,
        single: bool,
    ) -> Lattice<'a> {
        let (bos_rid, penalize_bos_particle, penalize_bos_aux) =
            self.context_bos_state(left_context);
        let len = text.len();
        let cap = (len * 4).max(32);
        let (mut nodes, mut end_head, mut end_next, mut begin_head, mut extra_links) =
            with_viterbi_scratch(|scratch| {
                (
                    std::mem::take(&mut scratch.lat_nodes),
                    std::mem::take(&mut scratch.lat_end_head),
                    std::mem::take(&mut scratch.lat_end_next),
                    std::mem::take(&mut scratch.lat_begin_head),
                    std::mem::take(&mut scratch.lat_extra_links),
                )
            });
        end_head.clear();
        end_head.resize(len + 1, NONE);
        end_next.clear();
        end_next.reserve(cap);
        begin_head.clear();
        begin_head.resize(len + 1, Starts::run(0, 0));
        extra_links.clear();
        // Round small allocations so doubling stays within the reuse limit.
        nodes.reserve(if cap <= MAX_CACHED_NODES {
            cap.next_power_of_two()
        } else {
            cap
        });
        let mut lat = Lattice {
            dirty_from: 0,
            nodes,
            end_head,
            end_next,
            begin_head,
            extra_links,
        };
        let push = |lat: &mut Lattice<'a>, n: Node<'a>| {
            let id = lat.nodes.len() as u32;
            lat.end_next.push(lat.end_head[n.end]);
            lat.end_head[n.end] = id;
            lat.nodes.push(n);
        };
        // BOS / EOS
        lat.nodes.push(Node {
            start: 0,
            end: 0,
            lid: 0,
            rid: bos_rid,
            wcost: 0,
            surface_bytes: b"",
            best: 0,
            best_prev: NONE,
            origin: None,
            hinted: false,
        });
        lat.end_next.push(NONE);
        lat.end_head[0] = BOS;
        lat.nodes.push(Node {
            start: len,
            end: len,
            lid: 0,
            rid: 0,
            wcost: 0,
            surface_bytes: b"",
            best: i32::MAX,
            best_prev: NONE,
            origin: None,
            hinted: false,
        });
        lat.end_next.push(NONE);

        let crosses = |s: usize, e: usize| boundaries.iter().any(|&b| s < b && b < e);
        let unk = self.dict.unknown_id();
        let is_shi_input = text == "し";
        let penalize_final_ka_suffix = self.should_penalize_final_ka_suffix(text);

        // Context rescoring needs all spellings. Determine eligibility
        // before generating any nodes, including short live compositions.
        let stats = self.active_context_stats(text, boundaries, left_context);
        let mut seen_counters: Vec<(usize, &'static str)> = Vec::new();
        let trailing_vowel_start = text
            .chars()
            .next_back()
            .filter(|c| matches!(c, 'あ' | 'い' | 'う' | 'え' | 'お'))
            .map_or(text.len(), |c| text.trim_end_matches(c).len());
        let emit_arabic_counters = self.number_pos.is_some();
        let mut pos = 0;
        while pos < len {
            let first = lat.nodes.len() as u32;
            let rest = &text[pos..];
            let c = rest.chars().next().unwrap();
            if !is_kana(c) {
                // Group a run of non-kana characters into one node.
                let run: usize = rest
                    .char_indices()
                    .find(|&(_, ch)| is_kana(ch))
                    .map(|(i, _)| i)
                    .unwrap_or(rest.len());
                let mut e = pos + run;
                if let Some(&b) = boundaries.iter().find(|&&b| pos < b && b < e) {
                    e = b;
                }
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
                push(
                    &mut lat,
                    Node {
                        start: pos,
                        end: e,
                        lid,
                        rid,
                        wcost,
                        surface_bytes: &text.as_bytes()[pos..e],
                        best: i32::MAX,
                        best_prev: NONE,
                        origin: None,
                        hinted: false,
                    },
                );
                lat.begin_head[pos] = Starts::run(first, first + 1);
                // Keep the literal run as a fallback, but also allow a
                // recognized spelling to connect to punctuation inside it
                // (the c and 、 of "anthropic," share a non-kana run).
                pos = extras
                    .iter()
                    .filter(|x| {
                        x.origin == Origin::Spelling
                            && pos < x.end
                            && x.end < e
                            && !crosses(x.start, x.end)
                            && text[x.end..].starts_with([
                                '、', '。', '，', '．', '！', '？', '「', '」', '・', '…', '～',
                                ',', '.', '!', '?', ':', ';', '(', ')', '（', '）',
                            ])
                    })
                    .map(|x| x.end)
                    .min()
                    .unwrap_or(e);
                continue;
            }
            seen_counters.clear();
            // A trailing run of identical vowels often represents emphasis.
            // Keep a one-kana homophone from consuming the start of the run.
            let cl = c.len_utf8();
            let repeated_vowel = pos >= trailing_vowel_start && rest.len() >= 3 * cl;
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
            // Check the reading once here instead of scanning the collocation
            // rules for each dictionary entry at an unrelated position.
            let before = if pos == 0 {
                active_context_line(left_context)
            } else {
                &text[..pos]
            };
            let cue = frames::cue(before, rest);
            let has_context_rule = has_context_rule_at(before, c, rest);
            // Only collapse spellings when every surface with the same POS
            // receives the same adjustment. Context rescoring needs all paths.
            let compact = single
                && stats.is_none()
                && cue.is_none()
                && !has_context_rule
                && !is_shi_input
                && !repeated_vowel
                && ka_suffix_penalty == 0
                && !(pos == 0 && penalize_bos_particle);
            let emit = |l: usize, e: crate::dict::LazyEntry<'a>| {
                if !boundaries.is_empty() && crosses(pos, pos + l) {
                    return;
                }
                // A dictionary compound beginning with the particle hides the
                // boundary in 元に|戻して and prevents editing either clause.
                if starts_with_nimodo
                    && l >= "にもど".len()
                    && e.surface_bytes().starts_with("に戻".as_bytes())
                {
                    return;
                }
                let mut wcost = i32::from(e.cost);
                let mut hinted = false;
                if let Some(hint) = cue {
                    let bonus = hint.bonus(l, e.surface_bytes());
                    if bonus > 0 {
                        wcost -= bonus;
                        hinted = true;
                    }
                }
                if has_context_rule {
                    let Some(surface) = e.surface() else {
                        return;
                    };
                    let bonus =
                        context_bonus(left_context, &text[..pos], &rest[..l], &rest[l..], surface);
                    if bonus > 0 {
                        wcost -= bonus;
                        hinted = true;
                    }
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
                        wcost +=
                            bos_particle_penalty(&rest[..3], text, surface, PosClass::Functional);
                    }
                    if penalize_bos_particle
                        && (self.dict.pos_meta_bits(e.lid) & META_NOUN_SUFFIX) != 0
                        && is_bos_symbol_counter(e.surface_bytes())
                    {
                        wcost += 2_600;
                    }
                    if penalize_bos_aux && self.dict.is_bos_auxiliary(e.lid) {
                        wcost += 2_000;
                    }
                }
                push(
                    &mut lat,
                    Node {
                        start: pos,
                        end: pos + l,
                        lid: e.lid,
                        rid: e.rid,
                        wcost,
                        surface_bytes: e.surface_bytes(),
                        best: i32::MAX,
                        best_prev: NONE,
                        origin: None,
                        hinted,
                    },
                );
                if emit_arabic_counters
                    && (6..=9).contains(&e.surface_len())
                    && matches!(e.surface_bytes().first(), Some(0xe4 | 0xe5))
                    && let Some(surface) = e.surface()
                    && let Some(arabic) = Self::counter_variant(surface)
                {
                    let end = pos + l;
                    if !seen_counters.contains(&(end, arabic)) {
                        seen_counters.push((end, arabic));
                        push(
                            &mut lat,
                            Node {
                                start: pos,
                                end,
                                lid: e.lid,
                                rid: e.rid,
                                wcost: i32::from(e.cost) + super::extras::NUMBER_ARABIC_EXTRA,
                                surface_bytes: arabic.as_bytes(),
                                best: i32::MAX,
                                best_prev: NONE,
                                origin: Some(Origin::Number),
                                hinted: false,
                            },
                        );
                    }
                }
            };
            self.dict
                .common_prefix_indexed(rest, compact.then_some(&self.kana_index), emit);
            // Always allow a single-character fallback to keep the lattice connected.
            push(
                &mut lat,
                Node {
                    start: pos,
                    end: pos + cl,
                    lid: unk,
                    rid: unk,
                    wcost: UNKNOWN_CHAR_COST,
                    surface_bytes: &text.as_bytes()[pos..pos + cl],
                    best: i32::MAX,
                    best_prev: NONE,
                    origin: None,
                    hinted: false,
                },
            );
            lat.begin_head[pos] = Starts::run(first, lat.nodes.len() as u32);
            pos += cl;
        }
        for x in extras {
            if x.end > x.start && !crosses(x.start, x.end) {
                let starts = &mut lat.begin_head[x.start];
                let link = lat.extra_links.len() as u32;
                lat.extra_links.push((lat.nodes.len() as u32, starts.extra));
                starts.extra = link;
                push(
                    &mut lat,
                    Node {
                        start: x.start,
                        end: x.end,
                        lid: x.lid,
                        rid: x.rid,
                        wcost: x.cost.saturating_add(if x.origin == Origin::Learned {
                            standalone_penalty(text, &x.surface).saturating_sub(context_bonus(
                                left_context,
                                &text[..x.start],
                                &text[x.start..x.end],
                                &text[x.end..],
                                &x.surface,
                            ))
                        } else {
                            0
                        }),
                        surface_bytes: x.surface.as_bytes(),
                        best: i32::MAX,
                        best_prev: NONE,
                        origin: Some(x.origin),
                        hinted: false,
                    },
                );
            }
        }
        lat.begin_head[len] = Starts::run(EOS, EOS + 1);
        if let Some(stats) = stats {
            self.weigh_context(&mut lat, stats, left_context, text);
        }
        lat
    }

    /// Trace incoming alternatives back to their first shared reading
    /// boundary. Compare the changed span plus three characters on either
    /// side (the dependency radius of a four-gram). Delay all updates until
    /// every comparison has used the same unmodified dictionary path.
    fn weigh_context(
        &self,
        lat: &mut Lattice<'_>,
        stats: &super::context_stats::ContextStats,
        left: &str,
        text: &str,
    ) {
        use super::context_stats::append;
        self.viterbi(lat);
        let Some(path) = self.best_path(lat) else {
            return;
        };
        const WINDOW: i32 = 4000;
        let has_personal = path.iter().any(|&id| {
            matches!(
                lat.nodes[id as usize].origin,
                Some(Origin::Learned | Origin::User | Origin::External)
            )
        });
        let personal_spans: Vec<(usize, usize, &[u8])> = if has_personal {
            path.iter()
                .filter_map(|&id| {
                    let n = &lat.nodes[id as usize];
                    matches!(
                        n.origin,
                        Some(Origin::Learned | Origin::User | Origin::External)
                    )
                    .then_some((n.start, n.end, n.surface_bytes))
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut ws = with_viterbi_scratch(|scratch| std::mem::take(&mut scratch.weigh));
        ws.line.clear();
        ws.line_kanji.clear();
        ws.offsets.clear();
        ws.temp.clear();
        ws.temp_kanji.clear();
        ws.changes.clear();
        ws.branch.clear();
        ws.saved.clear();
        ws.orig_wcosts.clear();
        ws.orig_best.clear();
        let context = active_context_line(left);
        let min_sum = if context.trim().is_empty() { 1.8 } else { 0.9 };
        // Short standalone readings need only local comparisons. Save a
        // copy of the original costs only for joint search.
        let need_cube = !has_personal
            && (text.chars().nth(15).is_some()
                || (text.chars().nth(7).is_some() && !context.trim().is_empty()));
        let orig_eos_best = if need_cube {
            ws.orig_wcosts.extend(lat.nodes.iter().map(|n| n.wcost));
            ws.orig_best.extend(lat.nodes.iter().map(|n| n.best));
            Some(lat.nodes[EOS as usize].best)
        } else {
            None
        };
        let from = context.char_indices().rev().nth(15).map_or(0, |(i, _)| i);
        append(&mut ws.line, &context[from..]);
        let ctx_end = ws.line.len();
        for &id in &path {
            ws.offsets.push(ws.line.len());
            append(&mut ws.line, lat.nodes[id as usize].surface());
        }
        ws.offsets.push(ws.line.len());
        ws.line_kanji
            .extend(ws.line.iter().map(|&c| stats.kanji_id(c)));

        for (i, &id) in path.iter().enumerate() {
            let base = &lat.nodes[id as usize];
            if base.origin.is_some() || base.hinted {
                continue;
            }
            let next = &lat.nodes[path.get(i + 1).copied().unwrap_or(EOS) as usize];

            let b = ws.offsets[i + 1];
            let end = (b + 3).min(ws.line.len());
            let mut old: [Option<(f32, f32)>; 5] = [None; 5];

            for alt in lat.ends_at(base.end) {
                let node = &lat.nodes[alt as usize];
                if node.origin.is_some() || alt == id {
                    continue;
                }
                let delta = node
                    .best
                    .saturating_add(self.dict.connection(node.rid, next.lid))
                    .saturating_sub(next.best.saturating_sub(next.wcost));
                if delta > WINDOW {
                    continue;
                }
                let mut start_word = i;
                let mut pred = alt;
                ws.branch.clear();
                loop {
                    let other = &lat.nodes[pred as usize];
                    ws.branch.push(pred);
                    if ws.branch.len() > 5 || other.origin.is_some() {
                        break;
                    }
                    let left = other.start;
                    while start_word > 0 && lat.nodes[path[start_word] as usize].start > left {
                        start_word -= 1;
                    }
                    if i - start_word >= old.len() {
                        break;
                    }
                    if lat.nodes[path[start_word] as usize].start == left {
                        if path[start_word..=i].iter().any(|&k| {
                            lat.nodes[k as usize].origin.is_some() || lat.nodes[k as usize].hinted
                        }) {
                            break;
                        }
                        let a = ws.offsets[start_word];
                        ws.temp.clear();
                        ws.temp.extend_from_slice(&ws.line[a.saturating_sub(3)..a]);
                        let start = ws.temp.len();
                        for &k in ws.branch.iter().rev() {
                            append(&mut ws.temp, lat.nodes[k as usize].surface());
                        }
                        let last = ws.temp.len();
                        if ws.temp[start..] == ws.line[a..b] {
                            break;
                        }
                        if !diff_has_kanji(&ws.line[a..b], &ws.temp[start..last]) {
                            break;
                        }
                        ws.temp.extend_from_slice(&ws.line[b..end]);
                        let new_ng = stats.score(&ws.temp, start);
                        ws.temp_kanji.clear();
                        ws.temp_kanji
                            .extend(ws.temp[start..last].iter().map(|&c| stats.kanji_id(c)));
                        let line_kanji = &ws.line_kanji;
                        let (orig_ng, orig_pair) = *old[i - start_word].get_or_insert_with(|| {
                            (
                                stats.score(&ws.line[..end], a),
                                stats.span_connection_ids(
                                    line_kanji,
                                    ctx_end,
                                    a,
                                    b,
                                    &line_kanji[a..b],
                                    false,
                                ),
                            )
                        });
                        let new_pair = stats.span_connection_ids(
                            line_kanji,
                            ctx_end,
                            a,
                            b,
                            &ws.temp_kanji,
                            false,
                        );
                        let d_ng = new_ng - orig_ng;
                        let sum = d_ng + (new_pair - orig_pair);
                        if sum >= min_sum && d_ng >= -1.5 {
                            ws.changes
                                .push((alt, (240.0 * (sum - 0.5)).min(WINDOW as f32) as i32));
                        }
                        break;
                    }
                    pred = other.best_prev;
                    if pred == BOS || pred == NONE {
                        break;
                    }
                }
            }
        }
        if has_personal && !ws.changes.is_empty() {
            ws.saved.reserve(ws.changes.len());
            for &(id, _) in &ws.changes {
                ws.saved.push((id, lat.nodes[id as usize].wcost));
            }
        }
        for &(id, gain) in &ws.changes {
            let node = &mut lat.nodes[id as usize];
            node.wcost = node.wcost.saturating_sub(gain);
            lat.dirty_from = lat.dirty_from.min(node.start);
        }
        self.viterbi(lat);
        if !personal_spans.is_empty() && !ws.saved.is_empty() {
            let kept = self.best_path(lat).is_some_and(|new_path| {
                personal_spans.iter().all(|&(ps, pe, psurf)| {
                    new_path.iter().any(|&nid| {
                        let n = &lat.nodes[nid as usize];
                        n.start == ps && n.end == pe && n.surface_bytes == psurf
                    })
                })
            });
            if !kept {
                for &(id, old_wcost) in &ws.saved {
                    let node = &mut lat.nodes[id as usize];
                    node.wcost = old_wcost;
                    lat.dirty_from = lat.dirty_from.min(node.start);
                }
                self.viterbi(lat);
            }
        }
        if let Some(orig_eos_best) = orig_eos_best
            && let Some(weigh_path) = self.best_path(lat)
        {
            self.cube_refine_context(
                lat,
                &ws.orig_wcosts,
                &ws.orig_best,
                orig_eos_best,
                stats,
                &ws.line[..ctx_end],
                &weigh_path,
            );
        }
        with_viterbi_scratch(|scratch| scratch.weigh = ws);
    }

    fn viterbi(&self, lat: &mut Lattice<'_>) {
        if lat.dirty_from >= lat.begin_head.len() {
            return;
        }
        with_viterbi_scratch(|scratch| {
            self.viterbi_with_scratch(lat, scratch);
            lat.dirty_from = lat.begin_head.len();
        });
    }

    fn viterbi_with_scratch(&self, lat: &mut Lattice<'_>, scratch: &mut ViterbiScratch) {
        let len = lat.end_head.len() - 1;
        // Alternative spellings with the same left POS share their incoming
        // transition cost at this position. Tags span lattices so typo scoring
        // and repeated calls reuse the POS tables without clearing them.
        let first_tag = scratch.prepare(self.dict.pos_count(), lat.end_head.len());
        let ViterbiScratch {
            incoming,
            outgoing,
            predecessors,
            successors,
            ..
        } = scratch;
        for pos in lat.dirty_from..=len {
            if lat.begin_head[pos].is_empty() || lat.end_head[pos] == NONE {
                continue;
            }
            let tag = first_tag + pos as u32;
            predecessors.clear();
            let mut id = lat.end_head[pos];
            while id != NONE {
                let prev = &lat.nodes[id as usize];
                if prev.best != i32::MAX {
                    let entry = &mut outgoing[prev.rid as usize];
                    if let Some(pred) = predecessors
                        .get_mut(*entry as usize)
                        .filter(|pred| pred.0 == prev.rid)
                    {
                        // `end_head` walks descending node ids; strict `<` keeps
                        // the largest `id` on ties to match `ends_at().find(...)`.
                        if prev.best < pred.1 {
                            pred.1 = prev.best;
                            pred.2 = id;
                        }
                    } else {
                        *entry = predecessors.len() as u16;
                        predecessors.push((prev.rid, prev.best, id));
                    }
                }
                id = lat.end_next[id as usize];
            }
            if predecessors.is_empty() {
                continue;
            }
            if let &[(rid, cost, prev_id)] = predecessors.as_slice()
                && let Some(row) = self.dict.connection_row_le(rid)
            {
                // With one incoming POS, each node can read the row directly.
                for id in lat.begin_head[pos].ids(&lat.extra_links) {
                    let node = &mut lat.nodes[id as usize];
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
            // Collect unique successor left-POS ids so we can stream each
            // predecessor's contiguous connection-matrix row once.
            successors.clear();
            for id in lat.begin_head[pos].ids(&lat.extra_links) {
                let lid = lat.nodes[id as usize].lid;
                let entry = &mut incoming[lid as usize];
                if entry.0 != tag {
                    *entry = (tag, i32::MAX, NONE);
                    successors.push(lid);
                }
            }
            for &(rid, cost, prev_id) in predecessors.iter() {
                if let Some(row) = self.dict.connection_row_le(rid) {
                    for &lid in successors.iter() {
                        let c = cost.saturating_add(i32::from(row[lid as usize]));
                        let entry = &mut incoming[lid as usize];
                        if c < entry.1 || (c == entry.1 && prev_id > entry.2) {
                            entry.1 = c;
                            entry.2 = prev_id;
                        }
                    }
                } else {
                    for &lid in successors.iter() {
                        let c = cost.saturating_add(self.dict.connection(rid, lid));
                        let entry = &mut incoming[lid as usize];
                        if c < entry.1 || (c == entry.1 && prev_id > entry.2) {
                            entry.1 = c;
                            entry.2 = prev_id;
                        }
                    }
                }
            }
            for id in lat.begin_head[pos].ids(&lat.extra_links) {
                let node = &mut lat.nodes[id as usize];
                let (_, best, prev_id) = incoming[node.lid as usize];
                node.best = if best == i32::MAX {
                    i32::MAX
                } else {
                    best.saturating_add(node.wcost)
                };
                node.best_prev = prev_id;
            }
        }
    }

    fn build_and_score_cost_lattice(
        &self,
        text: &str,
        extras: &[Extra],
        lat: &mut CostLattice,
        scratch: &mut ViterbiScratch,
        mut prefix: CostReuse<'_>,
    ) -> i32 {
        let len = text.len();
        // Nodes ending within the reused prefix are already scored there.
        let shared = match prefix {
            CostReuse::From(_, shared) => shared,
            _ => 0,
        };
        lat.reset(len);
        // BOS (0) and EOS (1)
        lat.nodes.push(CostNode {
            lid: 0,
            rid: 0,
            wcost: 0,
            best: 0,
        });
        lat.end_next.push(NONE);
        lat.end_head[0] = BOS;
        lat.begin_next.push(NONE);
        lat.nodes.push(CostNode {
            lid: 0,
            rid: 0,
            wcost: 0,
            best: i32::MAX,
        });
        lat.end_next.push(NONE);
        lat.begin_next.push(NONE);

        let unk = self.dict.unknown_id();
        let mut pos = 0;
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
                let (lid, rid, cost) =
                    self.punctuation_cost(&text[pos..e])
                        .unwrap_or((unk, unk, UNKNOWN_RUN_COST));
                lat.push(pos, e, lid, rid, cost);
                pos = e;
                continue;
            }
            // Within the shared prefix only words reaching past it are new,
            // and there are none where the saved search stopped short of it.
            let searched = match &prefix {
                CostReuse::From(base, _) if pos < shared => {
                    (base.stops[pos] as usize >= shared).then_some(shared - pos)
                }
                _ => Some(0),
            };
            if let Some(skip) = searched {
                let read = self
                    .dict
                    .common_prefix_costs_after(rest, skip, |l, lid, rid, cost| {
                        lat.push(pos, pos + l, lid, rid, i32::from(cost));
                    });
                if let CostReuse::Record(record) = &mut prefix {
                    record.stops[pos] = (pos + read) as u32;
                }
            }
            let cl = c.len_utf8();
            if pos + cl > shared {
                lat.push(pos, pos + cl, unk, unk, UNKNOWN_CHAR_COST);
            }
            pos += cl;
        }
        for x in extras.iter().filter(|x| x.end > x.start && x.end > shared) {
            lat.push(x.start, x.end, x.lid, x.rid, extra_cost(text, x));
        }
        lat.begin_next[EOS as usize] = lat.begin_head[len];
        lat.begin_head[len] = EOS;

        let first_tag = scratch.prepare(self.dict.pos_count(), len + 1);
        let ViterbiScratch {
            incoming,
            outgoing,
            cost_predecessors,
            successors,
            ..
        } = scratch;
        let recording = matches!(prefix, CostReuse::Record(_));
        for pos in 0..=len {
            if lat.begin_head[pos] == NONE && !recording {
                continue;
            }
            let tag = first_tag + pos as u32;
            let preds: &[(u16, i32)] = match &mut prefix {
                CostReuse::From(base, shared) if pos <= *shared => base.preds_at(pos),
                prefix => {
                    cost_predecessors.clear();
                    let mut id = lat.end_head[pos];
                    while id != NONE {
                        let prev = &lat.nodes[id as usize];
                        if prev.best != i32::MAX {
                            let entry = &mut outgoing[prev.rid as usize];
                            if let Some(pred) = cost_predecessors
                                .get_mut(*entry as usize)
                                .filter(|pred| pred.0 == prev.rid)
                            {
                                let best = &mut pred.1;
                                *best = (*best).min(prev.best);
                            } else {
                                *entry = cost_predecessors.len() as u16;
                                cost_predecessors.push((prev.rid, prev.best));
                            }
                        }
                        id = lat.end_next[id as usize];
                    }
                    if let CostReuse::Record(record) = prefix {
                        record.preds.extend_from_slice(cost_predecessors.as_slice());
                        record.offsets.push(record.preds.len() as u32);
                    }
                    cost_predecessors.as_slice()
                }
            };
            if preds.is_empty() || lat.begin_head[pos] == NONE {
                continue;
            }
            if let &[(rid, cost)] = preds {
                if let Some(row) = self.dict.connection_row_le(rid) {
                    let mut id = lat.begin_head[pos];
                    while id != NONE {
                        let node = &mut lat.nodes[id as usize];
                        node.best = cost
                            .saturating_add(i32::from(row[node.lid as usize]))
                            .saturating_add(node.wcost);
                        id = lat.begin_next[id as usize];
                    }
                } else {
                    let mut id = lat.begin_head[pos];
                    while id != NONE {
                        let node = &mut lat.nodes[id as usize];
                        node.best = cost
                            .saturating_add(self.dict.connection(rid, node.lid))
                            .saturating_add(node.wcost);
                        id = lat.begin_next[id as usize];
                    }
                }
                continue;
            }
            successors.clear();
            let mut id = lat.begin_head[pos];
            while id != NONE {
                let lid = lat.nodes[id as usize].lid;
                let entry = &mut incoming[lid as usize];
                if entry.0 != tag {
                    *entry = (tag, i32::MAX, NONE);
                    successors.push(lid);
                }
                id = lat.begin_next[id as usize];
            }
            for &(rid, cost) in preds {
                if let Some(row) = self.dict.connection_row_le(rid) {
                    for &lid in successors.iter() {
                        let c = cost.saturating_add(i32::from(row[lid as usize]));
                        let best = &mut incoming[lid as usize].1;
                        if c < *best {
                            *best = c;
                        }
                    }
                } else {
                    for &lid in successors.iter() {
                        let c = cost.saturating_add(self.dict.connection(rid, lid));
                        let best = &mut incoming[lid as usize].1;
                        if c < *best {
                            *best = c;
                        }
                    }
                }
            }
            let mut id = lat.begin_head[pos];
            while id != NONE {
                let node = &mut lat.nodes[id as usize];
                let best = incoming[node.lid as usize].1;
                node.best = if best == i32::MAX {
                    i32::MAX
                } else {
                    best.saturating_add(node.wcost)
                };
                id = lat.begin_next[id as usize];
            }
        }
        lat.nodes[EOS as usize].best
    }

    /// Traces the best path in O(path_len) directly from the backpointers saved
    /// during [`Converter::viterbi_with_scratch`].
    fn best_path(&self, lat: &Lattice<'_>) -> Option<Vec<u32>> {
        if lat.nodes[EOS as usize].best == i32::MAX {
            return None;
        }
        let mut path = Vec::with_capacity(16);
        let mut current = EOS;
        while current != BOS {
            let next = lat.nodes[current as usize].best_prev;
            if next == NONE {
                return None;
            }
            if next != BOS {
                path.push(next);
            }
            current = next;
        }
        path.reverse();
        Some(path)
    }

    /// Visits up to `n` N-best paths (BOS..EOS exclusive) via backward A* over
    /// the Viterbi forward costs, reusing thread-local arena, heap, and path
    /// buffers to avoid per-path heap allocations. Returning `false` stops early.
    fn for_each_nbest_path(
        &self,
        lat: &Lattice<'_>,
        n: usize,
        mut visit: impl FnMut(i32, &[u32]) -> bool,
    ) {
        if n == 0 || lat.nodes[EOS as usize].best == i32::MAX {
            return;
        }
        with_viterbi_scratch(|scratch| {
            let mut arena = std::mem::take(&mut scratch.astar_arena);
            let mut heap = std::mem::take(&mut scratch.astar_heap);
            // Most high-cost alternatives never get popped. Append them
            // without sifting and heapify only if the near frontier drains.
            // Arena indices preserve the original insertion order on ties.
            let mut deferred = std::mem::take(&mut scratch.deferred);
            deferred.clear();
            let mut cutoff = lat.nodes[EOS as usize].best.saturating_add(1200);
            let mut path_buf = std::mem::take(&mut scratch.path_buf);
            arena.clear();
            heap.clear();
            let cap = n.saturating_mul(4).clamp(64, 4096);
            arena.reserve(cap);
            heap.reserve(cap.min(256));
            arena.push((EOS, NONE));
            // Signed high bits order by cost. Low bits preserve insertion
            // order on ties, with one integer comparison per heap step.
            let priority = |cost: i32, id: u32| Reverse((i64::from(cost) << 32) | i64::from(id));
            heap.push(priority(lat.nodes[EOS as usize].best, 0));
            let mut pops = 0usize;
            let mut yielded = 0usize;
            while pops < 20_000 {
                if heap.is_empty() && !deferred.is_empty() {
                    let empty = heap.into_vec();
                    heap = BinaryHeap::from(deferred);
                    deferred = empty;
                    cutoff = i32::MAX;
                }
                let Some(Reverse(key)) = heap.pop() else {
                    break;
                };
                let f = (key >> 32) as i32;
                let ai = key as u32;
                pops += 1;
                let (node, parent) = arena[ai as usize];
                if node == BOS {
                    path_buf.clear();
                    let mut cur = parent;
                    while cur != NONE {
                        let (nd, next_parent) = arena[cur as usize];
                        if nd != EOS {
                            path_buf.push(nd);
                        }
                        cur = next_parent;
                    }
                    yielded += 1;
                    if !visit(f, &path_buf) || yielded >= n {
                        break;
                    }
                    continue;
                }
                let nd = &lat.nodes[node as usize];
                let g2 = f.saturating_sub(nd.best).saturating_add(nd.wcost);
                for p in lat.ends_at(nd.start) {
                    let prev = &lat.nodes[p as usize];
                    if prev.best == i32::MAX {
                        continue;
                    }
                    let g3 = g2.saturating_add(self.dict.connection(prev.rid, nd.lid));
                    arena.push((p, ai));
                    let score = prev.best.saturating_add(g3);
                    let item = priority(score, (arena.len() - 1) as u32);
                    if score > cutoff {
                        deferred.push(item);
                    } else {
                        heap.push(item);
                    }
                }
            }
            scratch.deferred = deferred;
            scratch.astar_arena = arena;
            scratch.astar_heap = heap;
            scratch.path_buf = path_buf;
        });
    }

    #[cfg(test)]
    fn nbest_paths<'a>(
        &'a self,
        lat: &'a Lattice<'_>,
        n: usize,
    ) -> impl Iterator<Item = (i32, Vec<u32>)> + 'a {
        let mut out = Vec::new();
        self.for_each_nbest_path(lat, n, |cost, path| {
            out.push((cost, path.to_vec()));
            true
        });
        out.into_iter()
    }

    fn to_words(&self, lat: &Lattice<'_>, text: &str, path: &[u32]) -> Vec<Word> {
        let mut words = Vec::with_capacity(path.len());
        for &i in path {
            let n = &lat.nodes[i as usize];
            let word = n.to_word(text);
            if let Some(parts) = self.split_motion_compound(&word) {
                words.extend(parts);
            } else {
                words.push(word);
            }
        }
        words
    }
}

/// Whether `s` starts with a kanji or katakana, as a content word written
/// out does; particles and word endings are hiragana.
fn kanji_or_katakana(s: &str) -> bool {
    s.chars()
        .next()
        .is_some_and(|c| matches!(c, '一'..='鿿' | '々' | 'ァ'..='ヺ'))
}

/// Writes a ー typed after English letters or digits as a hyphen, which
/// joins them to what follows (text-input-v3, gtk-4) rather than lengthening
/// a vowel.
fn ascii_hyphens(words: &mut [Word]) {
    for i in 1..words.len() {
        if words[i].surface == "ー"
            && words[i].reading == "ー"
            && words[i - 1]
                .surface
                .ends_with(|c: char| c.is_ascii_alphanumeric())
        {
            words[i].surface = "-".to_owned();
        }
    }
}

pub(super) fn repeated_kanji_in_words(words: &[std::rc::Rc<Word>]) -> Option<(&str, usize)> {
    let mut readings = Vec::new();
    for word in words.iter().filter(|word| super::kanji_homophone(word)) {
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
