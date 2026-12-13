//! Lattice construction, Viterbi and N-best search, and bunsetsu segmentation.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use crate::dict::{
    META_CLASS_MASK, META_DOUSHI, META_DOUSHI_JIRITSU, META_DOUSHI_RENYOU, META_FUKUSHI_KANOU,
    META_JOSHI, META_KEIYODOSHI_GOKAN, META_KEIYOUSHI, META_NOUN_HIJIRITSU, META_NOUN_SUFFIX,
    META_SAHEN_SETSUZOKU, PosClass,
};

use super::extras::{Extra, Origin};
use super::{Conversion, Converter, Segment, Word};

const NONE: u32 = u32::MAX;

thread_local! {
    static VITERBI_SCRATCH: RefCell<ViterbiScratch> = RefCell::new(ViterbiScratch::new(0));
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
}

impl<'a> Node<'a> {
    #[inline]
    fn surface(&self) -> &'a str {
        std::str::from_utf8(self.surface_bytes).unwrap_or("")
    }
}

const MAX_CACHED_NODES: usize = 1024;

struct Lattice<'a> {
    /// First byte offset whose outgoing nodes need their best costs recomputed.
    dirty_from: usize,
    nodes: Vec<Node<'a>>,
    /// Intrusive singly-linked lists of node indices ending/starting at each byte position
    /// (stored in reverse insertion order).
    end_head: Vec<u32>,
    end_next: Vec<u32>,
    begin_head: Vec<u32>,
    begin_next: Vec<u32>,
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
        let begin_next = std::mem::take(&mut self.begin_next);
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
                if begin_next.capacity() <= 4096
                    && begin_next.capacity() > scratch.lat_begin_next.capacity()
                {
                    scratch.lat_begin_next = begin_next;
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
        let mut shared = 0;
        for (a, b) in self.text.chars().zip(text.chars()) {
            if a != b {
                break;
            }
            shared += a.len_utf8();
        }
        // A run of other characters is one node up to the next kana, so it
        // may reach past the shared part. Restrict reuse to the leading
        // all-kana prefix so neither string can have a non-kana run crossing
        // `shared`.
        if shared == 0 || shared > self.kana_prefix_len {
            return 0;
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

struct ViterbiScratch {
    incoming: Vec<(u32, i32, u32)>,
    outgoing: Vec<(u32, u32)>,
    predecessors: Vec<(u16, i32, u32)>,
    cost_predecessors: Vec<(u16, i32)>,
    successors: Vec<u16>,
    cost_lattice: CostLattice,
    lat_nodes: Vec<Node<'static>>,
    lat_end_head: Vec<u32>,
    lat_end_next: Vec<u32>,
    lat_begin_head: Vec<u32>,
    lat_begin_next: Vec<u32>,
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
            outgoing: vec![(u32::MAX, 0); pos_count],
            predecessors: Vec::new(),
            cost_predecessors: Vec::new(),
            successors: Vec::new(),
            cost_lattice: CostLattice::default(),
            lat_nodes: Vec::new(),
            lat_end_head: Vec::new(),
            lat_end_next: Vec::new(),
            lat_begin_head: Vec::new(),
            lat_begin_next: Vec::new(),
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
    }

    fn prepare(&mut self, pos_count: usize, span: usize) -> u32 {
        if self.incoming.len() < pos_count {
            self.incoming.resize(pos_count, (u32::MAX, i32::MAX, NONE));
            self.outgoing.resize(pos_count, (u32::MAX, 0));
        }
        let span_u32 = u32::try_from(span).unwrap_or(u32::MAX);
        if self
            .next_tag
            .checked_add(span_u32)
            .is_none_or(|end| end == u32::MAX)
        {
            self.incoming.fill((u32::MAX, i32::MAX, NONE));
            self.outgoing.fill((u32::MAX, 0));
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

/// Text on the current line before the composition. Newlines start a new
/// paragraph/line, so text before the last line break does not continue into
/// the current reading.
pub(super) fn active_context_line(left_context: &str) -> &str {
    left_context.rsplit(['\n', '\r']).next().unwrap_or("")
}

/// Prefer common homophones where the surrounding reading or committed left
/// context already supplies unambiguous collocation context.
fn context_bonus(
    left_context: &str,
    before: &str,
    reading: &str,
    after: &str,
    surface: &str,
) -> i32 {
    let ctx = if before.is_empty() {
        active_context_line(left_context)
    } else {
        ""
    };
    let prev_ends = |kana: &str, committed: &str| {
        before.ends_with(kana)
            || (before.is_empty()
                && !ctx.is_empty()
                && (ctx.ends_with(kana) || (!committed.is_empty() && ctx.ends_with(committed))))
    };
    let prev_contains = |kana: &str, committed: &str| {
        before.contains(kana)
            || (before.is_empty()
                && !ctx.is_empty()
                && (ctx.contains(kana) || (!committed.is_empty() && ctx.contains(committed))))
    };
    let is_digit = |ch: char| ch.is_ascii_digit() || ('０'..='９').contains(&ch);
    // Dispatch on the first character so unrelated homophones skip the
    // remaining surface and context checks.
    let Some(first) = surface.chars().next() else {
        return 0;
    };
    match first {
        '位' if surface == "位置"
            && reading == "いち"
            && (prev_ends("たいしょうの", "対称の")
                || prev_ends("げんざいの", "現在の")
                || prev_ends("ちゅうしんの", "中心の")
                || after.starts_with("をかくにん")
                || after.starts_with("をちょうせい")) =>
        {
            2200
        }
        '信' if surface == "信任" && reading == "しんにん" && after.starts_with("をえ") => {
            2200
        }
        '見' if surface == "見当" && reading == "けんとう" && after.starts_with("をつけ") => {
            2200
        }
        '性' if surface == "性格"
            && reading == "せいかく"
            && (prev_ends("わがままな", "")
                || prev_ends("おだやかな", "穏やかな")
                || prev_ends("まじめな", "真面目な")
                || prev_ends("やさしい", "優しい")) =>
        {
            1800
        }
        '元' if surface == "元" && reading == "もと" && after.starts_with("にもど") => 1800,
        '円' if surface == "円"
            && reading == "えん"
            && (before.ends_with(is_digit) || (before.is_empty() && ctx.ends_with(is_digit))) =>
        {
            1200
        }
        '降' if reading.starts_with('ふ')
            && (prev_ends("あめが", "雨が") || prev_ends("ゆきが", "雪が")) =>
        {
            1200
        }
        '止' | 'や'
            if (surface.starts_with('止')
                || surface.starts_with("やん")
                || surface.starts_with("やむ"))
                && reading.starts_with('や')
                && (prev_ends("あめが", "雨が")
                    || prev_ends("ゆきが", "雪が")
                    || prev_ends("かぜが", "風が")) =>
        {
            1200
        }
        '撮' if reading.starts_with('と')
            && (prev_ends("しゃしんを", "写真を")
                || prev_ends("どうがを", "動画を")
                || prev_ends("えいがを", "映画を")) =>
        {
            1200
        }
        '髪' if surface == "髪"
            && reading == "かみ"
            && (after.starts_with("をき")
                || after.starts_with("がのび")
                || after.starts_with("をあら")
                || after.starts_with("をそめ")
                || after.starts_with("をかわか")) =>
        {
            1200
        }
        '風' if surface == "風邪"
            && reading == "かぜ"
            && (after.starts_with("をひ")
                || after.starts_with("がなお")
                || after.starts_with("ぐすり")) =>
        {
            1200
        }
        '箸' if surface == "箸"
            && reading == "はし"
            && (after.starts_with("でたべ")
                || after.starts_with("をつか")
                || after.starts_with("をもつ")
                || after.starts_with("をおく")) =>
        {
            1200
        }
        '渡' if reading.starts_with("わた") && prev_ends("はしを", "橋を") => 1200,
        '着' if (reading.starts_with("つく") || reading.starts_with("つい"))
            && (prev_ends("えきに", "駅に")
                || prev_ends("なんじに", "何時に")
                || prev_ends("くうこうに", "空港に")
                || prev_ends("いえに", "家に")
                || prev_ends("ほてるに", "ホテルに")) =>
        {
            1200
        }
        '入' | '淹'
            if reading.starts_with("いれ")
                && (prev_ends("こーひーを", "コーヒーを")
                    || prev_ends("おちゃを", "お茶を")
                    || prev_ends("こうちゃを", "紅茶を")) =>
        {
            1200
        }
        '機' if surface == "機械"
            && reading == "きかい"
            && (after.starts_with("がこしょう")
                || after.starts_with("をしゅうり")
                || after.starts_with("をそうさ")) =>
        {
            1200
        }
        '満' if surface == "満車"
            && reading == "まんしゃ"
            && prev_ends("ちゅうしゃじょうが", "駐車場が") =>
        {
            1500
        }
        '口' if surface == "口座"
            && reading == "こうざ"
            && (after.starts_with("をかいせつ")
                || after.starts_with("にふりこ")
                || after.starts_with("からひきお")) =>
        {
            1200
        }
        '開' if surface == "開設"
            && reading == "かいせつ"
            && (prev_ends("こうざを", "口座を")
                || prev_ends("ぎんこうこうざの", "銀行口座の")
                || prev_ends("ふつうこうざの", "普通口座の")) =>
        {
            1200
        }
        '漢' if surface == "漢字"
            && reading == "かんじ"
            && (after.starts_with("のよみ")
                || after.starts_with("をけんさく")
                || after.starts_with("をかく")
                || after.starts_with("をおぼ")
                || prev_contains("ひらがな", "平仮名")
                || prev_contains("かたかな", "カタカナ")
                || prev_contains("ろーまじ", "ローマ字")
                || prev_contains("かなに", "仮名に")
                || prev_contains("かなを", "仮名を")
                || prev_contains("かなと", "仮名と")
                || (prev_ends("にほんごの", "日本語の")
                    && !after.starts_with("がする")
                    && !after.starts_with("がし"))) =>
        {
            1500
        }
        '感' if surface == "感じ"
            && reading == "かんじ"
            && !(prev_contains("ひらがな", "平仮名")
                || prev_contains("かたかな", "カタカナ")
                || prev_contains("ろーまじ", "ローマ字")
                || prev_contains("かなに", "仮名に")
                || prev_contains("かなを", "仮名を")
                || prev_contains("かなと", "仮名と")
                || prev_contains("もじ", "文字"))
            && (prev_ends("いい", "良い")
                || prev_ends("よい", "良い")
                || prev_ends("こんな", "")
                || prev_ends("そんな", "")
                || prev_ends("あんな", "")
                || prev_ends("どんな", "")
                || prev_ends("おなじ", "同じ")
                || prev_ends("へんな", "変な")
                || prev_ends("いやな", "嫌な")
                || prev_ends("すてきな", "素敵な")
                || prev_ends("いう", "言う")
                || prev_ends("みたいな", "")
                || prev_ends("って", "")
                || after.starts_with("がする")
                || after.starts_with("がし")
                || after.starts_with("がいい")
                || after.starts_with("がよい")
                || after.starts_with("がわる")
                || after.starts_with("になる")
                || after.starts_with("になっ")
                || after.starts_with("になり")
                || after.starts_with("にする")
                || after.starts_with("にし")
                || after.starts_with("かも")
                || after.starts_with("かな")
                || after.starts_with("だよね")
                || after.starts_with("なんだ")
                || after.starts_with("だけど")
                || after.starts_with("ですね")
                || after.starts_with("でした")) =>
        {
            1200
        }
        'ジ' if surface == "ジム"
            && reading == "じむ"
            && (after.starts_with("にかよ") || after.starts_with("にいく")) =>
        {
            1200
        }
        '仕' if surface == "仕様"
            && reading == "しよう"
            && (after.starts_with("をきめ")
                || after.starts_with("をかえ")
                || after.starts_with("をへんこう")
                || after.starts_with("しょ")) =>
        {
            1200
        }
        '地' if surface == "地震"
            && reading == "じしん"
            && (after.starts_with("があっ")
                || after.starts_with("がおき")
                || after.starts_with("がくる")
                || after.starts_with("そくほう")) =>
        {
            1200
        }
        '異' if surface == "異常"
            && reading == "いじょう"
            && (after.starts_with("がみつ")
                || after.starts_with("がはっせい")
                || after.starts_with("がない")
                || after.starts_with("がある")) =>
        {
            1500
        }
        '法' if reading == "ほうてい"
            && surface == "法廷"
            && (after.starts_with("のはんけつ") || after.starts_with("でしんり")) =>
        {
            1500
        }
        '字' if reading == "じ"
            && surface == "字"
            && (after.starts_with("をかく")
                || after.starts_with("をかい")
                || after.starts_with("をかき"))
            && (prev_ends("よみにくい", "読みにくい") || prev_ends("よみやすい", "読みやすい")) =>
        {
            1500
        }
        '自' if reading == "じしん"
            && surface == "自信"
            && (after.starts_with("がある")
                || after.starts_with("がない")
                || after.starts_with("がなかっ")
                || after.starts_with("をも")
                || after.starts_with("にな")
                || after.starts_with("をつけ")
                || after.starts_with("をなく")
                || after.starts_with("をうしな")) =>
        {
            1400
        }
        '精' if reading == "せいど"
            && surface == "精度"
            && (after.starts_with("をたか")
                || after.starts_with("をあげ")
                || after.starts_with("があが")
                || after.starts_with("がたか")
                || after.starts_with("がひく")
                || after.starts_with("がおち")
                || after.starts_with("をかいぜん")
                || after.starts_with("をこうじょう")
                || after.starts_with("がよ")
                || after.starts_with("がわる")) =>
        {
            1400
        }
        '負' if reading.starts_with('お')
            && (prev_ends("せきにんを", "責任を")
                || prev_ends("きずを", "傷を")
                || prev_ends("ふたんを", "負担を")
                || prev_ends("ぎむを", "義務を")
                || prev_ends("しゃっきんを", "借金を")
                || prev_ends("けがを", "怪我を")) =>
        {
            1400
        }
        '応' if reading.starts_with("こたえ")
            && (prev_ends("きたいに", "期待に")
                || prev_ends("ようぼうに", "要望に")
                || prev_ends("ようきゅうに", "要求に")
                || prev_ends("こえに", "声に")
                || prev_ends("しんらいに", "信頼に")
                || prev_ends("ねがいに", "願いに")) =>
        {
            1400
        }
        '効' if reading.starts_with('き')
            && (prev_ends("くすりが", "薬が")
                || prev_ends("くすりも", "薬も")
                || prev_ends("くすりは", "薬は")
                || prev_ends("くーらーが", "クーラーが")
                || prev_ends("えあこんが", "エアコンが")
                || prev_ends("れいぼうが", "冷房が")
                || prev_ends("だんぼうが", "暖房が")
                || prev_ends("まほうが", "魔法が")
                || prev_ends("こうかが", "効果が")) =>
        {
            1400
        }
        '利' if reading.starts_with('き')
            && (prev_ends("ぶれーきが", "ブレーキが")
                || prev_ends("ぶれーきも", "ブレーキも")
                || prev_ends("ゆうずうが", "融通が")
                || prev_ends("きが", "気が")) =>
        {
            2400
        }
        '聴' if reading.starts_with('き')
            && (prev_ends("おんがくを", "音楽を")
                || prev_ends("きょくを", "曲を")
                || prev_ends("らじおを", "ラジオを")
                || prev_ends("うたを", "歌を")) =>
        {
            1600
        }
        '計' if reading.starts_with("はか")
            && (prev_ends("じかんを", "時間を")
                || prev_ends("おんどを", "温度を")
                || prev_ends("たいおんを", "体温を")
                || prev_ends("たいむを", "タイムを")) =>
        {
            2400
        }
        '量' if reading.starts_with("はか")
            && (prev_ends("たいじゅうを", "体重を")
                || prev_ends("おもさを", "重さを")
                || prev_ends("ぶんりょうを", "分量を")
                || prev_ends("ようりょうを", "容量を")) =>
        {
            2400
        }
        '測' if reading.starts_with("はか")
            && (prev_ends("きょりを", "距離を")
                || prev_ends("たかさを", "高さを")
                || prev_ends("ながさを", "長さを")
                || prev_ends("めんせきを", "面積を")
                || prev_ends("すいしんを", "水深を")
                || prev_ends("しりょくを", "視力を")
                || prev_ends("けつあつを", "血圧を")
                || prev_ends("しんちょうを", "身長を")) =>
        {
            2400
        }
        '収' if reading == "しゅうしゅう"
            && surface == "収拾"
            && (after.starts_with("がつか")
                || after.starts_with("がつく")
                || after.starts_with("をはか")) =>
        {
            2600
        }
        '納' if reading.starts_with("おさめ")
            && (prev_ends("ぜいきんを", "税金を")
                || prev_ends("かいひを", "会費を")
                || prev_ends("がくひを", "学費を")
                || prev_ends("じゅぎょうりょうを", "授業料を")
                || prev_ends("ねんぐを", "年貢を")) =>
        {
            2000
        }
        '修' if reading.starts_with("おさめ")
            && (prev_ends("がくもんを", "学問を")
                || prev_ends("かていを", "課程を")
                || prev_ends("たんいを", "単位を")) =>
        {
            2400
        }
        '精' if reading == "せいさん"
            && surface == "精算"
            && (prev_ends("かいけいを", "会計を")
                || prev_ends("こうつうひを", "交通費を")
                || prev_ends("けいひを", "経費を")
                || prev_ends("りょうきんを", "料金を")
                || prev_ends("だいきんを", "代金を")
                || after == "き"
                || after.starts_with("きを")
                || after.starts_with("きで")
                || after.starts_with("きに")
                || after.starts_with("きが")
                || after.starts_with("きは")) =>
        {
            2400
        }
        '勘' if reading == "かんじょう"
            && surface == "勘定"
            && (after.starts_with("をはら")
                || after.starts_with("をおねがい")
                || after.starts_with("をすま")
                || prev_ends("お", "")) =>
        {
            2600
        }
        '教' if reading == "きょうかい"
            && surface == "教会"
            && (after.starts_with("にいく")
                || after.starts_with("にいっ")
                || after.starts_with("へいく")
                || after.starts_with("のかね")
                || after.starts_with("でけっこん")) =>
        {
            1400
        }
        _ => 0,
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
        let (bos_rid, penalize_bos_particle, penalize_bos_aux) =
            self.context_bos_state(left_context);
        let len = text.len();
        let cap = (len * 4).max(32);
        let (mut nodes, mut end_head, mut end_next, mut begin_head, mut begin_next) =
            with_viterbi_scratch(|scratch| {
                (
                    std::mem::take(&mut scratch.lat_nodes),
                    std::mem::take(&mut scratch.lat_end_head),
                    std::mem::take(&mut scratch.lat_end_next),
                    std::mem::take(&mut scratch.lat_begin_head),
                    std::mem::take(&mut scratch.lat_begin_next),
                )
            });
        end_head.clear();
        end_head.resize(len + 1, NONE);
        end_next.clear();
        end_next.reserve(cap);
        begin_head.clear();
        begin_head.resize(len + 1, NONE);
        begin_next.clear();
        begin_next.reserve(cap);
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
            begin_next,
        };
        let push = |lat: &mut Lattice<'a>, n: Node<'a>| {
            let id = lat.nodes.len() as u32;
            lat.end_next.push(lat.end_head[n.end]);
            lat.end_head[n.end] = id;
            lat.begin_next.push(lat.begin_head[n.start]);
            lat.begin_head[n.start] = id;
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
        });
        lat.end_next.push(NONE);
        lat.end_head[0] = BOS;
        lat.begin_next.push(NONE);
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
        });
        lat.end_next.push(NONE);
        lat.begin_next.push(NONE);

        let crosses = |s: usize, e: usize| boundaries.iter().any(|&b| s < b && b < e);
        let unk = self.dict.unknown_id();
        let is_shi_input = text == "し";
        let penalize_final_ka_suffix = len >= 9 && text.ends_with('か') && {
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
        };

        let mut seen_counters: Vec<(usize, &'static str)> = Vec::new();
        let trailing_vowel_start = text
            .chars()
            .next_back()
            .filter(|c| matches!(c, 'あ' | 'い' | 'う' | 'え' | 'お'))
            .map_or(text.len(), |c| text.trim_end_matches(c).len());
        let emit_arabic_counters = self.number_pos.is_some();
        let mut pos = 0;
        while pos < len {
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
                    },
                );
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
            let has_context_rule = match c {
                'え' => rest.starts_with("えん"),
                'お' => true,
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
                    rest.starts_with("いれ")
                        || rest.starts_with("いじょう")
                        || rest.starts_with("いち")
                }
                'き' => true,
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
                'ふ' | 'や' | 'と' | 'じ' => true,
                _ => false,
            };
            self.dict.common_prefix_lazy(rest, |l, e| {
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
                if has_context_rule {
                    let Some(surface) = e.surface() else {
                        return;
                    };
                    wcost -=
                        context_bonus(left_context, &text[..pos], &rest[..l], &rest[l..], surface);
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
                            },
                        );
                    }
                }
            });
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
                },
            );
            pos += cl;
        }
        for x in extras {
            if x.end > x.start && !crosses(x.start, x.end) {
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
                    },
                );
            }
        }
        lat.begin_next[EOS as usize] = lat.begin_head[len];
        lat.begin_head[len] = EOS;
        if let Some(stats) = &self.stats
            && boundaries.is_empty()
            && text.len() <= 1024
        {
            // Require enough evidence on either side of a replacement.
            let min_chars = if active_context_line(left_context).trim().is_empty() {
                16
            } else {
                8
            };
            if text.chars().nth(min_chars - 1).is_some() {
                self.weigh_context(&mut lat, stats, left_context);
            }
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
    ) {
        use super::context_stats::append;
        self.viterbi(lat);
        let Some(path) = self.best_path(lat) else {
            return;
        };
        const WINDOW: i32 = 4000;
        if path.iter().any(|&id| {
            matches!(
                lat.nodes[id as usize].origin,
                Some(Origin::Learned | Origin::User | Origin::External)
            )
        }) {
            return;
        }
        let mut line = Vec::new();
        let mut offsets = Vec::new();
        let context = active_context_line(left);
        let from = context.char_indices().rev().nth(7).map_or(0, |(i, _)| i);
        append(&mut line, &context[from..]);
        for &id in &path {
            offsets.push(line.len());
            append(&mut line, lat.nodes[id as usize].surface());
        }
        offsets.push(line.len());
        let mut temp = Vec::new();
        let mut changes = Vec::new();
        let mut branch = Vec::with_capacity(6);
        let mut outside = Vec::new();
        for (i, &id) in path.iter().enumerate() {
            let base = &lat.nodes[id as usize];
            if base.origin.is_some() {
                continue;
            }
            let next = &lat.nodes[path.get(i + 1).copied().unwrap_or(EOS) as usize];

            let b = offsets[i + 1];
            let end = (b + 3).min(line.len());
            let mut old = [None; 5];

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
                branch.clear();
                loop {
                    let other = &lat.nodes[pred as usize];
                    branch.push(pred);
                    if branch.len() > 5 || other.origin.is_some() {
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
                        if path[start_word..=i]
                            .iter()
                            .any(|&k| lat.nodes[k as usize].origin.is_some())
                        {
                            break;
                        }
                        let a = offsets[start_word];
                        temp.clear();
                        temp.extend_from_slice(&line[a.saturating_sub(3)..a]);
                        let start = temp.len();
                        for &k in branch.iter().rev() {
                            append(&mut temp, lat.nodes[k as usize].surface());
                        }
                        let last = temp.len();
                        if temp[start..] == line[a..b] {
                            break;
                        }
                        let kanji = |s: &[u16]| s.iter().any(|c| (0x4e00..=0x9fff).contains(c));
                        if !kanji(&temp[start..]) || !kanji(&line[a..b]) {
                            break;
                        }
                        temp.extend_from_slice(&line[b..end]);
                        let new = stats.score(&temp, start);
                        outside.clear();
                        outside.extend_from_slice(&line[a.saturating_sub(15)..a.saturating_sub(1)]);
                        if b + 1 < line.len() {
                            outside.extend_from_slice(&line[b + 1..(b + 15).min(line.len())]);
                        }
                        let orig = *old[i - start_word].get_or_insert_with(|| {
                            stats.score(&line[..end], a) + stats.connection(&line[a..b], &outside)
                        });
                        let gain =
                            new + stats.connection(&temp[start..last], &outside) - orig - 0.5;
                        if gain > 0.0 {
                            changes.push((alt, (240.0 * gain).min(WINDOW as f32) as i32));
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
        for (id, gain) in changes {
            let node = &mut lat.nodes[id as usize];
            node.wcost = node.wcost.saturating_sub(gain);
            lat.dirty_from = lat.dirty_from.min(node.start);
        }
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
            if lat.begin_head[pos] == NONE || lat.end_head[pos] == NONE {
                continue;
            }
            let tag = first_tag + pos as u32;
            predecessors.clear();
            let mut id = lat.end_head[pos];
            while id != NONE {
                let prev = &lat.nodes[id as usize];
                if prev.best != i32::MAX {
                    let entry = &mut outgoing[prev.rid as usize];
                    if entry.0 == tag {
                        let pred = &mut predecessors[entry.1 as usize];
                        // `end_head` walks descending node ids; strict `<` keeps
                        // the largest `id` on ties to match `ends_at().find(...)`.
                        if prev.best < pred.1 {
                            pred.1 = prev.best;
                            pred.2 = id;
                        }
                    } else {
                        *entry = (tag, predecessors.len() as u32);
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
                let mut id = lat.begin_head[pos];
                while id != NONE {
                    let node = &mut lat.nodes[id as usize];
                    let best = cost.saturating_add(i32::from(row[node.lid as usize]));
                    node.best = if best == i32::MAX {
                        best
                    } else {
                        best.saturating_add(node.wcost)
                    };
                    node.best_prev = prev_id;
                    id = lat.begin_next[id as usize];
                }
                continue;
            }
            // Collect unique successor left-POS ids so we can stream each
            // predecessor's contiguous connection-matrix row once.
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
            let mut id = lat.begin_head[pos];
            while id != NONE {
                let node = &mut lat.nodes[id as usize];
                let (_, best, prev_id) = incoming[node.lid as usize];
                node.best = if best == i32::MAX {
                    i32::MAX
                } else {
                    best.saturating_add(node.wcost)
                };
                node.best_prev = prev_id;
                id = lat.begin_next[id as usize];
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
                            if entry.0 == tag {
                                let best = &mut cost_predecessors[entry.1 as usize].1;
                                *best = (*best).min(prev.best);
                            } else {
                                *entry = (tag, cost_predecessors.len() as u32);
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
            let surface_str = std::str::from_utf8(n.surface_bytes).unwrap_or(&text[n.start..n.end]);
            let word = Word {
                reading: text[n.start..n.end].to_string(),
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
        words
    }

    /// Recover the clause boundary hidden inside dictionary entries such as
    /// 見に行く. Only split when both verb forms independently exist in the
    /// dictionary and their readings and surfaces match the compound exactly.
    fn split_motion_compound(&self, word: &Word) -> Option<Vec<Word>> {
        if word.learned || word.user || !word.surface.contains('に') {
            return None;
        }
        let (particle_lid, particle_rid) = match self.ni_kakujoshi {
            Some(pair) => pair,
            None => self
                .dict
                .lookup_entries("に")
                .find(|e| {
                    e.surface == "に"
                        && (self.dict.pos_meta_bits(e.lid) & crate::dict::META_KAKUJOSHI) != 0
                })
                .map(|e| (e.lid, e.rid))?,
        };
        for (reading_at, _) in word.reading.match_indices('に') {
            let suffix_reading = &word.reading[reading_at + 'に'.len_utf8()..];
            if !(suffix_reading.starts_with("いき")
                || suffix_reading.starts_with("いく")
                || suffix_reading.starts_with("いっ")
                || suffix_reading.starts_with("くる")
                || suffix_reading.starts_with("きた")
                || suffix_reading.starts_with("きま"))
            {
                continue;
            }
            for (surface_at, _) in word.surface.match_indices('に') {
                let left_reading = &word.reading[..reading_at];
                let left_surface = &word.surface[..surface_at];
                let right_surface = &word.surface[surface_at + 'に'.len_utf8()..];
                if !right_surface.starts_with(['行', '来']) {
                    continue;
                }
                let left = self.dict.lookup_entries(left_reading).find(|e| {
                    e.surface == left_surface
                        && (self.dict.pos_meta_bits(e.rid) & META_DOUSHI_RENYOU) != 0
                });
                let right = self.dict.lookup_entries(suffix_reading).find(|e| {
                    e.surface == right_surface
                        && (self.dict.pos_meta_bits(e.lid) & META_DOUSHI_JIRITSU) != 0
                });
                if let (Some(left), Some(right)) = (left, right) {
                    return Some(vec![
                        Word {
                            reading: left_reading.into(),
                            surface: left_surface.into(),
                            lid: left.lid,
                            rid: left.rid,
                            cost: word.cost,
                            learned: false,
                            user: false,
                        },
                        Word {
                            reading: "に".into(),
                            surface: "に".into(),
                            lid: particle_lid,
                            rid: particle_rid,
                            cost: 0,
                            learned: false,
                            user: false,
                        },
                        Word {
                            reading: suffix_reading.into(),
                            surface: right_surface.into(),
                            lid: right.lid,
                            rid: right.rid,
                            cost: 0,
                            learned: false,
                            user: false,
                        },
                    ]);
                }
            }
        }
        None
    }

    /// The bunsetsu to edit `c` in: its segments, with dictionary phrases
    /// that span two bunsetsu split into their words. Mozc lists いい天気 as
    /// one adjective, 大きな声 as one adnominal and とても早く as one adverb.
    /// The surfaces stay as converted. Only the editing segments split: the
    /// reranker and the learned, registered and casual words keep the words.
    pub fn bunsetsu(&self, c: &Conversion) -> Vec<Segment> {
        let words = c
            .segments
            .iter()
            .flat_map(|s| s.words.iter().cloned())
            .collect();
        self.segment(self.split_phrases(words), &[])
    }

    fn split_phrases(&self, words: Vec<Word>) -> Vec<Word> {
        let mut out = Vec::with_capacity(words.len());
        for w in words {
            if let Some((head, tail)) = self.phrase_parts(&w) {
                out.push(head);
                out.push(tail);
            } else if let Some(parts) = self.particle_phrase_parts(&w) {
                out.extend(parts);
            } else {
                out.push(w);
            }
        }
        out
    }

    /// `w` as the words of the bunsetsu it spans, when the dictionary lists
    /// a phrase with a particle inside as one word: 虫を退治 (a noun) is
    /// 虫を|退治, and the title 風が吹いている is 風が|吹いている. The words
    /// must spell `w` exactly, and every bunsetsu but the last must end in a
    /// particle such as を or が, so compounds such as 思い出す stay whole.
    fn particle_phrase_parts(&self, w: &Word) -> Option<Vec<Word>> {
        // Kana-led words such as ながら, かける and はじめ only look like a
        // particle and a word (な|がら, か|ける).
        if w.learned || w.user || w.reading.chars().count() < 3 || !kanji_or_katakana(&w.surface) {
            return None;
        }
        // The particle inside the phrase must be one of the allowed kana particles.
        let has_particle_hint = w.surface.chars().skip(1).any(|c| {
            matches!(
                c,
                'を' | 'が' | 'に' | 'で' | 'と' | 'へ' | 'の' | 'は' | 'も' | 'や'
            )
        }) || w.surface.contains("から")
            || w.surface.contains("より")
            || w.surface.contains("まで");
        if !has_particle_hint {
            return None;
        }
        let mut lat = self.build_lattice(&w.reading, &[], &[]);
        self.viterbi(&mut lat);
        let mut found = None;
        self.for_each_nbest_path(&lat, 64, |_, path| {
            if path.len() < 2 || !lat.path_matches_surface(path, &w.surface) {
                return true;
            }
            let words = self.to_words(&lat, &w.reading, path);
            let segs = self.segment(words, &[]);
            // Each bunsetsu but the last ends in a particle that joins a
            // phrase (虫を, 風が, 昔の), and each after the first starts with
            // a real word, not a kana fragment (叩きの|めす).
            let ends_in_particle = |s: &Segment| {
                s.words.last().is_some_and(|w| {
                    matches!(
                        w.surface.as_str(),
                        "を" | "が"
                            | "に"
                            | "で"
                            | "と"
                            | "へ"
                            | "から"
                            | "より"
                            | "の"
                            | "は"
                            | "も"
                            | "まで"
                            | "や"
                    ) && (self.dict.pos_meta_bits(w.lid) & META_JOSHI) != 0
                })
            };
            let starts_with_word = |s: &Segment| {
                s.words.first().is_some_and(|w| {
                    kanji_or_katakana(&w.surface) || {
                        let meta = self.dict.pos_meta_bits(w.lid);
                        PosClass::from_u8((meta & META_CLASS_MASK) as u8) == PosClass::Content
                            && (meta & (META_DOUSHI | META_KEIYOUSHI)) != 0
                    }
                })
            };
            let is_noun_or_adv_noun = |id: u16| {
                let meta = self.dict.pos_meta_bits(id);
                PosClass::from_u8((meta & META_CLASS_MASK) as u8) == PosClass::Noun
                    || (meta & META_FUKUSHI_KANOU) != 0
            };
            let is_adverbial_noun =
                |id: u16| (self.dict.pos_meta_bits(id) & META_FUKUSHI_KANOU) != 0;
            // の joins a noun of two or more characters (最悪の|事態, 会議の|時間),
            // or a one-character temporal noun after a multi-character noun
            // (明日の|朝, 今日の|夜), while keeping lexicalized compounds such
            // as 男の子, 目の前, 世の中, and 叩きのめす whole.
            let no_before_noun = segs.windows(2).all(|pair| {
                pair[0].words.last().is_none_or(|w| w.surface != "の")
                    || pair[1].words.first().is_some_and(|w| {
                        if !is_noun_or_adv_noun(w.lid) {
                            return false;
                        }
                        if w.surface.chars().nth(1).is_some() {
                            return true;
                        }
                        let head_multi = pair[0].words.len() >= 2
                            && pair[0].words[pair[0].words.len() - 2]
                                .surface
                                .chars()
                                .nth(1)
                                .is_some();
                        head_multi
                            && (is_adverbial_noun(w.lid)
                                || matches!(w.surface.as_str(), "春" | "夏" | "秋" | "冬"))
                            && !matches!(
                                w.surface.as_str(),
                                "前" | "後" | "中" | "上" | "下" | "内" | "外" | "間"
                            )
                    })
            });
            let starts_with_predicate = |s: &Segment| {
                s.words.first().is_some_and(|w| {
                    let meta = self.dict.pos_meta_bits(w.lid);
                    PosClass::from_u8((meta & META_CLASS_MASK) as u8) == PosClass::Content
                        && (meta & (META_DOUSHI | META_KEIYOUSHI)) != 0
                })
            };
            // Every boundary before the last segment is either after a particle
            // (虫を|退治, 会議の|時間) or a clause boundary before a verb/adjective
            // in a multi-segment phrase (他に|案|ある).
            let valid_boundaries = segs.len() >= 2
                && ends_in_particle(&segs[0])
                && segs
                    .windows(2)
                    .all(|pair| ends_in_particle(&pair[0]) || starts_with_predicate(&pair[1]));
            if valid_boundaries && segs[1..].iter().all(starts_with_word) && no_before_noun {
                found = Some(segs.into_iter().flat_map(|s| s.words).collect());
            }
            // The best split that spells the phrase decides.
            false
        });
        found
    }

    /// `w` as a word that modifies the next and the word it modifies, when
    /// the dictionary has both with the spellings `w` uses: an adnominal or
    /// adjective before a noun (大きな|声, いい|天気), or an adverb before an
    /// adjective, verb or adverb (とても|早く). Compound verbs (思い出す) and
    /// other pairs stay whole.
    fn phrase_parts(&self, w: &Word) -> Option<(Word, Word)> {
        if w.learned || w.user || w.reading.chars().count() < 4 {
            return None;
        }
        let field = |id: u16, i: usize| {
            self.dict
                .feature(id)
                .unwrap_or("")
                .split(',')
                .nth(i)
                .unwrap_or("")
        };
        let pos = |id: u16| field(id, 0);
        // A whole word, not a stem (難し of 難しい) or other partial form.
        let whole = |id: u16| {
            let form = field(id, 5);
            !form.contains("語幹") && !form.contains("ガル接続")
        };
        let fits = |head: &str, tail_id: u16| {
            let tail = pos(tail_id);
            let tail_class = self.dict.pos_class(tail_id);
            match head {
                // Nouns that stand alone, including 時間 (副詞可能).
                "連体詞" | "形容詞" => {
                    tail == "名詞"
                        && !matches!(field(tail_id, 1), "非自立" | "接尾" | "代名詞" | "特殊")
                }
                "副詞" => {
                    matches!(tail, "形容詞" | "動詞" | "副詞")
                        && tail_class == PosClass::Content
                        && whole(tail_id)
                }
                _ => false,
            }
        };
        for (cut, _) in w.reading.char_indices().skip(2) {
            let (head_reading, tail_reading) = w.reading.split_at(cut);
            // A one-kana tail is a word's end (難しい), but a one-kanji noun
            // is a word (暑い|日).
            let one_kanji = |s: &str| {
                let mut c = s.chars();
                c.next().is_some_and(|c| matches!(c, '一'..='鿿' | '々')) && c.next().is_none()
            };
            for head in self.dict.lookup_entries(head_reading) {
                let Some(tail_surface) = w.surface.strip_prefix(head.surface) else {
                    continue;
                };
                if head.surface.is_empty()
                    || tail_surface.is_empty()
                    || (tail_reading.chars().nth(1).is_none() && !one_kanji(tail_surface))
                {
                    continue;
                }
                let head_pos = pos(head.lid);
                if !matches!(head_pos, "連体詞" | "形容詞" | "副詞")
                    || self.dict.pos_class(head.lid) != PosClass::Content
                    || (head_pos == "形容詞" && field(head.lid, 5) != "基本形")
                {
                    continue;
                }
                let Some(tail) = self
                    .dict
                    .lookup_entries(tail_reading)
                    .filter(|e| e.surface == tail_surface && fits(head_pos, e.lid))
                    .min_by_key(|e| e.cost)
                else {
                    continue;
                };
                let word = |reading: &str, surface: &str, lid: u16, rid: u16, cost: i16| Word {
                    reading: reading.to_owned(),
                    surface: surface.to_owned(),
                    lid,
                    rid,
                    cost: i32::from(cost),
                    learned: false,
                    user: false,
                };
                // The tail keeps the phrase's part of speech, which decides
                // how the next word attaches (長い間|お世話に, not 間お世話に).
                return Some((
                    word(head_reading, head.surface, head.lid, head.rid, head.cost),
                    word(tail_reading, tail_surface, w.lid, w.rid, tail.cost),
                ));
            }
        }
        None
    }

    /// Group words into bunsetsu. If `boundaries` is non-empty the segments
    /// are exactly the given spans.
    pub(super) fn segment(&self, mut words: Vec<Word>, boundaries: &[usize]) -> Vec<Segment> {
        if let [word] = words.as_slice() {
            return vec![Segment {
                reading: word.reading.clone(),
                surface: word.surface.clone(),
                words,
            }];
        }
        ascii_hyphens(&mut words);
        let mut segs = Vec::with_capacity(words.len().div_ceil(2).min(4));
        let mut prev_class = PosClass::Boundary;
        let mut pos = 0usize;
        // Spans up to the last boundary are fixed by the user; after it the
        // automatic rules apply.
        let fixed_until = boundaries.iter().copied().max().unwrap_or(0);
        let katakana_char = |c: char| matches!(c, 'ァ'..='ヺ' | 'ー');
        let mut prev_ends_katakana = false;
        let mut prev_is_sahen = false;
        for w in words {
            let meta = self.dict.pos_meta_bits(w.lid);
            let mut class = PosClass::from_u8((meta & META_CLASS_MASK) as u8);
            // の and ん before です (申し訳ないのですが) attach like particles.
            if (meta & META_NOUN_HIJIRITSU) != 0 && matches!(w.surface.as_str(), "の" | "ん") {
                class = PosClass::Functional;
            }
            // Kana-only na-adjective stems (あと, だめ, すき, らく) do not form
            // compound nouns with a following noun (あと|サイズ, not あとサイズ).
            if class == PosClass::Noun
                && (meta & META_KEIYODOSHI_GOKAN) != 0
                && !kanji_or_katakana(&w.surface)
            {
                class = PosClass::Content;
            }
            // Compound-noun tails tagged as adverbial nouns (開館時間, 提出期限)
            // attach to the preceding noun while staying separate at clause start.
            let is_compound_adv_noun = prev_class == PosClass::Noun
                && (meta & META_FUKUSHI_KANOU) != 0
                && matches!(
                    w.surface.as_str(),
                    "時間"
                        | "期間"
                        | "時期"
                        | "日時"
                        | "時刻"
                        | "日程"
                        | "期限"
                        | "当日"
                        | "翌日"
                        | "前日"
                        | "以前"
                        | "以降"
                        | "以内"
                        | "以上"
                        | "以下"
                        | "全体"
                        | "一部"
                        | "前後"
                        | "左右"
                        | "上下"
                        | "程度"
                        | "次第"
                );
            if is_compound_adv_noun {
                class = PosClass::Noun;
            }
            // A katakana word read as one-character pieces (テ, ー, ブ, ル)
            // stays one word; whole katakana words (ビール, ワーイ) do not join.
            let mut chars = w.surface.chars();
            let continues_katakana = chars.next().is_some_and(katakana_char)
                && chars.next().is_none()
                && !w.learned
                && !w.user
                && prev_ends_katakana;
            let start_new = if !boundaries.is_empty() && boundaries.contains(&pos) {
                true
            } else if pos < fixed_until || continues_katakana {
                false
            } else {
                match class {
                    PosClass::Functional => segs.is_empty(),
                    PosClass::Noun => !matches!(prev_class, PosClass::Noun | PosClass::Prefix),
                    PosClass::Content => {
                        let is_suru = matches!(
                            w.surface.as_str(),
                            "し" | "す" | "する" | "すれ" | "しろ" | "せよ" | "さ" | "せ"
                        );
                        let is_dekiru = prev_is_sahen
                            && (meta & META_DOUSHI_JIRITSU) != 0
                            && matches!(
                                w.surface.as_str(),
                                "でき"
                                    | "できる"
                                    | "できれ"
                                    | "できろ"
                                    | "できよ"
                                    | "出来"
                                    | "出来る"
                                    | "出来れ"
                                    | "出来ろ"
                                    | "出来よ"
                            );
                        prev_class != PosClass::Prefix
                            && !(is_suru && prev_class == PosClass::Noun)
                            && !is_dekiru
                    }
                    PosClass::Prefix | PosClass::Boundary => true,
                }
            };
            pos += w.reading.len();
            prev_class = class;
            prev_is_sahen = (meta & META_SAHEN_SETSUZOKU) != 0;
            prev_ends_katakana = w.surface.chars().next_back().is_some_and(katakana_char);
            if start_new || segs.is_empty() {
                segs.push(Segment {
                    reading: String::new(),
                    surface: String::new(),
                    words: Vec::with_capacity(2),
                });
            }
            let s = segs.last_mut().unwrap();
            s.reading.push_str(&w.reading);
            s.surface.push_str(&w.surface);
            s.words.push(w);
        }
        segs
    }

    /// Returns kana byte ranges `(start, end)` on the Viterbi best path where
    /// `connection(prev, node) + node.wcost >= min_step_cost`, indicating a
    /// likely typo-damaged region.
    pub fn suspicious_kana_spans(&self, text: &str, min_step_cost: i32) -> Vec<(usize, usize)> {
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
        let mut history = self.learning_enabled().then(|| self.history());
        if let Some(h) = history.as_mut() {
            h.reload_if_stale();
        }
        let mut extras = Vec::new();
        let mut hits = Vec::new();
        // The first text scored (what was typed) is the base the variants
        // share a prefix with.
        let mut base: Option<CostPrefix> = None;
        let mut keys = Vec::new();
        with_viterbi_scratch(|scratch| {
            let mut lat = std::mem::take(&mut scratch.cost_lattice);
            let res = evaluate(&mut |text| {
                if let Some(h) = history.as_ref() {
                    self.learned_extras_into(text, h, &mut extras, &mut hits);
                } else {
                    extras.clear();
                }
                let reuse = match &mut base {
                    Some(base) => match base.shared_len(text, &extras, &mut keys) {
                        0 => CostReuse::None,
                        shared => CostReuse::From(base, shared),
                    },
                    None => {
                        let record = base.insert(CostPrefix::default());
                        record.reset(text, &extras);
                        CostReuse::Record(record)
                    }
                };
                self.build_and_score_cost_lattice(text, &extras, &mut lat, scratch, reuse)
            });
            scratch.cost_lattice = lat;
            res
        })
    }

    /// Convert `text` (hiragana) into up to `n` whole-sentence candidates.
    /// `boundaries` are byte offsets that segments must break at (user-resized
    /// bunsetsu); pass `&[]` for automatic segmentation.
    pub fn convert(&self, text: &str, boundaries: &[usize], n: usize) -> Vec<Conversion> {
        self.convert_pool_in_context(text, boundaries, "", n, false)
    }

    pub(super) fn convert_pool_in_context(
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
        let extras = self.extras_in_context(text, left_context);
        let mut lat = self.build_lattice_in_context(text, boundaries, &extras, left_context);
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
                    std::str::from_utf8(nd.surface_bytes).unwrap_or(&text[nd.start..nd.end]),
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
    pub(super) fn join_drafts(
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
    pub(super) fn convert_raw_pool_in_context(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
        n: usize,
        expand_homophones: bool,
    ) -> Vec<(i32, String, Vec<Word>)> {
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
            return vec![(lat.nodes[EOS as usize].best, surface, words)];
        }
        let initial_cap = n.min(MAX_HOMOPHONE_CANDIDATES);
        // Small draft pools fit in a linear scan. Compare against the stored
        // surfaces directly to avoid a second String allocation and two hashes.
        let mut seen = (n > 24).then(|| HashSet::with_capacity(initial_cap));
        let mut res: Vec<(i32, String, Vec<Word>)> = Vec::with_capacity(initial_cap);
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
            surface_buf.clear();
            for &id in path {
                let nd = &lat.nodes[id as usize];
                surface_buf.push_str(
                    std::str::from_utf8(nd.surface_bytes).unwrap_or(&text[nd.start..nd.end]),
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
                (words, surface)
            } else {
                if duplicate(&surface_buf) {
                    return true;
                }
                let words = self.to_words(&lat, text, path);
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
    pub(super) fn spell(&self, text: &str, surface: &str) -> Option<Conversion> {
        self.spell_in_context(text, surface, "")
    }

    pub(super) fn spell_in_context(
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
                let mut id = lat.begin_head[pos];
                while id != NONE {
                    let node_id = id;
                    let node = &lat.nodes[id as usize];
                    id = lat.begin_next[id as usize];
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
        if self.learning_enabled() {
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

pub(super) fn repeated_kanji_in_words(words: &[Word]) -> Option<(&str, usize)> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn converter() -> Option<Converter> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
        crate::Dictionary::open(path).ok().map(Converter::new)
    }

    #[test]
    fn suffix_repair_matches_recomputing_every_node() {
        let Some(conv) = converter() else { return };
        let mut lat = conv.build_lattice("みんなでえいがをみた", &[], &[]);
        conv.viterbi(&mut lat);
        let path = conv.best_path(&lat).unwrap();
        let last = *path.last().unwrap() as usize;
        assert!(lat.nodes[last].start > 0);
        lat.nodes[last].wcost -= 2000;
        lat.dirty_from = lat.nodes[last].start;
        let before = lat.nodes[EOS as usize].best;
        conv.viterbi(&mut lat);
        assert_eq!(lat.nodes[EOS as usize].best, before - 2000);
        let snapshot = |lat: &Lattice<'_>| {
            lat.nodes
                .iter()
                .map(|n| (n.best, n.best_prev))
                .collect::<Vec<_>>()
        };
        let repaired = snapshot(&lat);
        lat.dirty_from = 0;
        conv.viterbi(&mut lat);
        assert_eq!(repaired, snapshot(&lat));
    }

    #[test]
    fn join_drafts_are_unique_spelled_paths_with_the_best_anchor() {
        let Some(conv) = converter() else { return };
        let text = "こうざをかいせつした";
        for ctx in ["", "先ほど"] {
            let drafts = conv.join_drafts(text, ctx, 12);
            let best = conv.convert_pool_in_context(text, &[], ctx, 1, false);
            assert_eq!(drafts.first(), best.first());
            assert!((2..=12).contains(&drafts.len()));
            assert!(drafts.windows(2).all(|w| w[0].cost <= w[1].cost));
            let mut seen = HashSet::new();
            for c in drafts {
                let surface = c.surface();
                let reading: String = c.segments.iter().map(|s| s.reading.as_str()).collect();
                assert_eq!(reading, text);
                assert!(seen.insert(surface.clone()));
                let spelled = conv.spell_in_context(text, &surface, ctx).unwrap();
                assert!(spelled.cost <= c.cost);
            }
        }
    }

    /// External words the system dictionary already has for the same
    /// reading are left to it, and private mode leaves them all out.
    #[test]
    fn external_words_skip_system_words_and_private_mode() {
        let Some(conv) = converter() else { return };
        let dir = std::env::temp_dir().join(format!(
            "sweet-ime-external-precedence-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (bytes, _) =
            crate::external_dict::compile("きしゃ\t汽車\t名詞\nきしゃ\tぽむ車\t名詞\n").unwrap();
        std::fs::write(dir.join("words.dict"), bytes).unwrap();
        let conv =
            conv.with_external_dictionaries(crate::external_dict::ExternalDictionaries::new(
                dir.clone(),
                dir.join("dictionaries.txt"),
            ));
        assert!(
            conv.dict
                .lookup("きしゃ")
                .iter()
                .any(|e| e.surface == "汽車")
        );
        let surfaces = |conv: &Converter| {
            let mut out = Vec::new();
            conv.external_extras("きしゃ", &mut out);
            out.into_iter().map(|x| x.surface).collect::<Vec<_>>()
        };
        assert_eq!(surfaces(&conv), ["ぽむ車"]);
        assert!(conv.predict("きし", 30).contains(&"ぽむ車".to_owned()));

        conv.apply_options(&crate::Options {
            private_mode: true,
            ..crate::Options::default()
        });
        assert!(surfaces(&conv).is_empty());
        assert!(!conv.predict("きし", 30).contains(&"ぽむ車".to_owned()));
        drop(conv);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Typo variants scored from the typed text's saved prefix cost the
    /// same as when each is scored on its own.
    #[test]
    fn typo_variants_reusing_the_typed_prefix_score_the_same() {
        let Some(conv) = converter() else { return };
        let unk = conv.dict.unknown_id();
        let mut history = crate::UserHistory::new();
        history.learn("てんき", "転機", unk, unk);
        history.learn("ありが", "蟻が", unk, unk);
        let conv = conv.with_history(history);
        for raw in [
            "kyouhaiitenkidesune",
            "arigatougozaimasu",
            "watashihadennshadeidousuru",
            "kinounokaiginoshiryou",
            "konnnitiha",
            "ko-hi-wonomu",
        ] {
            let typed = crate::romaji::to_hiragana(raw);
            let variants = crate::typo::variants(raw, 16);
            assert!(!variants.is_empty(), "{raw}");
            let reused: Vec<i32> = conv.score_typos(|cost| {
                cost(&typed);
                variants.iter().map(|(_, kana)| cost(kana)).collect()
            });
            for ((_, kana), reused) in variants.iter().zip(reused) {
                let alone = conv.score_typos(|cost| cost(kana));
                assert_eq!(reused, alone, "{raw}: {typed} -> {kana}");
            }
        }
    }

    #[test]
    fn left_context_disambiguates_collocations_and_bos_continuations() {
        let Some(conv) = converter() else { return };
        for (ctx, reading, expected) in [
            ("写真を", "とる", "撮る"),
            ("体重を", "はかる", "量る"),
            ("ブレーキが", "きく", "利く"),
            ("薬が", "きく", "効く"),
            ("日本語の", "かんじ", "漢字"),
            ("いい", "かんじ", "感じ"),
            ("1000", "えん", "円"),
            ("現在の", "いち", "位置"),
            ("", "いちをかくにん", "位置を確認"),
            ("", "しんにんをえる", "信任を得る"),
            ("", "けんとうをつける", "見当をつける"),
            ("穏やかな", "せいかく", "性格"),
            ("", "せいかくな", "正確な"),
            ("", "けんとうする", "検討する"),
            ("", "しがつじゅうごにち", "4月15日"),
            ("１２月", "にじゅうろくにち", "２６日"),
            // Newline resets left_context so the previous line does not bleed across.
            ("写真を\n", "とる", "取る"),
            // Mid-sentence noun/closing-bracket continuations accept leading particles.
            ("代表作", "にこんせいがっしょう", "に混声合唱"),
            ("成功", "をおさめた", "を収めた"),
            // Te-form continuations connect naturally to auxiliary verbs.
            ("食べて", "みる", "みる"),
            ("書いて", "おく", "おく"),
            ("持って", "くる", "くる"),
            ("終わって", "しまう", "しまう"),
            // Standalone sentence-start keeps main verb preference.
            ("", "くるじゃん", "来るじゃん"),
        ] {
            let got = conv.convert_best(reading, &[], ctx)[0].surface();
            assert_eq!(got, expected, "ctx={ctx:?} reading={reading:?}");
        }
    }

    #[test]
    fn spell_matches_fullwidth_digits_and_keeps_surface() {
        let Some(conv) = converter() else { return };
        let c = conv
            .spell("1いが", "１位が")
            .expect("fullwidth digit should spell");
        assert_eq!(c.surface(), "１位が");
        let c2 = conv
            .spell("だい6かいへい", "第６海兵")
            .expect("fullwidth digit inside phrase should spell");
        assert_eq!(c2.surface(), "第６海兵");
        assert!(!c2.segments.is_empty());
    }

    #[test]
    fn multi_digit_numbers_prefer_arabic_while_single_digits_keep_kanji() {
        let Some(conv) = converter() else { return };
        assert_eq!(
            conv.convert_best("にせんきゅうねん", &[], "")[0].surface(),
            "2009年"
        );
        assert_eq!(
            conv.convert_best("さんぜんえん", &[], "")[0].surface(),
            "3000円"
        );
        assert_eq!(conv.convert_best("ひとり", &[], "")[0].surface(), "一人");
        assert_eq!(conv.convert_best("ひとつ", &[], "")[0].surface(), "一つ");
        // Additional standard counters produce Arabic variants in the candidate pool.
        let cands = conv.convert("きゅうき", &[], 12);
        assert!(
            cands.iter().any(|c| c.surface() == "9基"),
            "expected 9基 in {:?}",
            cands.iter().map(|c| c.surface()).collect::<Vec<_>>()
        );
        // Counter-bound よ/く readings, calendar days, and full-width digit context.
        assert_eq!(
            conv.convert_best("にせんじゅうよねん", &[], "")[0].surface(),
            "2014年"
        );
        assert_eq!(
            conv.convert_best("にじゅうくにち", &[], "")[0].surface(),
            "29日"
        );
        assert_eq!(
            conv.convert_best("さんがつじゅうよっか", &[], "")[0].surface(),
            "3月14日"
        );
        assert_eq!(
            conv.convert_best("にがつにじゅうよっか", &[], "")[0].surface(),
            "2月24日"
        );
        assert_eq!(
            conv.convert_best("じゅうごにち", &[], "令和３年９月")[0].surface(),
            "１５日"
        );
        // Standalone round big units keep kanji while counter/composite forms use Arabic.
        assert_eq!(conv.convert_best("いちまん", &[], "")[0].surface(), "一万");
        assert_eq!(
            conv.convert_best("いちまんえん", &[], "")[0].surface(),
            "1万円"
        );
        // Lengthened sentence-ending particles and -化 vs particle か disambiguation.
        assert_eq!(
            conv.convert_best("かくわぁ", &[], "")[0].surface(),
            "書くわぁ"
        );
        assert_eq!(
            conv.convert_best("あしたからいくさー", &[], "")[0].surface(),
            "明日から行くさー"
        );
        assert_eq!(
            conv.convert_best("きほんかのように", &[], "")[0].surface(),
            "基本かのように"
        );
        assert_eq!(
            conv.convert_best("だいじょうぶか", &[], "")[0].surface(),
            "大丈夫か"
        );
    }

    #[test]
    fn deferred_frontier_preserves_order_across_the_cutoff() {
        let Some(conv) = converter() else { return };
        // Every path has one word, so we can sort the edges directly.
        let text = "か";
        let mut lat = conv.build_lattice(text, &[], &[]);
        conv.viterbi(&mut lat);
        let eos = &lat.nodes[EOS as usize];
        let mut expected: Vec<_> = lat
            .ends_at(text.len())
            .map(|id| {
                let node = &lat.nodes[id as usize];
                (
                    node.best + conv.dict.connection(node.rid, eos.lid) + eos.wcost,
                    vec![id],
                )
            })
            .collect();
        expected.sort_by_key(|(cost, _)| *cost);
        assert!(expected.last().unwrap().0 > eos.best + 1200);
        for n in [1, expected.len(), 2] {
            assert_eq!(conv.nbest_paths(&lat, n).collect::<Vec<_>>(), expected[..n]);
        }
    }

    #[test]
    fn skips_zero_length_extras_and_handles_extreme_costs_without_overflow() {
        let Some(conv) = converter() else { return };
        let empty_extra = Extra {
            start: 0,
            end: 0,
            lid: conv.dict.unknown_id(),
            rid: conv.dict.unknown_id(),
            cost: 0,
            surface: "bad".into(),
            origin: Origin::Spelling,
        };
        let huge_extra = Extra {
            start: 0,
            end: "あ".len(),
            lid: conv.dict.unknown_id(),
            rid: conv.dict.unknown_id(),
            cost: i32::MAX - 1,
            surface: "亜".into(),
            origin: Origin::Spelling,
        };
        let extras = [empty_extra, huge_extra];
        let mut lat = conv.build_lattice("あ", &[], &extras);
        conv.viterbi(&mut lat);
        assert!(lat.nodes.iter().all(|n| n.surface() != "bad"));
        assert!(conv.nbest_paths(&lat, 4).count() >= 1);
    }
}
