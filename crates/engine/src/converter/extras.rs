//! Additional lattice words from learning, the user dictionary, numbers, and English.

use std::sync::atomic::Ordering::Relaxed;

use super::{Converter, UserHistory, release_phrase};

/// Where an extra lattice word came from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Origin {
    Learned,
    User,
    /// A word from an external dictionary (see [`crate::external_dict`]).
    External,
    /// A number read out in kana (see [`crate::number`]).
    Number,
    /// An English word typed by its spelling (see [`crate::english`]).
    Spelling,
    /// A colloquial long vowel kept in hiragana (ちょーだい).
    LongVowel,
    ReleasePhrase,
    Greeting,
    CasualPhrase,
    ColloquialEnding,
    Traditional,
    Honorific,
}

/// A word placed into the lattice in addition to the system dictionary.
pub(super) struct Extra {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) lid: u16,
    pub(super) rid: u16,
    pub(super) cost: i32,
    pub(super) surface: String,
    pub(super) origin: Origin,
}

/// Base cost of a user dictionary word whose spelling the system dictionary
/// does not have for that reading (a cheaper system cost is used instead).
const USER_WORD_COST: i32 = 3000;
/// How much cheaper a user word is than its base cost.
const USER_WORD_BONUS: i32 = 1000;
/// Cost of a number written in kanji (三千); the Arabic forms cost more.
const NUMBER_COST: i32 = 2000;
pub(super) const NUMBER_ARABIC_EXTRA: i32 = 650;
/// Extra cost when the reading is also a dictionary word.
const NUMBER_WORD_PENALTY: i32 = 800;
/// Extra cost for a number ending in に, which is usually the particle.
const NUMBER_PARTICLE_PENALTY: i32 = 1500;
/// Cost of an English word typed by its spelling (ぎてゅb -> GitHub). The
/// letters around it would otherwise be unknown runs, which cost more.
const SPELLING_COST: i32 = 2600;
/// Cost of a word from the English word list typed by its spelling.
const WORD_LIST_COST: i32 = 3000;
/// How much more the English spelling costs than its loanword.
const LOANWORD_MARGIN: i32 = 400;
/// Dictionary cost above which a guessed loanword is not trusted.
const LOANWORD_MAX_COST: i32 = 5600;
/// How much cheaper a long vowel kept in hiragana (ちょーだい) is than the
/// katakana word for the same reading (チョーダイ).
const LONG_VOWEL_BONUS: i32 = 200;
/// How much more common the hiragana word (ちょうだい) must be than the
/// katakana one (チョーダイ). Loanwords are close to or below their hiragana
/// lookalikes (ソース 3911, そうす 3464).
const LONG_VOWEL_MARGIN: i32 = 1500;

/// The vowel a hiragana character ends in, for spelling out ー after it.
fn vowel(c: char) -> Option<char> {
    const ROWS: [(&str, char); 5] = [
        ("あかさたなはまやらわがざだばぱぁゃゎ", 'あ'),
        ("いきしちにひみりぎじぢびぴぃ", 'い'),
        ("うくすつぬふむゆるぐずづぶぷぅゅ", 'う'),
        ("えけせてねへめれげぜでべぺぇ", 'え'),
        ("おこそとのほもよろをごぞどぼぽぉょ", 'お'),
    ];
    ROWS.iter()
        .find(|(row, _)| row.contains(c))
        .map(|&(_, v)| v)
}

/// The readings of `reading` with each ー spelled out the way it is in
/// ordinary words (ちょー -> ちょう, ちょお; ねー -> ねい, ねえ).
fn spelled_out(reading: &str) -> Vec<String> {
    let mut out = vec![String::new()];
    let mut prev = None;
    for c in reading.chars() {
        if c != 'ー' {
            out.iter_mut().for_each(|r| r.push(c));
            prev = Some(c);
            continue;
        }
        let Some(v) = prev.and_then(vowel) else {
            return Vec::new();
        };
        let spellings: &[char] = match v {
            'え' => &['い', 'え'],
            'お' => &['う', 'お'],
            _ => &[v],
        };
        out = out
            .iter()
            .flat_map(|r| spellings.iter().map(move |&s| format!("{r}{s}")))
            .collect();
        if out.len() > 8 {
            return Vec::new();
        }
    }
    out
}

/// Casual readings that are usually written in hiragana.
pub(super) fn casual_phrases(
    text: &str,
) -> impl Iterator<Item = (usize, &'static str, &'static str)> {
    let opening = [
        ("もうそろ", "そろそろ"),
        ("あーね", "ああ"),
        ("りょ", "ああ"),
        ("うん", "うん"),
    ]
    .into_iter()
    .find(|(reading, _)| {
        text.strip_prefix(reading).is_some_and(|tail| {
            tail.is_empty()
                || tail.starts_with(['、', '。', '，', '．', '！', '？', '…', '!', '?'])
                || (*reading == "もうそろ"
                    && ["いこう", "いく", "かえ", "ねる", "でかけ", "はじめ", "おわ"]
                        .iter()
                        .any(|head| tail.starts_with(head)))
        })
    })
    .map(|(reading, reference)| (0, reading, reference));

    let question = text.strip_suffix(['？', '?']).and_then(|body| {
        ["ありか", "なしか", "まだか", "まじか", "ほんとか"]
            .into_iter()
            .find_map(|reading| {
                let before = body.strip_suffix(reading)?;
                (before.is_empty()
                    || before.ends_with(['は', '、', '。', '，', '．', '！', '？', ',', '!', '?']))
                .then_some((before.len(), reading, "どうか"))
            })
    });
    opening.into_iter().chain(question)
}

impl Converter {
    /// User dictionary words that occur in `text`, as lattice extras.
    pub(super) fn user_extras(&self, text: &str, out: &mut Vec<Extra>) {
        if self.private_mode() || !self.user_dict_active.load(Relaxed) {
            return;
        }
        let d = self.user_dict();
        if d.is_empty() {
            return;
        }
        for (pos, _) in text.char_indices() {
            d.common_prefix(&text[pos..], |l, w| {
                if crate::user_dict::is_abbreviation(&w.pos) {
                    return;
                }
                let Some(feature) = crate::user_dict::pos_feature(&w.pos) else {
                    return;
                };
                let id = self
                    .user_pos_ids
                    .iter()
                    .find_map(|&(f, id)| (f == feature).then_some(id))
                    .unwrap_or_else(|| self.dict.pos_id(feature).unwrap_or(self.dict.unknown_id()));
                let base = self
                    .dict
                    .lookup_entries(&text[pos..pos + l])
                    .filter(|e| e.surface == w.surface)
                    .map(|e| e.cost as i32)
                    .min()
                    .unwrap_or(USER_WORD_COST)
                    .min(USER_WORD_COST);
                out.push(Extra {
                    start: pos,
                    end: pos + l,
                    lid: id,
                    rid: id,
                    cost: (base - USER_WORD_BONUS).max(-USER_WORD_BONUS),
                    surface: w.surface.clone(),
                    origin: Origin::User,
                });
            });
        }
    }

    /// Words from the external dictionaries. A word the system dictionary
    /// already has for the same reading is left to the system dictionary,
    /// whose part of speech and cost are more precise.
    pub(super) fn external_extras(&self, text: &str, out: &mut Vec<Extra>) {
        // Like the user dictionary, external dictionaries may hold personal
        // words, so private mode leaves them out.
        if self.private_mode() || !self.external_active.load(Relaxed) {
            return;
        }
        let external = self.external();
        if external.dicts().is_empty() {
            return;
        }
        for (pos, _) in text.char_indices() {
            for d in external.dicts() {
                d.common_prefix(&text[pos..], |l, w| {
                    let reading = &text[pos..pos + l];
                    if self
                        .dict
                        .lookup_entries(reading)
                        .any(|e| e.surface == w.surface)
                    {
                        return;
                    }
                    out.push(Extra {
                        start: pos,
                        end: pos + l,
                        lid: w.id,
                        rid: w.id,
                        cost: i32::from(w.cost),
                        surface: w.surface.to_owned(),
                        origin: Origin::External,
                    });
                });
            }
        }
    }

    /// Numbers read out in kana in `text` (さんぜん), as lattice extras in
    /// kanji (三千) and Arabic digits (3000, and 10万 for large values).
    pub(super) fn number_extras(&self, text: &str, out: &mut Vec<Extra>) {
        self.number_extras_in_context(text, "", out);
    }

    pub(super) fn number_extras_in_context(
        &self,
        text: &str,
        left_context: &str,
        out: &mut Vec<Extra>,
    ) {
        let Some((kanji_id, arabic_id)) = self.number_pos else {
            return;
        };
        let digits = |value: u64| value.to_string();
        let mut prefixes = Vec::new();
        for (pos, _) in text.char_indices() {
            crate::number::parse_prefixes_into(&text[pos..], &mut prefixes);
            for n in &prefixes {
                let (start, end) = (pos, pos + n.len);
                // A reading that is also an ordinary word (さんじゅう 三重)
                // is more often that word.
                let word = (end - start <= 3)
                    || self.dict.lookup_entries(&text[start..end]).any(|e| {
                        !e.surface.chars().all(|c| {
                            c.is_ascii_digit() || "〇一二三四五六七八九十百千万億兆".contains(c)
                        })
                    });
                // A trailing に is more often the particle (三重に重なる).
                let particle = text[..end].ends_with("に") && end - start > "に".len();
                let cost = NUMBER_COST
                    + if word { NUMBER_WORD_PENALTY } else { 0 }
                    + if particle { NUMBER_PARTICLE_PENALTY } else { 0 };
                let mut push = |lid: u16, cost: i32, surface: String| {
                    out.push(Extra {
                        start,
                        end,
                        lid,
                        rid: lid,
                        cost,
                        surface,
                        origin: Origin::Number,
                    });
                };
                // Multi-digit numbers (10, 50, 300, 2009) are overwhelmingly
                // written in Arabic digits in modern Japanese, while single
                // digits (一..九) and standalone round big units (一万, 一億, 一兆)
                // keep kanji as the primary form.
                let standalone_unit = start == 0
                    && end == text.len()
                    && matches!(n.value, 10_000 | 100_000_000 | 1_000_000_000_000);
                let arabic_extra = if n.value >= 10 {
                    if word { 700 } else { 610 }
                } else {
                    NUMBER_ARABIC_EXTRA
                };
                let kanji_extra = if n.value >= 10 && !standalone_unit {
                    800
                } else {
                    0
                };
                push(
                    kanji_id,
                    cost + kanji_extra,
                    crate::number::to_kanji(n.value),
                );
                // Prefer Arabic digits for regular multi-digit days after a month.
                let suffix = &text[end..];
                let day = (11..=31).contains(&n.value)
                    && suffix.starts_with("にち")
                    && (text[..start].ends_with("がつ")
                        || (start == 0 && left_context.ends_with('月')));
                let bonus = if day { 2000 } else { 0 };
                push(arabic_id, cost + arabic_extra - bonus, digits(n.value));
                if let Some(s) = crate::number::to_arabic_big(n.value) {
                    let big_extra = if standalone_unit {
                        arabic_extra
                    } else {
                        arabic_extra - 100
                    };
                    push(arabic_id, cost + big_extra, s);
                } else if (200..=900).contains(&n.value) && n.value % 100 == 0 {
                    push(
                        arabic_id,
                        cost + arabic_extra + 200,
                        format!("{}百", digits(n.value / 100)),
                    );
                } else if (2000..=9000).contains(&n.value) && n.value % 1000 == 0 {
                    push(
                        arabic_id,
                        cost + arabic_extra + 200,
                        format!("{}千", digits(n.value / 1000)),
                    );
                }
            }
        }
        // Irregular multi-digit Japanese calendar day readings (`14日`, `20日`, `24日`),
        // preventing `にじゅうよっか` from splitting into `20四日` and offering
        // `20日` / `二十日` after `月` (`さんがつはつか`).
        let day_pos = self.noun_pos;
        for &(reading, arabic, kanji, after_month_only) in &[
            ("じゅうよっか", "14日", "十四日", false),
            ("にじゅうよっか", "24日", "二十四日", false),
            ("はつか", "20日", "二十日", true),
        ] {
            for (start, _) in text.match_indices(reading) {
                let end = start + reading.len();
                let after_month = text[..start].ends_with("がつ");
                if after_month_only && !after_month && !(start == 0 && end == text.len()) {
                    continue;
                }
                let base_cost = if after_month { 2400 } else { 2700 };
                out.push(Extra {
                    start,
                    end,
                    lid: day_pos,
                    rid: day_pos,
                    cost: base_cost,
                    surface: arabic.to_owned(),
                    origin: Origin::Number,
                });
                out.push(Extra {
                    start,
                    end,
                    lid: day_pos,
                    rid: day_pos,
                    cost: base_cost + 200,
                    surface: kanji.to_owned(),
                    origin: Origin::Number,
                });
            }
        }
    }

    /// Returns an Arabic-digit variant (`"1人"`, `"2個"`, ...) when `surface`
    /// consists of a single kanji digit (`一`..`九`) followed by a common counter.
    /// Backed by a static table so lattice construction needs neither a second
    /// FST walk nor per-node string allocations.
    #[inline]
    pub(super) fn counter_variant(surface: &str) -> Option<&'static str> {
        let len = surface.len();
        if !(6..=9).contains(&len) {
            return None;
        }
        let mut chars = surface.chars();
        let digit_idx = match chars.next()? {
            '一' => 0,
            '二' => 1,
            '三' => 2,
            '四' => 3,
            '五' => 4,
            '六' => 5,
            '七' => 6,
            '八' => 7,
            '九' => 8,
            _ => return None,
        };
        let rest = chars.as_str();
        const COUNTERS: [&str; 75] = [
            "人", "個", "本", "枚", "冊", "台", "回", "階", "年", "月", "日", "時", "分", "秒",
            "円", "歳", "才", "票", "位", "番", "件", "名", "つ", "度", "軒", "匹", "頭", "羽",
            "杯", "脚", "組", "点", "社", "校", "駅", "曲", "話", "章", "行", "列", "面", "勝",
            "敗", "倍", "割", "歩", "泊", "巻", "着", "足", "丁", "粒", "袋", "箱", "缶", "瓶",
            "皿", "玉", "つ目", "基", "隻", "機", "両", "種", "期", "版", "型", "層", "条", "項",
            "節", "段", "級", "号", "区",
        ];
        let counter_idx = match rest {
            "人" => 0,
            "個" => 1,
            "本" => 2,
            "枚" => 3,
            "冊" => 4,
            "台" => 5,
            "回" => 6,
            "階" => 7,
            "年" => 8,
            "月" => 9,
            "日" => 10,
            "時" => 11,
            "分" => 12,
            "秒" => 13,
            "円" => 14,
            "歳" => 15,
            "才" => 16,
            "票" => 17,
            "位" => 18,
            "番" => 19,
            "件" => 20,
            "名" => 21,
            "つ" => 22,
            "度" => 23,
            "軒" => 24,
            "匹" => 25,
            "頭" => 26,
            "羽" => 27,
            "杯" => 28,
            "脚" => 29,
            "組" => 30,
            "点" => 31,
            "社" => 32,
            "校" => 33,
            "駅" => 34,
            "曲" => 35,
            "話" => 36,
            "章" => 37,
            "行" => 38,
            "列" => 39,
            "面" => 40,
            "勝" => 41,
            "敗" => 42,
            "倍" => 43,
            "割" => 44,
            "歩" => 45,
            "泊" => 46,
            "巻" => 47,
            "着" => 48,
            "足" => 49,
            "丁" => 50,
            "粒" => 51,
            "袋" => 52,
            "箱" => 53,
            "缶" => 54,
            "瓶" => 55,
            "皿" => 56,
            "玉" => 57,
            "つ目" => 58,
            "基" => 59,
            "隻" => 60,
            "機" => 61,
            "両" => 62,
            "種" => 63,
            "期" => 64,
            "版" => 65,
            "型" => 66,
            "層" => 67,
            "条" => 68,
            "項" => 69,
            "節" => 70,
            "段" => 71,
            "級" => 72,
            "号" => 73,
            "区" => 74,
            _ => return None,
        };
        struct CounterTable {
            arena: Box<str>,
            offs: Box<[u16]>,
        }
        static TABLE: std::sync::OnceLock<CounterTable> = std::sync::OnceLock::new();
        let table = TABLE.get_or_init(|| {
            let count = 9 * COUNTERS.len();
            let mut arena = String::with_capacity(count * 5);
            let mut offs = Vec::with_capacity(count + 1);
            for d in '1'..='9' {
                for c in COUNTERS {
                    offs.push(arena.len() as u16);
                    arena.push(d);
                    arena.push_str(c);
                }
            }
            offs.push(arena.len() as u16);
            CounterTable {
                arena: arena.into_boxed_str(),
                offs: offs.into_boxed_slice(),
            }
        });
        let idx = digit_idx * COUNTERS.len() + counter_idx;
        Some(&table.arena[table.offs[idx] as usize..table.offs[idx + 1] as usize])
    }

    /// Every extra lattice word for `text` in `left_context`: learned and user
    /// dictionary words, numbers, spellings, and colloquial endings.
    pub(super) fn extras_in_context(&self, text: &str, left_context: &str) -> Vec<Extra> {
        let out = self.mutable_extras(text);
        self.append_system_extras(text, left_context, out)
    }

    pub(super) fn mutable_extras(&self, text: &str) -> Vec<Extra> {
        let mut out = self.learned_extras(text);
        self.user_extras(text, &mut out);
        self.external_extras(text, &mut out);
        out
    }

    pub(super) fn append_system_extras(
        &self,
        text: &str,
        left_context: &str,
        mut out: Vec<Extra>,
    ) -> Vec<Extra> {
        self.number_extras_in_context(text, left_context, &mut out);
        self.spelling_extras(text, &mut out);
        self.long_vowel_extras(text, &mut out);
        self.release_phrase_extra(text, &mut out);
        self.greeting_extra(text, &mut out);
        self.honorific_extras(text, left_context, &mut out);
        self.surname_extras(text, &mut out);
        self.colloquial_ending_extra(text, &mut out);
        for (start, reading, reference) in casual_phrases(text) {
            self.casual_phrase_extra(start, reading, reference, &mut out);
        }
        out
    }

    /// Colloquial lengthened sentence-ending particles (`来るわぁ`, `行くさー`,
    /// `着くさぁ`, `いいなぁ`). Without this, the trailing small vowel or `ー`
    /// becomes an unknown-noun node (`名詞,一般`), which penalizes `終助詞` and
    /// merges the verb stem + particle into an unrelated noun (`戦ー`, `尽くさぁ`).
    fn colloquial_ending_extra(&self, text: &str, out: &mut Vec<Extra>) {
        if self.ending_particles.is_empty() {
            return;
        }
        let body = text.trim_end_matches(['！', '？', '。', '、', '，', '．', '…', '!', '?']);
        for &(lengthened, lid, rid, base_cost) in &self.ending_particles {
            if body.len() > lengthened.len() && body.ends_with(lengthened) {
                let start = body.len() - lengthened.len();
                out.push(Extra {
                    start,
                    end: body.len(),
                    lid,
                    rid,
                    cost: i32::from(base_cost) + 700,
                    surface: lengthened.to_owned(),
                    origin: Origin::ColloquialEnding,
                });
                break;
            }
        }
    }

    fn casual_phrase_extra(
        &self,
        start: usize,
        reading: &str,
        reference: &str,
        out: &mut Vec<Extra>,
    ) {
        let end = start + reading.len();
        // A registered or learned spelling can override the default.
        if out.iter().any(|entry| {
            entry.start < end
                && start < entry.end
                && matches!(entry.origin, Origin::Learned | Origin::User)
        }) {
            return;
        }
        let Some(word) = self
            .dict
            .lookup_entries(reference)
            .filter(|entry| entry.surface == reference)
            .min_by_key(|entry| entry.cost)
        else {
            return;
        };
        out.push(Extra {
            start,
            end,
            lid: word.lid,
            rid: word.rid,
            cost: i32::from(word.cost).min(1500),
            surface: reading.into(),
            origin: Origin::CasualPhrase,
        });
    }

    fn greeting_extra(&self, text: &str, out: &mut Vec<Extra>) {
        let Some((reading, surface)) = [("こんにちわ", "こんにちは"), ("こんばんわ", "こんばんは")]
            .into_iter()
            .find(|(reading, _)| {
                text.strip_prefix(reading).is_some_and(|rest| {
                    rest.is_empty() || rest.starts_with(['、', '。', '，', '．', '！', '？', '…'])
                })
            })
        else {
            return;
        };
        // Borrow the dictionary's POS and prefer the standard spelling over
        // the phonetic one. The original reading remains a candidate.
        let standard = self
            .dict
            .lookup_entries(surface)
            .filter(|entry| entry.surface == surface)
            .min_by_key(|entry| entry.cost);
        if let Some(entry) = standard {
            out.push(Extra {
                start: 0,
                end: reading.len(),
                lid: entry.lid,
                rid: entry.rid,
                cost: i32::from(entry.cost) - 700,
                surface: surface.to_owned(),
                origin: Origin::Greeting,
            });
        }
    }

    // A title immediately following a name helps distinguish surnames
    // from common homophones. Keep the suffix as a separate editable word.
    fn surname_extras(&self, text: &str, out: &mut Vec<Extra>) {
        let Some((family, _)) = self.full_name_pos else {
            return;
        };
        for title in ["さん", "さま", "くん", "ちゃん", "せんせい"] {
            for (end, _) in text.match_indices(title) {
                let after = &text[end + title.len()..];
                // Do not infer a title from the start of a longer word.
                if !after.is_empty()
                    && !after.starts_with([
                        'は', 'が', 'を', 'に', 'と', 'の', 'へ', 'も', 'で', '、', '。', '？',
                        '！', ' ', '　',
                    ])
                {
                    continue;
                }
                for (start, _) in text[..end].char_indices().rev().take(8).skip(2) {
                    if start != 0
                        && !text[..start].ends_with([
                            'は', 'が', 'を', 'に', 'と', 'の', 'へ', 'も', 'で', '、', '。', '「',
                            ' ', '　',
                        ])
                    {
                        continue;
                    }
                    // A registered or learned spelling already resolves the
                    // ambiguity. Also protect longer personal dictionary words.
                    if out.iter().any(|x| {
                        x.start < end
                            && start < x.end
                            && matches!(x.origin, Origin::User | Origin::Learned | Origin::External)
                    }) {
                        continue;
                    }
                    if let Some(entry) = self.dict.lookup_entries(&text[start..end]).find(|e| {
                        e.lid == family
                            && e.rid == family
                            && e.surface.chars().all(|c| matches!(c, '一'..='鿿' | '々'))
                    }) {
                        out.push(Extra {
                            start,
                            end,
                            lid: family,
                            rid: family,
                            cost: i32::from(entry.cost) - 1400,
                            surface: entry.surface.to_owned(),
                            origin: Origin::Honorific,
                        });
                    }
                }
            }
        }
    }

    // The honorific in 御縁 is commonly written in kana. Prefer it
    // after a modifier of 縁, leaving amounts and medical 誤嚥 intact.
    fn honorific_extras(&self, text: &str, left_context: &str, out: &mut Vec<Extra>) {
        for (start, reading) in text.match_indices("ごえん") {
            let before = if start == 0 {
                left_context
            } else {
                &text[..start]
            };
            if ![
                "いい",
                "よい",
                "良い",
                "よき",
                "良き",
                "ふしぎな",
                "不思議な",
                "すてきな",
                "素敵な",
                "ありがたい",
                "こんな",
                "どんな",
                "なにかの",
                "何かの",
            ]
            .iter()
            .any(|s| before.ends_with(s))
            {
                continue;
            }
            if let Some(entry) = self
                .dict
                .lookup_entries(reading)
                .find(|e| e.surface == "御縁")
            {
                out.push(Extra {
                    start,
                    end: start + reading.len(),
                    lid: entry.lid,
                    rid: entry.rid,
                    cost: i32::from(entry.cost) - 2600,
                    surface: "ご縁".to_owned(),
                    origin: Origin::Honorific,
                });
            }
        }
    }

    // A single contracted digit before a counter is not a standalone
    // number ("いっ" also begins many verbs). Offer the complete form
    // only in expanded lists, without replacing words like 発展.
    pub(super) fn contracted_counter_extras(&self, reading: &str, out: &mut Vec<Extra>) {
        let Some((_, arabic_id)) = self.number_pos else {
            return;
        };
        let Some((digit, rest)) = [('1', "いっ"), ('6', "ろっ"), ('8', "はっ")]
            .into_iter()
            .find_map(|(d, k)| reading.strip_prefix(k).map(|r| (d, r)))
        else {
            return;
        };
        let suffix = match rest {
            "ぴょう" => "票",
            "ぽん" => "本",
            "ぴき" => "匹",
            "ぱい" => "杯",
            "ぷん" => "分",
            "こ" => "個",
            "かい" => "回",
            "けん" => "件",
            "てん" if digit != '6' => "点",
            "さつ" if digit != '6' => "冊",
            "とう" if digit != '6' => "頭",
            _ => return,
        };
        out.push(Extra {
            start: 0,
            end: reading.len(),
            lid: arabic_id,
            rid: self.noun_pos,
            cost: 9500,
            surface: format!("{digit}{suffix}"),
            origin: Origin::Number,
        });
    }

    fn release_phrase_extra(&self, text: &str, out: &mut Vec<Extra>) {
        let Some((start, end)) = release_phrase::span(text) else {
            return;
        };
        if let Some((lid, rid)) = self.release_phrase_pos {
            out.push(Extra {
                start,
                end,
                lid,
                rid,
                // Lower than the uncontracted path through 出 + た + ね.
                cost: 1800,
                surface: release_phrase::SURFACE.into(),
                origin: Origin::ReleasePhrase,
            });
        }
    }

    /// Colloquial long vowels kept in hiragana. A katakana dictionary word
    /// with ー (チョーダイ) whose reading, with ー spelled out, is a much
    /// more common hiragana word (ちょうだい) is offered in hiragana too
    /// (ちょーだい), a little ahead of the katakana. Loanwords keep their
    /// katakana: ホール is more common than ほうる.
    pub(super) fn long_vowel_extras(&self, text: &str, out: &mut Vec<Extra>) {
        const MAX_LONG_VOWEL_LEAD_BYTES: usize = 36;
        let Some(last_mark) = text.rfind('ー') else {
            return;
        };
        let marks: Vec<usize> = text.match_indices('ー').map(|(i, _)| i).collect();
        let mut mark_cursor = 0usize;
        let mut katakana: Vec<(usize, u16, u16, i32)> = Vec::new();
        let mut expected = String::new();
        for (pos, _) in text[..last_mark + 'ー'.len_utf8()].char_indices() {
            while mark_cursor < marks.len() && marks[mark_cursor] < pos {
                mark_cursor += 1;
            }
            let Some(&next_mark) = marks.get(mark_cursor) else {
                break;
            };
            // Skip positions too far before the next `ー` to start a single
            // katakana dictionary word containing `ー`.
            if next_mark - pos > MAX_LONG_VOWEL_LEAD_BYTES {
                continue;
            }
            let min_len_with_mark = next_mark - pos + 'ー'.len_utf8();
            katakana.clear();
            let mut checked_len = 0;
            self.dict.common_prefix_lazy(&text[pos..], |l, e| {
                if l < min_len_with_mark || e.surface_len() != l {
                    return;
                }
                if l != checked_len {
                    checked_len = l;
                    expected.clear();
                    for ch in text[pos..pos + l].chars() {
                        expected.push(match ch {
                            'ぁ'..='ゖ' => char::from_u32(u32::from(ch) + 0x60).unwrap_or(ch),
                            _ => ch,
                        });
                    }
                }
                if e.surface_bytes() == expected.as_bytes() {
                    katakana.push((l, e.lid, e.rid, i32::from(e.cost)));
                }
            });
            for words in katakana.chunk_by(|a, b| a.0 == b.0) {
                let l = words[0].0;
                let reading = &text[pos..pos + l];
                // Against the most common katakana word (シーン, not a rare
                // シーン with another part of speech).
                let least = words.iter().map(|word| word.3).min().unwrap();
                let hiragana = spelled_out(reading).iter().any(|r| {
                    self.dict
                        .lookup_entries(r)
                        .any(|h| h.surface == r && i32::from(h.cost) + LONG_VOWEL_MARGIN < least)
                });
                if !hiragana {
                    continue;
                }
                for &(_, lid, rid, cost) in words {
                    out.push(Extra {
                        start: pos,
                        end: pos + l,
                        lid,
                        rid,
                        cost: cost - LONG_VOWEL_BONUS,
                        surface: reading.to_string(),
                        origin: Origin::LongVowel,
                    });
                }
            }
        }
    }

    /// English words typed by their spelling in `text` (ぎてゅb), as
    /// lattice extras with that spelling (GitHub).
    pub(super) fn spelling_extras(&self, text: &str, out: &mut Vec<Extra>) {
        let id = self.noun_pos;
        for (start, end, spelling) in crate::english::marked_spelling_matches(text) {
            out.push(Extra {
                start,
                end,
                lid: id,
                rid: id,
                cost: SPELLING_COST,
                surface: spelling.to_owned(),
                origin: Origin::Spelling,
            });
        }
        // Spellings typed as romaji (ime reads いめ), at the start only, or
        // anywhere when no Japanese word starts like them (nvidia reads
        // んゔぃぢあ).
        let push_spelling = |start: usize, reading: &str, spelling: &str, out: &mut Vec<Extra>| {
            let end = start + reading.len();
            out.push(Extra {
                start,
                end,
                lid: id,
                rid: id,
                cost: SPELLING_COST,
                surface: spelling.to_string(),
                origin: Origin::Spelling,
            });
            self.n_row_after(spelling, reading, &text[end..], end, out);
        };
        // Pre-partition kana-spelled readings once by leading hiragana codepoint
        // (`0x3041..=0x3096`) so pure-hiragana sentences check all `anywhere`
        // and `start_only` entries in one O(len) pass instead of dozens of
        // full-string `match_indices` scans.
        const HIRA_BASE: usize = 0x3041;
        const HIRA_SLOTS: usize = 0x3096 - 0x3041 + 1;
        struct KanaSpelledIndex {
            anywhere_by_hira: [Vec<(&'static str, &'static str)>; HIRA_SLOTS],
            anywhere_other: Vec<(&'static str, &'static str)>,
            start_by_hira: [Vec<(&'static str, &'static str)>; HIRA_SLOTS],
            start_other: Vec<(&'static str, &'static str)>,
        }
        static KANA_SPELLED: std::sync::OnceLock<KanaSpelledIndex> = std::sync::OnceLock::new();
        let kana_index = KANA_SPELLED.get_or_init(|| {
            let mut anywhere_by_hira: [Vec<(&'static str, &'static str)>; HIRA_SLOTS] =
                std::array::from_fn(|_| Vec::new());
            let mut anywhere_other = Vec::new();
            let mut start_by_hira: [Vec<(&'static str, &'static str)>; HIRA_SLOTS] =
                std::array::from_fn(|_| Vec::new());
            let mut start_other = Vec::new();
            for (reading, spelling) in crate::english::kana_spelled_readings() {
                let is_anywhere = *spelling == "issue"
                    || reading
                        .starts_with(['ん', 'ぁ', 'ぃ', 'ぅ', 'ぇ', 'ぉ', 'っ', 'ゃ', 'ゅ', 'ょ']);
                let Some(first) = reading.chars().next() else {
                    continue;
                };
                let slot = (first as usize).wrapping_sub(HIRA_BASE);
                if is_anywhere {
                    if slot < HIRA_SLOTS {
                        anywhere_by_hira[slot].push((reading.as_str(), *spelling));
                    } else {
                        anywhere_other.push((reading.as_str(), *spelling));
                    }
                } else if slot < HIRA_SLOTS {
                    start_by_hira[slot].push((reading.as_str(), *spelling));
                } else {
                    start_other.push((reading.as_str(), *spelling));
                }
            }
            for &(reading, spelling) in &[
                ("ふぃぇ", "file"),
                ("ぃね", "LINE"),
                ("ぴっざ", "pizza"),
                ("じゃゔぁ", "Java"),
                ("うぃふぃ", "Wi-Fi"),
            ] {
                let first = reading.chars().next().unwrap();
                anywhere_by_hira[(first as usize) - HIRA_BASE].push((reading, spelling));
            }
            KanaSpelledIndex {
                anywhere_by_hira,
                anywhere_other,
                start_by_hira,
                start_other,
            }
        });
        for (pos, ch) in text.char_indices() {
            let slot = (ch as usize).wrapping_sub(HIRA_BASE);
            if pos == 0 {
                if slot < HIRA_SLOTS {
                    for &(reading, spelling) in &kana_index.start_by_hira[slot] {
                        if text.starts_with(reading) {
                            push_spelling(0, reading, spelling, out);
                        }
                    }
                } else {
                    for &(reading, spelling) in &kana_index.start_other {
                        if text.starts_with(reading) {
                            push_spelling(0, reading, spelling, out);
                        }
                    }
                }
            }
            if slot < HIRA_SLOTS {
                let entries = &kana_index.anywhere_by_hira[slot];
                if !entries.is_empty() {
                    let rest = &text[pos..];
                    for &(reading, spelling) in entries {
                        if rest.starts_with(reading) {
                            push_spelling(pos, reading, spelling, out);
                        }
                    }
                }
            }
            // `iPad` + `で`/`だ`/`ど` reads `いぱっで`/`いぱっだ`/`いぱっど`.
            if ch == 'い' && text[pos..].starts_with("いぱっ") {
                let end = pos + "いぱっ".len();
                if text[end..].starts_with(['で', 'だ', 'ど']) {
                    out.push(Extra {
                        start: pos,
                        end,
                        lid: id,
                        rid: id,
                        cost: SPELLING_COST,
                        surface: "iPad".to_string(),
                        origin: Origin::Spelling,
                    });
                }
            }
        }
        for &(reading, spelling) in &kana_index.anywhere_other {
            for (start, _) in text.match_indices(reading) {
                push_spelling(start, reading, spelling, out);
            }
        }
        // Handle English words whose final consonant merged into a following
        // Japanese particle in romaji:
        // - `s` + `ha` -> `しゃ` (newsha -> ねwしゃ -> news + は)
        // - `c` + `ha` -> `ちゃ` (pcha -> pちゃ -> PC + は)
        // - `x` + `n{a,i,u,e,o}` -> `ん{あ,い,う,え,お}` (linuxno -> ぃぬんお -> Linux + の)
        self.merged_particle_spellings(text, id, out);
        if !text.bytes().any(|b| b.is_ascii_alphabetic()) {
            return;
        }
        let bundled = crate::english::romaji_reading_index();
        for (start, _) in text.char_indices() {
            let rest = &text[start..];
            let mut has_ascii = false;
            for (i, c) in rest.char_indices() {
                let len = i + c.len_utf8();
                if len > bundled.max_len {
                    break;
                }
                if c.is_ascii_alphabetic() {
                    has_ascii = true;
                }
                if !has_ascii {
                    continue;
                }
                for &(reading, spelling) in bundled.lookup_all(&rest[..len]) {
                    let end = start + len;
                    out.push(Extra {
                        start,
                        end,
                        lid: id,
                        rid: id,
                        cost: SPELLING_COST,
                        surface: spelling.to_string(),
                        origin: Origin::Spelling,
                    });
                    self.n_row_after(spelling, reading, &text[end..], end, out);
                }
            }
        }
        if !self.english_words_enabled() {
            return;
        }
        if !self.private_mode() {
            for (reading, word) in self.typed.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                for (start, _) in text.match_indices(reading.as_str()) {
                    out.push(Extra {
                        start,
                        end: start + reading.len(),
                        lid: id,
                        rid: id,
                        cost: SPELLING_COST + 200,
                        surface: word.clone(),
                        origin: Origin::Spelling,
                    });
                }
            }
        }
        // Common English words ("kinoutestwo" reads きのうてstを).
        let index = crate::english::word_index();
        for (start, _) in text.char_indices() {
            let rest = &text[start..];
            let mut has_ascii = false;
            for (i, c) in rest.char_indices() {
                let end = i + c.len_utf8();
                if end > index.max_len {
                    break;
                }
                if c.is_ascii_alphabetic() {
                    has_ascii = true;
                }
                if !has_ascii {
                    continue;
                }
                if let Some(word) = index.get(&rest[..end]) {
                    // The loanword first when there is one (ベスト, then best).
                    let loanword = self.loanword(word);
                    let english_cost = WORD_LIST_COST
                        + if loanword.is_some() {
                            LOANWORD_MARGIN
                        } else {
                            0
                        };
                    if let Some((surface, lid, rid)) = loanword {
                        out.push(Extra {
                            start,
                            end: start + end,
                            lid,
                            rid,
                            cost: WORD_LIST_COST,
                            surface,
                            origin: Origin::Spelling,
                        });
                    }
                    out.push(Extra {
                        start,
                        end: start + end,
                        lid: id,
                        rid: id,
                        cost: english_cost,
                        surface: word.to_string(),
                        origin: Origin::Spelling,
                    });
                    self.n_row_after(word, &rest[..end], &rest[end..], start + end, out);
                }
            }
        }
    }

    /// Matches English spellings whose final `s`/`c`/`x` merged into the
    /// following Japanese particle (`は` via `sha`/`cha`, or `な/に/ぬ/ね/の`
    /// via `xn` -> `ん`).
    fn merged_particle_spellings(&self, text: &str, noun_id: u16, out: &mut Vec<Extra>) {
        if !text.contains(['し', 'ち', 'ん']) {
            return;
        }
        let romaji = crate::english::romaji_reading_index();
        let lookup_spelling = |cand: &str| -> Option<(&'static str, i32)> {
            if let Some(spelling) = romaji.get(cand) {
                return Some((spelling, SPELLING_COST));
            }
            if self.english_words_enabled()
                && let Some(word) = crate::english::word_index().get(cand)
            {
                return Some((word, WORD_LIST_COST));
            }
            None
        };
        let push_particle = |at: usize, len: usize, kana: &str, out: &mut Vec<Extra>| {
            for e in self.dict.lookup_entries(kana).filter(|e| e.surface == kana) {
                out.push(Extra {
                    start: at,
                    end: at + len,
                    lid: e.lid,
                    rid: e.rid,
                    cost: i32::from(e.cost),
                    surface: kana.to_string(),
                    origin: Origin::Spelling,
                });
            }
        };
        let max_stem = crate::english::word_index().max_len.max(32);
        let mut probe = String::new();

        for (merged, suffix_ch) in [("しゃ", 's'), ("ちゃ", 'c')] {
            if !text.contains(merged) {
                continue;
            }
            for (pos, _) in text.match_indices(merged) {
                if pos == 0 {
                    continue;
                }
                let prefix = &text[..pos];
                for (start, _) in prefix.char_indices().rev() {
                    if pos - start > max_stem {
                        break;
                    }
                    probe.clear();
                    probe.push_str(&prefix[start..]);
                    probe.push(suffix_ch);
                    if let Some((spelling, cost)) = lookup_spelling(&probe) {
                        out.push(Extra {
                            start,
                            end: pos,
                            lid: noun_id,
                            rid: noun_id,
                            cost,
                            surface: spelling.to_string(),
                            origin: Origin::Spelling,
                        });
                        push_particle(pos, merged.len(), "は", out);
                    }
                }
            }
        }

        if text.contains('ん') {
            for (pos, _) in text.match_indices('ん') {
                if pos == 0 {
                    continue;
                }
                let after = &text[pos + 'ん'.len_utf8()..];
                let Some(vowel) = after.chars().next() else {
                    continue;
                };
                let Some(vi) = "あいうえお".chars().position(|v| v == vowel) else {
                    continue;
                };
                let particle = ["な", "に", "ぬ", "ね", "の"][vi];
                let prefix = &text[..pos];
                for (start, _) in prefix.char_indices().rev() {
                    if pos - start > max_stem {
                        break;
                    }
                    probe.clear();
                    probe.push_str(&prefix[start..]);
                    probe.push('x');
                    if let Some((spelling, cost)) = lookup_spelling(&probe) {
                        out.push(Extra {
                            start,
                            end: pos,
                            lid: noun_id,
                            rid: noun_id,
                            cost,
                            surface: spelling.to_string(),
                            origin: Origin::Spelling,
                        });
                        push_particle(pos, 'ん'.len_utf8() + vowel.len_utf8(), particle, out);
                    }
                }
            }
        }
    }

    /// After a word ending in n, "nn" reads ん: "pythonno" is ぴyてょんお,
    /// not Python + の. Lets the vowel after such a word read as the n-row
    /// kana (お -> の) when it is a dictionary word spelled in kana.
    fn n_row_after(&self, word: &str, reading: &str, next: &str, at: usize, out: &mut Vec<Extra>) {
        if !word.ends_with(['n', 'N']) || !reading.ends_with('ん') {
            return;
        }
        let Some(vowel) = next.chars().next() else {
            return;
        };
        let Some(i) = "あいうえお".chars().position(|v| v == vowel) else {
            return;
        };
        let kana = "なにぬねの".chars().nth(i).unwrap_or('の').to_string();
        for e in self
            .dict
            .lookup_entries(&kana)
            .filter(|e| e.surface == kana)
        {
            out.push(Extra {
                start: at,
                end: at + vowel.len_utf8(),
                lid: e.lid,
                rid: e.rid,
                cost: i32::from(e.cost),
                surface: kana.clone(),
                origin: Origin::Spelling,
            });
        }
    }

    /// The common katakana loanword for an English word (best -> ベスト),
    /// with its POS ids, when katakana is preferred: a guessed reading whose
    /// katakana is a dictionary word. Rare dictionary words are left out;
    /// most of them are wrong guesses (game -> ガメ).
    fn loanword(&self, word: &str) -> Option<(String, u16, u16)> {
        if !self.katakana_on.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        for reading in crate::english::loanword_readings(word) {
            if reading.chars().count() < 3 {
                continue;
            }
            let kata = crate::romaji::to_katakana(&reading);
            let best = self
                .dict
                .lookup_entries(&reading)
                .filter(|e| e.surface == kata && i32::from(e.cost) <= LOANWORD_MAX_COST)
                .min_by_key(|e| e.cost);
            if let Some(e) = best {
                return Some((kata, e.lid, e.rid));
            }
        }
        None
    }

    /// The loanword for an English word typed whole, if it has one.
    pub fn loanword_for(&self, word: &str) -> Option<String> {
        if !self.english_words_enabled() {
            return None;
        }
        let reading = crate::romaji::to_hiragana(&word.to_ascii_lowercase());
        crate::english::word_index()
            .get(&reading)
            .filter(|w| w.eq_ignore_ascii_case(word))?;
        self.loanword(word).map(|(k, ..)| k)
    }

    /// Turns the English word list on or off (bundled spellings stay), and
    /// whether a listed word shows as its katakana loanword first.
    /// Learned words that occur in the reading, as lattice extras.
    fn learned_extras(&self, text: &str) -> Vec<Extra> {
        if !self.learning_enabled() || !self.history_active.load(Relaxed) {
            return Vec::new();
        }
        let mut h = self.history();
        h.reload_if_stale();
        self.learned_extras_from(text, &h)
    }

    pub(super) fn learned_extras_from(&self, text: &str, h: &UserHistory) -> Vec<Extra> {
        let mut out = Vec::new();
        let mut hits = Vec::new();
        self.learned_extras_into(text, h, &mut out, &mut hits);
        out
    }

    pub(super) fn learned_extras_into<'a>(
        &self,
        text: &str,
        h: &'a UserHistory,
        out: &mut Vec<Extra>,
        hits: &mut Vec<(usize, &'a crate::learning::Learned)>,
    ) {
        // Lock the user dictionary at most once per conversion instead of on
        // every learned prefix hit.
        let user_dict =
            (!h.is_empty() && !self.private_mode() && self.user_dict_active.load(Relaxed))
                .then(|| self.user_dict());
        self.learned_extras_with_user_dict(text, h, user_dict.as_deref(), out, hits);
    }

    pub(super) fn learned_extras_with_user_dict<'a>(
        &self,
        text: &str,
        h: &'a UserHistory,
        user_dict: Option<&crate::user_dict::UserDictionary>,
        out: &mut Vec<Extra>,
        hits: &mut Vec<(usize, &'a crate::learning::Learned)>,
    ) {
        out.clear();
        if h.is_empty() {
            return;
        }
        let is_abbr = |reading: &str, surface: &str| {
            user_dict.is_some_and(|u| {
                u.lookup(reading)
                    .any(|w| w.surface == surface && crate::user_dict::is_abbreviation(&w.pos))
            })
        };
        let pos_count = self.dict.pos_count();
        let current_pos = |id: u16| {
            if usize::from(id) < pos_count {
                id
            } else {
                self.noun_pos
            }
        };
        let mut pos_costs: Vec<(u16, u16, i32)> = Vec::new();
        for (pos, _) in text.char_indices() {
            hits.clear();
            h.common_prefix(&text[pos..], |l, e| hits.push((l, e)));
            if hits.is_empty() {
                continue;
            }
            // A learned word does not split a longer non-noun dictionary word
            // typed at the same place: たま -> 多摩 must not turn たまにする
            // into 多摩にする. Longer nouns (上二ケ, 京野) are mostly rare names.
            let mut longest = 0;
            self.dict
                .common_prefix_costs_after(&text[pos..], 0, |l, lid, _, _| {
                    // Dictionaries without POS features keep the old behavior.
                    if self.dict.is_known_non_noun(lid) {
                        longest = longest.max(l);
                    }
                });
            hits.retain(|&(l, e)| !is_abbr(&text[pos..pos + l], &e.surface));
            let mut idx = 0;
            while idx < hits.len() {
                let l = hits[idx].0;
                let mut end_idx = idx + 1;
                while end_idx < hits.len() && hits[end_idx].0 == l {
                    end_idx += 1;
                }
                let same_len_count = end_idx - idx;
                for (rank, &(_, e)) in hits[idx..end_idx].iter().enumerate() {
                    let recency = if same_len_count >= 2 {
                        match rank {
                            0 => 250.0,
                            1 => 100.0,
                            _ => 0.0,
                        }
                    } else {
                        0.0
                    };
                    let bonus = if l < longest {
                        0.0
                    } else {
                        1500.0 + 300.0 * (1.0 + e.count as f32).ln() + recency
                    };
                    let learned_cost = |dict_cost: i32| {
                        // Keep rare words competitive while preserving relative
                        // dictionary frequency between learned homophones.
                        let base = if dict_cost <= 4000 {
                            dict_cost
                        } else {
                            4000 + (dict_cost - 4000) / 8
                        };
                        (base as f32 - bonus).max(-4000.0) as i32
                    };
                    pos_costs.clear();
                    for d in self
                        .dict
                        .lookup_entries(&text[pos..pos + l])
                        .filter(|d| d.surface == e.surface)
                    {
                        let c = i32::from(d.cost);
                        if let Some(existing) = pos_costs
                            .iter_mut()
                            .find(|(lid, rid, _)| *lid == d.lid && *rid == d.rid)
                        {
                            existing.2 = existing.2.min(c);
                        } else {
                            pos_costs.push((d.lid, d.rid, c));
                        }
                    }
                    if pos_costs.is_empty() {
                        out.push(Extra {
                            start: pos,
                            end: pos + l,
                            lid: current_pos(e.lid),
                            rid: current_pos(e.rid),
                            cost: learned_cost(4000),
                            surface: e.surface.clone(),
                            origin: Origin::Learned,
                        });
                    } else {
                        let stored = (current_pos(e.lid), current_pos(e.rid));
                        let min_cost = pos_costs.iter().map(|&(_, _, c)| c).min().unwrap_or(4000);
                        if !pos_costs.iter().any(|&(lid, rid, _)| (lid, rid) == stored) {
                            pos_costs.push((stored.0, stored.1, min_cost));
                        }
                        for &(lid, rid, dict_cost) in &pos_costs {
                            out.push(Extra {
                                start: pos,
                                end: pos + l,
                                lid,
                                rid,
                                cost: learned_cost(dict_cost),
                                surface: e.surface.clone(),
                                origin: Origin::Learned,
                            });
                        }
                    }
                }
                idx = end_idx;
            }
        }
    }
}
