//! Bunsetsu segmentation: splitting converted words into the phrases the user edits.

use crate::converter::{Conversion, Converter, Segment, Word};
use crate::dict::{
    META_CLASS_MASK, META_DOUSHI, META_DOUSHI_JIRITSU, META_DOUSHI_RENYOU, META_FUKUSHI_KANOU,
    META_JOSHI, META_KEIYODOSHI_GOKAN, META_KEIYOUSHI, META_NOUN_HIJIRITSU, META_SAHEN_SETSUZOKU,
    PosClass,
};

use super::{ascii_hyphens, kanji_or_katakana};

impl Converter {
    /// Recover the clause boundary hidden inside dictionary entries such as
    /// 見に行く. Only split when both verb forms independently exist in the
    /// dictionary and their readings and surfaces match the compound exactly.
    pub(super) fn split_motion_compound(&self, word: &Word) -> Option<Vec<Word>> {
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
        // 間に合う is one inflected verb. Re-parsing its に as a case
        // particle would let the user edit 間に separately from 合う.
        if w.surface.starts_with("間に合") && w.reading.starts_with("まにあ") {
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
    pub(in crate::converter) fn segment(
        &self,
        mut words: Vec<Word>,
        boundaries: &[usize],
    ) -> Vec<Segment> {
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
        let mut group_len = 0;
        let mut reading_len = 0;
        let mut surface_len = 0;
        for (i, w) in words.iter().enumerate() {
            let meta = self.dict.pos_meta_bits(w.lid);
            let mut class = PosClass::from_u8((meta & META_CLASS_MASK) as u8);
            // Dependent の, ん and auxiliary みたい attach to the predicate.
            if (meta & META_NOUN_HIJIRITSU) != 0
                && matches!(w.surface.as_str(), "の" | "ん" | "みたい")
            {
                class = PosClass::Functional;
            }
            // Some inflections of auxiliary verbs are tagged independent.
            // Require the linking particle, not just a matching word ending.
            if group_len > 0 && class == PosClass::Content {
                let prev = &words[i - 1];
                if self.dict.pos_meta_bits(prev.lid) & (META_JOSHI | crate::dict::META_KAKUJOSHI)
                    == META_JOSHI
                    && matches!(
                        (prev.surface.as_str(), w.surface.as_str()),
                        (
                            "て" | "で",
                            "いただけ" | "いただける" | "いただき" | "いただく" | "いただい"
                        ) | ("かも", "しれ" | "しれない" | "しれません")
                    )
                {
                    class = PosClass::Functional;
                }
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
                    PosClass::Functional => group_len == 0,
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
            if start_new && group_len != 0 {
                segs.push((group_len, reading_len, surface_len));
                group_len = 0;
                reading_len = 0;
                surface_len = 0;
            }
            group_len += 1;
            reading_len += w.reading.len();
            surface_len += w.surface.len();
        }
        if group_len != 0 {
            segs.push((group_len, reading_len, surface_len));
        }
        // The boundaries now give exact capacities for all three allocations.
        let mut pending = words.into_iter();
        segs.into_iter()
            .map(|(count, reading_len, surface_len)| {
                let mut segment = Segment {
                    reading: String::with_capacity(reading_len),
                    surface: String::with_capacity(surface_len),
                    words: Vec::with_capacity(count),
                };
                for w in pending.by_ref().take(count) {
                    segment.reading.push_str(&w.reading);
                    segment.surface.push_str(&w.surface);
                    segment.words.push(w);
                }
                segment
            })
            .collect()
    }
}
