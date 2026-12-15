use std::collections::HashSet;

use super::*;

fn converter() -> Option<Converter> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    crate::Dictionary::open(path).ok().map(Converter::new)
}

#[test]
fn outgoing_runs_match_reverse_insertion_order_at_every_byte() {
    let Some(conv) = converter() else { return };
    let extra = |start, end| Extra {
        start,
        end,
        lid: conv.dict.unknown_id(),
        rid: conv.dict.unknown_id(),
        cost: 100,
        surface: "追加".into(),
        origin: Origin::User,
    };
    // Byte 1 is inside a literal run and has only extras. Byte 3 has
    // interleaved extras as well as dictionary and fallback nodes.
    let extras = [extra(3, 6), extra(1, 3), extra(3, 9), extra(0, 1)];
    for boundaries in [&[][..], &[1, 6]] {
        let text = "abcいちにち";
        let lat = conv.build_lattice(text, boundaries, &extras);
        for (pos, starts) in lat.begin_head.iter().enumerate() {
            let expected = lat
                .nodes
                .iter()
                .enumerate()
                .rev()
                .filter(|(id, node)| *id != BOS as usize && node.start == pos)
                .map(|(id, _)| id as u32)
                .collect::<Vec<_>>();
            assert_eq!(starts.is_empty(), expected.is_empty());
            assert_eq!(starts.ids(&lat.extra_links).collect::<Vec<_>>(), expected);
        }
    }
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
    let conv = conv.with_external_dictionaries(crate::external_dict::ExternalDictionaries::new(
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
        ("", "かんじへんかんのせいど", "漢字変換の精度"),
        ("", "おんせいにんしきのせいど", "音声認識の精度"),
        ("入力の", "せいど", "精度"),
        ("漢字変換の", "せいど", "精度"),
        ("奨学金の", "せいど", "制度"),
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

#[test]
fn compact_search_matches_full_lattice_for_every_hiragana() {
    let Some(conv) = converter() else { return };
    let mut saved = 0;
    for kana in 'ぁ'..='ゖ' {
        for text in [kana.to_string(), format!("あ{kana}です")] {
            let mut full = conv.build_lattice(&text, &[], &[]);
            let mut fast = conv.build_for_search(&text, &[], &[], "", true);
            saved += full.nodes.len() - fast.nodes.len();
            let solve = |lat: &mut Lattice<'_>| {
                conv.viterbi(lat);
                let ids = conv.best_path(lat).unwrap();
                (
                    lat.nodes[EOS as usize].best,
                    conv.to_words(lat, &text, &ids),
                )
            };
            assert_eq!(solve(&mut fast), solve(&mut full), "{text}");
        }
    }
    assert!(saved > 0);
}
