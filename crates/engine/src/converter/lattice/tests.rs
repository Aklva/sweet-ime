use std::collections::HashSet;

use super::*;

fn converter() -> Option<Converter> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    crate::Dictionary::open(path).ok().map(Converter::new)
}

#[test]
fn pure_kana_cache_matches_fresh_search_after_typed_word() {
    let Some(conv) = converter() else { return };
    conv.convert("てすと", &[], 1);
    assert!(conv.last_kana.lock().unwrap().is_some());
    conv.note_typed_word("てすと", "test");
    let cached = conv.convert("てすと", &[], 1);
    *conv.last_kana.lock().unwrap() = None;
    // spelling_extras skips typed words unless the input contains ASCII letters.
    assert_eq!(cached, conv.convert("てすと", &[], 1));
}

#[test]
fn repeated_best_respects_learning_boundaries_and_private_mode() {
    let Some(conv) = converter() else { return };
    let text = "きょうは";
    let original = conv.convert(text, &[], 1);
    assert_eq!(conv.convert(text, &[], 1), original);
    assert!(conv.last_kana.lock().unwrap().is_some());
    assert!(conv.convert(text, &[6], 1)[0].segments.len() >= 2);
    conv.learn(text, "今日葉");
    assert_eq!(conv.convert(text, &[], 1)[0].surface(), "今日葉");
    conv.apply_options(&crate::Options {
        private_mode: true,
        ..Default::default()
    });
    assert_eq!(conv.convert(text, &[], 1), original);
    assert!(conv.last_kana.lock().unwrap().is_none());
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

#[test]
fn edited_kana_costs_match_independent_lattices() {
    let Some(conv) = converter() else { return };
    for original in ["きょうはあめです", "かかかか", "カタカナ", "あ", "ｶﾀｶﾅ"]
    {
        let mut variants = Vec::new();
        for start in (0..=original.len()).step_by(3) {
            for end in (start..=original.len()).step_by(3) {
                for edit in ["", "い", "しょう", "ん", "ー", "k", "。"] {
                    variants.push(format!(
                        "{}{}{}",
                        &original[..start],
                        edit,
                        &original[end..]
                    ));
                }
            }
        }
        let costs = conv.score_typos(|cost| {
            cost(original);
            variants.iter().map(|v| cost(v)).collect::<Vec<_>>()
        });
        for (variant, actual) in variants.iter().zip(costs) {
            assert_eq!(actual, conv.typo_cost(variant), "{original} -> {variant}");
        }
    }
}

#[test]
fn unresolved_base_can_switch_to_a_complete_kana_candidate() {
    let Some(conv) = converter() else { return };
    let inputs = [
        "きょkうのよてい",
        "きょuのよてい",
        "きょうのよてい",
        "きょくのよてい",
        "きょうのよていです",
        "きのうのよてい",
        "あす",
        "",
    ];
    let expected = inputs.map(|input| conv.typo_cost(input));
    conv.score_typos_bounded(|cost| {
        for (input, exact) in inputs.into_iter().zip(expected) {
            assert_eq!(cost(input, i32::MAX), exact, "{input}");
            assert!(cost(input, exact - 1) >= exact - 1);
        }
    });
}

#[test]
fn bounded_crossing_costs_match_independent_lattices() {
    let Some(conv) = converter() else { return };
    for original in ["とうきょうえき", "きょうはあめです", "きょーと", "カタカナ"]
    {
        let mut cases = Vec::new();
        for pos in (0..original.len()).step_by(3) {
            for edit in ["", "ん", "あ", "しょ", "ー", "カ"] {
                let text = format!("{}{edit}{}", &original[..pos], &original[pos + 3..]);
                let exact = conv.typo_cost(&text);
                cases.push((text, exact));
            }
        }
        conv.score_typos_bounded(|cost| {
            cost(original, i32::MAX);
            for (text, exact) in cases {
                for bound in [exact - 1, exact, exact + 1] {
                    assert_eq!(
                        cost(&text, bound).min(bound),
                        exact.min(bound),
                        "{original} -> {text} at {bound}"
                    );
                }
            }
        });
    }
}

#[test]
fn cached_kana_search_keeps_the_cheapest_word_for_every_pos_pair() {
    use std::collections::BTreeMap;
    let Some(conv) = converter() else { return };
    for prefix in [
        "きょ", "しょ", "かい", "とう", "はん", "めい", "きゃ", "んん", "あー", "かカ",
    ] {
        for third in ('ぁ'..='ゖ').chain(['ん', 'タ', 'ー', 'ｱ', '。']) {
            let text = format!("{prefix}{third}する");
            for skip in [0, 3, 6, 9] {
                let mut full = BTreeMap::new();
                let mut cached = BTreeMap::new();
                let mut add = |len, l, r, c: i16| {
                    let entry = full.entry((len, l, r)).or_insert(c);
                    *entry = (*entry).min(c);
                };
                conv.dict.common_prefix_costs_after(&text, skip, &mut add);
                conv.dict.typo_prefix_costs(&text, skip, |len, l, r, c| {
                    let entry = cached.entry((len, l, r)).or_insert(c);
                    *entry = (*entry).min(c);
                });
                assert_eq!(full, cached, "{text} skipping {skip}");
            }
        }
    }
}

#[test]
fn suffix_reuse_preserves_learned_costs_across_insertions_and_deletions() {
    let Some(conv) = converter() else { return };
    let unk = conv.dict.unknown_id();
    let mut history = crate::UserHistory::new();
    for (reading, surface) in [
        ("あめ", "飴"),
        ("はあ", "葉亜"),
        ("きょう", "京"),
        ("めです", "目です"),
    ] {
        history.learn(reading, surface, unk, unk);
    }
    let conv = conv.with_history(history);
    let inputs = [
        "きょうはあめです",
        "きょうもあめです",
        "きょうあめです",
        "あめです",
        "きょうはあめ",
        "きょうはゆきです",
        "きょうはあめだよ",
        "きょうはあめあめです",
    ];
    for base in inputs {
        let costs = conv.score_typos(|cost| {
            cost(base);
            inputs.map(cost)
        });
        for (text, actual) in inputs.into_iter().zip(costs) {
            assert_eq!(actual, conv.typo_cost(text), "{base} -> {text}");
        }
    }
}

#[test]
fn cached_predictions_keep_context_and_learning_separate() {
    let Some(conv) = converter() else { return };
    let expected = conv.predict("きょ", 5);
    assert!(!expected.is_empty());
    assert_eq!(conv.predict("きょ", 5), expected);
    conv.learn("きょう", "今日の特別な候補");
    assert_eq!(conv.predict("きょ", 5)[0], "今日の特別な候補");
    conv.apply_options(&crate::Options {
        private_mode: true,
        ..crate::Options::default()
    });
    assert_eq!(conv.predict("きょ", 5), expected);
    conv.release_memory();
    assert!(conv.completions.lock().unwrap().is_empty());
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
fn expanded_lists_include_traditional_forms_and_contracted_counters() {
    let Some(conv) = converter() else { return };
    for (reading, variant) in [
        ("がっこう", "學校"),
        ("としょかん", "圖書館"),
        ("よさん", "豫算"),
        ("いっぴょう", "1票"),
        ("はってん", "8点"),
    ] {
        let all = conv.convert(reading, &[], 40);
        assert!(all.iter().any(|c| c.surface() == variant), "{reading}");
        let segment = conv.segment_candidates(reading, 40);
        assert_eq!(
            segment.iter().filter(|s| *s == variant).count(),
            1,
            "{reading}"
        );
    }
    assert_eq!(conv.convert("はってん", &[], 10)[0].surface(), "発展");
    assert!(
        conv.convert("いっぴょう", &[], 2)
            .iter()
            .any(|c| c.surface() == "一票")
    );
}

#[test]
fn left_context_disambiguates_collocations_and_bos_continuations() {
    let Some(conv) = converter() else { return };
    for (ctx, reading, expected) in [
        (
            "",
            "てんきがいいのでしゅだんをせんたくする",
            "天気がいいので手段を選択する",
        ),
        ("", "きょうきゅうりょうがふえる", "供給量が増える"),
        ("", "しおとおす", "塩とお酢"),
        ("", "かいしゃにいかなければ", "会社に行かなければ"),
        ("", "いいごえん", "いいご縁"),
        ("", "ごえん", "5円"),
        ("天気がいいので", "せんたくする", "洗濯する"),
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

#[test]
fn incremental_ties_prefer_later_extras_after_append_and_rollback() {
    let Some(conv) = converter() else { return };
    // Equalize the outgoing cost to both EOS and the next extra (lid 0).
    // The first two compete within a rid, the last across different rids.
    for text in ["あ", "あい", "あいう", "あい", "あ", "あいう"] {
        let mut extras = Vec::new();
        for (start, ch) in text.char_indices() {
            for (rid, surface) in [(0, "甲"), (0, "乙"), (1, "丙")] {
                extras.push(Extra {
                    start,
                    end: start + ch.len_utf8(),
                    lid: 0,
                    rid,
                    cost: -100_000 - conv.dict.connection(rid, 0),
                    surface: surface.into(),
                    origin: Origin::User,
                });
            }
        }
        let (words, cost, _) = conv
            .convert_single_incremental(text, &extras, "", None)
            .unwrap();
        let mut lat = conv.build_for_search(text, &[], &extras, "", true);
        conv.viterbi(&mut lat);
        assert_eq!(cost, lat.nodes[EOS as usize].best);
        assert_eq!(words.len(), text.chars().count());
        assert!(words.iter().all(|word| word.surface == "丙"));
    }
}

#[test]
fn incremental_prefix_matches_full_lattice_on_typing_backspace_and_context() {
    let Some(conv) = converter() else { return };
    let unk = conv.dict.unknown_id();
    let mut history = crate::UserHistory::new();
    history.learn("てんき", "転機", unk, unk);
    history.learn("はし", "端", unk, unk);
    let conv = conv.with_history(history);

    let full_solve = |text: &str, left_ctx: &str, min_step: i32| {
        let extras = conv.extras_in_context(text, left_ctx);
        let mut lat = conv.build_for_search(text, &[], &extras, left_ctx, true);
        conv.viterbi(&mut lat);
        let path = conv.best_path(&lat).unwrap();
        let mut spans = Vec::new();
        let mut prev_rid = lat.nodes[BOS as usize].rid;
        let mut prev_start = 0usize;
        for &id in &path {
            let node = &lat.nodes[id as usize];
            if conv.dict.connection(prev_rid, node.lid) + node.wcost >= min_step {
                spans.push((prev_start, node.end));
            }
            prev_rid = node.rid;
            prev_start = node.start;
        }
        if conv.dict.connection(prev_rid, lat.nodes[EOS as usize].lid) >= min_step {
            spans.push((prev_start, text.len()));
        }
        (
            conv.to_words(&lat, text, &path),
            lat.nodes[EOS as usize].best,
            spans,
        )
    };

    let cases: &[(&str, &str)] = &[
        ("", "きょうはいいてんきですね"),
        ("", "にほんごのへんかんこうほ"),
        ("", "いちにちにさんにんずつ"),
        ("", "きしゃにのってきかいをうごかした"),
        ("", "あめをなめていしをひろった"),
        ("", "かみをやぶってびんをあける"),
        ("", "しがつついたちにいっかい"),
        ("", "わたしはにほんごのにゅうりょくほうしきをつくっています"),
        ("", "はしでたべるはしをわたる"),
        ("", "かみをきるときかいがこしょうした"),
        ("", "しゅうしゅうがつかないもとに戻すもとにもどして"),
        ("", "しずかかかんたんかのように"),
        ("", "ししかしてし"),
        ("", "ああああすごいぃぃ"),
        ("", "1234えんanthropic、てすと"),
        ("原稿の", "こうせいをしてくださる"),
        ("", "いかなければ"),
        ("", "もうつくさぁ"),
        ("", "きょうきゅうりょうび"),
        ("", "ねんのため"),
        ("", "たなに"),
        ("", "にほんいちのやまは"),
        ("", "くるわぁ"),
        ("", "たちきえ"),
        ("", "いいごえんがある"),
        ("", "いじょうがみつかる"),
        ("先ほど", "こうざをかいせつした"),
        ("食べて", "いるところですがおさきに"),
        ("100", "えんかかった"),
    ];

    for &(ctx, sentence) in cases {
        let boundaries: Vec<usize> = sentence
            .char_indices()
            .skip(1)
            .map(|(i, _)| i)
            .chain(std::iter::once(sentence.len()))
            .collect();
        // Forward typing 1 char at a time
        for &end in &boundaries {
            let prefix = &sentence[..end];
            let extras = conv.extras_in_context(prefix, ctx);
            let inc = conv
                .convert_single_incremental(prefix, &extras, ctx, Some(4000))
                .unwrap();
            let full = full_solve(prefix, ctx, 4000);
            assert_eq!(inc, full, "forward mismatch ctx={ctx:?} prefix={prefix:?}");
        }
        // Backspace 1 char at a time
        for &end in boundaries.iter().rev().skip(1) {
            let prefix = &sentence[..end];
            let extras = conv.extras_in_context(prefix, ctx);
            let inc = conv
                .convert_single_incremental(prefix, &extras, ctx, Some(4000))
                .unwrap();
            let full = full_solve(prefix, ctx, 4000);
            assert_eq!(
                inc, full,
                "backspace mismatch ctx={ctx:?} prefix={prefix:?}"
            );
        }
    }
}

#[test]
fn cold_single_best_matches_full_viterbi_for_evaluation_readings() {
    let Some(conv) = converter() else { return };
    for cases in [
        include_str!("../../../../../eval/everyday.tsv"),
        include_str!("../../../../../eval/newwords.tsv"),
    ] {
        for text in cases
            .lines()
            .filter(|l| l.starts_with("OK:"))
            .filter_map(|l| l.split('\t').nth(1))
        {
            conv.release_memory();
            let extras = conv.extras_in_context(text, "");
            let (words, cost, _) = conv
                .convert_single_incremental(text, &extras, "", None)
                .unwrap();
            let mut lat = conv.build_for_search(text, &[], &extras, "", true);
            conv.viterbi(&mut lat);
            let path = conv.best_path(&lat).unwrap();
            assert_eq!(cost, lat.nodes[EOS as usize].best, "{text}");
            assert_eq!(words, conv.to_words(&lat, text, &path), "{text}");
        }
    }
}

#[test]
fn cube_pruning_finds_joint_two_word_kanji_switch() {
    use crate::dict::{self, Dictionary, SourceEntry};
    use std::io::{Seek, SeekFrom, Write};

    // Build a minimal dictionary where the 1-best spine is "視界|努め" (cost 100+100),
    // while "司会|務め" costs slightly more individually (220+220) but has strong
    // mutual kanji pair co-occurrence in ContextStats.
    let entry = |reading: &str, surface: &str, cost| SourceEntry {
        reading: reading.into(),
        lid: 0,
        rid: 0,
        cost,
        surface: surface.into(),
    };
    let mut dict_bytes = Vec::new();
    dict::build(
        &mut dict_bytes,
        vec![
            entry("あ", "あ", 100),
            entry("しかい", "視界", 100),
            entry("しかい", "司会", 250),
            entry("を", "を", 100),
            entry("つとめ", "努め", 100),
            entry("つとめ", "務め", 250),
        ],
        &["名詞,一般,*,*,*,*,*".into()],
        &[0i16],
    )
    .unwrap();
    let pid = std::process::id();
    let dict_path = std::env::temp_dir().join(format!("sweet-cube-test-{pid}.dict"));
    let ctx_path = std::env::temp_dir().join(format!("sweet-cube-test-{pid}.ctx"));
    std::fs::write(&dict_path, dict_bytes).unwrap();

    // Build a synthetic SWCTX001 / SWPAIR01 file where 司 (id=1) and 務 (id=2)
    // have strong mutual kanji-pair lift (+120 / 20 = +6.0), while neither
    // 司+努 nor 視+務 has lift.
    const NGRAM_BYTES: usize = 8 + 4 * (65536 + (4 << 19) + (4 << 21) + (4 << 22));
    const ID_BYTES: usize = 2 * (0xa000 - 0x4e00);
    const PAIRS: usize = NGRAM_BYTES + 8 + ID_BYTES;
    const FILE_BYTES: usize = PAIRS + 4096 * 4097 / 2;
    let mut ctx_file = std::fs::File::create(&ctx_path).unwrap();
    ctx_file.set_len(FILE_BYTES as u64).unwrap();
    ctx_file.write_all(b"SWCTX001").unwrap();
    ctx_file.seek(SeekFrom::Start(NGRAM_BYTES as u64)).unwrap();
    ctx_file.write_all(b"SWPAIR01").unwrap();
    let write_id = |f: &mut std::fs::File, ch: char, id: u16| {
        let off = NGRAM_BYTES + 8 + 2 * (ch as usize - 0x4e00);
        f.seek(SeekFrom::Start(off as u64)).unwrap();
        f.write_all(&id.to_le_bytes()).unwrap();
    };
    write_id(&mut ctx_file, '司', 1);
    write_id(&mut ctx_file, '務', 2);
    // Pair (high=2, low=1) -> PAIRS + 2*1/2 + 1 - 1 = PAIRS + 1
    ctx_file.seek(SeekFrom::Start((PAIRS + 1) as u64)).unwrap();
    ctx_file.write_all(&[100u8]).unwrap();
    drop(ctx_file);

    let text = format!("{}しかいをつとめ", "あ".repeat(12));
    let conv_plain = Converter::new(Dictionary::open(&dict_path).unwrap());
    assert!(
        conv_plain.convert(&text, &[], 1)[0]
            .surface()
            .ends_with("視界を努め")
    );

    let conv_ctx = Converter::new(Dictionary::open(&dict_path).unwrap())
        .with_context_stats(&ctx_path)
        .unwrap();
    let got = conv_ctx.convert(&text, &[], 1)[0].surface();
    assert!(
        got.ends_with("司会を務め"),
        "expected Cube Pruning to jointly switch both homophones, got {got}"
    );

    drop(conv_plain);
    drop(conv_ctx);
    let _ = std::fs::remove_file(dict_path);
    let _ = std::fs::remove_file(ctx_path);
}

#[test]
fn cube_pruning_unequal_word_deltas_do_not_promote_hybrid() {
    use crate::dict::{self, Dictionary, SourceEntry};
    use std::io::{Seek, SeekFrom, Write};

    // Unequal per-word cost deltas (視界=100, 努め=100 vs 司会=110, 務め=390):
    // a uniform split (-151 each) would turn 司会 into -41 and promote the
    // unscored hybrid "司会を努め" (cost 1200 + 59) over "司会を務め" (1200 + 198).
    let entry = |reading: &str, surface: &str, cost| SourceEntry {
        reading: reading.into(),
        lid: 0,
        rid: 0,
        cost,
        surface: surface.into(),
    };
    let mut dict_bytes = Vec::new();
    dict::build(
        &mut dict_bytes,
        vec![
            entry("あ", "あ", 100),
            entry("しかい", "視界", 100),
            entry("しかい", "司会", 110),
            entry("を", "を", 100),
            entry("つとめ", "努め", 100),
            entry("つとめ", "務め", 390),
        ],
        &["名詞,一般,*,*,*,*,*".into()],
        &[0i16],
    )
    .unwrap();
    let pid = std::process::id();
    let dict_path = std::env::temp_dir().join(format!("sweet-cube-unequal-{pid}.dict"));
    let ctx_path = std::env::temp_dir().join(format!("sweet-cube-unequal-{pid}.ctx"));
    std::fs::write(&dict_path, dict_bytes).unwrap();

    const NGRAM_BYTES: usize = 8 + 4 * (65536 + (4 << 19) + (4 << 21) + (4 << 22));
    const ID_BYTES: usize = 2 * (0xa000 - 0x4e00);
    const PAIRS: usize = NGRAM_BYTES + 8 + ID_BYTES;
    const FILE_BYTES: usize = PAIRS + 4096 * 4097 / 2;
    let mut ctx_file = std::fs::File::create(&ctx_path).unwrap();
    ctx_file.set_len(FILE_BYTES as u64).unwrap();
    ctx_file.write_all(b"SWCTX001").unwrap();
    ctx_file.seek(SeekFrom::Start(NGRAM_BYTES as u64)).unwrap();
    ctx_file.write_all(b"SWPAIR01").unwrap();
    let write_id = |f: &mut std::fs::File, ch: char, id: u16| {
        let off = NGRAM_BYTES + 8 + 2 * (ch as usize - 0x4e00);
        f.seek(SeekFrom::Start(off as u64)).unwrap();
        f.write_all(&id.to_le_bytes()).unwrap();
    };
    write_id(&mut ctx_file, '司', 1);
    write_id(&mut ctx_file, '務', 2);
    ctx_file.seek(SeekFrom::Start((PAIRS + 1) as u64)).unwrap();
    ctx_file.write_all(&[100u8]).unwrap();
    drop(ctx_file);

    let text = format!("{}しかいをつとめ", "あ".repeat(12));
    let conv_plain = Converter::new(Dictionary::open(&dict_path).unwrap());
    let plain = &conv_plain.convert(&text, &[], 1)[0];
    assert!(plain.surface().ends_with("視界を努め"));
    let plain_cost = plain.cost;

    let conv_ctx = Converter::new(Dictionary::open(&dict_path).unwrap())
        .with_context_stats(&ctx_path)
        .unwrap();
    let best = &conv_ctx.convert(&text, &[], 1)[0];
    assert!(
        best.surface().ends_with("司会を務め"),
        "expected joint winner 司会を務め (not unscored hybrid), got {}",
        best.surface()
    );
    assert_eq!(best.cost, plain_cost - 2);

    // N-best must keep the joint winner #1 ahead of any hybrid or baseline.
    let nbest = conv_ctx.convert(&text, &[], 4);
    assert!(nbest[0].surface().ends_with("司会を務め"));
    assert_eq!(nbest[0].cost, plain_cost - 2);
    for cand in &nbest[1..] {
        assert!(
            cand.cost > nbest[0].cost,
            "alternative {} (cost {}) must not beat joint winner (cost {})",
            cand.surface(),
            cand.cost,
            nbest[0].cost
        );
    }

    drop(conv_plain);
    drop(conv_ctx);
    let _ = std::fs::remove_file(dict_path);
    let _ = std::fs::remove_file(ctx_path);
}

#[test]
fn cube_pruning_preserves_kanji_history_across_kana_gap() {
    use crate::dict::{self, Dictionary, SourceEntry};
    use std::io::{Seek, SeekFrom, Write};

    // With a 3-kana gap ("として") between "しかい" and "つとめ", both
    // "視界として" and "司会として" share the same (rid, last3, last3_len).
    // Beam deduplication must keep distinct kanji histories so Cube Pruning
    // still discovers the joint "司会として務め" candidate.
    let entry = |reading: &str, surface: &str, cost| SourceEntry {
        reading: reading.into(),
        lid: 0,
        rid: 0,
        cost,
        surface: surface.into(),
    };
    let mut dict_bytes = Vec::new();
    dict::build(
        &mut dict_bytes,
        vec![
            entry("あ", "あ", 100),
            entry("しかい", "視界", 100),
            entry("しかい", "司会", 250),
            entry("として", "として", 100),
            entry("つとめ", "努め", 100),
            entry("つとめ", "務め", 250),
        ],
        &["名詞,一般,*,*,*,*,*".into()],
        &[0i16],
    )
    .unwrap();
    let pid = std::process::id();
    let dict_path = std::env::temp_dir().join(format!("sweet-cube-gap-{pid}.dict"));
    let ctx_path = std::env::temp_dir().join(format!("sweet-cube-gap-{pid}.ctx"));
    std::fs::write(&dict_path, dict_bytes).unwrap();

    const NGRAM_BYTES: usize = 8 + 4 * (65536 + (4 << 19) + (4 << 21) + (4 << 22));
    const ID_BYTES: usize = 2 * (0xa000 - 0x4e00);
    const PAIRS: usize = NGRAM_BYTES + 8 + ID_BYTES;
    const FILE_BYTES: usize = PAIRS + 4096 * 4097 / 2;
    let mut ctx_file = std::fs::File::create(&ctx_path).unwrap();
    ctx_file.set_len(FILE_BYTES as u64).unwrap();
    ctx_file.write_all(b"SWCTX001").unwrap();
    ctx_file.seek(SeekFrom::Start(NGRAM_BYTES as u64)).unwrap();
    ctx_file.write_all(b"SWPAIR01").unwrap();
    let write_id = |f: &mut std::fs::File, ch: char, id: u16| {
        let off = NGRAM_BYTES + 8 + 2 * (ch as usize - 0x4e00);
        f.seek(SeekFrom::Start(off as u64)).unwrap();
        f.write_all(&id.to_le_bytes()).unwrap();
    };
    write_id(&mut ctx_file, '司', 1);
    write_id(&mut ctx_file, '務', 2);
    ctx_file.seek(SeekFrom::Start((PAIRS + 1) as u64)).unwrap();
    ctx_file.write_all(&[100u8]).unwrap();
    drop(ctx_file);

    let text = format!("{}しかいとしてつとめ", "あ".repeat(12));
    let conv_ctx = Converter::new(Dictionary::open(&dict_path).unwrap())
        .with_context_stats(&ctx_path)
        .unwrap();
    let got = conv_ctx.convert(&text, &[], 1)[0].surface();
    assert!(
        got.ends_with("司会として務め"),
        "expected Cube Pruning to preserve kanji history across 3-kana gap, got {got}"
    );

    drop(conv_ctx);
    let _ = std::fs::remove_file(dict_path);
    let _ = std::fs::remove_file(ctx_path);
}

#[test]
fn incremental_cache_separates_distinct_dictionaries() {
    use crate::dict::{self, Dictionary, SourceEntry};

    let build_one = |path: &std::path::Path, surface: &str| {
        let mut bytes = Vec::new();
        dict::build(
            &mut bytes,
            vec![
                SourceEntry {
                    reading: "しかい".into(),
                    lid: 0,
                    rid: 0,
                    cost: 100,
                    surface: surface.into(),
                },
                SourceEntry {
                    reading: "を".into(),
                    lid: 0,
                    rid: 0,
                    cost: 100,
                    surface: "を".into(),
                },
            ],
            &["名詞,一般,*,*,*,*,*".into()],
            &[0i16],
        )
        .unwrap();
        std::fs::write(path, bytes).unwrap();
    };
    let pid = std::process::id();
    let path_a = std::env::temp_dir().join(format!("sweet-inc-id-a-{pid}.dict"));
    let path_b = std::env::temp_dir().join(format!("sweet-inc-id-b-{pid}.dict"));
    build_one(&path_a, "視界");
    build_one(&path_b, "司会");

    let dict_a = Dictionary::open(&path_a).unwrap();
    let id_a = dict_a.identity();
    let conv_a = Box::new(Converter::new(dict_a));
    assert_eq!(conv_a.convert("しかい", &[], 1)[0].surface(), "視界");
    drop(conv_a);

    let dict_b = Dictionary::open(&path_b).unwrap();
    let id_b = dict_b.identity();
    assert_ne!(id_a, id_b);
    let conv_b = Box::new(Converter::new(dict_b));
    assert_eq!(conv_b.convert("しかいを", &[], 1)[0].surface(), "司会を");
    drop(conv_b);

    let _ = std::fs::remove_file(path_a);
    let _ = std::fs::remove_file(path_b);
}

#[test]
fn proofreading_requests_respect_the_object_and_numeric_thresholds() {
    let Some(conv) = converter() else { return };
    for (ctx, reading, expected) in [
        ("原稿の", "こうせいをいらいする", "校正"),
        ("システムの", "こうせいをいらいする", "構成"),
        ("", "いじょうがはっせいした", "異常"),
        ("１０", "いじょうがある", "以上"),
    ] {
        let result = conv.convert_best(reading, &[], ctx);
        assert!(
            result[0].surface().starts_with(expected),
            "{ctx} {reading}: {:?}",
            result[0].surface()
        );
    }
}

#[test]
fn shared_draft_words_preserve_paths_and_displayed_surfaces() {
    let Some(conv) = converter() else { return };
    for text in [
        "きょうはいいてんきですね",
        "きしゃのきしゃがきしゃできしゃした",
        "がっこうにいく",
        "gtkー4",
    ] {
        for n in [1, 8, 48] {
            let raw = conv.convert_raw_pool_in_context(text, &[], "", n, false);
            let plain = conv.convert_pool_in_context(text, &[], "", n, false);
            assert_eq!(raw.len(), plain.len());
            for ((cost, surface, words), expected) in raw.into_iter().zip(plain) {
                assert_eq!(cost, expected.cost);
                assert_eq!(surface, expected.surface());
                let owned: Vec<_> = words
                    .into_iter()
                    .map(std::rc::Rc::unwrap_or_clone)
                    .collect();
                assert_eq!(conv.segment(owned, &[]), expected.segments);
            }
        }
    }
}

#[test]
fn object_context_survives_committing_before_the_particle() {
    let Some(conv) = converter() else { return };
    for (noun, reading, expected) in [
        ("写真", "とる", "撮る"),
        ("音声", "とる", "録る"),
        ("検体", "とる", "採る"),
        ("体重", "はかる", "量る"),
        ("長さ", "はかる", "測る"),
        ("時間", "はかる", "計る"),
        ("音楽", "きく", "聴く"),
        ("絵", "かく", "描く"),
        ("漫画", "かいた", "描いた"),
        ("名前", "かく", "書く"),
        ("手紙", "かく", "書く"),
        ("休み", "とる", "取る"),
    ] {
        for particle in ["", "を"] {
            let context = if particle.is_empty() {
                format!("{noun}を")
            } else {
                noun.to_owned()
            };
            let input = format!("{particle}{reading}");
            let got = conv.convert_best(&input, &[], &context)[0].surface();
            assert_eq!(got, format!("{particle}{expected}"), "{context} / {input}");
        }
    }
    assert_eq!(context_bonus("写真\n", "を", "とる", "", "撮る"), 0);
    assert_eq!(context_bonus("名前", "を", "かく", "", "描く"), 0);
    assert_eq!(context_bonus("", "こたえを", "かく", "", "描く"), 0);
}

#[test]
fn strong_object_evidence_only_protects_isolated_unlearned_verbs() {
    let Some(conv) = converter() else { return };
    let mut best = conv.convert_best("をとる", &[], "検体").remove(0);
    assert!(strong_object_match(&conv.dict, "検体", "をとる", &best));
    assert!(!strong_object_match(&conv.dict, "休み", "をとる", &best));
    assert!(!strong_object_match(
        &conv.dict,
        "検体",
        "をとるなら",
        &best
    ));
    best.segments
        .last_mut()
        .unwrap()
        .words
        .last_mut()
        .unwrap()
        .learned = true;
    assert!(!strong_object_match(&conv.dict, "検体", "をとる", &best));
}

#[test]
fn auxiliary_join_respects_explicit_boundaries() {
    let Some(conv) = converter() else { return };
    for (left, right) in [("かくにんして", "いただけますか"), ("ふる", "みたいだ")]
    {
        let reading = format!("{left}{right}");
        let best = conv.convert(&reading, &[], 1).remove(0);
        let words: Vec<_> = best.segments.into_iter().flat_map(|s| s.words).collect();
        assert_eq!(conv.segment(words.clone(), &[]).len(), 1);
        assert_eq!(conv.segment(words, &[left.len()])[0].reading, left);
    }
}

#[test]
fn weigh_context_disambiguates_homophone_beside_learned_word() {
    use crate::dict::{self, Dictionary, SourceEntry};
    use std::io::{Seek, SeekFrom, Write};

    let entry = |reading: &str, surface: &str, cost| SourceEntry {
        reading: reading.into(),
        lid: 0,
        rid: 0,
        cost,
        surface: surface.into(),
    };
    let mut dict_bytes = Vec::new();
    dict::build(
        &mut dict_bytes,
        vec![
            entry("あ", "あ", 100),
            entry("れきし", "歴史", 100),
            entry("れきし", "暦史", 300),
            entry("か", "火", 100),
            entry("か", "科", 200),
        ],
        &["名詞,一般,*,*,*,*,*".into()],
        &[0i16],
    )
    .unwrap();
    let pid = std::process::id();
    let dict_path = std::env::temp_dir().join(format!("sweet-weigh-learned-{pid}.dict"));
    let ctx_path = std::env::temp_dir().join(format!("sweet-weigh-learned-{pid}.ctx"));
    std::fs::write(&dict_path, dict_bytes).unwrap();

    const NGRAM_BYTES: usize = 8 + 4 * (65536 + (4 << 19) + (4 << 21) + (4 << 22));
    const ID_BYTES: usize = 2 * (0xa000 - 0x4e00);
    const PAIRS: usize = NGRAM_BYTES + 8 + ID_BYTES;
    const FILE_BYTES: usize = PAIRS + 4096 * 4097 / 2;
    let mut ctx_file = std::fs::File::create(&ctx_path).unwrap();
    ctx_file.set_len(FILE_BYTES as u64).unwrap();
    ctx_file.write_all(b"SWCTX001").unwrap();
    ctx_file.seek(SeekFrom::Start(8 + 4 * '科' as u64)).unwrap();
    ctx_file.write_all(&1_000_000_000u32.to_le_bytes()).unwrap();
    ctx_file.seek(SeekFrom::Start(NGRAM_BYTES as u64)).unwrap();
    ctx_file.write_all(b"SWPAIR01").unwrap();
    drop(ctx_file);

    let conv = Converter::new(Dictionary::open(&dict_path).unwrap())
        .with_context_stats(&ctx_path)
        .unwrap();
    conv.learn("れきし", "暦史");
    let text = format!("れきし{}か", "あ".repeat(16));
    let got = conv.convert(&text, &[], 1)[0].surface();
    assert!(got.starts_with("暦史"), "learned word must stay: {got}");
    assert!(
        got.ends_with('科'),
        "context stats should still apply beside learned word: {got}"
    );
    drop(conv);
    let _ = std::fs::remove_file(dict_path);
    let _ = std::fs::remove_file(ctx_path);
}

#[test]
fn diff_has_kanji_rejects_orthography_drift_only() {
    let u16s = |s: &str| s.encode_utf16().collect::<Vec<_>>();
    assert!(!super::diff_has_kanji(
        &u16s("お疲れ様"),
        &u16s("お疲れさま")
    ));
    assert!(!super::diff_has_kanji(&u16s("ほど"), &u16s("程")));
    assert!(!super::diff_has_kanji(&u16s("響"), &u16s("響き")));
    assert!(super::diff_has_kanji(&u16s("低温"), &u16s("低音")));
    assert!(super::diff_has_kanji(&u16s("講義"), &u16s("抗議")));
}

#[test]
fn context_stats_preserves_hinted_object_collocations() {
    let ctx_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.ctx");
    if !std::path::Path::new(ctx_path).exists() {
        return;
    }
    let Some(mut conv) = converter() else { return };
    conv.load_context_stats(ctx_path).unwrap();
    assert_eq!(
        conv.convert_best("とる", &[], "番組を")[0].surface(),
        "録る"
    );
    assert_eq!(
        conv.convert_best("をとる", &[], "番組")[0].surface(),
        "を録る"
    );
}

#[test]
fn bos_symbol_counter_prefers_word_form_only_at_sentence_start() {
    let Some(conv) = converter() else { return };
    assert_eq!(
        conv.convert("ぱーせんとにかんさんすると", &[], 1)[0].surface(),
        "パーセントに換算すると"
    );
    assert_eq!(conv.convert("50ぱーせんと", &[], 1)[0].surface(), "50%");
    let extras = conv.extras_in_context("ぱーせんとにかんさんすると", "");
    let inc = conv
        .convert_single_incremental("ぱーせんとにかんさんすると", &extras, "", None)
        .unwrap();
    let inc_surface: String = inc.0.iter().map(|w| w.surface.as_str()).collect();
    assert_eq!(inc_surface, "パーセントに換算すると");
    let extras_num = conv.extras_in_context("50ぱーせんと", "");
    let inc_num = conv
        .convert_single_incremental("50ぱーせんと", &extras_num, "", None)
        .unwrap();
    let inc_num_surface: String = inc_num.0.iter().map(|w| w.surface.as_str()).collect();
    assert_eq!(inc_num_surface, "50%");
}

#[test]
fn context_stats_cube_keeps_formal_kana_and_upgrades_content_verbs() {
    let ctx_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.ctx");
    if !std::path::Path::new(ctx_path).exists() {
        return;
    }
    let Some(mut conv) = converter() else { return };
    conv.load_context_stats(ctx_path).unwrap();
    assert_ne!(
        conv.convert_best("ごかくにんのほどよろしくおねがいいたします", &[], "")[0].surface(),
        "ご確認の程よろしくお願い致します"
    );
    assert_eq!(
        conv.convert_best(
            "こぼれおちたしゅしはあきにめばえ、ろぜっとでふゆをこす",
            &[],
            ""
        )[0]
        .surface(),
        "こぼれ落ちた種子は秋に芽生え、ロゼットで冬を越す"
    );
}
