use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use super::pool::diverse;
use super::*;
use crate::converter::Segment;

fn sample_conversion(surface: &str, cost: i32, word_cost: i32) -> Conversion {
    Conversion {
        segments: vec![Segment {
            reading: "あずみの".into(),
            surface: surface.into(),
            words: vec![Word {
                reading: "あずみの".into(),
                surface: surface.into(),
                lid: 0,
                rid: 0,
                cost: word_cost,
                learned: false,
                user: false,
            }],
        }],
        cost,
    }
}

struct CountingReranker {
    calls: Arc<AtomicUsize>,
    result: Option<String>,
    barrier: Option<Arc<Barrier>>,
}

impl Reranker for CountingReranker {
    fn choose(&self, _: &str, _: &str, candidates: &[Conversion]) -> Option<usize> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        candidates
            .iter()
            .enumerate()
            .min_by_key(|(_, candidate)| candidate.cost)
            .map(|(index, _)| index)
    }

    fn generate(&self, _: &str, _: &str, _: &Conversion) -> Option<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(b) = &self.barrier {
            b.wait();
        }
        self.result.clone()
    }
}

#[test]
fn cached_choice_recomputes_when_the_same_surfaces_change_cost() {
    let state = RerankState::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let reranker = CountingReranker {
        calls: calls.clone(),
        result: None,
        barrier: None,
    };
    let mut candidates = [
        sample_conversion("阿曇野", 12000, 9000),
        sample_conversion("安曇野", 13000, 9500),
    ];
    for _ in 0..2 {
        assert_eq!(
            state.cached_choice(&reranker, "あずみの", "", &candidates, true, true),
            Some(0)
        );
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    candidates[1].cost = 11000;
    assert_eq!(
        state.cached_choice(&reranker, "あずみの", "", &candidates, true, true),
        Some(1)
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    // Changing `allow_generate` uses a distinct cache entry and calls choose_without_generate.
    struct SplitReranker {
        calls: Arc<AtomicUsize>,
    }
    impl Reranker for SplitReranker {
        fn choose(&self, _: &str, _: &str, _: &[Conversion]) -> Option<usize> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Some(0)
        }
        fn choose_without_generate(&self, _: &str, _: &str, _: &[Conversion]) -> Option<usize> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Some(1)
        }
    }
    let split_calls = Arc::new(AtomicUsize::new(0));
    let split = SplitReranker {
        calls: Arc::clone(&split_calls),
    };
    let split_state = RerankState::default();
    assert_eq!(
        split_state.cached_choice(&split, "あずみの", "", &candidates, true, true),
        Some(0)
    );
    assert_eq!(
        split_state.cached_choice(&split, "あずみの", "", &candidates, false, true),
        Some(1)
    );
    assert_eq!(split_calls.load(Ordering::SeqCst), 2);
    // Private mode skips reading and writing cache entries.
    assert_eq!(
        state.cached_choice(&reranker, "あずみの", "", &candidates, true, false),
        Some(1)
    );
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}

#[test]
fn cached_generate_memoizes_some_and_none_and_invalidates_on_cost_change() {
    let state = RerankState::default();
    let best = sample_conversion("阿曇野", 12000, 9000);

    let calls_some = Arc::new(AtomicUsize::new(0));
    let r_some = CountingReranker {
        calls: calls_some.clone(),
        result: Some("安曇野".into()),
        barrier: None,
    };
    assert_eq!(
        state
            .cached_generate(&r_some, "あずみの", "", &best, &|_| None, true)
            .as_deref(),
        Some("安曇野")
    );
    assert_eq!(
        state
            .cached_generate(&r_some, "あずみの", "", &best, &|_| None, true)
            .as_deref(),
        Some("安曇野")
    );
    assert_eq!(calls_some.load(Ordering::SeqCst), 1);

    // Changing word cost invalidates the cached outcome.
    let changed = sample_conversion("阿曇野", 12000, 9500);
    assert_eq!(
        state
            .cached_generate(&r_some, "あずみの", "", &changed, &|_| None, true)
            .as_deref(),
        Some("安曇野")
    );
    assert_eq!(calls_some.load(Ordering::SeqCst), 2);

    // `None` results are cached as well.
    let calls_none = Arc::new(AtomicUsize::new(0));
    let r_none = CountingReranker {
        calls: calls_none.clone(),
        result: None,
        barrier: None,
    };
    assert_eq!(
        state.cached_generate(&r_none, "ほげ", "", &best, &|_| None, true),
        None
    );
    assert_eq!(
        state.cached_generate(&r_none, "ほげ", "", &best, &|_| None, true),
        None
    );
    assert_eq!(calls_none.load(Ordering::SeqCst), 1);
}

#[test]
fn cached_generate_coalesces_concurrent_requests() {
    let state = Arc::new(RerankState::default());
    let calls = Arc::new(AtomicUsize::new(0));
    let started = Arc::new(Barrier::new(2));

    struct SlowReranker {
        calls: Arc<AtomicUsize>,
        started: Arc<Barrier>,
    }
    impl Reranker for SlowReranker {
        fn choose(&self, _: &str, _: &str, _: &[Conversion]) -> Option<usize> {
            None
        }
        fn generate(&self, _: &str, _: &str, _: &Conversion) -> Option<String> {
            if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                self.started.wait();
            }
            std::thread::sleep(std::time::Duration::from_millis(40));
            Some("安曇野".into())
        }
    }

    let reranker = Arc::new(SlowReranker {
        calls: calls.clone(),
        started: started.clone(),
    });
    let best = sample_conversion("阿曇野", 12000, 9000);

    let s1 = state.clone();
    let r1 = reranker.clone();
    let b1 = best.clone();
    let t1 = std::thread::spawn(move || {
        s1.cached_generate(r1.as_ref(), "あずみの", "", &b1, &|_| None, true)
    });

    // Wait until t1 has entered `generate` (so key is in `gen_running`), then invoke t2.
    started.wait();
    let res2 = state.cached_generate(reranker.as_ref(), "あずみの", "", &best, &|_| None, true);
    let res1 = t1.join().unwrap();

    assert_eq!(res1.as_deref(), Some("安曇野"));
    assert_eq!(res2.as_deref(), Some("安曇野"));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn a_given_name_is_lone_unless_it_follows_a_family_name_or_is_kept() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(dict) = crate::Dictionary::open(path) else {
        return;
    };
    let conv = Converter::new(dict);
    let spell = |reading, surface| conv.spell(reading, surface).unwrap();
    let best = spell("ただのりはだめ", "タダ乗りはだめ");
    let generated = spell("ただのりはだめ", "正典はだめ");
    assert!(conv.adds_lone_given_name(&generated, &best));
    // The lattice already chose the name.
    assert!(!conv.adds_lone_given_name(&generated, &generated));
    // A family name comes first.
    let full = spell("すずきたかのり", "鈴木孝典");
    let other = spell("すずきたかのり", "鈴木貴教");
    let (family, given) = conv.full_name_pos.unwrap();
    let words: Vec<&Word> = full.segments.iter().flat_map(|s| &s.words).collect();
    assert!(
        words
            .windows(2)
            .any(|w| w[0].rid == family && w[1].lid == given && w[1].rid == given),
        "the fixture must spell a family name followed by a given name"
    );
    assert!(!conv.adds_lone_given_name(&full, &other));
    // A kanji piece inside a contiguous kanji compound (e.g. 長船首楼型,
    // 凌波性) is not a lone given name even when the dictionary tags it as one.
    let ship_reading = "きほんてきにたかいかんげんをもつちょうせんしゅろうがたせんたいでがいようでのりょうはせいはりょうこうであった。";
    let ship_best = conv.convert(ship_reading, &[], 1)[0].clone();
    let ship_gen = spell(
        ship_reading,
        "基本的に高い乾舷を持つ長船首楼型船体で外洋での凌波性は良好であった。",
    );
    assert!(!conv.adds_lone_given_name(&ship_gen, &ship_best));
    // Splitting a single lexicalized all-kanji word already in `best` or
    // replacing a trailing 1-mora kana suffix with a given-name POS entry
    // is rejected even next to kanji.
    let word = |r: &str, s: &str, lid: u16, rid: u16| Word {
        reading: r.into(),
        surface: s.into(),
        lid,
        rid,
        cost: 5000,
        learned: false,
        user: false,
    };
    let lexical_best = Conversion {
        segments: vec![Segment {
            reading: "おしむすめ".into(),
            surface: "唖娘".into(),
            words: vec![word("おしむすめ", "唖娘", conv.noun_pos, conv.noun_pos)],
        }],
        cost: 5000,
    };
    let split_given = Conversion {
        segments: vec![Segment {
            reading: "おしむすめ".into(),
            surface: "忍娘".into(),
            words: vec![
                word("おし", "忍", given, given),
                word("むすめ", "娘", conv.noun_pos, conv.noun_pos),
            ],
        }],
        cost: 7000,
    };
    assert!(conv.adds_lone_given_name(&split_given, &lexical_best));
    let suffix_best = Conversion {
        segments: vec![Segment {
            reading: "ほくとらの".into(),
            surface: "北斗らの".into(),
            words: vec![
                word("ほくと", "北斗", conv.noun_pos, conv.noun_pos),
                word("ら", "ら", conv.noun_pos, conv.noun_pos),
                word("の", "の", conv.noun_pos, conv.noun_pos),
            ],
        }],
        cost: 5000,
    };
    let suffix_given = Conversion {
        segments: vec![Segment {
            reading: "ほくとらの".into(),
            surface: "北斗羅の".into(),
            words: vec![
                word("ほくと", "北斗", conv.noun_pos, conv.noun_pos),
                word("ら", "羅", given, given),
                word("の", "の", conv.noun_pos, conv.noun_pos),
            ],
        }],
        cost: 7000,
    };
    assert!(conv.adds_lone_given_name(&suffix_given, &suffix_best));
    // Out-of-pool fragmented katakana replacing a single kanji+okurigana verb is rejected.
    let boat_best = spell("あかつきにふねをいだす", "暁に船を出だす");
    let boat_gen = conv.spell("あかつきにふねをいだす", "暁に船をイダス");
    assert!(conv.replaces_single_kanji_word_with_katakana(
        "暁に船をイダス",
        boat_gen.as_ref(),
        &boat_best,
    ));
}

#[test]
fn fallback_choose_only_scores_full_fast_pool() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(dict) = crate::Dictionary::open(path) else {
        return;
    };
    struct FallbackReranker {
        seen_len: Arc<AtomicUsize>,
    }
    impl Reranker for FallbackReranker {
        fn candidates(&self) -> usize {
            8
        }
        fn fast_candidates_for(&self, _: &str, _: &str) -> Option<usize> {
            Some(8)
        }
        fn fast_decide(
            &self,
            _: &str,
            _: &str,
            _: &[Conversion],
            _: &dyn Fn(&str) -> Option<i32>,
        ) -> Option<FastDecision> {
            Some(FastDecision::FallbackChooseOnly)
        }
        fn choose(&self, _: &str, _: &str, _: &[Conversion]) -> Option<usize> {
            panic!("FallbackChooseOnly should call choose_without_generate")
        }
        fn choose_without_generate(
            &self,
            _: &str,
            _: &str,
            candidates: &[Conversion],
        ) -> Option<usize> {
            self.seen_len.store(candidates.len(), Ordering::SeqCst);
            (candidates.len() > 5).then_some(5)
        }
    }
    let seen_len = Arc::new(AtomicUsize::new(0));
    let conv = Converter::new(dict).with_reranker(Box::new(FallbackReranker {
        seen_len: Arc::clone(&seen_len),
    }));
    let reading = "こうせいをかいせつする";
    let plain = conv.convert(reading, &[], 8);
    let res = conv.convert_best(reading, &[], "");
    assert!(
        seen_len.load(Ordering::SeqCst) >= 8,
        "FallbackChooseOnly must not truncate the fast pool to 4 candidates"
    );
    assert_ne!(res[0].surface(), plain[0].surface());
}

#[test]
fn bridge_keeps_each_local_edit_once() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(dict) = crate::Dictionary::open(path) else {
        return;
    };
    let conv = Converter::new(dict);
    let text = "こうざをかいせつした";
    // Force common boundaries. A real dictionary may also encode the
    // entire phrase as one indivisible word.
    let path = |noun: &str, verb: &str| {
        let words = [
            ("こうざ", noun),
            ("を", "を"),
            ("かいせつ", verb),
            ("した", "した"),
        ]
        .map(|(reading, surface)| Word {
            reading: reading.into(),
            surface: surface.into(),
            lid: 0,
            rid: 0,
            cost: 0,
            learned: false,
            user: false,
        });
        Conversion {
            segments: conv.segment(words.to_vec(), &[]),
            cost: conv.dict.connection(0, 0) * 5,
        }
    };
    let mut results = vec![
        path("口座", "開設"),
        path("講座", "解説"),
        path("口座", "解説"),
    ];
    struct NoPrefer;
    impl Reranker for NoPrefer {
        fn choose(&self, _: &str, _: &str, _: &[Conversion]) -> Option<usize> {
            None
        }
    }
    conv.bridge_edits(&mut results, 0, text, "", &NoPrefer);
    let mut surfaces: Vec<_> = results.iter().map(Conversion::surface).collect();
    surfaces.sort();
    let mut expected = [
        "口座を開設した",
        "講座を解説した",
        "口座を解説した",
        "講座を開設した",
    ];
    expected.sort();
    assert_eq!(surfaces, expected);
}

#[test]
fn bridge_promotes_restored_only_when_reranker_prefers_it() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(dict) = crate::Dictionary::open(path) else {
        return;
    };
    let conv = Converter::new(dict);
    let text = "こうざをかいせつした";
    let make = |noun: &str, verb: &str, extra_cost: i32| {
        let words = [
            ("こうざ", noun, extra_cost),
            ("を", "を", 0),
            ("かいせつ", verb, 0),
            ("した", "した", 0),
        ]
        .map(|(reading, surface, cost)| Word {
            reading: reading.into(),
            surface: surface.into(),
            lid: 0,
            rid: 0,
            cost,
            learned: false,
            user: false,
        });
        Conversion {
            segments: conv.segment(words.to_vec(), &[]),
            cost: conv.dict.connection(0, 0) * 5 + extra_cost,
        }
    };
    struct TogglePrefer(bool);
    impl Reranker for TogglePrefer {
        fn choose(&self, _: &str, _: &str, _: &[Conversion]) -> Option<usize> {
            None
        }
        fn prefer_bridged(&self, _: &str, _: &str, _: &Conversion, _: &Conversion) -> bool {
            self.0
        }
    }
    // Single high-cost edit: keep generated when false, promote dict when true.
    let mut keep = vec![make("高座", "開設", 2500), make("口座", "開設", 0)];
    conv.bridge_edits(&mut keep, 0, text, "", &TogglePrefer(false));
    assert_eq!(keep[0].surface(), "高座を開設した");

    let mut restore = vec![make("高座", "開設", 2500), make("口座", "開設", 0)];
    conv.bridge_edits(&mut restore, 0, text, "", &TogglePrefer(true));
    assert_eq!(restore[0].surface(), "口座を開設した");
}

#[test]
fn diverse_synthesizes_crossover_when_combined_path_is_outside_pool() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(dict) = crate::Dictionary::open(path) else {
        return;
    };
    let conv = Converter::new(dict);
    let reading = "こうざをかいせつした";
    let base = conv.spell(reading, "講座を解説した").unwrap();
    let fix_a = conv.spell(reading, "口座を解説した").unwrap();
    let fix_b = conv.spell(reading, "講座を開設した").unwrap();
    // Pool omits the joint fix "口座を開設した", yet diverse() must synthesize it.
    let pool = vec![base, fix_a, fix_b];
    let picked = diverse(&conv, &pool, 2, &[], 0);
    assert!(
        picked.iter().any(|c| c.surface() == "口座を開設した"),
        "expected synthesized crossover in {:?}",
        picked.iter().map(Conversion::surface).collect::<Vec<_>>()
    );
}

#[test]
fn diverse_prevents_one_region_from_monopolizing_primary_slots() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(dict) = crate::Dictionary::open(path) else {
        return;
    };
    let conv = Converter::new(dict);
    let reading = "こうせいをかいせつする";
    let base = conv.spell(reading, "構成を解説する").unwrap();
    // 5 alternatives all changing the first word, followed by 2 changing the second word.
    let mut pool = vec![base];
    for s in [
        "校正を解説する",
        "更生を解説する",
        "厚生を解説する",
        "公正を解説する",
        "攻勢を解説する",
        "構成を開設する",
        "構成を回折する",
    ] {
        if let Some(c) = conv.spell(reading, s) {
            pool.push(c);
        }
    }
    // With n=6, MAX_PER_REGION=4 defers the 5th first-word variant so the
    // second-word alternative enters the primary slots.
    let picked = diverse(&conv, &pool, 6, &[], 0);
    assert!(
        picked[..6].iter().any(|c| c.surface() == "構成を開設する"),
        "expected second-region candidate in primary slots: {:?}",
        picked[..6]
            .iter()
            .map(Conversion::surface)
            .collect::<Vec<_>>()
    );
}

#[test]
fn ordering_keeps_the_anchor_and_tracks_the_winner() {
    let mut candidates = ["a", "b", "c", "d"].map(|s| sample_conversion(s, 0, 0));
    let choice = FastDecision::RankedPick {
        index: 1,
        order: vec![0, 2, 2, 99, 3, 1],
    };
    assert_eq!(
        choice.apply_order(&mut candidates),
        Some(FastDecision::Pick(3))
    );
    assert_eq!(
        candidates.each_ref().map(Conversion::surface),
        ["a", "c", "d", "b"]
    );
}

#[test]
fn cached_fast_decide_memoizes_decisions() {
    struct FastReranker {
        fast_calls: Arc<AtomicUsize>,
        decision: Option<FastDecision>,
    }
    impl Reranker for FastReranker {
        fn choose(&self, _: &str, _: &str, _: &[Conversion]) -> Option<usize> {
            panic!("choose should not be called by cached_fast_decide")
        }
        fn fast_decide(
            &self,
            _: &str,
            _: &str,
            _: &[Conversion],
            _: &dyn Fn(&str) -> Option<i32>,
        ) -> Option<FastDecision> {
            self.fast_calls.fetch_add(1, Ordering::SeqCst);
            self.decision.clone()
        }
    }

    let state = RerankState::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let reranker = FastReranker {
        fast_calls: Arc::clone(&calls),
        decision: Some(FastDecision::Pick(1)),
    };
    let cands = vec![
        sample_conversion("安曇野", 100, 100),
        sample_conversion("あずみ野", 200, 200),
    ];
    assert_eq!(
        state.cached_fast_decide(&reranker, "あずみの", "", &cands, &|_| None, true),
        Some(FastDecision::Pick(1))
    );
    assert_eq!(
        state.cached_fast_decide(&reranker, "あずみの", "", &cands, &|_| None, true),
        Some(FastDecision::Pick(1))
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    state.clear();
    assert_eq!(
        state.cached_fast_decide(&reranker, "あずみの", "", &cands, &|_| None, true),
        Some(FastDecision::Pick(1))
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn private_mode_clears_and_bypasses_rerank_caches_and_typed_words() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(dict) = crate::Dictionary::open(path) else {
        return;
    };
    struct CountingFast {
        calls: Arc<AtomicUsize>,
    }
    impl Reranker for CountingFast {
        fn candidates(&self) -> usize {
            4
        }
        fn choose(&self, _: &str, _: &str, _: &[Conversion]) -> Option<usize> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Some(1)
        }
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let conv = Converter::new(dict).with_reranker(Box::new(CountingFast {
        calls: Arc::clone(&calls),
    }));
    conv.note_typed_word("てすと", "test");
    let _ = conv.convert_best("あずみの", &[], "");
    let _ = conv.convert_best("あずみの", &[], "");
    let after_warm = calls.load(Ordering::SeqCst);
    assert!(after_warm >= 1);

    conv.apply_options(&crate::Options {
        private_mode: true,
        neural: true,
        ..crate::Options::default()
    });
    assert!(conv.typed.lock().unwrap().is_empty());
    conv.note_typed_word("ないしょ", "secret");
    assert!(conv.typed.lock().unwrap().is_empty());
    let _ = conv.convert_best("あずみの", &[], "");
    let _ = conv.convert_best("あずみの", &[], "");
    assert_eq!(calls.load(Ordering::SeqCst), after_warm + 2);
}

#[test]
fn context_digit_widening_skips_ascii_alphanumeric_tokens() {
    let make = |surface: &str| Conversion {
        segments: vec![Segment {
            reading: "てすと".into(),
            surface: surface.into(),
            words: vec![Word {
                reading: "てすと".into(),
                surface: surface.into(),
                lid: 0,
                rid: 0,
                cost: 0,
                learned: false,
                user: false,
            }],
        }],
        cost: 0,
    };
    let mut res = vec![
        make("2026年10個"),
        make("Windows11とv2とB5で3回"),
        Conversion {
            segments: vec![Segment {
                reading: "ぱいそんさんじゅう".into(),
                surface: "Python30".into(),
                words: vec![
                    Word {
                        reading: "ぱいそん".into(),
                        surface: "Python".into(),
                        lid: 0,
                        rid: 0,
                        cost: 0,
                        learned: false,
                        user: false,
                    },
                    Word {
                        reading: "さんじゅう".into(),
                        surface: "30".into(),
                        lid: 0,
                        rid: 0,
                        cost: 0,
                        learned: false,
                        user: false,
                    },
                ],
            }],
            cost: 0,
        },
    ];
    widen_conversions_for_context("てすと", "第１回", &mut res);
    assert_eq!(res[0].surface(), "２０２６年１０個");
    assert_eq!(res[1].surface(), "Windows11とv2とB5で３回");
    assert_eq!(res[2].surface(), "Python30");
    assert_eq!(res[2].segments[0].words[0].surface, "Python");
    assert_eq!(res[2].segments[0].words[1].surface, "30");

    // Full-width ASCII letters in left context without half-width alphanumerics
    // also indicate full-width style for digits (e.g. `ｄｉａへ投稿された`).
    let mut fw_alpha_ctx = vec![make("3月12日に発売")];
    widen_conversions_for_context(
        "さんがつじゅうににちにはつばい",
        "ｄｉａへ投稿された",
        &mut fw_alpha_ctx,
    );
    assert_eq!(fw_alpha_ctx[0].surface(), "３月１２日に発売");

    let mut mixed_alpha_ctx = vec![make("3月12日に発売")];
    widen_conversions_for_context(
        "さんがつじゅうににちにはつばい",
        "ｄｉａとAPIの",
        &mut mixed_alpha_ctx,
    );
    assert_eq!(mixed_alpha_ctx[0].surface(), "3月12日に発売");
}

#[test]
fn picks_survive_eviction_but_respect_context_costs_and_clear() {
    let state = RerankState::with_normal_memory();
    let calls = Arc::new(AtomicUsize::new(0));
    let reranker = CountingReranker {
        calls: calls.clone(),
        result: None,
        barrier: None,
    };
    let mut cands = [
        sample_conversion("安曇野", 100, 100),
        sample_conversion("あずみ野", 200, 200),
    ];
    let run = |text: &str, ctx: &str, items: &[Conversion], memoize: bool| {
        state.cached_choice(&reranker, text, ctx, items, true, memoize)
    };
    assert_eq!(run("あずみの", "", &cands, true), Some(0));
    for i in 0..24 {
        run(&i.to_string(), "", &cands, true);
    }
    assert_eq!(run("あずみの", "", &cands, true), Some(0));
    assert_eq!(calls.load(Ordering::SeqCst), 25);
    // Score requests must still execute the reranker, even with a saved pick.
    crate::rerank_scores::capture(|| run("あずみの", "", &cands, true));
    assert_eq!(calls.load(Ordering::SeqCst), 26);
    run("あずみの", "", &cands, false);
    run("あずみの", "長野", &cands, true);
    cands[0].segments[0].words[0].learned = true;
    run("あずみの", "", &cands, true);
    cands[1].cost = 50;
    assert_eq!(run("あずみの", "", &cands, true), Some(1));
    assert_eq!(calls.load(Ordering::SeqCst), 30);
    state.clear();
    run("あずみの", "", &cands, true);
    assert_eq!(calls.load(Ordering::SeqCst), 31);
}

#[test]
fn cancelled_or_cleared_picks_do_not_repopulate_the_cache() {
    struct Clearing<'a>(&'a RerankState, AtomicUsize);
    impl Reranker for Clearing<'_> {
        fn choose(&self, _: &str, _: &str, _: &[Conversion]) -> Option<usize> {
            if self.1.fetch_add(1, Ordering::SeqCst) == 0 {
                self.0.clear();
            }
            Some(0)
        }
    }
    let state = RerankState::default();
    let reranker = Clearing(&state, AtomicUsize::new(0));
    let cands = [sample_conversion("安曇野", 100, 100)];
    let run = || state.cached_choice(&reranker, "あずみの", "", &cands, true, true);
    run();
    crate::cancel::with_flag(&Arc::new(std::sync::atomic::AtomicBool::new(true)), run);
    run();
    run();
    assert_eq!(reranker.1.load(Ordering::SeqCst), 3);
}

#[test]
fn fast_decisions_recheck_spelling_before_reuse() {
    struct Spelling(AtomicUsize);
    impl Reranker for Spelling {
        fn choose(&self, _: &str, _: &str, _: &[Conversion]) -> Option<usize> {
            Some(0)
        }
        fn fast_decide(
            &self,
            _: &str,
            _: &str,
            _: &[Conversion],
            cost: &dyn Fn(&str) -> Option<i32>,
        ) -> Option<FastDecision> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Some(FastDecision::Pick(if cost("安曇野").is_some() {
                0
            } else {
                1
            }))
        }
    }
    let state = RerankState::with_normal_memory();
    let cands = [
        sample_conversion("安曇野", 100, 100),
        sample_conversion("あずみ野", 200, 200),
    ];
    let spelling = Spelling(AtomicUsize::new(0));
    let run = |text: &str, cost: Option<i32>| {
        state.cached_fast_decide(&spelling, text, "", &cands, &|_| cost, true)
    };
    assert_eq!(run("あずみの", Some(1)), Some(FastDecision::Pick(0)));
    for i in 0..24 {
        run(&i.to_string(), None);
    }
    assert_eq!(run("あずみの", Some(1)), Some(FastDecision::Pick(0)));
    assert_eq!(spelling.0.load(Ordering::SeqCst), 25);
    assert_eq!(run("あずみの", None), Some(FastDecision::Pick(1)));
    assert_eq!(spelling.0.load(Ordering::SeqCst), 26);
}

#[test]
fn contextual_ranking_preserves_personal_choices_and_other_model_edits() {
    let sentence = |noun: &str, verb: &str, cost| {
        let mut c = sample_conversion(noun, cost, cost);
        let seg = &mut c.segments[0];
        seg.surface = format!("{noun}を{verb}");
        seg.reading = "かみをやぶる".into();
        let mut particle = seg.words[0].clone();
        particle.reading = "を".into();
        particle.surface = "を".into();
        let mut predicate = particle.clone();
        predicate.reading = "やぶる".into();
        predicate.surface = verb.into();
        seg.words[0].reading = "かみ".into();
        seg.words.extend([particle, predicate]);
        c
    };
    let draft = sentence("紙", "破る", 100);
    let ai = sentence("神", "破る", 200);
    let mut choices = [ai.clone(), draft.clone()];
    reconcile_frame("かみをやぶる", &mut choices);
    assert_eq!(
        choices[0].cost,
        if crate::engine_v2::enabled() {
            100
        } else {
            200
        }
    );
    for personal in [true, false] {
        let mut chosen = ai.clone();
        let word = &mut chosen.segments[0].words[0];
        word.user = personal;
        word.learned = !personal;
        let mut choices = [chosen.clone(), draft.clone()];
        reconcile_frame("かみをやぶる", &mut choices);
        assert_eq!(choices[0], chosen);
    }
    let mut choices = [sentence("神", "やぶる", 200), draft];
    reconcile_frame("かみをやぶる", &mut choices);
    assert_eq!(choices[0].cost, 200);
}

#[test]
fn generate_spelled_accepts_personal_preserving_edit_and_rejects_dropping_one() {
    struct GenReranker(&'static str);
    impl Reranker for GenReranker {
        fn choose(&self, _: &str, _: &str, _: &[Conversion]) -> Option<usize> {
            None
        }
        fn generate_spelled(
            &self,
            _: &str,
            _: &str,
            _: &Conversion,
            _: &dyn Fn(&str) -> Option<i32>,
        ) -> Option<String> {
            Some(self.0.to_owned())
        }
    }
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(dict1) = crate::Dictionary::open(path) else {
        return;
    };
    let Ok(dict2) = crate::Dictionary::open(path) else {
        return;
    };
    let conv_keep =
        Converter::new(dict1).with_reranker(Box::new(GenReranker("あした汽車を診ます")));
    conv_keep.learn("きしゃ", "汽車");
    let got_keep = conv_keep.convert_best("あしたきしゃをみます", &[], "")[0].surface();
    assert_eq!(got_keep, "あした汽車を診ます");

    let conv_drop =
        Converter::new(dict2).with_reranker(Box::new(GenReranker("あした記者を診ます")));
    conv_drop.learn("きしゃ", "汽車");
    let got_drop = conv_drop.convert_best("あしたきしゃをみます", &[], "")[0].surface();
    assert!(
        got_drop.contains("汽車"),
        "generation dropping learned word must be rejected: {got_drop}"
    );
}
