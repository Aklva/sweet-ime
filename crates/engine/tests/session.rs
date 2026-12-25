//! Session behaviour against the real system dictionary.
//! Skipped when data/system.dict has not been built.

use sweet_engine::{
    Conversion, Converter, Dictionary, Key, ListKind, Options, Segment, Session, SpanAttr,
};

/// Session with live conversion and suggestions off (classic behaviour).
fn plain() -> Session {
    let mut s = Session::new();
    s.options = Options {
        live_conversion: false,
        suggestions: false,
        ..Options::default()
    };
    s
}

fn converter() -> Option<Converter> {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    Dictionary::open(p).ok().map(Converter::new)
}

fn type_str(s: &mut Session, c: &Converter, text: &str) {
    for ch in text.chars() {
        assert!(s.handle(c, Key::Char(ch)));
    }
}

#[track_caller]
fn type_and_convert(s: &mut Session, c: &Converter, input: &str) {
    type_str(s, c, input);
    assert!(s.handle(c, Key::Space));
}

#[track_caller]
fn confirm(s: &mut Session, c: &Converter) -> String {
    assert!(s.handle(c, Key::Enter));
    s.take_commit()
}

fn typed(c: &Converter, input: &str) -> Session {
    let mut s = Session::new();
    type_str(&mut s, c, input);
    s
}

#[test]
fn rejects_truncated_dictionary_sections_and_skips_invalid_pos_entries() {
    use sweet_engine::dict::{self, SourceEntry};

    let path = std::env::temp_dir().join(format!(
        "sweet-ime-invalid-dict-{}.dict",
        std::process::id()
    ));
    let mut bytes = Vec::new();
    let entry = SourceEntry {
        reading: "ほん".into(),
        lid: 1,
        rid: 1,
        cost: 0,
        surface: "本".into(),
    };
    dict::build(
        &mut bytes,
        vec![entry],
        &["名詞,一般,*,*,*,*,*".into()],
        &[0],
    )
    .unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    assert!(
        matches!(Dictionary::open(&path), Err(error) if error.kind() == std::io::ErrorKind::InvalidData)
    );
    std::fs::write(&path, &bytes).unwrap();
    let dictionary = Dictionary::open(&path).unwrap();
    assert!(dictionary.lookup("ほん").is_empty());
    assert!(
        !Converter::new(dictionary)
            .convert("ほん", &[], 1)
            .is_empty()
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn learned_words_survive_a_dictionary_with_fewer_pos_ids() {
    use sweet_engine::dict;
    use sweet_engine::learning::UserHistory;

    let path = std::env::temp_dir().join(format!(
        "sweet-ime-smaller-dict-{}.dict",
        std::process::id()
    ));
    let mut data = Vec::new();
    dict::build(&mut data, Vec::new(), &["名詞,一般,*,*,*,*,*".into()], &[0]).unwrap();
    std::fs::write(&path, data).unwrap();
    let mut history = UserHistory::new();
    history.learn("ほん", "本", 100, 101);
    let converter = Converter::new(Dictionary::open(&path).unwrap()).with_history(history);
    let conversions = converter.convert("ほん", &[], 1);
    assert_eq!(conversions[0].surface(), "本");
    assert_eq!(conversions[0].learned_words(), 1);
    drop(converter);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn symbol_readings_offer_symbols_when_typing_and_converting() {
    let Some(c) = converter() else { return };
    for (reading, symbols) in [
        ("なかぐろ", &["・", "･"][..]),
        ("なかてん", &["・", "･"]),
        ("てん", &["・", "･"]),
        ("さんてんりーだー", &["…"]),
        ("さんてん", &["…"]),
        ("てんてんてん", &["…"]),
        ("かっこ", &["()", "（）", "「」"]),
        ("おどりじ", &["々"]),
        ("くりかえし", &["々"]),
        ("おなじ", &["々"]),
        ("のま", &["々"]),
        ("まる", &["○", "●"]),
        ("さんかく", &["△", "▲", "▽", "▼"]),
        ("しかく", &["□", "■", "◇", "◆"]),
        ("やじるし", &["→", "←"]),
        ("きごう", &["※", "☆"]),
        ("けいせん", &["─", "│"]),
        ("にじゅうけいせん", &["═", "║"]),
        ("ちぇっく", &["✓", "☑"]),
        ("かいてんやじるし", &["↻", "⟲"]),
        ("せきぶん", &["∫", "∬"]),
        ("ふとうごう", &["<", "≤", "≥"]),
        ("ぶんすう", &["½", "⅔"]),
        ("まるつきすうじ", &["①", "③"]),
        ("えんまーく", &["¥", "￥"]),
        ("ゆーろ", &["€"]),
        ("こぴーらいと", &["©", "℗"]),
        ("おんぷ", &["♪", "♬"]),
        ("とおんきごう", &["𝄞"]),
        ("とらんぷ", &["♠", "♣"]),
        ("あるふぁ", &["α", "Α"]),
        ("arufa", &["α", "Α"]),
        ("アルファ", &["α", "Α"]),
        ("べーた", &["β", "Β"]),
        ("がんま", &["γ", "Γ"]),
        ("しぐま", &["σ", "Σ", "ς"]),
        ("shiguma", &["σ", "Σ", "ς"]),
        ("シグマ", &["σ", "Σ", "ς"]),
        ("おめが", &["ω", "Ω"]),
    ] {
        for convert in [false, true] {
            let mut s = if convert { plain() } else { Session::new() };
            type_str(&mut s, &c, reading);
            if convert {
                assert!(s.handle(&c, Key::Space));
                assert!(s.handle(&c, Key::Space));
            }
            let list = s
                .candidates()
                .unwrap_or_else(|| panic!("{reading} did not offer any candidates"));
            if !convert {
                assert!(
                    list.items.len() <= 5,
                    "{reading} exceeded the suggestion limit"
                );
            }
            // Typing shows only the first symbols; conversion lists them all.
            let expected = if convert { symbols } else { &symbols[..1] };
            for symbol in expected {
                assert!(
                    list.items.iter().any(|item| item == symbol)
                        || !convert && s.preedit().text == *symbol,
                    "{reading} -> {symbol} missing from {:?}",
                    list.items
                );
            }
            if let Some(index) = list.items.iter().position(|item| item == symbols[0]) {
                assert!(s.select_candidate(&c, index));
            } else {
                assert!(s.handle(&c, Key::Enter));
            }
            assert_eq!(s.take_commit(), symbols[0]);
        }
    }
}

#[test]
fn symbol_suggestions_keep_the_plain_conversion_without_live_conversion() {
    let Some(c) = converter() else { return };
    for (keys, plain, symbol) in [
        ("shiguma", "シグマ", "σ"),
        ("arufa", "アルファ", "α"),
        ("maru", "丸", "○"),
        ("yajirusi", "矢印", "→"),
    ] {
        let mut s = Session::new();
        s.options.live_conversion = false;
        type_str(&mut s, &c, keys);
        let list = s.candidates().unwrap();
        assert_eq!(list.items[0], plain, "{keys}: {:?}", list.items);
        assert!(
            list.items.iter().any(|item| item == symbol),
            "{keys}: {:?}",
            list.items
        );
        assert!(s.select_candidate(&c, 0));
        assert_eq!(s.take_commit(), plain);
    }
}

#[test]
fn symbol_suggestions_leave_room_for_predictions() {
    let Some(c) = converter() else { return };
    for keys in ["kakeru", "batu", "kakudo", "kigou", "yajirusi"] {
        let mut s = Session::new();
        type_str(&mut s, &c, keys);
        let list = s.candidates().unwrap();
        let symbols = list
            .items
            .iter()
            .filter(|item| {
                !item
                    .chars()
                    .any(|ch| ('ぁ'..='ヶ').contains(&ch) || ('一'..='鿿').contains(&ch))
            })
            .count();
        assert!(symbols <= 2, "{keys}: {:?}", list.items);
    }
}

#[test]
fn dates_follow_the_word_they_stand_for() {
    for (reading, learned, expected) in [
        ("きょう", None, &["今日"][..]),
        ("きょう", Some("強"), &["強", "今日"]),
        ("きのう", Some("昨日"), &["昨日"]),
        ("きのう", Some("機能"), &["機能", "昨日"]),
    ] {
        let Some(c) = converter() else { return };
        let c = c.with_history(sweet_engine::UserHistory::new());
        if let Some(surface) = learned {
            c.learn(reading, surface);
        }
        let mut s = plain();
        type_and_convert(&mut s, &c, reading);
        assert!(s.handle(&c, Key::Space));
        let items = s.candidates().unwrap().items;
        let date = items
            .iter()
            .position(|item| item.starts_with("20"))
            .unwrap();
        assert_eq!(items[..date], *expected, "{reading}: {items:?}");
    }
}

#[test]
fn symbol_conversion_keeps_candidates_beyond_the_first_page() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_and_convert(&mut s, &c, "まるつきすうじ");
    assert!(s.handle(&c, Key::Space));
    let list = s.candidates().unwrap();
    let index = list.items.iter().position(|item| item == "⑳").unwrap();
    assert!(index >= list.page_size);
    assert!(s.select_candidate(&c, index));
    assert_eq!(s.take_commit(), "⑳");
}

#[test]
fn question_conversion_keeps_punctuation_and_colloquial_kana() {
    let Some(c) = converter() else { return };
    for (keys, expected) in [
        ("gakusyuu,dou?", "学習、どう？"),
        ("arika?", "ありか？"),
        ("konkaihanasika?", "今回はなしか？"),
    ] {
        let mut s = plain();
        type_and_convert(&mut s, &c, keys);
        assert_eq!(s.preedit().text, expected);
        assert_eq!(confirm(&mut s, &c), expected);
    }
}

#[test]
fn halfwidth_space_option_changes_inserted_spaces_without_disabling_conversion() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    s.options.halfwidth_space = false;
    assert!(s.handle(&c, Key::Space));
    assert_eq!(s.take_commit(), "\u{3000}");
    assert!(s.handle(&c, Key::HalfSpace));
    assert_eq!(s.take_commit(), " ");

    type_str(&mut s, &c, "nihonn");
    assert!(s.handle(&c, Key::HalfSpace));
    assert_eq!(s.take_commit(), "にほん ");

    s.options.halfwidth_space = true;
    assert!(s.handle(&c, Key::Space));
    assert_eq!(s.take_commit(), " ");
    type_and_convert(&mut s, &c, "nihongo");
    assert_eq!(s.preedit().text, "日本語");
    assert_eq!(s.take_commit(), "");
    assert!(s.handle(&c, Key::HalfSpace));
    assert_eq!(s.take_commit(), "日本語 ");
    assert!(!s.is_active());
}

#[test]
fn typed_input_stays_original_until_committed() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "konnnitihk");
    assert_eq!(s.typed_input(), "konnnitihk");
    assert!(s.handle(&c, Key::Backspace));
    assert_eq!(s.typed_input(), "konnnitih");
    type_str(&mut s, &c, "a");
    assert_eq!(s.preedit().text, "こんにちは");
    assert_eq!(s.typed_input(), "konnnitiha");
    assert!(s.handle(&c, Key::Space));
    assert_eq!(s.typed_input(), "konnnitiha");
    assert!(s.handle(&c, Key::Enter));
    assert!(s.typed_input().is_empty());
}

#[test]
fn typed_input_keeps_romaji_after_editing_the_reading() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "nihongo");
    assert!(s.handle(&c, Key::Left));
    assert_eq!(s.typed_input(), "nihongo");
    assert!(s.handle(&c, Key::Delete));
    assert_eq!(s.preedit().text, "にほん");
    assert_eq!(s.typed_input(), "nihon");
}

#[test]
fn typed_input_display_switches_between_romaji_and_reading() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    s.options.live_conversion = true;
    s.options.show_typed_input = true;
    type_str(&mut s, &c, "konnnitiha");
    assert_eq!(s.typed_input_display(), "konnnitiha");
    s.options.typed_input_style = sweet_engine::TypedInputStyle::Reading;
    assert_eq!(s.typed_input_display(), "こんにちは");
    assert!(s.handle(&c, Key::Backspace));
    assert_eq!(s.typed_input_display(), "こんにち");
    assert!(s.handle(&c, Key::Enter));
    assert!(s.typed_input_display().is_empty());
}

#[test]
fn backspace_reopens_romaji_after_a_mistyped_key() {
    let Some(c) = converter() else { return };
    for (mistyped, deletes, rest, expected) in [
        ("githyb", 2, "ub,", "GitHub、"),
        ("anthorpic", 5, "ropic,", "Anthropic、"),
        ("konnbanwq", 1, "a", "こんばんは"),
    ] {
        let mut s = Session::new();
        type_str(&mut s, &c, mistyped);
        for _ in 0..deletes {
            assert!(s.handle(&c, Key::Backspace));
        }
        type_str(&mut s, &c, rest);
        assert_eq!(s.preedit().text, expected);
        assert_eq!(confirm(&mut s, &c), expected);
    }

    let mut s = plain();
    type_str(&mut s, &c, "kya");
    assert!(s.handle(&c, Key::Backspace));
    assert_eq!(s.preedit().text, "き");
}

#[test]
fn listed_english_word_preserves_a_following_japanese_ending() {
    let Some(c) = converter() else { return };
    for (input, expected) in [("busydesu", "busyです"), ("busy", "busy")] {
        for convert in [false, true] {
            let mut s = Session::new();
            type_str(&mut s, &c, input);
            if convert {
                assert!(s.handle(&c, Key::Space));
            }
            assert_eq!(s.preedit().text, expected);
            assert_eq!(confirm(&mut s, &c), expected);
        }
    }
}

#[test]
fn lattice_prefers_currency_and_weather_homophones_in_context() {
    let Some(c) = converter() else { return };
    for (input, expected) in [
        ("1000enn", "1000円"),
        ("1,000ennwoshiharau", "1,000円を支払う"),
        ("kyouhaamegafutteiru", "今日は雨が降っている"),
        ("yukigafutteita", "雪が降っていた"),
        ("hatawofutteiru", "旗を振っている"),
    ] {
        let mut s = plain();
        type_and_convert(&mut s, &c, input);
        assert_eq!(confirm(&mut s, &c), expected);
    }
}

#[test]
fn exposes_exact_homophones_beyond_the_ranked_candidates() {
    let Some(c) = converter() else { return };
    let reading = "こう";
    let ranked = c.segment_candidates(reading, 40);
    let exact = c.dictionary().lookup(reading);
    let omitted = exact
        .iter()
        .find(|word| !ranked.iter().any(|candidate| candidate == word.surface))
        .expect("the bounded ranking should omit some exact matches");

    let mut s = plain();
    type_str(&mut s, &c, "kou");
    s.handle(&c, Key::Space);
    let first = s.preedit().text;
    assert!(s.open_candidates(&c));
    let list = s.candidates().unwrap();
    assert_eq!(list.items.first(), Some(&first));
    assert!(
        exact
            .iter()
            .all(|word| list.items.iter().any(|item| item == word.surface))
    );
    let index = list
        .items
        .iter()
        .position(|item| item == omitted.surface)
        .unwrap();
    assert!(s.select_candidate(&c, index));
    assert_eq!(s.take_commit(), omitted.surface);

    type_str(&mut s, &c, "kou");
    assert!(s.expand_predictions(&c));
    let list = s.candidates().unwrap();
    assert_eq!(list.kind, ListKind::Conversion);
    assert!(
        exact
            .iter()
            .all(|word| list.items.iter().any(|item| item == word.surface))
    );
}

#[test]
fn lists_the_typed_romaji_after_the_conversion_candidates() {
    let Some(c) = converter() else { return };
    let romaji = [
        "konnnitiwa",
        "KONNNITIWA",
        "Konnnitiwa",
        "ｋｏｎｎｎｉｔｉｗａ",
        "ＫＯＮＮＮＩＴＩＷＡ",
        "Ｋｏｎｎｎｉｔｉｗａ",
    ];

    let mut s = plain();
    type_str(&mut s, &c, "konnnitiwa");
    assert!(s.expand_predictions(&c));
    let items = s.candidates().unwrap().items;
    assert!(items.iter().any(|item| item == "こんにちわ"));
    assert_eq!(&items[items.len() - romaji.len()..], romaji);
    s.reset();

    // A segment shorter than the composition has no romaji of its own.
    type_str(&mut s, &c, "watasihagakusei");
    s.handle(&c, Key::Space);
    if s.preedit().spans.len() > 1 {
        assert!(s.open_candidates(&c));
        let items = s.candidates().unwrap().items;
        assert!(!items.iter().any(|item| item.is_ascii()));
    }
}

#[test]
fn shift_starts_english_until_space_or_enter() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    type_str(&mut s, &c, "kana");
    assert!(s.handle(&c, Key::ShiftedLetter('G')));
    assert_eq!(s.take_commit(), "かな");
    type_str(&mut s, &c, "it");
    assert!(s.handle(&c, Key::ShiftedLetter('H')));
    type_str(&mut s, &c, "ub");
    assert_eq!(s.preedit().text, "GitHub");
    assert!(s.candidates().is_none());
    assert!(s.live_request().is_none());
    assert!(s.handle(&c, Key::Space));
    assert_eq!(s.take_commit(), "GitHub ");
    assert!(!s.is_active());

    type_str(&mut s, &c, "kana");
    assert_eq!(s.preedit().text, "かな");
    assert!(s.handle(&c, Key::Escape));
    assert!(s.handle(&c, Key::ShiftedLetter('I')));
    assert!(s.handle(&c, Key::ShiftedLetter('M')));
    assert!(s.handle(&c, Key::ShiftedLetter('E')));
    assert_eq!(confirm(&mut s, &c), "かなIME");
    assert!(!s.is_active());
}

#[test]
fn temporary_english_supports_editing_and_cancellation() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    assert!(s.handle(&c, Key::ShiftedLetter('T')));
    type_str(&mut s, &c, "oo");
    assert!(s.handle(&c, Key::Left));
    assert!(s.handle(&c, Key::Delete));
    type_str(&mut s, &c, "ol");
    assert_eq!(s.preedit().text, "Tool");
    assert!(s.handle(&c, Key::Escape));
    assert_eq!(s.take_commit(), "");

    assert!(s.handle(&c, Key::ShiftedLetter('A')));
    assert!(s.handle(&c, Key::Backspace));
    assert!(!s.is_active());
    type_str(&mut s, &c, "a");
    assert_eq!(s.preedit().text, "あ");
}

#[test]
fn japanese_readings_convert_to_case_sensitive_technical_terms() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    for (reading, spelling) in [("aiemui-", "IME"), ("gittohabu", "GitHub")] {
        type_and_convert(&mut s, &c, reading);
        assert_eq!(s.preedit().text, spelling);
        assert_eq!(confirm(&mut s, &c), spelling);
    }
}

#[test]
fn japanese_readings_convert_to_game_names_and_music_genres() {
    let Some(c) = converter() else { return };
    for (romaji, katakana, expected) in [
        ("purojekutomu-n", "プロジェクトムーン", "ProjectMoon"),
        (
            "robotomi-ko-pore-syon",
            "ロボトミーコーポレーション",
            "LobotomyCorporation",
        ),
        (
            "raiburari-oburuina",
            "ライブラリーオブルイナ",
            "LibraryOfRuina",
        ),
        (
            "raiburarioburuina",
            "ライブラリオブルイナ",
            "LibraryOfRuina",
        ),
        ("rinbasukanpani-", "リンバスカンパニー", "LimbusCompany"),
        ("haipa-furippu", "ハイパーフリップ", "hyperflip"),
        ("dariakoa", "ダリアコア", "dariacore"),
        ("ji-zasukurabu", "ジーザスクラブ", "jesusclub"),
        ("ja-ji-kurabu", "ジャージークラブ", "jerseyclub"),
        ("ja-jikurabu", "ジャージクラブ", "jerseyclub"),
    ] {
        for typed in [romaji, katakana] {
            let mut s = plain();
            type_and_convert(&mut s, &c, typed);
            assert_eq!(s.preedit().text, expected, "{typed}");
            assert_eq!(confirm(&mut s, &c), expected);
        }
    }
}

#[test]
fn soundcloud_vocabulary_is_available_from_kana_and_romaji() {
    let Some(c) = converter() else { return };
    for (romaji, katakana, expected) in [
        ("saundokuraudo", "サウンドクラウド", "SoundCloud"),
        ("dejirukoa", "デジルコア", "digilcore"),
        ("shijirukoa", "シジルコア", "sigilcore"),
        ("bureikukoa", "ブレイクコア", "breakcore"),
        ("firi-kurabu", "フィリークラブ", "philly club"),
        ("puraguenubi-", "プラグエヌビー", "pluggnb"),
        ("dorifutofonku", "ドリフトフォンク", "drift phonk"),
        ("ha-dowe-bu", "ハードウェーブ", "hardwave"),
    ] {
        for typed in [romaji, katakana] {
            let mut s = plain();
            type_and_convert(&mut s, &c, typed);
            assert_eq!(s.preedit().text, expected, "{typed}");
        }
    }

    for (typed, first, alternative) in [
        ("じゃーじーくらぶ", "jerseyclub", "jersey club"),
        ("ふっとわーく", "フットワーク", "footwork"),
        ("ぷらぐ", "プラグ", "plugg"),
    ] {
        let mut s = plain();
        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, first, "{typed}");
        assert!(s.open_candidates(&c));
        assert!(
            s.candidates()
                .unwrap()
                .items
                .iter()
                .any(|item| item == alternative),
            "{alternative}",
        );
    }
}

#[test]
fn converts_ai_avatar_and_pc_vocabulary() {
    let Some(c) = converter() else { return };
    for (typed, expected) in [
        ("kuensantenroku", "Qwen3.6"),
        ("ジーエルエムゴテンサン", "GLM-5.3"),
        ("ji-ji-yu-efu", "GGUF"),
        ("けーぶいきゃっしゅ", "KVキャッシュ"),
        ("エヌディーエムエフ", "NDMF"),
        ("ma-jia-machua", "Merge Armature"),
        ("きせかえぎみっく", "着せ替えギミック"),
        ("えーえむでぃーえきすぽ", "AMD EXPO"),
        ("enubuiemui-", "NVMe"),
        ("かんいすいれい", "簡易水冷"),
    ] {
        let mut s = plain();
        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected, "{typed}");
    }

    let mut s = plain();
    type_and_convert(&mut s, &c, "ragu");
    assert_eq!(s.preedit().text, "ラグ");
    assert!(s.open_candidates(&c));
    assert!(
        s.candidates()
            .unwrap()
            .items
            .iter()
            .any(|item| item == "RAG")
    );
}

#[test]
fn bundled_spellings_convert_live_from_letters_digits_and_symbols() {
    let Some(c) = converter() else { return };
    for (typed, expected) in [
        ("m。2", "M.2"),
        ("m.2", "M.2"),
        ("m2", "M.2"),
        ("ｍ．２", "M.2"),
        ("glm-5.3", "GLM-5.3"),
        ("qwen3。6", "Qwen3.6"),
        ("gemma4", "Gemma 4"),
        ("q4_k_m", "Q4_K_M"),
        ("node。js", "Node.js"),
        ("miniーitx", "Mini-ITX"),
        ("c++", "C++"),
        ("ci/cd", "CI/CD"),
        ("ndmf", "NDMF"),
        ("vrcquesttools", "VRCQuestTools"),
        ("mergearmature", "Merge Armature"),
        ("gguf", "GGUF"),
        ("vllm", "vLLM"),
        ("comfyui", "ComfyUI"),
        ("nvme", "NVMe"),
        ("amdexpo", "AMD EXPO"),
        ("projectmoon", "ProjectMoon"),
    ] {
        let mut s = Session::new();
        type_str(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected, "{typed}");
        assert_eq!(confirm(&mut s, &c), expected, "{typed}");

        let mut s = plain();
        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected, "{typed}");
    }
}

#[test]
fn dedicated_symbol_keys_stay_in_a_bundled_spelling() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    type_str(&mut s, &c, "m");
    assert!(s.handle_symbol(&c, '。'));
    assert_eq!(s.take_commit(), "");
    type_str(&mut s, &c, "2");
    assert_eq!(s.preedit().text, "M.2");
    assert!(s.handle(&c, Key::Backspace));
    assert_ne!(s.preedit().text, "M.2");
    type_str(&mut s, &c, "2");
    assert_eq!(s.preedit().text, "M.2");

    for typed in ["arigatou", "m2", "gg"] {
        let mut s = Session::new();
        type_str(&mut s, &c, typed);
        assert!(!s.handle_symbol(&c, '。'), "{typed}");
    }
}

#[test]
fn lowercase_technical_terms_convert_to_their_canonical_spelling() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    for (typed, expected) in [("ime", "IME"), ("ieee", "IEEE"), ("github", "GitHub")] {
        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected);
        assert_eq!(confirm(&mut s, &c), expected);
    }

    type_and_convert(&mut s, &c, "ime-ji");
    assert_eq!(s.preedit().text, "イメージ");
}

#[test]
fn technical_spellings_offer_ordered_kana_candidates() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    for (typed, expected) in [
        ("nginx", ["Nginx", "ﾝｷﾞｯｸｽ", "エンジンエックス"]),
        ("ieee", ["IEEE", "アイエエエ", "アイトリプルイー"]),
        (
            "kubectl",
            ["kubectl", "キューブコントロール", "キューブシーティーエル"],
        ),
        ("sql", ["SQL", "エスキューエル", "シークェル"]),
    ] {
        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected[0]);
        assert!(s.handle(&c, Key::Space));
        let list = s.candidates().expect("technical spelling candidates");
        assert_eq!(list.items[..expected.len()], expected, "{typed}");
        assert_eq!(s.preedit().text, expected[1]);
        assert_eq!(confirm(&mut s, &c), expected[1]);
    }
}

#[test]
fn technical_spellings_convert_from_kana_aliases() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    for (typed, expected) in [
        ("ngikkusu", "Nginx"),
        ("ンギックス", "Nginx"),
        ("ﾝｷﾞｯｸｽ", "Nginx"),
        ("ンギンクス", "Nginx"),
        ("ennjinnekkusu", "Nginx"),
        ("aieee", "IEEE"),
        ("アイエエエ", "IEEE"),
        ("しーくぇる", "SQL"),
        ("ぽすぐれ", "PostgreSQL"),
        ("クベコン", "kubectl"),
    ] {
        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected, "{typed}");
        assert_eq!(confirm(&mut s, &c), expected);
    }

    for (key, kana) in [
        (Key::ToKatakana, "ンギックス"),
        (Key::ToHalfKatakana, "ﾝｷﾞｯｸｽ"),
    ] {
        type_str(&mut s, &c, "ngikkusu");
        assert!(s.handle(&c, key));
        assert_eq!(s.preedit().text, kana);
        assert!(s.handle(&c, Key::Space));
        assert_eq!(s.preedit().text, "Nginx");
        assert_eq!(confirm(&mut s, &c), "Nginx");
    }
}

#[test]
fn standalone_interjections_stay_in_hiragana_until_explicit_conversion() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    for (typed, expected) in [
        ("oo", "おお"),
        ("oo,", "おお、"),
        ("oo!", "おお！"),
        ("oo-", "おおー"),
        ("aa", "ああ"),
    ] {
        type_str(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected);
        assert!(s.live_request().is_none());
        assert_eq!(confirm(&mut s, &c), expected);
    }

    type_and_convert(&mut s, &c, "oo");
    assert!(s.handle(&c, Key::Space));
    let list = s.candidates().expect("explicit conversion candidates");
    assert!(list.items.iter().any(|item| item == "大"));
    assert!(s.select_candidate(
        &c,
        list.items.iter().position(|item| item == "おお").unwrap()
    ));
    assert_eq!(s.take_commit(), "おお");

    type_str(&mut s, &c, "ookii");
    assert_eq!(s.preedit().text, "大きい");
}

#[test]
fn vrchat_terms_convert_from_short_readings_and_ascii() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    for (typed, expected) in [
        ("funyaosu", "ふにゃオス"),
        ("fizubo", "PhysBone"),
        ("mojuaba", "Modular Avatar"),
        ("abaopu", "Avatar Optimizer"),
        ("physbone", "PhysBone"),
        ("vrchat", "VRChat"),
        ("liltoon", "lilToon"),
    ] {
        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected, "{typed}");
        assert_eq!(confirm(&mut s, &c), expected);
    }

    type_and_convert(&mut s, &c, "fizubowoireru");
    assert!(s.preedit().text.starts_with("PhysBoneを"));
    assert!(s.handle(&c, Key::Enter));
    assert!(s.take_commit().starts_with("PhysBoneを"));

    type_and_convert(&mut s, &c, "buicha");
    assert!(s.handle(&c, Key::Space));
    let list = s.candidates().expect("VRChat conversion candidates");
    assert!(list.items.iter().any(|item| item == "VRChat"));
    assert!(list.items.iter().any(|item| item == "ぶいちゃ"));
}

#[test]
fn net_slang_converts_from_meme_readings() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    for (typed, expected) in [
        ("romusenn", "ROM専"),
        ("dohakusinn", "（ド迫真）"),
        ("sui-toaiemui-", "Sweet IME"),
    ] {
        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected, "{typed}");
        assert_eq!(confirm(&mut s, &c), expected);
    }

    // Ordinary readings keep their ordinary first candidate.
    for (typed, first) in [
        ("iizokore", "いいぞこれ"),
        ("yarimasune", "やりますね"),
        ("hakusin", "迫真"),
    ] {
        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, first, "{typed}");
        s.reset();
    }

    // 男の子 stays first; 男の娘 is the next candidate.
    type_and_convert(&mut s, &c, "otokonoko");
    assert_eq!(s.preedit().text, "男の子");
    assert!(s.handle(&c, Key::Space));
    assert_eq!(s.preedit().text, "男の娘");
    s.reset();
}

#[test]
fn compose_convert_commit() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "kyouhaiitenkidesune");
    assert_eq!(s.preedit().text, "きょうはいいてんきですね");
    s.handle(&c, Key::Space);
    let p = s.preedit();
    assert_eq!(p.text, "今日はいい天気ですね");
    assert!(p.spans.len() >= 2);
    assert_eq!(p.spans[0].2, SpanAttr::Focused);
    assert!(s.candidates().is_none());
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "今日はいい天気ですね");
    assert!(!s.is_active());
}

#[test]
fn best_path_matches_the_first_nbest_candidate() {
    let Some(c) = converter() else { return };
    for (reading, boundaries) in [
        ("きしゃのきしゃ", &[][..]),
        ("きょうはいいてんきですね", &[9, 12][..]),
        ("ぶいちゃであそぶ", &[][..]),
        ("きのうabcのかいぎ", &[12][..]),
    ] {
        let best = c.convert(reading, boundaries, 1);
        let ranked = c.convert(reading, boundaries, 5);
        assert_eq!(best[0].cost, ranked[0].cost, "{reading}");
        assert_eq!(best[0].segments, ranked[0].segments, "{reading}");
    }
}

#[test]
fn candidate_window_and_selection() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "kisha");
    s.handle(&c, Key::Space);
    s.handle(&c, Key::Space);
    let list = s.candidates().expect("window open");
    assert!(list.items.len() > 3, "{:?}", list.items);
    assert_eq!(list.selected, 1);
    s.handle(&c, Key::Char('3'));
    let committed = s.take_commit();
    assert_eq!(committed, list.items[2]);
}

#[test]
fn motion_compounds_split_into_editable_segments() {
    let Some(c) = converter() else { return };
    for (reading, expected) in [
        ("えいがをみにいく", vec!["映画を", "見に", "行く"]),
        ("たべにくる", vec!["食べに", "来る"]),
        ("あそびにいった", vec!["遊びに", "行った"]),
        ("てつだってくれる", vec!["手伝ってくれる"]),
        ("みにくい", vec!["醜い"]),
    ] {
        let results = c.convert_best(reading, &[], "");
        let actual: Vec<_> = results[0]
            .segments
            .iter()
            .map(|s| s.surface.as_str())
            .collect();
        assert_eq!(actual, expected, "{reading}");
    }
    let mut session = plain();
    type_str(&mut session, &c, "miniiku");
    session.handle(&c, Key::Space);
    let preedit = session.preedit();
    assert_eq!(preedit.text, "見に行く");
    assert_eq!(preedit.spans.len(), 2);
    session.handle(&c, Key::Right);
    assert_eq!(session.preedit().spans[1].2, SpanAttr::Focused);
    session.handle(&c, Key::Space);
    let candidates = session.candidates().expect("second clause candidates");
    assert!(candidates.items.iter().any(|item| item == "行く"));
}

#[test]
fn return_to_original_form_keeps_editable_bunsetsu() {
    let Some(c) = converter() else { return };
    for (reading, expected) in [
        ("もとにもどして", ["元に", "戻して"]),
        ("もとにもどした", ["元に", "戻した"]),
        ("はこにもどして", ["箱に", "戻して"]),
        ("ほんにもどして", ["本に", "戻して"]),
    ] {
        let results = c.convert_best(reading, &[], "");
        let actual: Vec<_> = results[0]
            .segments
            .iter()
            .map(|s| s.surface.as_str())
            .collect();
        assert_eq!(actual, expected, "{reading}");
    }
}

#[test]
fn resize_segment() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "watashihanihonjindesu");
    s.handle(&c, Key::Space);
    let before = s.preedit().spans.len();
    s.handle(&c, Key::ShrinkSegment);
    let p = s.preedit();
    assert!(p.spans.len() >= before, "{p:?}");
    s.handle(&c, Key::ExtendSegment);
    s.handle(&c, Key::Enter);
    assert!(!s.take_commit().is_empty());
}

fn extend_to_the_end(s: &mut Session, c: &Converter) {
    for _ in 0..20 {
        s.handle(c, Key::ExtendSegment);
    }
}

#[test]
fn extending_the_first_segment_to_the_end_makes_one_segment() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_and_convert(&mut s, &c, "aiueokaki");
    assert!(s.preedit().spans.len() >= 2, "{:?}", s.preedit());
    extend_to_the_end(&mut s, &c);
    let p = s.preedit();
    assert_eq!(p.spans.len(), 1, "{p:?}");
}

#[test]
fn extending_a_later_segment_to_the_end_joins_the_rest() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_and_convert(&mut s, &c, "kyouhatenkigayoidesune");
    let before = s.preedit().spans.len();
    assert!(before >= 3, "{:?}", s.preedit());
    assert!(s.handle(&c, Key::Right));
    extend_to_the_end(&mut s, &c);
    let p = s.preedit();
    assert_eq!(p.spans.len(), 2, "{p:?}");
}

#[test]
fn delete_last_segment_preserves_surviving_focus_and_choices() {
    for focus in [Key::Home, Key::Right, Key::End] {
        let Some(c) = converter() else { return };
        let mut s = plain();
        type_str(&mut s, &c, "kyouhatenkigayoidesune");
        for key in [Key::Space, Key::ToKatakana, focus, Key::Space] {
            assert!(s.handle(&c, key));
        }
        assert!(s.preedit().spans.len() >= 3, "{focus:?} {:?}", s.preedit());
        for _ in 0..2 {
            let before = s.preedit();
            let selected = before
                .spans
                .iter()
                .position(|s| s.2 == SpanAttr::Focused)
                .unwrap();
            let last = before.spans.len() - 1;
            assert!(s.handle(&c, Key::DeleteSegment));
            let after = s.preedit();
            assert_eq!(after.text, &before.text[..before.spans[last].0]);
            assert_eq!(after.spans.len(), last);
            assert_eq!(after.spans[selected.min(last - 1)].2, SpanAttr::Focused);
            assert!(s.candidates().is_none());
            assert_eq!(s.take_commit(), "");
        }
        let remaining = s.preedit().text;
        type_str(&mut s, &c, "a");
        assert_eq!(s.take_commit(), remaining);
        assert_eq!(s.preedit().text, "あ");
    }
}

#[test]
fn undo_after_deleting_the_last_segment_restores_only_the_survivor() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "kyouhatenki");
    for key in [Key::Space, Key::End, Key::DeleteSegment, Key::ToHalfAscii] {
        assert!(s.handle(&c, key));
    }
    assert_eq!(s.preedit().text, "kyouha");
    assert_eq!(confirm(&mut s, &c), "kyouha");
    assert!(s.handle(&c, Key::UndoCommit));
    assert_eq!(s.preedit().text, "きょうは");
}

#[test]
fn ascii_keys_spell_the_focused_segment_of_several() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "kyouhatenki");
    s.handle(&c, Key::Space);
    let p = s.preedit();
    assert!(p.spans.len() >= 2, "{p:?}");
    s.handle(&c, Key::ToHalfAscii);
    let p = s.preedit();
    assert!(p.text.starts_with("kyouha"), "{p:?}");
    assert!(p.text.len() > "kyouha".len(), "{p:?}");
    s.handle(&c, Key::Right);
    s.handle(&c, Key::ToFullAscii);
    assert!(
        s.preedit().text.ends_with("ｔｅｎｋｉ"),
        "{:?}",
        s.preedit()
    );
}

#[test]
fn caret_editing_and_escape() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "kaki");
    s.handle(&c, Key::Left);
    type_str(&mut s, &c, "n");
    s.handle(&c, Key::End);
    assert_eq!(s.preedit().text, "かんき");
    s.handle(&c, Key::Space);
    s.handle(&c, Key::Escape);
    assert_eq!(s.preedit().text, "かんき");
    s.handle(&c, Key::Escape);
    assert!(!s.is_active());
}

#[test]
fn cancelling_space_resumes_typing_at_the_end() {
    let Some(c) = converter() else { return };
    let check = |mut s: Session, expected: &str| {
        assert!(s.handle(&c, Key::Space), "{expected}");
        assert!(s.is_converting(), "{expected}");
        assert!(s.handle(&c, Key::Escape), "{expected}");
        assert!(!s.is_converting(), "{expected}");
        type_str(&mut s, &c, "a");
        assert_eq!(s.preedit().text, expected);
    };

    let trailing_n = typed(&c, "n");
    check(trailing_n, "な");

    let mut midword = plain();
    type_str(&mut midword, &c, "kaki");
    assert!(midword.handle(&c, Key::Left));
    type_str(&mut midword, &c, "n");
    check(midword, "かんきあ");
}

#[test]
fn an_unfinished_consonant_can_be_completed_after_moving_the_caret() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    type_str(&mut s, &c, "zuttopattidakda");
    assert!(s.handle(&c, Key::Left));
    let preedit = s.preedit();
    assert_eq!(&preedit.text[..preedit.caret], "ずっとぱっちだk");
    assert_eq!(&preedit.text[preedit.caret..], "だ");

    type_str(&mut s, &c, "e");
    let preedit = s.preedit();
    assert_eq!(&preedit.text[..preedit.caret], "ずっとぱっちだけ");
    assert_eq!(&preedit.text[preedit.caret..], "だ");
    assert!(s.handle(&c, Key::Space));
    assert_eq!(confirm(&mut s, &c), "ずっとパッチだけだ");
}

#[test]
fn transliterate_keys() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "ko-hi-");
    s.handle(&c, Key::ToKatakana);
    assert_eq!(s.preedit().text, "コーヒー");
    s.handle(&c, Key::ToHalfAscii);
    assert_eq!(s.preedit().text, "ko-hi-");
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "ko-hi-");
}

#[test]
fn transliterate_keys_repeat_the_same_result_by_default() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "aiu");
    for _ in 0..3 {
        assert!(s.handle(&c, Key::ToHiragana));
        assert_eq!(s.preedit().text, "あいう");
    }
}

#[test]
fn stepwise_transliteration_follows_microsoft_ime() {
    let Some(c) = converter() else { return };
    let cases: [(Key, &[&str]); 5] = [
        (Key::ToHiragana, &["あいう", "アいう", "アイう", "あいう"]),
        (Key::ToKatakana, &["アイウ", "アイう", "アいう", "アイウ"]),
        (Key::ToHalfKatakana, &["ｱｲｳ", "ｱｲう", "ｱいう", "ｱｲｳ"]),
        (Key::ToHalfAscii, &["aiu", "AIU", "Aiu", "aiu"]),
        (Key::ToFullAscii, &["ａｉｕ", "ＡＩＵ", "Ａｉｕ", "ａｉｕ"]),
    ];
    for (key, stages) in cases {
        let mut s = plain();
        s.options.stepwise_transliteration = true;
        type_str(&mut s, &c, "aiu");
        for stage in stages {
            assert!(s.handle(&c, key));
            assert_eq!(s.preedit().text, *stage, "{key:?}");
        }
        assert_eq!(confirm(&mut s, &c), stages[stages.len() - 1], "{key:?}");
    }
}

#[test]
fn stepwise_transliteration_restarts_after_another_key() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    s.options.stepwise_transliteration = true;
    type_str(&mut s, &c, "aiu");
    assert!(s.handle(&c, Key::ToHiragana));
    assert!(s.handle(&c, Key::ToHiragana));
    assert_eq!(s.preedit().text, "アいう");
    // Another transliteration key starts from its own first stage.
    assert!(s.handle(&c, Key::ToKatakana));
    assert_eq!(s.preedit().text, "アイウ");
    assert!(s.handle(&c, Key::ToHiragana));
    assert_eq!(s.preedit().text, "あいう");
    // So does the same key after moving between segments.
    assert!(s.handle(&c, Key::ToHiragana));
    assert_eq!(s.preedit().text, "アいう");
    assert!(s.handle(&c, Key::Right));
    assert!(s.handle(&c, Key::ToHiragana));
    assert_eq!(s.preedit().text, "あいう");
}

#[test]
fn kana_cycle_goes_through_katakana_half_katakana_and_hiragana() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "kana");
    for expected in ["カナ", "ｶﾅ", "かな", "カナ"] {
        assert!(s.handle(&c, Key::KanaCycle));
        assert_eq!(s.preedit().text, expected);
    }
    assert_eq!(confirm(&mut s, &c), "カナ");
}

#[test]
fn stepwise_transliteration_restarts_after_choosing_a_candidate() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    s.options.stepwise_transliteration = true;
    type_and_convert(&mut s, &c, "watasihanihonjindesu");
    let focused = |s: &Session| {
        let p = s.preedit();
        p.spans
            .iter()
            .find(|span| span.2 == SpanAttr::Focused)
            .map(|span| p.text[span.0..span.1].to_owned())
            .unwrap()
    };
    let first = focused(&s);
    assert!(s.handle(&c, Key::ToHiragana));
    assert!(s.handle(&c, Key::ToHiragana));
    // Touch keyboards keep the list open and choose from it, which moves
    // the focus to the next segment without a key press in between.
    assert!(s.open_candidates(&c));
    let selected = s.candidates().unwrap().selected;
    assert!(s.select_candidate(&c, selected));
    let next = focused(&s);
    assert_ne!(next, first);
    assert!(s.handle(&c, Key::ToHiragana));
    let shown = focused(&s);
    assert!(
        !shown.chars().any(|ch| ('ァ'..='ヶ').contains(&ch)),
        "F6 should start at hiragana, got {shown}"
    );
}

#[test]
fn kana_cycle_goes_on_from_the_form_shown() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "kana");
    // F7 shows katakana; the cycle then moves on to half-width katakana.
    assert!(s.handle(&c, Key::ToKatakana));
    assert_eq!(s.preedit().text, "カナ");
    assert!(s.handle(&c, Key::KanaCycle));
    assert_eq!(s.preedit().text, "ｶﾅ");
    assert!(s.handle(&c, Key::KanaCycle));
    assert_eq!(s.preedit().text, "かな");
}

#[test]
fn expanding_the_list_keeps_a_transliteration_selected() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_and_convert(&mut s, &c, "egao");
    assert!(s.handle(&c, Key::ToKatakana));
    assert_eq!(s.preedit().text, "エガオ");
    // Space inserts 😊 and other specials after the first candidate, then
    // moves on by one; Up returns to the katakana.
    assert!(s.handle(&c, Key::Space));
    assert!(s.handle(&c, Key::Up));
    assert_eq!(s.preedit().text, "エガオ");
    assert_eq!(confirm(&mut s, &c), "エガオ");
}

#[test]
fn learns_selected_candidate() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "kisha");
    s.handle(&c, Key::Space);
    let first = s.preedit().text;
    s.handle(&c, Key::Space); // open window, select 2nd
    let second = s.candidates().unwrap().items[1].clone();
    assert_ne!(first, second);
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), second);

    // Now the learned word wins, alone and inside a sentence.
    type_str(&mut s, &c, "kisha");
    s.handle(&c, Key::Space);
    assert_eq!(s.preedit().text, second);
    s.handle(&c, Key::Enter);
    s.take_commit();
    type_str(&mut s, &c, "ashitakishaninarimasu");
    s.handle(&c, Key::Space);
    assert!(s.preedit().text.contains(&second), "{}", s.preedit().text);
}

#[test]
fn private_field_learns_nothing() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    s.private = true;
    type_str(&mut s, &c, "kisha");
    s.handle(&c, Key::Space);
    let first = s.preedit().text;
    s.handle(&c, Key::Space);
    let second = s.candidates().unwrap().items[1].clone();
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), second);

    type_str(&mut s, &c, "kisha");
    s.handle(&c, Key::Space);
    assert_eq!(s.preedit().text, first);
}

#[test]
fn deleting_a_live_segment_then_typing_matches_fresh_input() {
    let Some(c) = converter() else { return };
    for (input, prefix, shown) in [("kisha", "", ""), ("kyouhatenki", "kyouha", "今日は")] {
        let mut s = Session::new();
        type_str(&mut s, &c, input);
        assert!(s.handle(&c, Key::DeleteSegment));
        assert_eq!(s.preedit().text, shown);
        assert_eq!(s.is_active(), !prefix.is_empty());
        type_str(&mut s, &c, "a");
        let mut fresh = Session::new();
        type_str(&mut fresh, &c, &format!("{prefix}a"));
        assert_eq!(s.preedit(), fresh.preedit());
        assert_eq!(s.take_commit(), "");
    }
}

#[test]
fn unchanged_live_kana_can_be_deleted_and_retyped() {
    let Some(c) = converter() else { return };
    for (prefix, shown) in [("", ""), ("kyouha", "今日は")] {
        let mut s = Session::new();
        type_str(&mut s, &c, prefix);
        for _ in 0..2 {
            type_str(&mut s, &c, "kore");
            assert_eq!(s.preedit().text, format!("{shown}これ"));
            assert!(s.handle(&c, Key::DeleteSegment));
            assert_eq!(s.preedit().text, shown);
            assert_eq!(s.take_commit(), "");
        }
    }
}

#[test]
fn rejected_segment_deletion_preserves_undo_and_unfinished_shortcodes() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "kyou");
    assert!(s.handle(&c, Key::Enter));
    s.take_commit();
    assert!(s.can_undo());
    assert!(!s.handle(&c, Key::DeleteSegment));
    assert!(s.can_undo());

    // The composition keeps the key even when nothing can be deleted.
    type_str(&mut s, &c, "tyuui:tyuui");
    assert!(s.handle(&c, Key::DeleteSegment));
    assert_eq!(s.preedit().text, "ちゅうい:tyuui");
}

#[test]
fn segment_deletion_uses_the_live_boundary_before_shortcode_reopening() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    type_str(&mut s, &c, "kyouhatenki:k");
    assert!(s.can_delete_segment());
    assert!(s.handle(&c, Key::DeleteSegment));
    assert_eq!(s.preedit().text, "今日は");
}

#[track_caller]
fn delete_displayed(s: &mut Session, c: &Converter, tab: bool) {
    if tab {
        assert!(s.handle(c, Key::Tab));
        assert!(s.is_converting());
    }
    assert!(s.handle(c, Key::DeleteSegment), "tab={tab}");
}

fn preview(parts: &[(&str, &str)]) -> Conversion {
    Conversion {
        segments: parts
            .iter()
            .map(|&(reading, surface)| Segment {
                reading: reading.into(),
                surface: surface.into(),
                words: Vec::new(),
            })
            .collect(),
        cost: 0,
    }
}

#[test]
fn worker_delivers_the_reranked_conversion_for_segment_deletion() {
    use std::time::Duration;
    use sweet_engine::live::LiveConversionWorker;

    static WORKER: LiveConversionWorker = LiveConversionWorker::new();
    let Some(c) = converter() else { return };
    let c = Box::leak(Box::new(c.with_reranker(Box::new(PickLast))));
    let mut s = typed(c, "kyouhatenki");
    let (reading, left) = s.live_request().unwrap();
    let expected = c.convert_best(&reading, &[], &left).remove(0);
    assert_ne!(expected.surface(), s.preedit().text);
    let (tx, rx) = std::sync::mpsc::channel();
    WORKER.submit(c, reading.clone(), left.clone(), move |request, winner| {
        tx.send((request, winner)).unwrap();
    });
    let (request, winner) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(request, reading);
    assert_eq!(winner, expected);
    assert!(s.apply_live_for(&request, &left, &winner));
    assert_eq!(s.preedit().text, expected.surface());
    assert!(s.handle(c, Key::DeleteSegment));
    let kept = &expected.segments[..expected.segments.len() - 1];
    assert_eq!(
        sweet_engine::romaji::to_hiragana(&s.typed_input()),
        kept.iter()
            .map(|seg| seg.reading.as_str())
            .collect::<String>()
    );
}

#[test]
fn tab_deletion_uses_the_displayed_boundary_for_the_same_reading() {
    let Some(c) = converter() else { return };
    let reading = "きょうはてんき";
    let joined = &c.convert(reading, &[reading.len()], 1)[0];
    assert_eq!(joined.segments.len(), 1);
    let rewritten = preview(&[("きょう", "今日"), ("はてんき", "派天気")]);
    let stale = preview(&[("きょう", "別")]);
    for (winner, expected) in [(joined, ""), (&rewritten, "kyou")] {
        for tab in [false, true] {
            let mut s = typed(&c, "kyouhatenki");
            assert_eq!(s.preedit().text, joined.surface());
            assert_eq!(
                s.apply_live_conversion(reading, winner),
                winner.surface() != joined.surface()
            );
            assert!(!s.apply_live_for(reading, "古い", &stale));
            assert!(!s.apply_live_conversion("きょう", &stale));
            delete_displayed(&mut s, &c, tab);
            assert_eq!(s.typed_input(), expected, "tab={tab}, winner={winner:?}");
        }
    }
}

#[test]
fn refined_prefix_keeps_the_lattice_tail_until_refinement_arrives() {
    let Some(c) = converter() else { return };
    let mut s = typed(&c, "kyouha");
    assert!(s.apply_live_conversion("きょうは", &preview(&[("きょうは", "今日派")])));
    type_str(&mut s, &c, "ame");
    assert_eq!(s.preedit().text, "今日派雨");
    assert!(s.handle(&c, Key::DeleteSegment));
    assert_eq!(s.typed_input(), "kyouha");
}

#[test]
fn delete_segment_keeps_unfinished_romaji_inside_the_ime() {
    let Some(c) = converter() else { return };
    let mut s = typed(&c, "ky");
    assert!(s.can_delete_segment());
    assert!(s.handle(&c, Key::DeleteSegment));
    assert_eq!(s.typed_input(), "k");
    assert!(s.handle(&c, Key::DeleteSegment));
    assert!(!s.is_active());
    assert!(!s.can_delete_segment());
    assert!(!s.handle(&c, Key::DeleteSegment));
    assert_eq!(s.take_commit(), "");
}

#[track_caller]
fn check_prefix(s: &mut Session, c: &Converter, tab: bool, reading: &str, old: &Conversion) {
    let input = s.typed_input().into_owned();
    s.apply_live_conversion(reading, old);
    assert!(s.can_delete_segment(), "{input}, tab={tab}");
    delete_displayed(s, c, tab);
    assert!(
        matches!(s.typed_input(), std::borrow::Cow::Borrowed("kyouha")),
        "{input}, tab={tab}, got {:?}",
        s.typed_input()
    );
    assert!(!s.apply_live_conversion(reading, old), "{input}, tab={tab}");
    assert_eq!(s.preedit().text, "今日は", "{input}, tab={tab}");
}

#[test]
fn delete_segment_removes_dangling_keys_and_does_not_restore_deleted_text() {
    let Some(c) = converter() else { return };
    let old = preview(&[("きょうは", "今日は"), ("あめ", "雨")]);
    for tail in ["k", "n", "ky"] {
        for tab in [false, true] {
            let mut s = typed(&c, "kyouhahare");
            assert!(s.handle(&c, Key::DeleteSegment));
            type_str(&mut s, &c, &format!("ame{tail}"));
            check_prefix(&mut s, &c, tab, "きょうはあめ", &old);
            type_str(&mut s, &c, "hare");
            assert_eq!(s.typed_input(), "kyouhahare");
            assert!(s.handle(&c, Key::DeleteSegment));
            assert_eq!(s.preedit().text, "今日は");
            assert_eq!(s.take_commit(), "");
        }
    }
}

#[test]
fn delete_segment_handles_sh_both_pending_and_in_a_spelling() {
    let Some(c) = converter() else { return };
    let sh_in_mesh = ("kyouhaamesh", "きょうはあめsh");
    let pending_sh = ("kyouhaharesh", "きょうははれ");
    for (input, reading) in [sh_in_mesh, pending_sh] {
        for tab in [false, true] {
            let mut s = typed(&c, input);
            assert_eq!(s.live_request().unwrap().0, reading);
            if tab {
                let suggested = s.candidates().is_some();
                assert!(s.handle(&c, Key::Tab));
                assert_eq!(s.is_converting(), suggested);
            }
            assert!(s.handle(&c, Key::DeleteSegment));
            assert_eq!(s.typed_input(), "kyouha", "{input}, tab={tab}");
            assert_eq!(s.preedit().text, "今日は");
            assert_eq!(s.take_commit(), "");
        }
    }
}

#[test]
fn delete_segment_uses_the_refined_boundary_when_sh_completes_mesh() {
    let Some(c) = converter() else { return };
    let mut s = typed(&c, "kyouhaamesh");
    let winner = preview(&[("きょうは", "今日は"), ("あ", "あ"), ("めsh", "mesh")]);
    assert!(s.apply_live_conversion("きょうはあめsh", &winner));
    assert_eq!(s.preedit().text, "今日はあmesh");
    assert!(s.handle(&c, Key::DeleteSegment));
    assert_eq!(s.typed_input(), "kyouhaa");
    assert_eq!(s.preedit(), typed(&c, "kyouhaa").preedit());
    assert_eq!(s.take_commit(), "");
}

#[test]
fn delete_segment_replays_only_a_verified_prefix_before_a_typo() {
    let Some(c) = converter() else { return };
    let old = preview(&[("きょうは", "今日は"), ("あめはれ", "雨晴")]);
    for tab in [false, true] {
        let mut s = typed(&c, "kyouhaamekhare");
        assert_eq!(s.live_request().unwrap().0, "きょうはあめはれ");
        check_prefix(&mut s, &c, tab, "きょうはあめはれ", &old);
        type_str(&mut s, &c, "ame");
        assert_eq!(s.typed_input(), "kyouhaame");
        assert_eq!(s.take_commit(), "");
    }
}

#[test]
fn delete_segment_accepts_a_repaired_prefix() {
    let Some(c) = converter() else { return };
    let mut s = typed(&c, "saisiylono,");
    let old = preview(&[("さいしょ", "最初"), ("の、", "の、")]);
    s.apply_live_conversion("さいしょの、", &old);
    assert!(s.can_delete_segment());
    assert!(s.handle(&c, Key::DeleteSegment));
    assert_eq!(s.preedit().text, "最初");
    assert_eq!(s.take_commit(), "");
}

#[test]
fn pending_consonant_preserves_the_refined_boundary() {
    let Some(c) = converter() else { return };
    let mut s = typed(&c, "kyouhatenki");
    let surface = s.preedit().text;
    assert!(!s.apply_live_conversion("きょうはてんき", &preview(&[("きょうはてんき", &surface)])));
    type_str(&mut s, &c, "k");
    assert_eq!(s.preedit().text, format!("{surface}k"));
    assert!(s.handle(&c, Key::DeleteSegment));
    assert_eq!(s.typed_input(), "");
}

#[test]
fn delete_segment_leaves_raw_and_unsegmented_input_alone() {
    let Some(c) = converter() else { return };
    let mut raw = plain();
    type_str(&mut raw, &c, "kisha");
    let mut refined = typed(&c, "kisha");
    assert!(refined.apply_live("きしゃ", "汽車"));
    let mut mid = typed(&c, "kaki");
    assert!(mid.handle(&c, Key::Left));
    let mut pending = plain();
    type_str(&mut pending, &c, "ky");
    for mut s in [raw, refined, mid, pending] {
        let before = s.preedit();
        assert!(s.handle(&c, Key::DeleteSegment));
        assert_eq!(s.preedit(), before);
        assert_eq!(s.take_commit(), "");
        type_str(&mut s, &c, "a");
        assert_ne!(s.preedit(), before);
        assert_eq!(s.take_commit(), "");
    }
}

#[test]
fn delete_segment_keeps_corrected_kana_when_raw_cannot_spell_it() {
    let Some(c) = converter() else { return };
    for tab in [false, true] {
        let mut s = typed(&c, "saisiylonohito");
        assert_eq!(s.preedit().text, "最初の人");
        delete_displayed(&mut s, &c, tab);
        assert_eq!(s.preedit().text, "最初の");
        type_str(&mut s, &c, "a");
        assert!(s.handle(&c, Key::ToHiragana));
        assert_eq!(s.preedit().text, "さいしょのあ");
        assert_eq!(s.take_commit(), "");
    }
}

#[test]
fn delete_segment_edits_only_pending_keys_without_a_reading() {
    let Some(c) = converter() else { return };
    for (input, remaining, continued) in [("ky", "k", "か"), ("n", "", "あ")] {
        let mut s = typed(&c, input);
        assert!(s.handle(&c, Key::DeleteSegment));
        assert_eq!(s.typed_input(), remaining);
        type_str(&mut s, &c, "a");
        assert_eq!(s.preedit().text, continued);
        assert_eq!(s.take_commit(), "");
    }
}

#[test]
fn live_conversion() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    s.options.suggestions = false;
    type_str(&mut s, &c, "kyouhaiitenkidesune");
    assert_eq!(s.preedit().text, "今日はいい天気ですね");
    // Pending romaji is shown after the converted part.
    s.handle(&c, Key::Char('k'));
    assert_eq!(s.preedit().text, "今日はいい天気ですねk");
    s.handle(&c, Key::Backspace);
    // First Esc reveals the reading, the second cancels.
    s.handle(&c, Key::Escape);
    assert_eq!(s.preedit().text, "きょうはいいてんきですね");
    s.handle(&c, Key::Escape);
    assert!(!s.is_active());
    // Enter commits the live result.
    type_str(&mut s, &c, "kyouhaiitenkidesune");
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "今日はいい天気ですね");
}

#[test]
fn repeated_live_deletion_refreshes_the_last_boundary_after_each_press() {
    let Some(c) = converter() else { return };
    for tab in [false, true] {
        let mut s = Session::new();
        type_str(&mut s, &c, "kyouhatenki");
        if tab {
            assert!(s.handle(&c, Key::Tab));
            assert!(s.is_converting());
        }
        for remaining in ["今日は", ""] {
            assert!(s.handle(&c, Key::DeleteSegment));
            assert_eq!(s.preedit().text, remaining);
        }
        type_str(&mut s, &c, "a");
        assert_eq!(s.preedit().text, "あ");
        assert_eq!(s.take_commit(), "");
    }
}

fn tab_with_pending_romaji(c: &Converter, input: &str) -> Session {
    let mut s = typed(c, input);
    assert!(s.handle(c, Key::Tab));
    assert_eq!(s.candidates().unwrap().kind, ListKind::Conversion);
    s
}

#[test]
fn tab_half_ascii_keeps_pending_romaji() {
    let Some(c) = converter() else { return };
    let mut s = tab_with_pending_romaji(&c, "kyouhatenkik");
    assert!(s.handle(&c, Key::ToHalfAscii));
    assert_eq!(s.preedit().text, "kyouhatenkik");
}

#[test]
fn tab_cancel_keeps_pending_romaji() {
    let Some(c) = converter() else { return };
    for keys in [
        &[Key::ShrinkSegment, Key::Escape][..],
        &[Key::Backspace],
        &[Key::Escape, Key::Escape],
    ] {
        for (input, tail, expected) in [
            ("kyouhatenkik", 'k', "きょうはてんきか"),
            ("kyouhatenkin", 'ん', "きょうはてんきな"),
        ] {
            let mut s = tab_with_pending_romaji(&c, input);
            for &key in keys {
                assert!(s.handle(&c, key), "{input}, {keys:?}, failed at {key:?}");
                if key == Key::ShrinkSegment {
                    assert!(s.preedit().spans.len() > 1);
                    assert!(s.preedit().text.ends_with(tail), "{:?}", s.preedit());
                }
            }
            assert!(!s.is_converting(), "{input}, {keys:?}");
            type_str(&mut s, &c, "a");
            assert!(s.handle(&c, Key::ToHiragana), "{input}, {keys:?}");
            assert_eq!(s.preedit().text, expected, "{input}, {keys:?}");
        }
    }
}

#[test]
fn tab_delete_segment_uses_the_last_live_boundary_then_resumes_typing() {
    let Some(c) = converter() else { return };
    for (input, remaining) in [("kyouhatenki", "kyouha"), ("kisha", "")] {
        let mut s = Session::new();
        type_str(&mut s, &c, input);
        assert!(s.handle(&c, Key::Tab));
        assert!(s.is_converting());
        assert!(s.handle(&c, Key::DeleteSegment));
        assert!(!s.is_converting());
        let mut fresh = Session::new();
        type_str(&mut fresh, &c, remaining);
        assert_eq!(s.preedit(), fresh.preedit());
        type_str(&mut s, &c, "a");
        type_str(&mut fresh, &c, "a");
        assert_eq!(s.preedit(), fresh.preedit());
        assert_eq!(s.take_commit(), "");
    }
}

#[test]
fn tab_delete_segment_cancels_ambiguous_predictions_without_losing_input() {
    let Some(c) = converter() else { return };
    let input = "kyouhatenki";
    for live in [false, true] {
        let mut s = Session::new();
        s.options.live_conversion = live;
        type_str(&mut s, &c, input);
        if live {
            let surface_without_boundary = "今日ハ天気";
            assert!(s.apply_live("きょうはてんき", surface_without_boundary));
        }
        let before = s.preedit();
        assert!(s.handle(&c, Key::Tab));
        assert!(s.is_converting());
        assert!(s.handle(&c, Key::DeleteSegment));
        assert!(!s.is_converting());
        assert_eq!(s.preedit(), before);
        type_str(&mut s, &c, "a");
        let mut fresh = Session::new();
        fresh.options.live_conversion = live;
        type_str(&mut fresh, &c, &format!("{input}a"));
        assert_eq!(s.preedit(), fresh.preedit());
        assert_eq!(s.take_commit(), "");
    }
}

#[test]
fn suggestions_tab_select() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    s.options.live_conversion = false;
    type_str(&mut s, &c, "arigat");
    let list = s.candidates().expect("suggestions");
    assert_eq!(list.kind, ListKind::Suggestion);
    assert!(!list.items.is_empty());
    let first = list.items[0].clone();
    s.handle(&c, Key::Tab);
    let list = s.candidates().expect("conversion window");
    assert_eq!(list.kind, ListKind::Conversion);
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), first);
}

#[test]
fn click_selects_candidate() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "kisha");
    s.handle(&c, Key::Space);
    s.handle(&c, Key::Space);
    let third = s.candidates().unwrap().items[2].clone();
    assert!(s.select_candidate(&c, 2));
    assert_eq!(s.take_commit(), third);
    assert!(!s.is_active());

    let mut s = Session::new();
    s.options.live_conversion = false;
    type_str(&mut s, &c, "arigat");
    let first = s.candidates().unwrap().items[0].clone();
    assert!(s.select_candidate(&c, 0));
    assert_eq!(s.take_commit(), first);
    assert!(!s.select_candidate(&c, 0));
}

#[test]
fn live_refinement_applies_only_to_current_reading() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    s.options.suggestions = false;
    type_str(&mut s, &c, "kinounokaigi");
    let (reading, _) = s.live_request().expect("live");
    assert_eq!(reading, "きのうのかいぎ");
    assert!(!s.apply_live_conversion("ちがうよみ", &preview(&[("ちがうよみ", "違う")])));
    assert!(s.apply_live_conversion(&reading, &preview(&[(&reading, "昨日の会議")])));
    assert_eq!(s.preedit().text, "昨日の会議");
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "昨日の会議");
}

#[test]
fn typo_correction_on_space_and_escape() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    for keys in ["saisiylo", "saisiyxo"] {
        type_str(&mut s, &c, keys);
        assert_eq!(s.preedit().text, "さいしyぉ");
        s.handle(&c, Key::Space);
        assert_eq!(s.preedit().text, "最初");
        s.handle(&c, Key::Escape);
        assert_eq!(s.preedit().text, "さいしyぉ");
        s.handle(&c, Key::Space);
        assert_ne!(s.preedit().text, "最初");
        s.handle(&c, Key::Escape);
        s.handle(&c, Key::Enter);
        assert_eq!(s.take_commit(), "さいしyぉ");
    }
}

#[test]
fn decimal_point_between_digits() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "5.5");
    assert_eq!(s.preedit().text, "5.5");
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "5.5");

    type_str(&mut s, &c, "1,000enn");
    s.handle(&c, Key::Space);
    s.handle(&c, Key::Enter);
    assert!(s.take_commit().starts_with("1,000"));

    type_str(&mut s, &c, "5.");
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "5。");

    // Live conversion keeps the number as typed.
    let mut s = Session::new();
    type_str(&mut s, &c, "5.5kai");
    s.handle(&c, Key::Enter);
    assert!(s.take_commit().starts_with("5.5"));
}

#[test]
fn url_keys_stay_ascii_in_japanese_mode() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    type_str(&mut s, &c, "https");
    assert!(s.handle_symbol(&c, ':'));
    assert!(s.handle_symbol(&c, '/'));
    assert!(s.handle_symbol(&c, '/'));
    type_str(&mut s, &c, "example.com/");
    s.handle(&c, Key::ShiftedLetter('A'));
    type_str(&mut s, &c, "Pi?x=5.3&y=foo-bar#Part");
    let url = "https://example.com/APi?x=5.3&y=foo-bar#Part";
    assert_eq!(s.preedit().text, url);
    assert!(s.live_request().is_none());
    s.handle(&c, Key::Space);
    assert_eq!(s.take_commit(), format!("{url} "));
    type_str(&mut s, &c, "nihongo");
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "日本語");
}

#[test]
fn bare_domains_keep_their_typed_spelling() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    for url in ["www.example.dev/a", "example.co.jp/wiki", "my-site.com"] {
        type_str(&mut s, &c, url);
        assert_eq!(s.preedit().text, url);
        s.handle(&c, Key::Enter);
        assert_eq!(s.take_commit(), url);
    }
    type_str(&mut s, &c, "arigatou.");
    assert!(!s.handle_symbol(&c, '/'));
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "ありがとう。");
    // A sentence typed on past a period passes through "desu.me" and the like,
    // which spell a domain only in romaji. It stays Japanese.
    for (typed, kana) in [
        ("desu.mezurashii", "です。めずらしい"),
        ("sou.aisatsu", "そう。あいさつ"),
        ("ii.netto", "いい。ねっと"),
    ] {
        type_str(&mut s, &c, typed);
        assert_eq!(s.preedit().text, kana);
        s.handle(&c, Key::Enter);
        assert_eq!(s.take_commit(), kana);
    }
}

#[test]
fn email_addresses_and_localhost_ports_stay_ascii_in_japanese_mode() {
    let Some(c) = converter() else { return };
    for input in [
        "dev@example.com",
        "test.user+dev@example.co.jp",
        "localhost:3000/test?lang=ja",
    ] {
        let mut s = Session::new();
        type_str(&mut s, &c, input);
        assert_eq!(s.preedit().text, input);
        assert_eq!(confirm(&mut s, &c), input);
    }
}

#[test]
fn a_comma_can_precede_japanese_after_a_shift_started_word() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    assert!(s.handle(&c, Key::ShiftedLetter('A')));
    type_str(&mut s, &c, "nthropic,kyouhadousuru");
    assert_eq!(confirm(&mut s, &c), "Anthropic、今日はどうする");
}

#[test]
fn typo_early_in_a_long_reading_is_fixed() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    // The stray "y" is far from the end, out of reach of the last keys.
    type_str(&mut s, &c, "kakuyninnshiteokimasu");
    assert_eq!(s.preedit().text, "かくyにんしておきます");
    s.handle(&c, Key::Space);
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "確認しておきます");
}

#[test]
fn a_better_early_typo_repair_beats_a_late_candidate() {
    let Some(c) = converter() else { return };
    let fix = sweet_engine::typo::correct(
        &c,
        "ariatougozaimasu",
        1000,
        std::time::Duration::from_millis(250),
    )
    .expect("the missing g can be repaired");
    assert_eq!(fix.reading, "ありがとうございます");
}

#[test]
fn live_typo_correction_uses_the_corrected_reading() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    type_str(&mut s, &c, "saisiylo");
    assert_eq!(s.preedit().text, "最初");
    assert_eq!(s.live_request().unwrap().0, "さいしょ");
    assert!(!s.apply_live_conversion("さいしyぉ", &preview(&[("さいしyぉ", "際しyぉ")])));
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "最初");

    type_str(&mut s, &c, "saisiylo");
    s.handle(&c, Key::Escape);
    assert_eq!(s.preedit().text, "さいしyぉ");
}

#[test]
fn live_typo_correction_survives_more_keys_and_punctuation() {
    let Some(c) = converter() else { return };
    for expand in [false, true] {
        let mut s = Session::new();
        type_str(&mut s, &c, "saisiylo");
        assert_eq!(s.preedit().text, "最初");
        type_str(&mut s, &c, "n");
        assert_eq!(s.preedit().text, "最初n");
        assert_eq!(s.live_commit_request().unwrap().0, "さいしょん");
        type_str(&mut s, &c, "o,");
        assert_eq!(s.preedit().text, "最初の、");
        assert_eq!(s.live_request().unwrap().0, "さいしょの、");
        assert!(!s.apply_live_conversion("さいしょ", &preview(&[("さいしょ", "最初")])));
        if expand {
            assert!(s.expand_predictions(&c));
            assert_eq!(s.preedit().text, "最初の、");
        }
        assert_eq!(confirm(&mut s, &c), "最初の、");
    }

    let mut s = Session::new();
    type_str(&mut s, &c, "kakuyninn");
    assert_eq!(s.preedit().text, "確認");
    for ch in "shiteokimasu.".chars() {
        assert!(s.handle(&c, Key::Char(ch)));
        assert!(s.preedit().text.starts_with("確認"), "{}", s.preedit().text);
    }
    assert_eq!(confirm(&mut s, &c), "確認しておきます。");
}

#[test]
fn editing_or_dismissing_a_live_typo_preserves_the_original_keys() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    type_str(&mut s, &c, "saisiylono,");
    assert!(s.handle(&c, Key::Backspace));
    assert_eq!(s.preedit().text, "最初の");
    assert!(s.handle(&c, Key::Backspace));
    assert_eq!(s.preedit().text, "最初n");
    assert!(s.handle(&c, Key::Backspace));
    assert_eq!(s.preedit().text, "最初");
    assert!(s.handle(&c, Key::Backspace));
    assert!(s.preedit().text.ends_with("yl"), "{}", s.preedit().text);

    s.reset();
    type_str(&mut s, &c, "saisiylono,");
    assert!(s.handle(&c, Key::Escape));
    assert_eq!(s.preedit().text, "さいしyぉの、");
    assert!(!s.is_converting());
    assert_eq!(s.typed_input(), "saisiylono,");
}

#[test]
fn explicit_spellings_only_block_repairs_that_change_them() {
    let Some(c) = converter() else { return };
    let dir = std::env::temp_dir().join(format!("sweet-ime-typo-spelling-{}", std::process::id()));
    let path = dir.join("user_dict.tsv");
    let mut d = sweet_engine::UserDictionary::with_file(&path);
    d.add("じgべえ", "Zigbee", "名詞", "").unwrap();
    let c = c.with_user_dict(d);

    for live in [false, true] {
        let mut s = if live { Session::new() } else { plain() };
        type_and_convert(&mut s, &c, "kyouhazigbeewotsukau");
        assert_eq!(s.preedit().text, "今日はZigbeeを使う");
    }

    let c = converter().unwrap();
    c.learn("じgべえ", "zigbee");
    let mut s = Session::new();
    type_str(&mut s, &c, "saisiylo,zigbee");
    assert_eq!(s.preedit().text, "最初、zigbee");
    assert_eq!(confirm(&mut s, &c), "最初、zigbee");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn predicted_typo_is_not_feedback() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    s.options.live_conversion = false;
    s.capture_feedback = true;
    type_str(&mut s, &c, "konyaku");
    assert!(s.handle(&c, Key::Tab));
    assert!(s.handle(&c, Key::Enter));
    let text = s.take_commit();
    assert_eq!(text, "婚約");
    assert!(s.conversion_feedback(&text).is_none());
}

#[test]
fn valid_kana_typo_is_offered_as_a_suggestion() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    s.options.live_conversion = false;
    type_str(&mut s, &c, "konyaku");
    assert_eq!(s.preedit().text, "こにゃく");
    assert_eq!(s.candidates().unwrap().items[0], "婚約");
    s.handle(&c, Key::Tab);
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "婚約");

    type_str(&mut s, &c, "konyaku");
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "こにゃく");
}

/// Enough time for the search to finish on a slow CI runner; these tests check
/// what it finds, not how fast.
const TYPO_TEST_BUDGET: std::time::Duration = std::time::Duration::from_secs(5);

#[test]
fn typo_correction_restores_missing_consonants() {
    let Some(c) = converter() else { return };
    for (keys, reading) in [
        ("oyasuminaai", "おやすみなさい"),
        ("dennshagatomateiru", "でんしゃがとまっている"),
    ] {
        let fix = sweet_engine::typo::correct(&c, keys, 1000, TYPO_TEST_BUDGET).unwrap();
        assert_eq!(fix.reading, reading, "{keys}");
    }
}

#[test]
fn corrects_early_typos_even_when_the_wrong_reading_is_all_kana() {
    let Some(c) = converter() else { return };
    let fix = sweet_engine::typo::correct(&c, "raigatougozaimasu", 1000, TYPO_TEST_BUDGET).unwrap();
    assert_eq!(fix.reading, "ありがとうございます");
}

#[test]
fn space_applies_confident_typos_that_produce_valid_kana() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    let keys = "kaiginnoshiryou";
    type_and_convert(&mut s, &c, keys);
    assert_eq!(s.preedit().text, "会議の資料");
    assert!(s.handle(&c, Key::Escape));
    assert_eq!(s.typed_input(), keys);
    assert!(s.handle(&c, Key::Space));
    assert_ne!(s.preedit().text, "会議の資料");
}

#[test]
fn explicit_conversion_keeps_the_live_typo_fix_until_cancelled() {
    let Some(c) = converter() else { return };
    let keys = "raigatougozaimasu";
    let mut s = Session::new();
    s.options.simeji_cloud = true;

    type_str(&mut s, &c, keys);
    assert_eq!(s.preedit().text, "ありがとうございます");
    assert_eq!(confirm(&mut s, &c), "ありがとうございます");

    type_str(&mut s, &c, keys);
    assert_eq!(s.simeji_conversion_reading(Key::Space), None);
    assert!(s.handle(&c, Key::Space));
    assert!(s.is_converting());
    assert_eq!(s.preedit().text, "ありがとうございます");
    assert!(!s.apply_live_conversion(
        "ありがとうございます",
        &preview(&[("ありがとうございます", "ありがとうございます")])
    ));
    assert!(s.handle(&c, Key::Escape));
    let reading = sweet_engine::romaji::to_hiragana(keys);
    assert_eq!(s.preedit().text, reading);
    assert_eq!(s.typed_input(), keys);
    assert!(!s.is_converting());
    assert_eq!(
        s.simeji_conversion_reading(Key::Space).as_deref(),
        Some(reading.as_str())
    );
    assert!(s.handle(&c, Key::Space));
    assert!(s.is_converting());
    assert_ne!(s.preedit().text, "ありがとうございます");
}

#[test]
fn learns_the_corrected_reading_only_when_the_user_picks_it() {
    for (use_tab, private) in [(false, false), (true, false), (true, true)] {
        let Some(c) = converter() else { return };
        let mut s = Session::new();
        s.options.live_conversion = false;
        s.private = private;
        type_str(&mut s, &c, "konyaku");
        assert_eq!(c.convert("こんやく", &[], 1)[0].learned_words(), 0);
        assert_eq!(s.candidates().unwrap().items[0], "婚約");
        if use_tab {
            s.handle(&c, Key::Tab);
            s.handle(&c, Key::Enter);
        } else {
            assert!(s.select_candidate(&c, 0));
        }
        assert_eq!(s.take_commit(), "婚約");
        assert_eq!(
            c.convert("こんやく", &[], 1)[0].learned_words(),
            usize::from(!private)
        );
        assert_eq!(c.convert("こにゃく", &[], 1)[0].learned_words(), 0);
    }
}

/// Always prefers the last candidate, to make reranking observable.
struct PickLast;

impl sweet_engine::Reranker for PickLast {
    fn choose(&self, _r: &str, _l: &str, c: &[sweet_engine::Conversion]) -> Option<usize> {
        Some(c.len() - 1)
    }
}

/// Prefers the first candidate containing `surface`, like a model that
/// knows と大して変わらない better than と対して.
struct Prefers(&'static str);

impl sweet_engine::Reranker for Prefers {
    fn choose(&self, _r: &str, _l: &str, c: &[sweet_engine::Conversion]) -> Option<usize> {
        c.iter().position(|c| c.surface().contains(self.0))
    }

    fn generate(
        &self,
        reading: &str,
        _left_context: &str,
        _best: &sweet_engine::Conversion,
    ) -> Option<String> {
        (reading == "たいしてぜんたいてきなきょうかがされている")
            .then(|| "大して全体的な強化がサレている".into())
    }
}

#[test]
fn reranking_keeps_taishite_without_a_negative_ending() {
    let Some(c) = converter() else { return };
    let c = c.with_reranker(Box::new(Prefers("大して")));
    let best = |reading| c.convert_best(reading, &[], "前作")[0].surface();
    assert_eq!(
        best("とたいしてぜんたいてきなきょうかがされている"),
        "と対して全体的な強化がされている"
    );
    assert_eq!(best("とたいして"), "と対して");
    assert_eq!(best("とたいしてかわらない"), "と大して変わらない");
    assert_eq!(best("とたいしてかわってないね"), "と大して変わってないね");
    // Nor does a generated conversion switch to it.
    assert_eq!(
        best("たいしてぜんたいてきなきょうかがされている"),
        "対して全体的な強化がされている"
    );
}

/// Generates `surface` and records the lattice cost offered for it and for
/// a spelling no dictionary path produces.
struct Generates {
    surface: &'static str,
    costs: std::sync::Arc<std::sync::Mutex<Vec<Option<i32>>>>,
}

impl sweet_engine::Reranker for Generates {
    fn choose(&self, _r: &str, _l: &str, _c: &[sweet_engine::Conversion]) -> Option<usize> {
        None
    }

    fn generate_spelled(
        &self,
        _reading: &str,
        _left_context: &str,
        _best: &sweet_engine::Conversion,
        spelled_cost: &dyn Fn(&str) -> Option<i32>,
    ) -> Option<String> {
        let mut costs = self.costs.lock().unwrap();
        costs.push(spelled_cost(self.surface));
        costs.push(spelled_cost("今日はいい天気ｘ"));
        Some(self.surface.into())
    }
}

#[test]
fn generated_conversions_spelled_by_dictionary_words_keep_their_words() {
    let Some(c) = converter() else { return };
    let reading = "きょうはいいてんき";
    let lattice = c.convert(reading, &[], 1)[0].cost;
    // An odd spelling, so it is not already a lattice candidate.
    let surface = "今日葉良い天気";
    assert!(
        !c.convert(reading, &[], 10)
            .iter()
            .any(|c| c.surface() == surface)
    );
    let costs = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let c = c.with_reranker(Box::new(Generates {
        surface,
        costs: costs.clone(),
    }));
    let best = &c.convert_best(reading, &[], "")[0];
    assert_eq!(best.surface(), surface);
    assert!(best.segments.len() > 1, "{best:?}");
    assert!(
        best.segments
            .iter()
            .flat_map(|s| &s.words)
            .any(|w| w.surface == "葉"),
        "{best:?}"
    );
    // Dictionary words spell the generated text at a lattice path's cost,
    // which is no cheaper than the lattice best; nothing spells the other.
    let costs = costs.lock().unwrap();
    let spelled = costs[0].expect("spelled by dictionary words");
    assert!(spelled >= lattice, "{spelled} < {lattice}");
    assert_eq!(costs[1], None);
}

#[test]
fn neural_reranking_keeps_learned_words_and_still_picks_other_words() {
    let Some(c) = converter() else { return };
    c.learn("きしゃ", "汽車");
    let reading = "あしたきしゃになります";
    let lattice_candidates = c.convert(reading, &[], 1);
    assert_eq!(
        lattice_candidates[0].learned_words(),
        1,
        "{lattice_candidates:?}"
    );
    let lattice = lattice_candidates[0].surface();
    let c = c.with_reranker(Box::new(PickLast));
    let best = &c.convert_best(reading, &[], "")[0];
    assert!(best.surface().contains("汽車"), "{}", best.surface());
    assert_ne!(best.surface(), lattice);
}

#[test]
fn learned_words_do_not_split_a_longer_adverb() {
    let Some(c) = converter() else { return };
    c.learn("たま", "多摩");
    for (reading, expected) in [
        ("たまにする", "たまにする"),
        ("たまにされる", "たまにされる"),
    ] {
        assert_eq!(c.convert(reading, &[], 1)[0].surface(), expected);
    }
    c.learn("かみ", "紙");
    assert_eq!(c.convert("かみにかく", &[], 1)[0].surface(), "紙に書く");
}

#[test]
fn live_conversion_uses_the_text_committed_before_the_new_reading() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    s.set_left_context("先に");
    s.handle(&c, Key::ShiftedLetter('G'));
    type_str(&mut s, &c, "ooglehakensaku");
    assert_eq!(s.take_commit(), "Google");
    let (reading, context) = s.live_request().unwrap();
    assert_eq!(reading, "はけんさく");
    assert_eq!(context, "先にGoogle");
}

#[test]
fn distinguishes_release_announcements_from_seeds() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    type_str(&mut s, &c, "imadetane");
    s.handle(&c, Key::Enter);
    assert_eq!(s.take_commit(), "今出たね");
    assert_eq!(c.convert("にわでたね", &[], 1)[0].surface(), "庭で種");
    assert_eq!(
        c.convert("はなをそだてるのでたねをかう", &[], 1)[0].surface(),
        "花を育てるので種を買う"
    );

    let c = c.with_reranker(Box::new(PickLast));
    for (reading, context, surface) in [
        ("GLM 5.3でたね", "", "GLM 5.3出たね"),
        ("でたね", "GLM 5.3", "出たね"),
    ] {
        assert_eq!(c.convert_best(reading, &[], context)[0].surface(), surface);
    }
}

/// A slow reranker that counts its runs.
struct Slow(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl sweet_engine::Reranker for Slow {
    fn choose(&self, _r: &str, _l: &str, c: &[sweet_engine::Conversion]) -> Option<usize> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(200));
        Some(c.len() - 1)
    }
}

#[test]
fn identical_rerank_runs_at_once_share_one_model_run() {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(d) = Dictionary::open(p) else { return };
    let runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let c = Converter::new(d).with_reranker(Box::new(Slow(runs.clone())));
    // A background refinement and the following Space convert the same reading.
    let results: Vec<String> = std::thread::scope(|s| {
        let a = s.spawn(|| c.convert_best("きしゃ", &[], "")[0].surface());
        std::thread::sleep(std::time::Duration::from_millis(50));
        let b = s.spawn(|| c.convert_best("きしゃ", &[], "")[0].surface());
        vec![a.join().unwrap(), b.join().unwrap()]
    });
    assert_eq!(results[0], results[1]);
    assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[test]
fn neural_and_learning_switches() {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(d) = Dictionary::open(p) else { return };
    let c = Converter::new(d).with_reranker(Box::new(PickLast));
    let lattice_best = c.convert("きしゃ", &[], 1)[0].surface();
    assert_ne!(c.convert_best("きしゃ", &[], "")[0].surface(), lattice_best);
    c.configure(false, true);
    assert!(!c.has_reranker());
    assert_eq!(c.convert_best("きしゃ", &[], "")[0].surface(), lattice_best);

    // Learning off: nothing is learned and nothing learned is used.
    c.configure(false, false);
    let other = c.segment_candidates("きしゃ", 5)[2].clone();
    c.learn("きしゃ", &other);
    assert_eq!(c.convert("きしゃ", &[], 1)[0].surface(), lattice_best);
    c.configure(false, true);
    c.learn("きしゃ", &other);
    assert_eq!(c.convert("きしゃ", &[], 1)[0].surface(), other);
}

#[test]
fn user_dictionary_words_convert_and_connect() {
    let Some(c) = converter() else { return };
    let dir =
        std::env::temp_dir().join(format!("sweet-ime-userdict-session-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("user_dict.tsv");
    let mut d = sweet_engine::UserDictionary::with_file(&path);
    d.add("ぽむ", "ぽむ太郎", "人名", "").unwrap();
    d.add("さとう", "佐東", "姓", "").unwrap();
    d.add("すいあい", "Sweet IME の設定", "サジェストのみ", "")
        .unwrap();
    let c = c.with_user_dict(sweet_engine::UserDictionary::with_file(&path));

    let best = |s: &str| c.convert_best(s, &[], "")[0].surface();
    assert_eq!(best("ぽむがきた"), "ぽむ太郎が来た");
    assert!(best("さとうさんにあう").starts_with("佐東さんに"));
    assert!(
        c.segment_candidates("さとう", 10)
            .contains(&"砂糖".to_string())
    );
    assert_eq!(c.segment_candidates("さとう", 10)[0], "佐東");
    // Suggestion-only words are offered while typing but never converted.
    assert!(
        c.predict("すいあ", 5)
            .contains(&"Sweet IME の設定".to_string())
    );
    assert_ne!(best("すいあい"), "Sweet IME の設定");

    // Edits from another process (the settings app) are picked up once
    // conversion checks the file again, at most half a second later.
    let mut d = sweet_engine::UserDictionary::with_file(&path);
    d.remove(0).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(600));
    let _ = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .and_then(|f| {
            f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5))
        });
    assert_ne!(best("ぽむがきた"), "ぽむ太郎が来た");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn names_written_both_ways_offer_katakana_then_english() {
    let Some(c) = converter() else { return };
    for (typed, katakana, english) in [
        ("enubidhia", "エヌビディア", "NVIDIA"),
        ("amazon", "アマゾン", "Amazon"),
        ("gu-guru", "グーグル", "Google"),
        ("interu", "インテル", "Intel"),
    ] {
        let mut s = plain();
        type_str(&mut s, &c, typed);
        s.handle(&c, Key::Space);
        assert_eq!(s.preedit().text, katakana, "{typed}");
        s.handle(&c, Key::Space);
        let list = s.candidates().expect("candidate list");
        assert_eq!(&list.items[..2], [katakana, english], "{typed}");
        s.handle(&c, Key::Escape);
        s.handle(&c, Key::Escape);
        s.take_commit();
    }
}

#[test]
fn english_words_typed_by_spelling_show_as_words() {
    let Some(c) = converter() else { return };
    for (typed, expected) in [
        // Bundled spellings, also while the last key is still pending.
        ("github", "GitHub"),
        ("linux", "Linux"),
        ("iphone", "iPhone"),
        ("vscode", "VS Code"),
        ("nvidia", "NVIDIA"),
        ("geforce", "GeForce"),
        ("xiaomi", "Xiaomi"),
        ("huggingface", "Hugging Face"),
        // Keys that are not romaji, shown as typed.
        ("discord", "Discord"),
        ("server", "server"),
        // Inside a sentence.
        ("vrchatdeasobu", "VRChatで遊ぶ"),
        ("githubnipusshusuru", "GitHubにプッシュする"),
        ("githubnoissuewomita", "GitHubのissueを見た"),
        ("githubnodeploywosuru", "GitHubのdeployをする"),
        ("kyouhanvidianokabu", "今日はNVIDIAの株"),
        ("kyouhadiscorddehanasu", "今日はDiscordで話す"),
        // Japanese is unchanged.
        ("kyouhaiitenkidesu", "今日はいい天気です"),
    ] {
        let mut s = Session::new();
        type_str(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected, "live {typed}");
        assert_eq!(confirm(&mut s, &c), expected, "enter {typed}");

        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected, "space {typed}");
        assert!(s.handle(&c, Key::Escape));
        assert!(s.handle(&c, Key::Escape));
        s.take_commit();
    }
    // Typing on past an unresolved letter keeps the kana while a typo fix is possible.
    let mut s = Session::new();
    type_str(&mut s, &c, "kak");
    assert_eq!(s.preedit().text, "かk");
    // A word being typed after Japanese doesn't turn the sentence into keys.
    let mut s = Session::new();
    for (i, ch) in "kyouhadiscorddehanasu".chars().enumerate() {
        assert!(s.handle(&c, Key::Char(ch)));
        assert!(
            i < 5 || s.preedit().text.starts_with("今日は"),
            "{}",
            s.preedit().text
        );
    }
}

#[test]
fn english_words_stay_intact_before_punctuation() {
    let Some(c) = converter() else { return };
    for (typed, expected) in [
        ("anthropic,", "Anthropic、"),
        ("anthropic.", "Anthropic。"),
        ("korehaanthropic,", "これはAnthropic、"),
        ("anthropicdesu", "Anthropicです"),
        ("busy（", "busy（"),
        ("busy）", "busy）"),
    ] {
        let mut s = Session::new();
        type_str(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected, "{typed}");
        assert_eq!(confirm(&mut s, &c), expected);

        let mut s = plain();
        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected, "{typed}");
    }
}

#[test]
fn listed_english_words_convert_inside_sentences() {
    let Some(c) = converter() else { return };
    let convert = |c: &Converter, typed: &str, on: bool| {
        let mut s = Session::new();
        s.options.english_words = on;
        type_str(&mut s, c, typed);
        let live = s.preedit().text;
        assert!(s.handle(c, Key::Space));
        (live, s.preedit().text)
    };
    for (typed, word) in [
        // A common loanword shows in katakana.
        ("korehabestdesu", "ベスト"),
        ("kyouhadesktopwokau", "デスクトップ"),
        // Others keep their spelling.
        ("watashihasoftwarewotsukuru", "software"),
        // Letters that spell a word are not a typo (not 部署).
        ("konnshuuhabusydesu", "busy"),
        ("nginxwotsukau", "Nginx"),
    ] {
        let (live, space) = convert(&c, typed, true);
        assert!(live.contains(word), "live {typed}: {live}");
        assert!(space.contains(word), "space {typed}: {space}");
    }
    // The spelling is the next candidate, also for a word typed alone.
    for typed in ["best", "korehabestdesu"] {
        let mut s = Session::new();
        type_and_convert(&mut s, &c, typed);
        if typed != "best" {
            assert!(s.handle(&c, Key::Right));
        }
        assert!(s.preedit().text.contains("ベスト"), "{}", s.preedit().text);
        assert!(s.handle(&c, Key::Space));
        let items = s.candidates().unwrap().items;
        assert_eq!(
            items.get(1).map(|i| i.starts_with("best")),
            Some(true),
            "{typed}: {items:?}"
        );
    }
    // Katakana off: the spelling.
    c.set_english_words(true, false);
    assert!(convert(&c, "korehabestdesu", true).1.contains("best"));
    c.set_english_words(true, true);
    // Romaji and typos stay Japanese.
    for (typed, expected) in [
        ("tesuto", "テスト"),
        ("shigtoo", "仕事"),
        ("arigatpu", "ありがとう"),
    ] {
        let mut s = Session::new();
        type_str(&mut s, &c, typed);
        assert_eq!(confirm(&mut s, &c), expected, "{typed}");
    }
    // Off: only bundled spellings are words.
    c.set_english_words(false, true);
    let (_, space) = convert(&c, "korehabestdesu", false);
    assert!(!space.contains("best"), "{space}");
    c.set_english_words(true, true);
}

#[test]
fn two_listed_spellings_keep_the_japanese_text_between_them() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    type_str(&mut s, &c, "testnobest");
    assert_eq!(s.preedit().text, "testのベスト");
    assert!(s.handle(&c, Key::Space));
    assert_eq!(s.preedit().text, "testのベスト");
}

#[test]
fn isolated_shi_does_not_prioritize_a_frequently_learned_death() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(dict) = Dictionary::open(path) else {
        return;
    };
    let mut history = sweet_engine::UserHistory::new();
    let death = dict
        .lookup("し")
        .into_iter()
        .find(|entry| entry.surface == "死")
        .unwrap();
    for _ in 0..256 {
        history.learn("し", "死", death.lid, death.rid);
    }
    let conv = Converter::new(dict).with_history(history);
    let mut s = Session::new();
    type_str(&mut s, &conv, "shi");
    assert_eq!(s.preedit().text, "し");
    assert!(s.handle(&conv, Key::Space));
    assert_eq!(s.preedit().text, "し");
    s.open_candidates(&conv);
    assert!(s.candidates().unwrap().items.contains(&"死".to_owned()));
}

/// Prefers the first candidate that spells "best", like a model reading the
/// typed keys.
struct PickSpelling;

impl sweet_engine::Reranker for PickSpelling {
    fn choose(&self, _r: &str, _l: &str, c: &[sweet_engine::Conversion]) -> Option<usize> {
        c.iter().position(|c| c.surface().contains("best"))
    }
}

#[test]
fn reranking_keeps_the_katakana_loanword() {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
    let Ok(d) = Dictionary::open(p) else { return };
    let c = Converter::new(d).with_reranker(Box::new(PickSpelling));
    let reading = sweet_engine::romaji::to_hiragana("korehabestdesu");
    assert_eq!(
        c.convert_best(&reading, &[], "")[0].surface(),
        "これはベストです"
    );
    c.set_english_words(true, false);
    assert_eq!(
        c.convert_best(&reading, &[], "")[0].surface(),
        "これはbestです"
    );
}

#[test]
fn a_word_ending_in_n_takes_the_n_row_kana() {
    let Some(c) = converter() else { return };
    // "nn" reads ん, so "pythonno" would be Python + お.
    for (typed, want) in [
        ("pythonnoscriptwokaita", "Pythonの"),
        ("designnoteian", "designの"),
    ] {
        let mut s = Session::new();
        type_and_convert(&mut s, &c, typed);
        assert!(
            s.preedit().text.starts_with(want),
            "{typed}: {}",
            s.preedit().text
        );
    }
}

#[test]
fn english_words_not_on_the_list_are_learned() {
    let Some(c) = converter() else { return };
    let sentence = |c: &Converter| {
        let mut s = Session::new();
        type_str(&mut s, c, "kyouhazigbeewotsukau");
        assert!(s.handle(c, Key::Space));
        s.preedit().text
    };
    assert!(!sentence(&c).contains("zigbee"));
    let mut s = Session::new();
    // A typo fix reads it as 地下絵; F10 gives the keys back.
    type_str(&mut s, &c, "zigbee");
    assert!(s.handle(&c, Key::ToHalfAscii));
    assert_eq!(confirm(&mut s, &c), "zigbee");
    assert!(sentence(&c).contains("zigbee"), "{}", sentence(&c));
    // Romaji fixed with F10 is not learned as English.
    let mut s = Session::new();
    type_str(&mut s, &c, "kore");
    assert!(s.handle(&c, Key::ToHalfAscii));
    assert_eq!(confirm(&mut s, &c), "kore");
    type_and_convert(&mut s, &c, "kore");
    assert_ne!(s.preedit().text, "kore");
}

#[test]
fn special_readings_offer_dates_emoji_and_arithmetic() {
    let Some(c) = converter() else { return };
    // The candidate list for `typed` (Space twice) with `options`.
    let list = |typed: &str, options: Options| {
        let mut s = Session::new();
        s.options = options;
        type_and_convert(&mut s, &c, typed);
        assert!(s.handle(&c, Key::Space));
        s.candidates().map(|l| l.items).unwrap_or_default()
    };
    let commit = |typed: &str, options: Options| {
        let mut s = Session::new();
        s.options = options;
        type_and_convert(&mut s, &c, typed);
        assert!(s.handle(&c, Key::Enter));
        s.take_commit()
    };
    let on = Options {
        live_conversion: false,
        suggestions: false,
        ..Options::default()
    };
    // A date follows the dictionary's 今日 in the candidate list.
    let today = list("kyou", on);
    assert_eq!(today[0], "今日");
    assert!(
        today[1].starts_with("20") && today[1].contains('/'),
        "{today:?}"
    );
    assert!(list("egao", on).contains(&"😊".to_string()));
    // Arithmetic: Space gives the value; 123/456 types as 123・456.
    assert_eq!(commit("1+2*3=", on), "7");
    // ... and the value is the first prediction while typing.
    let mut live = Session::new();
    type_str(&mut live, &c, "123/456=");
    assert_eq!(live.candidates().unwrap().items[0], "0.2697368421");

    // Each can be turned off.
    let off = Options {
        dates: false,
        emoji: false,
        calculator: false,
        ..on
    };
    assert!(!list("kyou", off).iter().any(|c| c.contains('/')));
    assert!(!list("egao", off).contains(&"😊".to_string()));
    assert_ne!(commit("1+2*3=", off), "7");
}

#[test]
fn commit_all_resolves_pending_romaji_like_enter() {
    let Some(c) = converter() else { return };
    let plain_options = Options {
        live_conversion: false,
        suggestions: false,
        ..Options::default()
    };
    for options in [plain_options, Options::default()] {
        let mut s = Session::new();
        s.options = options;
        type_str(&mut s, &c, "nihon");
        assert!(s.handle(&c, Key::Enter));
        let enter = s.take_commit();
        assert!(!enter.ends_with('n'), "{enter}");

        type_str(&mut s, &c, "nihon");
        s.commit_all(Some(&c));
        assert_eq!(s.take_commit(), enter);
        assert!(!s.is_active());
    }
    // Without a converter, the reading still resolves.
    let mut s = plain();
    type_str(&mut s, &c, "nihon");
    s.commit_all(None);
    assert_eq!(s.take_commit(), "にほん");
}

#[test]
fn undo_commit_restores_the_reading() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_and_convert(&mut s, &c, "kyou");
    assert_eq!(confirm(&mut s, &c), "今日");
    assert!(s.can_undo());
    assert!(s.handle(&c, Key::UndoCommit));
    assert_eq!(s.take_undo().as_deref(), Some("今日"));
    assert_eq!(s.preedit().text, "きょう");
    // Typing goes on from the reading.
    type_str(&mut s, &c, "ha");
    assert_eq!(s.preedit().text, "きょうは");
    assert_eq!(confirm(&mut s, &c), "きょうは");

    // Only right after the commit.
    type_str(&mut s, &c, "a");
    assert!(s.handle(&c, Key::Enter));
    s.take_commit();
    type_str(&mut s, &c, "i");
    assert!(s.handle(&c, Key::Escape));
    assert!(!s.can_undo());
    assert!(!s.handle(&c, Key::UndoCommit));

    // Live conversion: the English word comes back as its keys.
    let mut s = Session::new();
    type_str(&mut s, &c, "github");
    assert_eq!(confirm(&mut s, &c), "GitHub");
    assert!(s.handle(&c, Key::UndoCommit));
    assert_eq!(s.take_undo().as_deref(), Some("GitHub"));
    assert!(s.handle(&c, Key::ToHalfAscii));
    assert_eq!(confirm(&mut s, &c), "github");

    // Off in the settings.
    let mut s = plain();
    s.options.undo_commit = false;
    type_str(&mut s, &c, "a");
    assert!(s.handle(&c, Key::Enter));
    assert!(!s.can_undo());
    assert!(!s.handle(&c, Key::UndoCommit));
}

#[test]
fn report_commit_records_the_reading_and_the_text() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_and_convert(&mut s, &c, "kyou");
    assert_eq!(confirm(&mut s, &c), "今日");
    assert_eq!(s.reportable_commit(), Some("今日"));
    assert!(s.handle(&c, Key::ReportCommit));
    let report = s.take_report().unwrap();
    assert_eq!(
        (report.reading.as_str(), report.text.as_str()),
        ("きょう", "今日")
    );
    // It can still be taken back.
    assert!(s.handle(&c, Key::UndoCommit));
    assert_eq!(s.take_undo().as_deref(), Some("今日"));

    // Only right after the commit, and not in private fields.
    assert!(!s.handle(&c, Key::ReportCommit));
    s.reset();
    s.private = true;
    type_str(&mut s, &c, "a");
    assert!(s.handle(&c, Key::Enter));
    assert!(s.reportable_commit().is_none());
    assert!(!s.handle(&c, Key::ReportCommit));
    assert!(s.take_report().is_none());
    s.private = false;
    assert!(s.reportable_commit().is_none());
    assert!(!s.handle(&c, Key::ReportCommit));
}

#[test]
fn feedback_records_a_selected_alternative_only_after_consent() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    s.capture_feedback = true;
    type_and_convert(&mut s, &c, "kousya");
    let original = s.preedit().text;
    assert!(s.handle(&c, Key::Space));
    let alternate = s.preedit().text;
    assert_ne!(original, alternate);
    assert!(s.handle(&c, Key::Enter));
    let text = s.take_commit();
    assert_eq!(
        s.conversion_feedback(&text),
        Some(("こうしゃ", alternate.as_str(), Some(original.as_str())))
    );
    s.suppress_commit_report();
    assert!(s.conversion_feedback(&text).is_none());

    let mut s = plain();
    type_and_convert(&mut s, &c, "kyou");
    assert!(s.handle(&c, Key::Enter));
    let text = s.take_commit();
    s.capture_feedback = true;
    assert!(s.conversion_feedback(&text).is_none());
}

#[test]
fn picking_the_first_candidate_clears_the_previous_feedback_alternative() {
    let Some(c) = converter() else { return };
    for by_keyboard in [false, true] {
        let mut s = plain();
        s.capture_feedback = true;
        type_and_convert(&mut s, &c, "kisha");
        assert!(s.handle(&c, Key::Space));
        let list = s.candidates().expect("conversion window");
        assert_eq!(list.selected, 1);
        if by_keyboard {
            assert!(s.handle(&c, Key::Char('1')));
        } else {
            assert!(s.select_candidate(&c, 0));
        }
        let text = s.take_commit();
        assert_eq!(text, list.items[0]);
        assert_eq!(
            s.conversion_feedback(&text),
            Some(("きしゃ", text.as_str(), None))
        );
    }
}

#[test]
fn private_mode_ignores_learned_words_and_the_user_dictionary() {
    let Some(c) = converter() else { return };
    c.learn("じgべえ", "zigbee");
    assert!(c.predict("じg", 5).iter().any(|w| w == "zigbee"));

    let dir = std::env::temp_dir().join(format!("sweet-ime-private-{}", std::process::id()));
    let path = dir.join("user_dict.tsv");
    let mut d = sweet_engine::UserDictionary::with_file(&path);
    d.add("ぽむぽむ", "PomPom", "名詞", "").unwrap();
    let c = c.with_user_dict(d);
    assert!(c.predict("ぽむ", 5).iter().any(|w| w == "PomPom"));

    let private = sweet_engine::Options {
        private_mode: true,
        ..Default::default()
    };
    c.apply_options(&private);
    assert!(!c.predict("じg", 5).iter().any(|w| w == "zigbee"));
    assert!(!c.predict("ぽむ", 5).iter().any(|w| w == "PomPom"));
    // Nothing new is learned in private mode either.
    c.learn("ずずずず", "ZZZZ");
    c.apply_options(&sweet_engine::Options::default());
    assert!(!c.predict("ずず", 5).iter().any(|w| w == "ZZZZ"));
    assert!(c.predict("じg", 5).iter().any(|w| w == "zigbee"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn private_mode_stops_reports_and_feedback() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    s.options.private_mode = true;
    s.capture_feedback = true;
    type_and_convert(&mut s, &c, "kyou");
    assert_eq!(confirm(&mut s, &c), "今日");
    assert!(s.reportable_commit().is_none());
    assert!(!s.handle(&c, Key::ReportCommit));
    assert!(s.take_report().is_none());

    let mut s = plain();
    s.options.private_mode = true;
    s.capture_feedback = true;
    type_and_convert(&mut s, &c, "kousya");
    assert!(s.handle(&c, Key::Space));
    assert!(s.handle(&c, Key::Enter));
    let text = s.take_commit();
    assert!(s.conversion_feedback(&text).is_none());
}

#[test]
fn text_typed_in_private_mode_stays_private_after_it_is_turned_off() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    s.options.private_mode = true;
    s.capture_feedback = true;
    type_str(&mut s, &c, "kousya");
    s.options.private_mode = false;
    assert!(s.handle(&c, Key::Space));
    assert!(s.handle(&c, Key::Space));
    assert!(s.handle(&c, Key::Enter));
    let text = s.take_commit();
    assert!(s.conversion_feedback(&text).is_none());
    assert!(s.reportable_commit().is_none());

    // The next composition, typed after private mode ended, is not restricted.
    type_and_convert(&mut s, &c, "kyou");
    assert_eq!(confirm(&mut s, &c), "今日");
    assert!(s.reportable_commit().is_some());
}

#[test]
fn private_text_stays_private_through_undo_and_implicit_commits() {
    let Some(c) = converter() else { return };
    // Undoing a private commit restores a private reading.
    let mut s = plain();
    s.options.private_mode = true;
    type_and_convert(&mut s, &c, "kyou");
    assert_eq!(confirm(&mut s, &c), "今日");
    assert!(s.handle(&c, Key::UndoCommit));
    s.options.private_mode = false;
    assert!(s.handle(&c, Key::Space));
    assert_eq!(confirm(&mut s, &c), "今日");
    assert!(s.reportable_commit().is_none());

    // A key typed during a private conversion commits it and starts a new,
    // private composition.
    let mut s = plain();
    s.options.private_mode = true;
    type_and_convert(&mut s, &c, "kyou");
    type_str(&mut s, &c, "kyou");
    assert_eq!(s.take_commit(), "今日");
    s.options.private_mode = false;
    assert!(s.handle(&c, Key::Space));
    assert_eq!(confirm(&mut s, &c), "今日");
    assert!(s.reportable_commit().is_none());
}

#[test]
fn direct_suggestion_pick_is_not_feedback() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    s.options.live_conversion = false;
    s.capture_feedback = true;
    type_str(&mut s, &c, "konyaku");
    assert_eq!(s.candidates().unwrap().items[0], "婚約");
    assert!(s.select_candidate(&c, 0));
    let text = s.take_commit();
    assert_eq!(text, "婚約");
    assert!(s.conversion_feedback(&text).is_none());
}

#[test]
fn live_typo_feedback_uses_the_corrected_reading() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    s.capture_feedback = true;
    type_str(&mut s, &c, "saisiylo");
    assert_eq!(s.preedit().text, "最初");
    assert!(s.handle(&c, Key::Enter));
    let text = s.take_commit();
    assert_eq!(text, "最初");
    assert_eq!(
        s.conversion_feedback(&text),
        Some(("さいしょ", "最初", None))
    );
}

/// Live text after typing `typed`.
fn live_text(c: &Converter, typed: &str) -> String {
    let mut s = Session::new();
    type_str(&mut s, c, typed);
    s.preedit().text
}

#[test]
fn spellings_typed_as_romaji_convert_at_the_start() {
    let Some(c) = converter() else { return };
    // ime reads いめ: IME live too, and Enter commits it.
    assert_eq!(live_text(&c, "ime"), "IME");
    let mut s = Session::new();
    type_str(&mut s, &c, "ime");
    assert_eq!(confirm(&mut s, &c), "IME");
    assert!(live_text(&c, "imewotsukau").starts_with("IMEを"));
    assert!(live_text(&c, "debiannoinsuto").starts_with("Debianの"));
    // Japanese that starts with the same kana stays Japanese.
    assert_eq!(live_text(&c, "ime-ji"), "イメージ");
    assert!(live_text(&c, "aaoishii").starts_with("ああ"));
}

#[test]
fn a_word_ending_in_pending_keys_converts_at_once() {
    let Some(c) = converter() else { return };
    // The last key ("x", "b") is still pending romaji.
    assert_eq!(live_text(&c, "kyouhalinux"), "今日はLinux");
    assert_eq!(live_text(&c, "kyouhagithub"), "今日はGitHub");
    assert_eq!(live_text(&c, "kyouhak"), "今日はk");
}

#[test]
fn a_typed_word_split_by_romaji_stays_whole() {
    let Some(c) = converter() else { return };
    // "systemctl" reads sysてmctl.
    assert_eq!(live_text(&c, "kyouhasystemctl"), "今日はsystemctl");
    assert!(live_text(&c, "systemctlwotsukau").starts_with("systemctlを"));
}

/// Types `text` with Shift on its first letter; returns what was committed
/// and the preedit.
fn shift_type(c: &Converter, s: &mut Session, text: &str) -> (String, String) {
    let mut committed = String::new();
    for (i, ch) in text.chars().enumerate() {
        let key = if i == 0 {
            Key::ShiftedLetter(ch)
        } else {
            Key::Char(ch)
        };
        assert!(s.handle(c, key));
        committed.push_str(&s.take_commit());
    }
    (committed, s.preedit().text)
}

#[test]
fn marked_spellings_convert_inside_japanese_sentences() {
    let Some(c) = converter() else { return };
    for (typed, expected) in [
        ("kyouhaqwen3.6wotsukau", "今日はQwen3.6を使う"),
        ("kyouham.2wotsukau", "今日はM.2を使う"),
        ("kyouhagm2wotsukau", "今日はgm2を使う"),
        ("kyouhaq4_kmwotsukau", "今日はQ4_K_Mを使う"),
        ("ci/cdde", "CI/CDで"),
        ("kyouhawi-fiwotsukau", "今日はWi-Fiを使う"),
    ] {
        let mut s = Session::new();
        type_and_convert(&mut s, &c, typed);
        assert_eq!(s.preedit().text, expected, "{typed}");
    }
}

#[test]
fn a_shift_word_ends_when_japanese_follows() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    let (committed, shown) = shift_type(&c, &mut s, "Googlehakensakuenzindesu");
    assert_eq!(committed, "Google");
    assert_eq!(shown, "は検索エンジンです");
    // The longest word: Hello + を, not Hell + おを.
    let mut s = Session::new();
    assert_eq!(shift_type(&c, &mut s, "Hellowosagasu").0, "Hello");
    // A particle ends it at Enter or Space.
    let mut s = Session::new();
    shift_type(&c, &mut s, "Googleha");
    assert_eq!(confirm(&mut s, &c), "Googleは");
    // The word with a particle after it: Chrome + で, not Chromed + え.
    let mut s = Session::new();
    assert_eq!(shift_type(&c, &mut s, "Chromedehiraku").0, "Chrome");
    // Capitals end a word before a particle.
    for (text, word) in [("Xdekaku", "X"), ("AIwotukau", "AI")] {
        let mut s = Session::new();
        assert_eq!(shift_type(&c, &mut s, text).0, word);
    }
    for (text, word) in [
        ("Qwen3.6wotsukau", "Qwen3.6"),
        ("Projectmoonwotsukau", "ProjectMoon"),
        ("Zyph42wotsukau", "Zyph42"),
    ] {
        let mut s = Session::new();
        assert_eq!(shift_type(&c, &mut s, text).0, word, "{text}");
    }
    // Short endings end it at Enter too.
    for (text, out) in [
        ("Applesan", "Appleさん"),
        ("Macdayo", "Macだよ"),
        ("GitHubdesu", "GitHubです"),
    ] {
        let mut s = Session::new();
        let mut committed = String::new();
        for (i, ch) in text.chars().enumerate() {
            let key = if i == 0 || ch.is_ascii_uppercase() {
                Key::ShiftedLetter(ch)
            } else {
                Key::Char(ch)
            };
            assert!(s.handle(&c, key));
            committed.push_str(&s.take_commit());
        }
        assert!(s.handle(&c, Key::Enter));
        committed.push_str(&s.take_commit());
        assert_eq!(committed, out);
    }
    // Names stay whole.
    for name in ["Tomoko", "Takeshi", "Superman", "Sweetime"] {
        let mut s = Session::new();
        shift_type(&c, &mut s, name);
        assert!(s.handle(&c, Key::Space));
        assert_eq!(s.take_commit(), format!("{name} "));
    }
    // A whole word, or no Japanese after it, stays English.
    let mut s = Session::new();
    shift_type(&c, &mut s, "Hello");
    assert!(s.handle(&c, Key::Space));
    assert_eq!(s.take_commit(), "Hello ");
    // Off: English until Space.
    let mut s = Session::new();
    s.options.shift_one_word = false;
    let (committed, shown) = shift_type(&c, &mut s, "Googlehakensaku");
    assert_eq!(
        (committed.as_str(), shown.as_str()),
        ("", "Googlehakensaku")
    );
}

#[test]
fn predictions_use_the_preceding_words_and_an_unfinished_tail() {
    let Some(c) = converter() else { return };
    for (typed, expected) in [
        ("しりょうをおく", "資料を送る"),
        ("おへんじあり", "お返事ありがとう"),
        ("きょうはらいぶらりーおぶる", "今日はLibraryOfRuina"),
    ] {
        let mut s = Session::new();
        type_str(&mut s, &c, typed);
        let candidates = s.candidates().expect("predictions for incomplete reading");
        assert_eq!(candidates.kind, ListKind::Suggestion);
        assert_eq!(
            candidates.items.first().map(String::as_str),
            Some(expected),
            "{typed}"
        );
    }
}

#[test]
fn predictions_do_not_split_a_suru_verb_into_new_words() {
    let Some(c) = converter() else { return };
    // 作成 | した is a verb; した must not complete as 下地 or 死体. Stopping
    // at the verb can leave no prediction at all.
    for (reading, verb) in [
        ("しりょうをさくせいした", "作成し"),
        ("あしたれんらくします", "連絡し"),
        ("かいしゃにきしゃした", "帰社し"),
    ] {
        let predictions = c.predict_sentence(reading, 5);
        assert!(
            predictions.iter().all(|p| p.contains(verb)),
            "{reading}: {predictions:?}"
        );
        assert!(
            !predictions
                .iter()
                .any(|p| p.contains("下地") || p.contains("死体")),
            "{reading}: {predictions:?}"
        );
    }
    // Positive control: a word that is not する still completes, so the
    // checks above are not passing only because predictions are broken.
    let predictions = c.predict_sentence("おへんじあり", 5);
    assert!(
        predictions.iter().any(|p| p == "お返事ありがとう"),
        "{predictions:?}"
    );
}

#[test]
fn full_names_do_not_lead_predictions() {
    let Some(c) = converter() else { return };
    let predictions = c.predict("ほしいな", 5);
    assert_ne!(
        predictions.first().map(String::as_str),
        Some("星井七瀬"),
        "{predictions:?}"
    );
}

#[test]
fn colloquial_long_vowels_stay_hiragana() {
    let Some(c) = converter() else { return };
    for (reading, expected) in [
        ("ちょーだい", "ちょーだい"),
        ("これちょーだい", "これちょーだい"),
        ("そーなんだ", "そーなんだ"),
        ("こーひー", "コーヒー"),
        ("ほーる", "ホール"),
        ("そーす", "ソース"),
        ("まなー", "マナー"),
    ] {
        assert_eq!(
            c.convert(reading, &[], 1)[0].surface(),
            expected,
            "{reading}"
        );
    }
    let candidates = c.segment_candidates("ちょーだい", 5);
    assert_eq!(candidates[..2], ["ちょーだい", "チョーダイ"]);
}

#[test]
fn casual_reactions_keep_their_hiragana_spelling() {
    let Some(c) = converter() else { return };
    let c = c.with_reranker(Box::new(PickLast));
    for (romaji, reading, katakana) in [
        ("mousoro", "もうそろ", "もうソロ"),
        ("a-ne", "あーね", "アーネ"),
        ("ryo", "りょ", "リョ"),
    ] {
        assert_eq!(c.convert(reading, &[], 1)[0].surface(), reading);
        assert_eq!(c.convert_best(reading, &[], "")[0].surface(), reading);
        let with_punctuation = format!("{reading}。");
        assert_eq!(
            c.convert_best(&with_punctuation, &[], "")[0].surface(),
            with_punctuation
        );
        let prefix = format!("{reading}、");
        let sentence = format!("{prefix}いこう");
        assert!(
            c.convert(&sentence, &[], 1)[0]
                .surface()
                .starts_with(&prefix)
        );
        assert!(
            c.convert_best(&sentence, &[], "")[0]
                .surface()
                .starts_with(&prefix)
        );
        let mut s = Session::new();
        type_str(&mut s, &c, romaji);
        assert_eq!(s.preedit().text, reading, "{romaji}");
        assert!(s.handle(&c, Key::Space));
        assert_eq!(s.preedit().text, reading, "{romaji}");
        assert!(
            c.convert(reading, &[], 12)
                .iter()
                .any(|item| item.surface() == katakana)
        );
    }
    assert_eq!(c.convert("りょうかい", &[], 1)[0].surface(), "了解");
    assert!(
        c.convert("もうそろいこう", &[], 1)[0]
            .surface()
            .starts_with("もうそろ")
    );
    assert!(
        c.convert_best("もうそろいこう", &[], "")[0]
            .surface()
            .starts_with("もうそろ")
    );
    assert_eq!(
        c.convert("もうそろでうたう", &[], 1)[0].surface(),
        "もうソロで歌う"
    );
}

#[test]
fn ranks_the_interjection_un_before_kanji() {
    let Some(c) = converter() else { return };
    let c = c.with_reranker(Box::new(Prefers("運")));
    assert_eq!(c.convert_best("うん", &[], "")[0].surface(), "うん");
    assert_eq!(c.convert_best("うん。", &[], "")[0].surface(), "うん。");
    assert_eq!(
        c.convert_best("うんがいい", &[], "")[0].surface(),
        "運がいい"
    );
    assert_eq!(
        c.convert_best("うんどうぶそくだ", &[], "")[0].surface(),
        "運動不足だ"
    );

    let mut s = Session::new();
    type_str(&mut s, &c, "unn");
    assert_eq!(s.preedit().text, "うん");
    assert!(s.handle(&c, Key::Space));
    assert!(s.open_candidates(&c));
    let list = s.candidates().expect("conversion candidates");
    assert_eq!(list.items[0], "うん");
    assert!(list.items.iter().any(|item| item == "運"));
}

#[test]
fn merged_particle_english_spellings_and_punctuation_typos_convert_cleanly() {
    let Some(c) = converter() else { return };
    for (keys, expected) in [
        ("konopchaugokigaosoi.", "このPCは動きが遅い。"),
        ("linuxnokernelwokoushinshita.", "Linuxのkernelを更新した。"),
        ("sslnoshoumeishogakiresouda.", "SSLの証明書が切れそうだ。"),
        ("sononewshahontoudesuka?", "そのnewsは本当ですか？"),
        ("ashitnoasahaamerashiiyo.", "明日の朝は雨らしいよ。"),
    ] {
        let mut s = plain();
        type_and_convert(&mut s, &c, keys);
        assert_eq!(confirm(&mut s, &c), expected, "{keys}");
    }
}

#[test]
fn always_show_suggestions_offers_predictions_from_first_kana() {
    let Some(c) = converter() else { return };

    // Default behavior: 1-char settled kana does not open suggestions.
    let mut default_session = plain();
    type_str(&mut default_session, &c, "a");
    assert!(default_session.candidates().is_none());

    // With always_show_suggestions enabled: 1-char settled kana shows suggestions.
    let mut always = Session::new();
    always.options.suggestions = true;
    always.options.always_show_suggestions = true;
    type_str(&mut always, &c, "a");
    let list = always
        .candidates()
        .expect("1-char reading should show suggestions when always_show_suggestions is on");
    assert_eq!(list.kind, ListKind::Suggestion);
    assert!(!list.items.is_empty());

    // Even when a long reading has no prefix completions, suggestions stay visible.
    type_str(&mut always, &c, "rigatougozaimashita.");
    let list = always.candidates().expect(
        "completed reading should keep suggestions visible when always_show_suggestions is on",
    );
    assert_eq!(list.kind, ListKind::Suggestion);
    assert!(!list.items.is_empty());
}

#[test]
fn leading_particle_kana_does_not_split_words_like_haika() {
    let Some(c) = converter() else { return };
    assert_eq!(c.convert("はいか", &[], 1)[0].surface(), "配下");
    assert_eq!(c.convert("はいかの", &[], 1)[0].surface(), "配下の");
    assert_eq!(c.convert("はいかにある", &[], 1)[0].surface(), "配下にある");
}

#[test]
fn learned_kanji_does_not_override_learned_kanji_feeling_in_noun_positions() {
    let Some(c) = converter() else { return };
    // Learning both standalone words must keep 感じ usable as a noun before particles,
    // not only as the verb stem 連用形 that won standalone.
    c.learn("かんじ", "感じ");
    c.learn("かんじ", "漢字");
    for (reading, expected) in [
        ("かんじ", "感じ"),
        ("かんじになる", "感じになる"),
        ("かんじにした", "感じにした"),
        ("かんじがする", "感じがする"),
        ("そんなかんじ", "そんな感じ"),
        (
            "ぺーじをひらくときにわんてんぽおくれるかんじになる",
            "ページを開くときにワンテンポ遅れる感じになる",
        ),
        ("かんじをかく", "漢字を書く"),
        ("かんじのよみ", "漢字の読み"),
    ] {
        assert_eq!(
            c.convert(reading, &[], 1)[0].surface(),
            expected,
            "{reading}"
        );
    }
}

#[test]
fn converting_typed_corner_brackets_offers_alternative_brackets() {
    let Some(c) = converter() else { return };
    let mut suggestions = Session::new();
    type_str(&mut suggestions, &c, "[]");
    let items = suggestions.candidates().unwrap().items;
    assert_eq!(items.get(..2).unwrap(), ["【】", "『』"]);
    for (input, brackets) in [
        ("[]", ["【】", "（）", "()"]),
        ("[", ["【", "（", "("]),
        ("]", ["】", "）", ")"]),
        ("「」", ["【】", "（）", "()"]),
    ] {
        let mut s = Session::new();
        type_and_convert(&mut s, &c, input);
        assert!(s.handle(&c, Key::Space));
        let items = s.candidates().map(|list| list.items).unwrap_or_default();
        for bracket in brackets {
            assert!(
                items.iter().any(|item| item == bracket),
                "{input}: {items:?}"
            );
        }
    }
}

#[test]
fn repeated_w_stays_laughter_after_japanese() {
    let Some(c) = converter() else { return };
    for (input, expected) in [("wwwww", "wwwww"), ("gawwwwwww", "がwwwwwww")] {
        let mut s = Session::new();
        type_str(&mut s, &c, input);
        assert_eq!(s.preedit().text, expected);
        s.handle(&c, Key::Enter);
        assert_eq!(s.take_commit(), expected);
    }
    // One w ends English words.
    for word in ["show", "window", "know"] {
        let mut s = Session::new();
        type_str(&mut s, &c, word);
        s.handle(&c, Key::Enter);
        assert_eq!(s.take_commit(), word);
    }
}

#[test]
fn space_conversion_splits_dictionary_phrases_into_bunsetsu() {
    let Some(c) = converter() else { return };
    for (reading, want) in [
        // Mozc lists いい天気, とても早く and 大きな声 as single words.
        ("きょうはいいてんきですね", "今日は|いい|天気ですね"),
        ("かれはとてもはやくはしった", "彼は|とても|早く|走った"),
        (
            "おおきなこえではなさないでください",
            "大きな|声で|話さないでください",
        ),
        // Words that are one bunsetsu stay whole.
        ("むかしをおもいだした", "昔を|思い出した"),
        ("まるいテーブルをかった", "丸い|テーブルを|買った"),
        (
            "もうしわけないのですがおくれます",
            "申し訳ないのですが|遅れます",
        ),
        // Phrases with a particle inside split at the particle: Mozc lists
        // 虫を退治 as a noun, and SudachiDict the title 風が吹いている.
        ("むしをたいじしておく", "虫を|退治しておく"),
        ("きもちいいかぜがふいている", "気持ちいい|風が|吹いている"),
        ("きかいがこしょうした", "機械が|故障した"),
        // Words that only look like a particle and a word stay whole.
        ("あいてをたたきのめす", "相手を|叩きのめす"),
        (
            "ごはんをたべながらテレビをみる",
            "ご飯を|食べながら|テレビを|見る",
        ),
        ("そうじきをかける", "掃除機を|かける"),
        // の-phrases before adverbial/seasonal nouns split while lexicalized
        // compounds stay whole.
        (
            "かいぎのじかんがへんこうになりました",
            "会議の|時間が|変更に|なりました",
        ),
        (
            "あしたのあさまでにしりょうをまとめておきます",
            "明日の|朝までに|資料を|まとめておきます",
        ),
        ("きょうのよるにあおう", "今日の|夜に|会おう"),
        ("ことしのなつはあつい", "今年の|夏は|暑い"),
        ("おとこのこがはしる", "男の子が|走る"),
        // Compound-noun tails tagged as adverbial nouns stay joined to the
        // preceding noun, and sahen nouns join with potential できる.
        ("ぎゃらりーのかいかんじかん", "ギャラリーの|開館時間"),
        ("せいかくにへんかんできる", "正確に|変換できる"),
        ("あたらしいともだちできるかな", "新しい|友達|できるかな"),
        ("あんぜんたいさくをする", "安全対策を|する"),
        // Multi-segment dictionary phrases with a clause boundary split cleanly.
        ("ほかにあんある", "他に|案|ある"),
    ] {
        let mut s = plain();
        type_str(&mut s, &c, reading);
        s.handle(&c, Key::Space);
        let p = s.preedit();
        let segs: Vec<&str> = p.spans.iter().map(|&(a, b, _)| &p.text[a..b]).collect();
        assert_eq!(segs.join("|"), want, "{reading}");
    }
}

#[test]
fn lattice_collocation_rules_pick_natural_homophones() {
    let Some(c) = converter() else { return };
    for (reading, want) in [
        ("じしんがある", "自信がある"),
        ("じしんをもっている", "自信を持っている"),
        ("おおきなじしんがおきた", "大きな地震が起きた"),
        ("せいどをたかめる", "精度を高める"),
        ("せきにんをおう", "責任を負う"),
        ("きたいにこたえる", "期待に応える"),
        ("くすりがきく", "薬が効く"),
        ("ぶれーきがきく", "ブレーキが利く"),
        ("おんがくをきく", "音楽を聴く"),
        ("じかんをはかる", "時間を計る"),
        ("たいじゅうをはかる", "体重を量る"),
        ("きょりをはかる", "距離を測る"),
        ("しゅうしゅうがつかない", "収拾がつかない"),
        ("ぜいきんをおさめる", "税金を納める"),
        ("がくもんをおさめる", "学問を修める"),
        ("かいけいをせいさんする", "会計を精算する"),
        ("せいさんきのう", "生産機能"),
        ("かんじょうをはらう", "勘定を払う"),
        ("きょうかいにいく", "教会に行く"),
        ("とかい", "都会"),
    ] {
        let got = c.convert_best(reading, &[], "")[0].surface();
        assert_eq!(got, want, "{reading}");
    }
}

#[test]
fn hyphen_after_english_letters_stays_ascii() {
    let Some(c) = converter() else { return };
    for (input, expected) in [
        ("text-input-v3", "text-input-v3"),
        ("gtk-4", "gtk-4"),
        ("ko-hi-", "コーヒー"),
    ] {
        let mut s = Session::new();
        type_str(&mut s, &c, input);
        assert_eq!(s.preedit().text, expected);
        s.handle(&c, Key::Space);
        assert_eq!(s.preedit().text, expected);
        // ー and - candidates that show alike are listed once.
        assert!(s.open_candidates(&c));
        let items = s.candidates().unwrap().items;
        let unique: std::collections::HashSet<_> = items.iter().collect();
        assert_eq!(unique.len(), items.len(), "{items:?}");
        s.handle(&c, Key::Enter);
        assert_eq!(s.take_commit(), expected);
    }
}

#[test]
fn backspace_after_a_stray_letter_deletes_the_last_character_shown() {
    let Some(c) = converter() else { return };
    // トークン typed as to-knn shows とーkん. Deleting ん leaves the k
    // waiting for its vowel.
    for live in [false, true] {
        let mut s = if live { Session::new() } else { plain() };
        type_str(&mut s, &c, "to-knn");
        assert!(s.handle(&c, Key::Backspace));
        assert_eq!(s.preedit().text, "とーk");
        type_str(&mut s, &c, "unn");
        s.handle(&c, Key::Space);
        assert_eq!(s.preedit().text, "トークン");
    }
}

#[test]
fn backspace_reopens_a_consonant_after_the_last_reading_was_deleted() {
    // Romaji only, so an empty dictionary will do.
    let path =
        std::env::temp_dir().join(format!("sweet-ime-empty-dict-{}.dict", std::process::id()));
    let mut data = Vec::new();
    sweet_engine::dict::build(&mut data, Vec::new(), &["名詞,一般,*,*,*,*,*".into()], &[0])
        .unwrap();
    std::fs::write(&path, &data).unwrap();
    let c = Converter::new(Dictionary::open(&path).unwrap());
    std::fs::remove_file(&path).unwrap();
    for live in [false, true] {
        let mut s = if live { Session::new() } else { plain() };
        // わ goes with one Backspace, but it took two keys.
        type_str(&mut s, &c, "wa");
        assert!(s.handle(&c, Key::Backspace));
        assert_eq!(s.preedit().text, "");
        type_str(&mut s, &c, "wr");
        assert!(s.handle(&c, Key::Backspace));
        assert_eq!(s.preedit().text, "w");
        type_str(&mut s, &c, "a");
        assert_eq!(s.preedit().text, "わ", "live {live}");
    }
}

#[test]
fn backspace_reopens_a_commit_with_letters_left_between_kana() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    s.options.undo_commit = true;
    // トークン typed as to-kn and committed as shown: とーkん.
    type_str(&mut s, &c, "to-kn");
    assert_eq!(confirm(&mut s, &c), "とーkん");
    assert!(s.backspace_reopens());
    assert!(s.handle(&c, Key::ReopenCommit));
    // The frontend deletes the commit and shows the reading without its
    // last key; the k waits for its vowel.
    assert_eq!(s.take_undo().as_deref(), Some("とーkん"));
    assert_eq!(s.preedit().text, "とーk");
    type_str(&mut s, &c, "unn");
    assert_eq!(s.preedit().text, "トークン");

    // The letters can follow converted text: 今日wq for こんにちわ.
    s.reset();
    type_str(&mut s, &c, "konnnitiwq");
    assert!(s.handle(&c, Key::Enter));
    let committed = s.take_commit();
    assert!(committed.ends_with("wq"), "{committed}");
    assert!(s.backspace_reopens());
    assert!(s.handle(&c, Key::ReopenCommit));
    assert_eq!(s.take_undo().as_deref(), Some(committed.as_str()));
    assert!(s.preedit().text.ends_with('w'), "{}", s.preedit().text);
    type_str(&mut s, &c, "a");
    assert!(s.typed_input().ends_with("wa"), "{}", s.typed_input());

    // Converted or fully romaji commits stay as they are, as does a word
    // spelled in the letters (VRChatで).
    for input in ["konnnitiha", "github", "vrchatde"] {
        s.reset();
        type_str(&mut s, &c, input);
        assert!(s.handle(&c, Key::Enter));
        s.take_commit();
        assert!(!s.backspace_reopens(), "{input}");
        assert!(!s.handle(&c, Key::ReopenCommit), "{input}");
    }
    // Only right after the commit, with undo_commit on.
    s.reset();
    s.options.undo_commit = false;
    type_str(&mut s, &c, "to-kn");
    assert!(s.handle(&c, Key::Enter));
    assert!(!s.backspace_reopens());
}

#[test]
fn suggestions_never_hold_only_the_hiragana_reading() {
    let Some(c) = converter() else { return };
    // Typing a sentence quickly switched the list between predictions and the
    // bare reading on every key, resizing and moving the window each time.
    let mut s = Session::new();
    for ch in "saigensurukanatoomottarasaigensitanodesaigensimasita".chars() {
        s.handle(&c, Key::Char(ch));
        if let Some(list) = s.candidates() {
            let only_kana = list.items.len() == 1
                && list.items[0]
                    .chars()
                    .all(|c| matches!(c, 'ぁ'..='ゖ' | 'ー'));
            assert!(!only_kana, "{:?} after {ch}", list.items);
        }
    }
}

#[test]
fn emoji_shortcodes_stay_ascii_and_convert_as_one_segment() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "hogehoge:hugging_face:fugafuga");
    assert_eq!(s.preedit().text, "ほげほげ:hugging_face:ふがふが");
    assert!(s.handle(&c, Key::Space));
    let text = s.preedit().text;
    assert!(text.contains("🤗") && !text.contains("hugging"), "{text}");
    assert!(s.handle(&c, Key::Enter));
    let commit = s.take_commit();
    assert!(
        commit.contains("🤗") && !commit.contains("hugging"),
        "{commit}"
    );

    // The shortcode is a segment of its own, with the name as the next candidate.
    type_and_convert(&mut s, &c, "hogehoge:hugging_face:fugafuga");
    let focused = |s: &Session| {
        let p = s.preedit();
        p.spans
            .iter()
            .find(|&&(_, _, attr)| attr == SpanAttr::Focused)
            .map(|&(a, b, _)| p.text[a..b].to_string())
    };
    for _ in 0..8 {
        if focused(&s).as_deref() == Some("🤗") {
            break;
        }
        assert!(s.handle(&c, Key::Right));
    }
    assert_eq!(focused(&s).as_deref(), Some("🤗"), "{}", s.preedit().text);
    assert!(s.handle(&c, Key::Down));
    let list = s.candidates().unwrap();
    assert_eq!(list.items[0], "🤗");
    assert_eq!(list.items[1], ":hugging_face:");
}

#[test]
fn unfinished_emoji_shortcodes_go_back_to_romaji() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "tyuui:tyuui");
    assert_eq!(s.preedit().text, "ちゅうい:tyuui");
    assert_eq!(confirm(&mut s, &c), "ちゅうい:ちゅうい");

    // A key that cannot be in a name ends it as romaji too.
    type_str(&mut s, &c, "a:sore.");
    assert_eq!(s.preedit().text, "あ:それ。");
    s.commit_all(Some(&c));
    s.take_commit();

    // A time keeps its romaji after the colon.
    type_str(&mut s, &c, "10:30ni");
    assert_eq!(s.preedit().text, "10:30に");
}

#[test]
fn emoji_shortcodes_are_left_alone_without_emoji_candidates() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    s.options.emoji = false;
    type_str(&mut s, &c, "a:smile:");
    assert!(!s.preedit().text.contains("smile"), "{}", s.preedit().text);
}

#[test]
fn enter_commits_an_emoji_shortcode_as_typed_with_live_conversion() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    type_str(&mut s, &c, "hoge:smile:");
    assert!(s.handle(&c, Key::Enter));
    let commit = s.take_commit();
    assert!(commit.ends_with(":smile:"), "{commit}");
    // Space still gives the emoji.
    type_and_convert(&mut s, &c, "hoge:smile:");
    assert!(s.preedit().text.ends_with("😄"), "{}", s.preedit().text);
}

#[test]
fn symbol_keys_type_emoji_shortcodes() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_str(&mut s, &c, "a");
    assert!(s.handle_symbol(&c, ':'));
    type_str(&mut s, &c, "e");
    assert!(s.handle_symbol(&c, '-'));
    type_str(&mut s, &c, "mail");
    assert!(s.handle_symbol(&c, ':'));
    assert_eq!(s.preedit().text, "あ:e-mail:");
    // Outside a shortcode the symbol keys work as before.
    assert!(!s.handle_symbol(&c, '-'));
}

#[test]
fn resizing_segments_keeps_emoji_shortcodes() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    type_and_convert(&mut s, &c, "kyouha:smile:tenki");
    assert!(s.preedit().text.contains("😄"), "{}", s.preedit().text);
    assert!(s.handle(&c, Key::ShrinkSegment));
    assert!(s.preedit().text.contains("😄"), "{}", s.preedit().text);
    // Extending into the shortcode takes all of it, never part of it.
    for _ in 0..3 {
        assert!(s.handle(&c, Key::ExtendSegment));
        assert!(
            s.preedit().text.contains("😄") || s.preedit().text.contains(":smile:"),
            "{}",
            s.preedit().text
        );
        assert!(
            !s.preedit().text.contains(":smi") || s.preedit().text.contains(":smile:"),
            "{}",
            s.preedit().text
        );
    }
    s.reset();
    type_and_convert(&mut s, &c, "kyouha:smile:tenki");
    assert!(s.handle(&c, Key::ExtendSegment));
    assert!(s.handle(&c, Key::Enter));
    let commit = s.take_commit();
    assert!(
        commit.contains("😄") || commit.contains(":smile:"),
        "{commit}"
    );
    assert!(
        !commit.contains(":smi") || commit.contains(":smile:"),
        "{commit}"
    );

    // A shortcode on its own: resizing it still shows the emoji first.
    type_and_convert(&mut s, &c, ":smile:");
    assert_eq!(s.preedit().text, "😄");
    assert!(s.handle(&c, Key::ShrinkSegment));
    assert!(s.handle(&c, Key::ExtendSegment));
    assert_eq!(s.preedit().text, "😄");
}

#[test]
fn a_colon_alone_starts_an_emoji_shortcode_from_a_symbol_key() {
    let Some(c) = converter() else { return };
    let mut s = plain();
    assert!(s.handle_symbol(&c, ':'));
    type_str(&mut s, &c, "smile");
    assert!(s.handle_symbol(&c, ':'));
    assert_eq!(s.preedit().text, ":smile:");
    assert!(s.handle(&c, Key::Space));
    assert_eq!(s.preedit().text, "😄");
}

#[test]
fn punctuation_style_changes_typed_comma_and_period() {
    use sweet_engine::PunctuationStyle;
    let Some(c) = converter() else { return };
    for (style, comma, period) in [
        (PunctuationStyle::Japanese, "、", "。"),
        (PunctuationStyle::Fullwidth, "，", "．"),
        (PunctuationStyle::JapaneseComma, "、", "．"),
        (PunctuationStyle::JapanesePeriod, "，", "。"),
    ] {
        let mut s = plain();
        s.options.punctuation_style = style;
        type_str(&mut s, &c, "nihon,nihon.");
        assert_eq!(
            s.preedit().text,
            format!("にほん{comma}にほん{period}"),
            "{style:?}"
        );
        assert_eq!(s.typed_input(), "nihon,nihon.", "{style:?}");
        assert!(s.handle(&c, Key::Space));
        let converted = s.preedit().text;
        assert!(
            converted.contains(comma) && converted.ends_with(period),
            "{style:?}: {converted}"
        );
        assert_eq!(confirm(&mut s, &c), converted);

        // Between digits they stay a decimal point and a thousands separator.
        type_str(&mut s, &c, "1,000.5");
        assert_eq!(s.preedit().text, "1,000.5", "{style:?}");
        s.reset();
    }
}

#[test]
fn symbols_default_to_fullwidth_and_offer_both_widths_on_space() {
    let Some(c) = converter() else { return };

    // Default (halfwidth_symbols = false): ASCII symbols enter as full-width
    // and Space offers the half-width counterpart.
    for (typed, full, half) in [
        ("(", "（", "("),
        (")", "）", ")"),
        ("@", "＠", "@"),
        ("#", "＃", "#"),
        ("!", "！", "!"),
        ("?", "？", "?"),
        ("+", "＋", "+"),
        ("=", "＝", "="),
    ] {
        let mut s = plain();
        assert!(!s.options.halfwidth_symbols);
        type_str(&mut s, &c, typed);
        assert_eq!(s.preedit().text, full, "default full-width for {typed}");
        assert!(s.handle(&c, Key::Space));
        assert!(s.handle(&c, Key::Space));
        let cands = &s.candidates().unwrap().items;
        assert!(
            cands.iter().any(|item| item == half),
            "expected half-width {half:?} in candidates for {typed:?}, got {cands:?}"
        );
        assert!(
            cands.iter().any(|item| item == full),
            "expected full-width {full:?} in candidates for {typed:?}, got {cands:?}"
        );
    }

    // halfwidth_symbols = true: ASCII symbols enter as half-width and Space
    // still offers the full-width counterpart, while Japanese punctuation
    // (, . - [ ]) stays Japanese.
    for (typed, half, full) in [
        ("(", "(", "（"),
        (")", ")", "）"),
        ("@", "@", "＠"),
        ("!", "!", "！"),
        ("?", "?", "？"),
        ("/", "/", "・"),
        ("~", "~", "〜"),
    ] {
        let mut s = plain();
        s.options.halfwidth_symbols = true;
        type_str(&mut s, &c, typed);
        assert_eq!(s.preedit().text, half, "halfwidth_symbols for {typed}");
        assert!(s.handle(&c, Key::Space));
        assert!(s.handle(&c, Key::Space));
        let cands = &s.candidates().unwrap().items;
        assert!(
            cands.iter().any(|item| item == full),
            "expected full-width {full:?} in candidates for {typed:?}, got {cands:?}"
        );
        assert!(
            cands.iter().any(|item| item == half),
            "expected half-width {half:?} in candidates for {typed:?}, got {cands:?}"
        );
    }

    let mut s = plain();
    s.options.halfwidth_symbols = true;
    type_str(&mut s, &c, "ra-men,[a].");
    assert_eq!(s.preedit().text, "らーめん、「あ」。");

    // Numeric width variants use full-width comma/period (，．), not 、。
    let mut s = plain();
    type_str(&mut s, &c, "2,500.75");
    assert_eq!(s.preedit().text, "2,500.75");
    assert!(s.handle(&c, Key::Space));
    assert!(s.handle(&c, Key::Space));
    let cands = &s.candidates().unwrap().items;
    assert!(
        cands.iter().any(|item| item == "２，５００．７５"),
        "expected full-width number in {cands:?}"
    );
    assert!(
        !cands.iter().any(|item| item == "２、５００。７５"),
        "unexpected ideographic comma/period in {cands:?}"
    );

    // Clock colon stays ASCII between digits; trailing colon after Japanese
    // becomes full-width `：` when no shortcode follows, while `:smile:` still
    // converts to emoji.
    let mut s = plain();
    type_str(&mut s, &c, "10:30");
    assert_eq!(s.preedit().text, "10:30");
    s.reset();
    type_str(&mut s, &c, "koreha:");
    assert_eq!(confirm(&mut s, &c), "これは：");
    type_and_convert(&mut s, &c, ":smile:");
    assert_eq!(s.preedit().text, "😄");

    // With halfwidth_symbols enabled, a trailing colon stays ASCII `:`.
    let mut s = plain();
    s.options.halfwidth_symbols = true;
    type_str(&mut s, &c, "koreha:");
    assert_eq!(confirm(&mut s, &c), "これは:");
}

#[test]
fn katakana_loanwords_offer_their_english_word_after_the_katakana() {
    let Some(c) = converter() else { return };
    for (reading, katakana, english) in [
        ("てすと", "テスト", "test"),
        ("さーばー", "サーバー", "server"),
        ("てすとを", "テストを", "testを"),
        ("ぶろっく", "ブロック", "block"),
    ] {
        let cands = c.segment_candidates(reading, 20);
        let k = cands
            .iter()
            .position(|s| s == katakana)
            .unwrap_or_else(|| panic!("{reading}: {cands:?}"));
        assert_eq!(
            cands.get(k + 1).map(String::as_str),
            Some(english),
            "{reading}: {cands:?}"
        );
    }
    // Readings that are not listed loanwords get no English word.
    let cands = c.segment_candidates("ちゃんと", 20);
    assert!(!cands.iter().any(|s| s == "chant"), "{cands:?}");
    // Both spellings of a katakana with two.
    let cands = c.segment_candidates("らいと", 20);
    let k = cands.iter().position(|s| s == "ライト").unwrap();
    assert_eq!(&cands[k + 1..k + 3], ["light", "right"], "{cands:?}");

    let mut s = plain();
    type_and_convert(&mut s, &c, "tesuto");
    assert!(s.handle(&c, Key::Space));
    let items = s.candidates().expect("candidate list").items;
    let k = items
        .iter()
        .position(|s| s == "テスト")
        .unwrap_or_else(|| panic!("{items:?}"));
    assert_eq!(
        items.get(k + 1).map(String::as_str),
        Some("test"),
        "{items:?}"
    );
}

#[test]
fn abbreviations_convert_only_their_whole_reading_on_space() {
    let Some(c) = converter() else { return };
    let dir = std::env::temp_dir().join(format!("sweet-ime-abbreviation-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("user_dict.tsv");
    let mut d = sweet_engine::UserDictionary::with_file(&path);
    d.add("あり", "ありがとうございます。", "短縮よみ", "")
        .unwrap();
    let c = c.with_user_dict(sweet_engine::UserDictionary::with_file(&path));
    let abbreviation = "ありがとうございます。";

    // Never inside a longer conversion or live conversion.
    assert!(
        !c.convert_best("ありだとおもいます", &[], "")[0]
            .surface()
            .contains(abbreviation)
    );
    let mut s = Session::new();
    type_str(&mut s, &c, "aridatoomoimasu");
    assert!(
        !s.preedit().text.contains(abbreviation),
        "{}",
        s.preedit().text
    );
    // Its segment still lists it among the candidates.
    assert!(
        c.segment_candidates("あり", 10)
            .contains(&abbreviation.to_string())
    );

    // Live conversion leaves the reading alone; Space converts to it.
    let mut s = Session::new();
    type_str(&mut s, &c, "ari");
    assert!(
        !s.preedit().text.contains(abbreviation),
        "{}",
        s.preedit().text
    );
    assert!(s.handle(&c, Key::Space));
    assert_eq!(s.preedit().text, abbreviation);
    assert!(s.handle(&c, Key::Space));
    let items = s.candidates().expect("candidate list").items;
    assert_eq!(items[0], abbreviation, "{items:?}");
    assert!(items.len() > 1, "{items:?}");
    assert_eq!(confirm(&mut s, &c), items[1]);

    // Picking it from a candidate list mid-sentence is learned, but does
    // not bring it into longer conversions.
    c.learn("あり", abbreviation);
    assert!(
        !c.convert_best("ありだとおもいます", &[], "")[0]
            .surface()
            .contains(abbreviation)
    );
    let mut s = Session::new();
    type_str(&mut s, &c, "aridatoomoimasu");
    assert!(
        !s.preedit().text.contains(abbreviation),
        "{}",
        s.preedit().text
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn live_conversion_uses_left_context_for_collocations_and_newlines() {
    let Some(c) = converter() else { return };
    for (ctx, input, expected) in [
        ("写真を", "toru", "撮る"),
        ("体重を", "hakaru", "量る"),
        ("食べて", "miru", "みる"),
        ("写真を\n", "toru", "取る"),
    ] {
        let mut s = Session::new();
        s.set_left_context(ctx);
        type_str(&mut s, &c, input);
        assert_eq!(s.preedit().text, expected, "ctx={ctx:?} input={input:?}");
    }
}

#[test]
fn numpad_keys_pass_through_only_when_enabled_and_idle() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    assert!(!s.numpad_passes_through(0x61));
    s.options.numpad_direct = true;
    assert!(s.numpad_passes_through(0x61));
    assert!(s.numpad_passes_through(0x6B));
    // The digit row is not the keypad.
    assert!(!s.numpad_passes_through(0x31));
    // A reading in progress keeps the keypad digit (1じ -> 1時).
    type_str(&mut s, &c, "ka");
    assert!(!s.numpad_passes_through(0x61));
}

#[test]
fn a_typo_repair_gives_way_when_the_typed_reading_reads_well_again() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    // "haa" first reads as a doubled key, but "ame" makes あめ a word.
    type_str(&mut s, &c, "watasihakyouhaame");
    assert_eq!(s.preedit().text, "私は今日は雨");
}

#[test]
fn delete_segment_stays_in_the_composition() {
    let Some(c) = converter() else { return };
    let mut s = Session::new();
    type_str(&mut s, &c, "kyouhar");
    // A verified zero boundary removes the entire segment and pending key.
    assert!(s.handle(&c, Key::DeleteSegment));
    assert!(!s.is_active());
    assert_eq!(s.take_commit(), "");
    type_str(&mut s, &c, "a");
    assert_eq!(s.typed_input(), "a");

    // A shown typo repair (when found in time) still has segments to delete.
    let mut s = Session::new();
    type_str(&mut s, &c, "watasihakyouhaa");
    let shown = s.preedit().text;
    assert!(s.can_delete_segment());
    assert!(s.handle(&c, Key::DeleteSegment));
    let kept = s.preedit().text;
    assert!(!kept.is_empty() && kept.len() < shown.len() && shown.starts_with(&kept));

    let mut s = Session::new();
    assert!(!s.handle(&c, Key::DeleteSegment));
}

#[test]
fn reselecting_common_word_after_rare_learned_word_restores_first_candidate() {
    let Some(c) = converter() else { return };
    for rare in ["強", "京"] {
        let Some(conv) = converter() else { return };
        conv.learn("きょう", rare);
        assert_eq!(conv.convert("きょう", &[], 1)[0].surface(), rare);
        conv.learn("きょう", "今日");
        assert_eq!(
            conv.convert("きょう", &[], 1)[0].surface(),
            "今日",
            "expected 今日 to return to #1 after learning {rare}"
        );
    }
    // Via Session conversion selection flow too:
    let mut s = Session::new();
    type_str(&mut s, &c, "kyou");
    assert!(s.handle(&c, Key::Space));
    s.open_candidates(&c);
    let strong_idx = s
        .candidates()
        .unwrap()
        .items
        .iter()
        .position(|item| item == "強")
        .expect("強 candidate missing");
    assert!(s.select_candidate(&c, strong_idx));
    if s.is_active() {
        assert!(s.handle(&c, Key::Enter));
    }
    assert_eq!(s.take_commit(), "強");

    type_str(&mut s, &c, "kyou");
    assert!(s.handle(&c, Key::Space));
    assert_eq!(s.preedit().text, "強");
    s.open_candidates(&c);
    let today_idx = s
        .candidates()
        .unwrap()
        .items
        .iter()
        .position(|item| item == "今日")
        .expect("今日 candidate missing");
    assert!(s.select_candidate(&c, today_idx));
    if s.is_active() {
        assert!(s.handle(&c, Key::Enter));
    }
    assert_eq!(s.take_commit(), "今日");

    type_str(&mut s, &c, "kyou");
    assert!(s.handle(&c, Key::Space));
    assert_eq!(s.preedit().text, "今日");
}

#[test]
fn tied_learned_homophones_prefer_most_recent_selection() {
    let Some(c) = converter() else { return };
    let mut history = sweet_engine::UserHistory::new();
    // Same POS and equal count=1, with a strictly newer timestamp on the second choice.
    let e1 = c
        .dictionary()
        .lookup("きしゃ")
        .into_iter()
        .find(|e| e.surface == "貴社")
        .unwrap();
    let e2 = c
        .dictionary()
        .lookup("きしゃ")
        .into_iter()
        .find(|e| e.surface == "汽車")
        .unwrap();
    history.learn("きしゃ", "貴社", e1.lid, e1.rid);
    std::thread::sleep(std::time::Duration::from_millis(5));
    history.learn("きしゃ", "汽車", e2.lid, e2.rid);
    let c = Converter::new(
        Dictionary::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/system.dict"
        ))
        .unwrap(),
    )
    .with_history(history);
    assert_eq!(c.convert("きしゃ", &[], 1)[0].surface(), "汽車");
}

#[test]
fn live_preview_uses_left_context_even_with_reranker_attached() {
    struct NoopReranker;
    impl sweet_engine::Reranker for NoopReranker {
        fn choose(&self, _: &str, _: &str, _: &[sweet_engine::Conversion]) -> Option<usize> {
            None
        }
    }
    let Some(base) = converter() else { return };
    let without_ctx = base.convert("をかく", &[], 1)[0].surface();
    let with_ctx = base.convert_best("をかく", &[], "絵")[0].surface();
    if without_ctx == with_ctx {
        return;
    }
    let c = base.with_reranker(Box::new(NoopReranker));
    let mut s = Session::new();
    s.options.live_conversion = true;
    s.options.suggestions = false;
    s.set_left_context("絵");
    type_str(&mut s, &c, "wokaku");
    assert_eq!(s.preedit().text, with_ctx);
}

#[test]
fn auto_commit_punctuation_commits_live_conversion_and_brackets() {
    let Some(c) = converter() else { return };

    // Disabled by default: typing `.` leaves the composition active.
    let mut off = Session::new();
    type_str(&mut off, &c, "kyouhaiitenkidesu.");
    assert!(off.is_active());
    assert!(off.take_commit().is_empty());

    // Enabled with default symbols (`、` `。` `「` `」` `（` `）`).
    let mut s = Session::new();
    s.options.auto_commit_punctuation = true;
    s.capture_feedback = true;

    type_str(&mut s, &c, "kyouhaiitenkidesu.");
    assert!(!s.is_active());
    assert_eq!(s.take_commit(), "今日はいい天気です。");
    assert_eq!(
        s.conversion_feedback("今日はいい天気です。"),
        Some(("きょうはいいてんきです。", "今日はいい天気です。", None))
    );

    // UndoCommit right after auto-commit restores the full reading including `。`.
    assert!(s.can_undo());
    assert!(s.handle(&c, Key::UndoCommit));
    assert_eq!(s.take_undo().as_deref(), Some("今日はいい天気です。"));
    assert_eq!(s.preedit().text, "きょうはいいてんきです。");
    assert!(s.handle(&c, Key::Escape));
    assert!(!s.is_active());

    // Dialogue and parentheses flow without manual Enter.
    type_str(&mut s, &c, "karehahanasita.");
    assert_eq!(s.take_commit(), "彼は話した。");
    assert!(!s.is_active());
    type_str(&mut s, &c, "[");
    assert_eq!(s.take_commit(), "「");
    assert!(!s.is_active());
    type_str(&mut s, &c, "ohayou]");
    assert_eq!(s.take_commit(), "おはよう」");
    assert!(!s.is_active());
    type_str(&mut s, &c, "hosoku(koko)");
    assert_eq!(s.take_commit(), "補足（ここ）");
    assert!(!s.is_active());

    // Double corner brackets (`z[`, `z]`) follow `OpenCorner`/`CloseCorner`,
    // while `z.` (`…`) and `z,` (`‥`) do not trigger period/comma auto-commit.
    type_str(&mut s, &c, "z[kokoroz]");
    assert_eq!(s.take_commit(), "『心』");
    assert!(!s.is_active());
    type_str(&mut s, &c, "souz.");
    assert!(s.is_active());
    assert!(s.take_commit().is_empty());
    assert!(s.handle(&c, Key::Escape));
    if s.is_active() {
        assert!(s.handle(&c, Key::Escape));
    }

    // Pending `n` resolves to `ん` before auto-committing.
    type_str(&mut s, &c, "nihon.");
    assert!(!s.is_active());
    assert_eq!(s.take_commit(), "日本。");

    // Preserves background-refined live conversion text instead of flipping it.
    type_str(&mut s, &c, "kikai");
    assert!(s.apply_live("きかい", "機械"));
    type_str(&mut s, &c, ".");
    assert!(!s.is_active());
    assert_eq!(s.take_commit(), "機械。");
}

#[test]
fn auto_commit_punctuation_respects_symbol_selection_and_guards() {
    use sweet_engine::{AutoCommitSymbol, AutoCommitSymbols, PunctuationStyle};

    let Some(c) = converter() else { return };
    let mut s = Session::new();
    s.options.auto_commit_punctuation = true;

    // Only period and question mark enabled: comma stays uncommitted, `?` commits.
    s.options.auto_commit_symbols = AutoCommitSymbols::NONE
        .with(AutoCommitSymbol::Period)
        .with(AutoCommitSymbol::Question);
    type_str(&mut s, &c, "kyouha,");
    assert!(s.is_active());
    assert!(s.take_commit().is_empty());
    type_str(&mut s, &c, "tenki?");
    assert!(!s.is_active());
    assert_eq!(s.take_commit(), "今日は、天気？");

    // Works with fullwidth comma/period style and halfwidth symbols.
    s.options.punctuation_style = PunctuationStyle::Fullwidth;
    s.options.halfwidth_symbols = true;
    s.options.auto_commit_symbols = AutoCommitSymbols::DEFAULT;
    type_str(&mut s, &c, "kyouha,");
    assert!(!s.is_active());
    assert_eq!(s.take_commit(), "今日は，");
    type_str(&mut s, &c, "tenki.");
    assert!(!s.is_active());
    assert_eq!(s.take_commit(), "天気．");
    type_str(&mut s, &c, "hosoku(koko)");
    assert!(!s.is_active());
    assert_eq!(s.take_commit(), "補足(ここ)");

    // Decimal points and thousands separators stay editable; closing paren after digits commits.
    s.options.punctuation_style = PunctuationStyle::Japanese;
    s.options.halfwidth_symbols = false;
    type_str(&mut s, &c, "3.14");
    assert!(s.is_active());
    assert!(s.take_commit().is_empty());
    assert_eq!(s.preedit().text, "3.14");
    assert!(s.handle(&c, Key::Enter));
    assert_eq!(s.take_commit(), "3.14");

    type_str(&mut s, &c, "1,000");
    assert!(s.is_active());
    assert_eq!(s.preedit().text, "1,000");
    assert!(s.handle(&c, Key::Enter));
    assert_eq!(s.take_commit(), "1,000");

    type_str(&mut s, &c, "2026)");
    assert!(!s.is_active());
    assert_eq!(s.take_commit(), "2026）");

    // Bare domains and Shift-started literal English words do not commit prematurely on `.`.
    type_str(&mut s, &c, "example.com");
    assert!(s.is_active());
    assert_eq!(s.preedit().text, "example.com");
    assert!(s.handle(&c, Key::Enter));
    assert_eq!(s.take_commit(), "example.com");

    assert!(s.handle(&c, Key::ShiftedLetter('G')));
    type_str(&mut s, &c, "oogle.com");
    assert!(s.is_active());
    assert_eq!(s.preedit().text, "Google.com");
    assert!(s.handle(&c, Key::Enter));
    assert_eq!(s.take_commit(), "Google.com");

    // Mid-composition insertion (after `Left`) and post-Escape raw-kana mode do not auto-commit.
    type_str(&mut s, &c, "kyouha");
    assert!(s.handle(&c, Key::Left));
    type_str(&mut s, &c, ",");
    assert!(s.is_active());
    assert!(s.take_commit().is_empty());
    assert!(s.handle(&c, Key::Escape));
    assert!(!s.is_active());

    // Converting state + punctuation commits both the conversion and the punctuation.
    type_str(&mut s, &c, "kyouha");
    assert!(s.handle(&c, Key::Space));
    type_str(&mut s, &c, ",");
    assert!(!s.is_active());
    assert_eq!(s.take_commit(), "今日は、");
    assert!(s.handle(&c, Key::UndoCommit));
    assert_eq!(s.take_undo().as_deref(), Some("今日は、"));
    assert_eq!(s.preedit().text, "きょうは、");
    assert!(s.handle(&c, Key::Escape));
    assert!(!s.is_active());

    // Live conversion OFF: converts and commits when punctuation is typed.
    s.options.live_conversion = false;
    type_str(&mut s, &c, "kyouhaiitenkidesu.");
    assert!(!s.is_active());
    assert_eq!(s.take_commit(), "今日はいい天気です。");
}
