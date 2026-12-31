use super::super::{SegState, SegmentSource};
use super::*;
use crate::{Converter, Dictionary, dict};

fn converter() -> &'static Converter {
    static CONV: std::sync::OnceLock<Converter> = std::sync::OnceLock::new();
    CONV.get_or_init(|| {
        let path = std::env::temp_dir().join(format!("sweet-skk-{}.dict", std::process::id()));
        let mut bytes = Vec::new();
        dict::build(
            &mut bytes,
            vec![dict::SourceEntry {
                reading: "にほんご".into(),
                surface: "日本語".into(),
                lid: 0,
                rid: 0,
                cost: 1,
            }],
            &["名詞,一般,*,*,*,*,*".into()],
            &[0],
        )
        .unwrap();
        std::fs::write(&path, bytes).unwrap();
        let dict = Dictionary::open(&path).unwrap();
        let _ = std::fs::remove_file(path);
        Converter::new(dict)
    })
}

fn session() -> Session {
    let mut s = Session::new();
    s.options.live_conversion = false;
    s.options.suggestions = false;
    s
}

fn press(s: &mut Session, chord: Chord, c: Option<char>) -> bool {
    let Some(input) = s.desktop_input(&Keymap::default(), chord, || c) else {
        return false;
    };
    s.handle_desktop(converter(), input)
}

fn type_text(s: &mut Session, text: &str) {
    for c in text.chars() {
        assert!(
            press(
                s,
                Chord {
                    shift: c.is_ascii_uppercase() || c == '!',
                    ..Chord::key(if c == '!' {
                        0x31
                    } else {
                        c.to_ascii_uppercase() as u16
                    })
                },
                Some(c)
            ),
            "{c}"
        );
        assert!(s.take_commit().is_empty());
    }
}

fn ctrl(s: &mut Session, c: u8) -> bool {
    press(s, Chord::ctrl(c.into()), None)
}

#[test]
fn direct_input_keeps_the_ime_open_and_survives_reset() {
    let mut s = session();
    assert!(ctrl(&mut s, b'J'));
    assert!(!ctrl(&mut s, b'G'));
    type_text(&mut s, "l");
    s.reset();
    for c in "hello world\rlq\x08\x7f".chars() {
        assert!(!press(
            &mut s,
            Chord::key(c.to_ascii_uppercase() as u16),
            Some(c)
        ));
    }
    assert!(s.alphabet());
    assert!(!s.is_active());
    assert!(ctrl(&mut s, b'J'));
    assert!(!s.alphabet());
}

#[test]
fn l_only_continues_pending_rules() {
    for (input, want, alphabet) in [
        ("zl", "→", false),
        ("nl", "ん", true),
        ("kyl", "ky", true),
        ("xaxtuxya", "ぁっゃ", false),
    ] {
        let mut s = session();
        type_text(&mut s, input);
        assert_eq!(s.preedit().text, want);
        assert_eq!(s.alphabet(), alphabet);
    }
}
#[test]
fn mixed_text_survives_midword_edits_and_conversion() {
    let mut s = session();
    type_text(&mut s, "watashihalLinux");
    assert!(ctrl(&mut s, b'J'));
    type_text(&mut s, "wotsukau");
    assert!(s.handle(converter(), Key::Enter));
    assert_eq!(s.take_commit(), "わたしはLinuxをつかう");
    type_text(&mut s, "ai");
    s.handle(converter(), Key::Left);
    type_text(&mut s, "lLinux 2!");
    s.handle(converter(), Key::Left);
    s.handle(converter(), Key::Delete);
    assert_eq!(s.preedit().caret, "あLinux 2".len());
    assert!(ctrl(&mut s, b'J'));
    s.handle(converter(), Key::Space);
    assert!(s.preedit().text.contains("Linux 2"));
    type_text(&mut s, "l");
    assert_eq!(s.preedit().text, "あLinux 2い");
    assert_eq!(s.preedit().caret, "あLinux 2".len());
    s.handle(converter(), Key::Right);
    s.handle(converter(), Key::Left);
    s.handle(converter(), Key::Backspace);
    s.handle(converter(), Key::Backspace);
    assert!(ctrl(&mut s, b'J'));
    type_text(&mut s, "a");
    assert_eq!(s.preedit().text, "あLinuxあい");
}

#[test]
fn mixed_live_text_preserves_case_spaces_and_symbols() {
    let mut s = session();
    s.options.live_conversion = true;
    type_text(&mut s, "nihongo");
    assert_eq!(s.preedit().text, "日本語");
    type_text(&mut s, "l");
    assert_eq!(s.preedit().text, "日本語");
    type_text(&mut s, "Linux :qa");
    assert_eq!(s.preedit().text, "日本語Linux :qa");
    assert!(ctrl(&mut s, b'J'));
    assert_eq!(s.preedit().text, "日本語Linux :qa");
    type_text(&mut s, "wo");
    assert_eq!(s.preedit().text, "日本語Linux :qaを");
    assert!(ctrl(&mut s, b'J'));
    assert_eq!(s.take_commit(), "日本語Linux :qaを");
}

#[test]
fn alphabet_input_keeps_the_refined_live_surface() {
    let mut s = session();
    s.options.live_conversion = true;
    type_text(&mut s, "nihongo");
    assert!(s.apply_live("にほんご", "ニホンゴ"));
    type_text(&mut s, "lABC");
    assert_eq!(s.preedit().text, "ニホンゴABC");
    assert!(s.handle(converter(), Key::Backspace));
    assert_eq!(s.preedit().text, "ニホンゴAB");
    assert!(s.handle(converter(), Key::Enter));
    assert_eq!(s.take_commit(), "ニホンゴAB");
}

#[test]
fn deleting_the_alphabet_suffix_restores_the_japanese_segment() {
    let mut s = session();
    s.options.live_conversion = true;
    type_text(&mut s, "nihongolABC");
    assert!(s.handle(converter(), Key::DeleteSegment));
    assert_eq!(s.preedit().text, "日本語");
    assert!(s.can_delete_segment());
}

#[test]
fn cancel_walks_the_focused_list_once_then_restores_the_reading() {
    for selected in [0, 2, 9, 12] {
        let mut s = session();
        s.options.live_conversion = true;
        type_text(&mut s, "kan");
        s.handle(converter(), Key::Space);
        let cv = s.conv.as_mut().unwrap();
        let seg = &mut cv.segs[0];
        seg.cands = (0..12).map(|n| format!("候補{n}")).collect();
        seg.selected = selected;
        seg.expanded = true;
        cv.window = selected != 0;
        if selected < 12 {
            for want in (0..selected).rev() {
                assert!(ctrl(&mut s, b'G'));
                assert_eq!(s.preedit().text, format!("候補{want}"));
            }
        } else {
            seg.cands.clear();
        }
        assert!(ctrl(&mut s, b'G'));
        assert!(!s.is_converting());
        assert_eq!(s.preedit().text, "かn");
        type_text(&mut s, "a");
        assert_eq!(s.preedit().text, "かな");
        assert!(ctrl(&mut s, b'G'));
        assert!(!s.is_active());
        assert!(!ctrl(&mut s, b'G'));
    }
}

#[test]
fn live_cancel_rejects_late_results_until_the_next_reading() {
    let mut s = session();
    s.options.live_conversion = true;
    type_text(&mut s, "nihongo");
    assert!(s.comp.live.is_some());
    s.apply_live("にほんご", "日本語");
    assert_eq!(s.preedit().text, "日本語");
    assert!(ctrl(&mut s, b'G'));
    assert_eq!(s.preedit().text, "にほんご");
    assert!(!s.apply_live("にほんご", "日本語"));
    assert!(ctrl(&mut s, b'G'));
    assert!(!s.is_active());
    type_text(&mut s, "nihongo");
    assert!(s.comp.live.is_some());
    s.handle(converter(), Key::Left);
    assert!(ctrl(&mut s, b'G'));
    assert!(!s.is_active());
    type_text(&mut s, "k");
    assert!(ctrl(&mut s, b'G'));
    assert!(!s.is_active());
}

#[test]
fn q_uses_the_same_action_as_f7() {
    let mut s = session();
    type_text(&mut s, "qa");
    assert_eq!(s.preedit().text, "くぁ");
    for step in [true, false] {
        s.options.stepwise_transliteration = step;
        for _ in 0..3 {
            assert_eq!(
                s.desktop_input(&Keymap::default(), Chord::key(0x51), || Some('q')),
                s.desktop_input(&Keymap::default(), Chord::key(0x76), || None)
            );
            type_text(&mut s, "q");
        }
        assert!(ctrl(&mut s, b'G'));
        assert_eq!(s.preedit().text, "くぁ");
        assert!(ctrl(&mut s, b'G'));
        type_text(&mut s, "qa");
    }
}

#[test]
fn focused_q_matches_repeated_f7_and_keeps_other_segments() {
    for stepwise in [false, true] {
        for finish in [Key::Enter, Key::Escape] {
            let run = |vk: u16, c| {
                let mut s = session();
                s.options.live_conversion = true;
                s.options.stepwise_transliteration = stepwise;
                type_text(&mut s, "nihongo");
                assert!(s.comp.live.is_some());
                assert!(press(&mut s, Chord::key(vk), c));
                assert!(ctrl(&mut s, b'G'));
                type_text(&mut s, "kana");
                s.handle(converter(), Key::Space);
                let cv = s.conv.as_mut().unwrap();
                cv.segs = ["にほんご", "かな"]
                    .into_iter()
                    .map(|reading| SegState {
                        reading: reading.into(),
                        cands: vec![reading.into()],
                        expanded: true,
                        selected: 0,
                        source: SegmentSource::Conversion,
                        cloud: 0..0,
                    })
                    .collect();
                cv.focus = 1;
                let mut states = Vec::new();
                for _ in 0..3 {
                    assert!(press(&mut s, Chord::key(vk), c));
                    let cv = s.conv.as_ref().unwrap();
                    assert_eq!(cv.focus, 1);
                    assert!(s.preedit().text.starts_with("にほんご"));
                    states.push((
                        s.preedit(),
                        s.candidates(),
                        cv.segs[1].cands.clone(),
                        cv.segs[1].selected,
                    ));
                }
                assert!(s.handle(converter(), finish));
                (states, s.preedit(), s.take_commit())
            };
            assert_eq!(run(0x51, Some('q')), run(0x76, None));
        }
    }
}

#[test]
fn explicit_chords_override_desktop_commands_even_after_remapping_f7() {
    use crate::keymap::{Binding, When};
    let mut s = session();
    type_text(&mut s, "ka");
    let mut map = Keymap::default();
    map.bindings.retain(|b| b.chord != Chord::key(0x76));
    assert_eq!(
        s.desktop_input(&map, Chord::key(0x51), || Some('q')),
        Some(Input::Standard(Action::Key(Key::ToKatakana)))
    );
    for chord in [
        Chord::ctrl(0x47),
        Chord::ctrl(0x4A),
        Chord::key(0x51),
        Chord::key(0x4C),
    ] {
        let action = Action::Key(Key::Left);
        map.bindings.push(Binding {
            chord,
            action,
            when: When::Composing,
        });
        assert_eq!(
            s.desktop_input(&map, chord, || panic!("mapped key translated")),
            Some(Input::Standard(action))
        );
    }
}

#[test]
fn ending_mixed_text_does_not_reset_alphabet_mode() {
    for key in [Key::Enter, Key::Escape, Key::Backspace] {
        let mut s = session();
        type_text(&mut s, "al");
        assert!(s.handle(converter(), key));
        assert_eq!(s.take_commit(), if key == Key::Enter { "あ" } else { "" });
        assert!(!s.is_active());
        assert!(s.alphabet());
        assert!(!press(&mut s, Chord::key(0x41), Some('a')));
    }
}

#[test]
fn bindings_win_in_the_actual_state() {
    use crate::keymap::KeymapPreset;
    let mut s = session();
    type_text(&mut s, "ka");
    for converting in [false, true] {
        if converting {
            s.handle(converter(), Key::Space);
        }
        for &preset in KeymapPreset::ALL {
            let expected = match preset {
                KeymapPreset::SweetDefault if converting => Input::CancelConversion,
                KeymapPreset::SweetDefault => Input::Standard(Action::Key(Key::Escape)),
                KeymapPreset::MsIme if converting => Input::Standard(Action::Key(Key::Escape)),
                _ => Input::Standard(Action::Key(Key::Delete)),
            };
            assert_eq!(
                s.desktop_input(&preset.keymap(), Chord::ctrl(0x47), || None),
                Some(expected)
            );
        }
        for vk in [0x47, 0x4A] {
            assert_eq!(
                s.desktop_input(&Keymap::default(), Chord::ctrl_shift(vk), || None),
                None
            );
        }
    }
}
