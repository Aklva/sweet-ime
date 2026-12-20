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
                    shift: c.is_ascii_uppercase(),
                    ..Chord::key(c.to_ascii_uppercase() as u16)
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
    type_text(&mut s, "nihongolLinux :qa");
    assert!(ctrl(&mut s, b'J'));
    type_text(&mut s, "wo");
    assert!(s.comp.live.is_some());
    assert!(s.preedit().text.contains("Linux :qa"));
    assert!(ctrl(&mut s, b'J'));
    assert!(s.take_commit().contains("Linux :qa"));
}
