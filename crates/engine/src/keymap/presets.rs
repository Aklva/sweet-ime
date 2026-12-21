//! Built-in keymap templates selectable in the Settings app.

use crate::session::Key as K;

use super::{Action, Binding, Chord, Keymap, When};

/// Built-in keymap templates selectable in the Settings app.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeymapPreset {
    SweetDefault,
    Google,
    MsIme,
    Atok,
}

impl KeymapPreset {
    pub const ALL: &[Self] = &[Self::SweetDefault, Self::Google, Self::MsIme, Self::Atok];

    pub fn label(self) -> &'static str {
        match self {
            Self::SweetDefault => "Sweet IME デフォルト",
            Self::Google => "Google 日本語入力",
            Self::MsIme => "MS-IME",
            Self::Atok => "ATOK",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::SweetDefault => "Sweet IME 標準のシンプルな割り当て（Ctrl+英字はアプリを優先）。",
            Self::Google => {
                "Google 日本語入力風の割り当て（変換/無変換、Shift+Space/Tab で前候補、Ctrl 編集ショートカット）。"
            }
            Self::MsIme => {
                "Microsoft IME 風の割り当て（無変換でカタカナ、Shift+Space で変換/前候補、Ctrl+U/I/O/P/T や Ctrl+K/L）。"
            }
            Self::Atok => {
                "ATOK 風の割り当て（変換中は ←/→ で文節伸縮・Shift+←/→ で文節移動、変換/Shift+変換でページ移動）。"
            }
        }
    }

    pub fn keymap(self) -> Keymap {
        match self {
            Self::SweetDefault => Keymap::default(),
            preset => preset_keymap(preset),
        }
    }
}

fn preset_keymap(preset: KeymapPreset) -> Keymap {
    let ms = preset == KeymapPreset::MsIme;
    let atok = preset == KeymapPreset::Atok;
    use Action::*;
    let always = |chord, action| Binding {
        chord,
        action,
        when: When::Always,
    };
    let comp = |chord, action| Binding {
        chord,
        action,
        when: When::Composing,
    };
    let conv = |chord, action| Binding {
        chord,
        action,
        when: When::Converting,
    };
    let idle = |chord, action| Binding {
        chord,
        action,
        when: When::Idle,
    };
    let k = Chord::key;
    let s = Chord::shift;
    let c = Chord::ctrl;

    let cs = Chord::ctrl_shift;
    let mut bindings = vec![
        always(k(0x19), ImeToggle),
        always(
            Chord {
                vk: 0xC0,
                ctrl: false,
                shift: false,
                alt: true,
            },
            ImeToggle,
        ),
        always(k(0x16), ImeOn),
        always(k(0xF2), ImeOn),
        always(k(0x1A), ImeOff),
        always(k(0xF0), ImeToggle),
        always(k(0x1C), ImeOn),
        comp(k(0x1C), Key(K::Space)),
    ];
    if atok {
        bindings.extend([
            conv(k(0x1C), Key(K::PageDown)),
            comp(s(0x1C), Key(K::Space)),
            conv(s(0x1C), Key(K::PageUp)),
        ]);
    } else {
        bindings.push(conv(s(0x1C), Key(K::Up)));
    }
    bindings.push(always(k(0x1D), ImeOff));
    bindings.push(comp(
        k(0x1D),
        Key(if ms { K::ToKatakana } else { K::ToHiragana }),
    ));
    if !atok {
        bindings.push(comp(s(0x1D), Key(K::ToFullAscii)));
    }
    bindings.extend([
        always(k(0x20), Key(K::Space)),
        always(s(0x20), Key(K::HalfSpace)),
    ]);
    if ms || atok {
        bindings.push(comp(s(0x20), Key(K::Space)));
    }
    if !atok {
        bindings.push(conv(s(0x20), Key(K::Up)));
    }
    if ms || atok {
        bindings.push(comp(c(0x20), Key(if ms { K::HalfSpace } else { K::Space })));
    }
    bindings.extend([
        always(k(0x0D), Key(K::Enter)),
        always(k(0x1B), Key(K::Escape)),
        always(k(0x08), Key(K::Backspace)),
        always(k(0x2E), Key(K::Delete)),
    ]);
    if atok {
        bindings.push(conv(k(0x2D), Key(K::Escape)));
    }
    bindings.extend([always(k(0x09), Key(K::Tab)), conv(s(0x09), Key(K::Up))]);
    if atok {
        bindings.extend([
            // ATOK: Left/Right resize segments while converting; Shift+Left/Right move between segments.
            always(k(0x25), Key(K::Left)),
            conv(k(0x25), Key(K::ShrinkSegment)),
            always(k(0x27), Key(K::Right)),
            conv(k(0x27), Key(K::ExtendSegment)),
            conv(s(0x25), Key(K::Left)),
            conv(s(0x27), Key(K::Right)),
            conv(cs(0x25), Key(K::ShrinkSegment)),
            conv(cs(0x27), Key(K::ExtendSegment)),
            comp(c(0x25), Key(K::Home)),
            comp(c(0x27), Key(K::End)),
            always(k(0x26), Key(K::Up)),
            always(k(0x28), Key(K::Down)),
            conv(c(0x26), Key(K::Up)),
            conv(c(0x28), Key(K::Down)),
            always(k(0x24), Key(K::Home)),
            always(k(0x23), Key(K::End)),
            always(k(0x21), Key(K::PageUp)),
            always(k(0x22), Key(K::PageDown)),
        ]);
    } else {
        bindings.extend([
            always(k(0x25), Key(K::Left)),
            always(k(0x27), Key(K::Right)),
            always(k(0x26), Key(K::Up)),
            always(k(0x28), Key(K::Down)),
            always(k(0x24), Key(K::Home)),
            always(k(0x23), Key(K::End)),
            always(k(0x21), Key(K::PageUp)),
            always(k(0x22), Key(K::PageDown)),
            conv(s(0x26), Key(K::PageUp)),
            conv(s(0x28), Key(K::PageDown)),
            always(s(0x25), Key(K::ShrinkSegment)),
            always(s(0x27), Key(K::ExtendSegment)),
        ]);
        if ms {
            bindings.extend([
                comp(c(0x25), Key(K::Home)),
                comp(c(0x27), Key(K::End)),
                comp(c(0x26), Key(K::Home)),
                conv(c(0x26), Key(K::Up)),
                comp(c(0x28), Key(K::End)),
            ]);
        }
    }
    bindings.extend([
        always(k(0x75), Key(K::ToHiragana)),
        always(k(0x76), Key(K::ToKatakana)),
        always(k(0x77), Key(K::ToHalfKatakana)),
        always(k(0x78), Key(K::ToFullAscii)),
        always(k(0x79), Key(K::ToHalfAscii)),
        comp(c(0x48), Key(K::Backspace)),
    ]);
    if ms || atok {
        bindings.push(conv(c(0x48), Key(K::Escape)));
    }
    bindings.push(comp(c(0x47), Key(K::Delete)));
    if ms {
        bindings.push(conv(c(0x47), Key(K::Escape)));
    }
    if !atok {
        bindings.extend([
            comp(c(0x53), Key(K::Left)),
            comp(c(0x44), Key(K::Right)),
            comp(c(0x41), Key(K::Home)),
            comp(c(0x46), Key(K::End)),
            comp(c(0x45), Key(K::Home)),
            conv(c(0x45), Key(K::Up)),
            comp(c(0x58), Key(K::End)),
            conv(c(0x58), Key(K::Down)),
        ]);
    }
    bindings.extend([
        comp(c(0x4B), Key(K::Left)),
        conv(c(0x4B), Key(K::ShrinkSegment)),
        comp(c(0x4C), Key(K::Right)),
        conv(c(0x4C), Key(K::ExtendSegment)),
        comp(c(0x55), Key(K::ToHiragana)),
        comp(c(0x49), Key(K::ToKatakana)),
        comp(c(0x4F), Key(K::ToHalfKatakana)),
        comp(c(0x50), Key(K::ToFullAscii)),
    ]);
    if !atok {
        bindings.push(comp(c(0x54), Key(K::ToHalfAscii)));
    }
    bindings.push(comp(c(0x4D), Key(K::Enter)));
    if atok {
        bindings.push(comp(c(0x4E), Key(K::Enter)));
    }
    bindings.push(comp(c(0x0D), Key(K::Enter)));
    if ms {
        bindings.push(comp(c(0x4E), Key(K::End)));
    }
    if !atok {
        bindings.push(comp(c(0x5A), Key(K::Escape)));
    }
    bindings.extend([
        comp(c(0x08), Key(K::DeleteSegment)),
        idle(c(0x08), Key(K::UndoCommit)),
        idle(c(0x7B), Key(K::ReportCommit)),
    ]);
    Keymap { bindings }
}
