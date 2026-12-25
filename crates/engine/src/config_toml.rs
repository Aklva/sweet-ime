//! Unified TOML configuration (`config.toml`) and one-time migration from
//! legacy `.txt` settings files.
//!
//! All 10 user-facing `.txt` settings files are consolidated into sections of
//! `config.toml`:
//! - `[options]` — former `config.txt`
//! - `[candidate]` — former `candidate-font.txt`
//! - `[keymap]` — former `keymap.txt`
//! - `[apps]` — former `apps.txt`
//! - `[user_theme]` — former `user_theme.txt`
//! - `[[user_themes]]` — former `user_themes.txt`
//! - `[dictionaries]` — former `dictionaries.txt`
//! - `[feedback]` — former `alpha-feedback-consent.txt`
//! - `[settings_app]` — former `settings-app.txt`
//! - `[update]` — former `update.txt`
//!
//! When legacy `.txt` files exist in a writable settings directory, they are
//! merged into `config.toml` (without overwriting sections already present in
//! `config.toml`) and then moved into `legacy/` so the directory stays tidy
//! while preserving a backup for downgrade recovery.

use std::collections::HashSet;
use std::io::{self, ErrorKind, Read};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use toml::{Table, Value};

use crate::app_modes::{AppMode, AppModes};
use crate::keymap::{ACTIONS, Binding, Chord, KEYMAP_VERSION, Keymap, WHENS, When};
use crate::session::options::{DEFAULT_LIVE_DEBOUNCE_MS, MAX_LIVE_DEBOUNCE_MS};
use crate::session::{
    AnimationSpeed, AutoCommitSymbol, AutoCommitSymbols, CandidateFontWeight,
    CandidateNumberLabelStyle, Options, PunctuationStyle, ReadingColor, TypedInputStyle,
};
use crate::theme::{
    AcrylicBlur, MAX_PANEL_PADDING, MIN_BG_ALPHA, MIN_PANEL_PADDING, SavedUserTheme, Theme,
    UserTheme, fmt_hex, parse_hex, sanitize_theme_name,
};

/// File name of the unified TOML settings file.
pub const CONFIG_FILE_NAME: &str = "config.toml";

/// Subfolder where migrated legacy `.txt` files are archived.
pub const LEGACY_DIR_NAME: &str = "legacy";

/// Maximum accepted size of `config.toml` (matches the 8 MiB preset limit).
pub const MAX_CONFIG_BYTES: u64 = 8 * 1024 * 1024;

/// Maximum accepted size of small legacy `.txt` settings files.
const MAX_LEGACY_SETTING_BYTES: u64 = 256 * 1024;

/// Legacy `.txt` settings files migrated into `config.toml`.
pub const LEGACY_FILES: [&str; 10] = [
    "config.txt",
    "keymap.txt",
    "apps.txt",
    "candidate-font.txt",
    "user_theme.txt",
    "user_themes.txt",
    "dictionaries.txt",
    "alpha-feedback-consent.txt",
    "settings-app.txt",
    "update.txt",
];

/// Remembered auto-update check state stored in `[update]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UpdateState {
    pub last_check: u64,
    pub skip: String,
    pub channel: Option<String>,
}

fn config_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn read_limited_utf8(path: &Path, limit: u64) -> io::Result<String> {
    let file = crate::user_file::open_regular(path)?;
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "settings file is too large",
        ));
    }
    String::from_utf8(bytes)
        .map_err(|_| io::Error::new(ErrorKind::InvalidData, "the file is not UTF-8"))
}

fn parse_bool(v: &Value) -> Option<bool> {
    match v {
        Value::Boolean(b) => Some(*b),
        Value::Integer(n) => Some(*n != 0),
        Value::String(s) => match s.trim() {
            "true" | "on" | "1" => Some(true),
            "false" | "off" | "0" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn parse_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Float(x) if x.is_finite() => Some(*x),
        Value::Integer(n) => Some(*n as f64),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|x| x.is_finite()),
        _ => None,
    }
}

fn parse_u64(v: &Value) -> Option<u64> {
    match v {
        Value::Integer(n) if *n >= 0 => Some(*n as u64),
        Value::String(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    }
}

fn round2_f64(v: f32) -> f64 {
    ((f64::from(v)) * 100.0).round() / 100.0
}

fn insert_f64_opt(t: &mut Table, key: &str, v: f64) {
    t.insert(key.to_owned(), Value::Float(v));
}

/// Serializes display-only fields of `Options` into a TOML table (used by
/// `[display]` in `theme.toml` and as a subset of `[options]` in `config.toml`).
pub fn display_to_table(o: &Options) -> Table {
    let mut t = Table::new();
    t.insert("theme".into(), Value::String(o.theme.id().into()));
    t.insert("window_fade".into(), Value::Boolean(o.window_fade));
    t.insert(
        "animation_speed".into(),
        Value::String(o.animation_speed.id().into()),
    );
    t.insert("gaming_mode".into(), Value::Boolean(o.gaming_mode));
    t.insert(
        "candidate_corner_radius".into(),
        Value::Integer(i64::from(o.candidate_corner_radius)),
    );
    insert_f64_opt(
        &mut t,
        "candidate_selection_corner_radius",
        f64::from(o.candidate_selection_corner_radius) / 10.0,
    );
    insert_f64_opt(
        &mut t,
        "candidate_row_gap",
        f64::from(o.candidate_row_gap) / 10.0,
    );
    t.insert(
        "candidate_separator".into(),
        Value::Boolean(o.candidate_separator),
    );
    t.insert(
        "candidate_segment_preview".into(),
        Value::Boolean(o.candidate_segment_preview),
    );
    t.insert(
        "candidate_number_label_style".into(),
        Value::String(o.candidate_number_label_style.id().into()),
    );
    t.insert(
        "candidate_font_weight".into(),
        Value::String(o.candidate_font_weight.id().into()),
    );
    t.insert(
        "candidate_accent_bar".into(),
        Value::Boolean(o.candidate_accent_bar),
    );
    insert_f64_opt(
        &mut t,
        "candidate_accent_bar_width",
        f64::from(o.candidate_accent_bar_width) / 10.0,
    );
    insert_f64_opt(
        &mut t,
        "candidate_reading_size",
        f64::from(o.candidate_reading_size) / 100.0,
    );
    t.insert(
        "candidate_reading_color".into(),
        Value::String(o.candidate_reading_color.id().into()),
    );
    insert_f64_opt(
        &mut t,
        "candidate_border_width",
        f64::from(o.candidate_border_width) / 10.0,
    );
    insert_f64_opt(
        &mut t,
        "candidate_shadow",
        f64::from(o.candidate_shadow) / 100.0,
    );
    insert_f64_opt(
        &mut t,
        "candidate_gaming_border_width",
        f64::from(o.candidate_gaming_border_width) / 10.0,
    );
    t
}

/// Serializes all fields of [`Options`] into a TOML table (`[options]`).
pub fn options_to_table(o: &Options) -> Table {
    let mut t = Table::new();
    t.insert("live_conversion".into(), Value::Boolean(o.live_conversion));
    t.insert(
        "live_debounce_ms".into(),
        Value::Integer(i64::from(o.live_debounce_ms.min(MAX_LIVE_DEBOUNCE_MS))),
    );
    t.insert(
        "auto_commit_punctuation".into(),
        Value::Boolean(o.auto_commit_punctuation),
    );
    t.insert(
        "auto_commit_symbols".into(),
        Value::Array(
            o.auto_commit_symbols
                .ids()
                .into_iter()
                .map(|id| Value::String(id.into()))
                .collect(),
        ),
    );
    t.insert("suggestions".into(), Value::Boolean(o.suggestions));
    t.insert("halfwidth_space".into(), Value::Boolean(o.halfwidth_space));
    t.insert(
        "halfwidth_symbols".into(),
        Value::Boolean(o.halfwidth_symbols),
    );
    t.insert(
        "stepwise_transliteration".into(),
        Value::Boolean(o.stepwise_transliteration),
    );
    t.insert(
        "punctuation_style".into(),
        Value::String(o.punctuation_style.id().into()),
    );
    t.insert(
        "always_show_suggestions".into(),
        Value::Boolean(o.always_show_suggestions),
    );
    t.insert("simeji_cloud".into(), Value::Boolean(o.simeji_cloud));
    t.insert("google_cloud".into(), Value::Boolean(o.google_cloud));
    t.insert(
        "show_typed_input".into(),
        Value::Boolean(o.show_typed_input),
    );
    t.insert(
        "typed_input_style".into(),
        Value::String(o.typed_input_style.id().into()),
    );
    t.insert("neural".into(), Value::Boolean(o.neural));
    t.insert("learning".into(), Value::Boolean(o.learning));
    t.insert("private_mode".into(), Value::Boolean(o.private_mode));
    t.insert("mode_indicator".into(), Value::Boolean(o.mode_indicator));
    t.insert(
        "mode_icon_style".into(),
        Value::String(o.mode_icon_style.id().into()),
    );
    t.insert(
        "app_icon_style".into(),
        Value::String(o.app_icon_style.id().into()),
    );
    for (k, v) in display_to_table(o) {
        t.insert(k, v);
    }
    t.insert("update_check".into(), Value::Boolean(o.update_check));
    t.insert("dates".into(), Value::Boolean(o.dates));
    t.insert("emoji".into(), Value::Boolean(o.emoji));
    t.insert("calculator".into(), Value::Boolean(o.calculator));
    t.insert("undo_commit".into(), Value::Boolean(o.undo_commit));
    t.insert("private_fields".into(), Value::Boolean(o.private_fields));
    t.insert("english_words".into(), Value::Boolean(o.english_words));
    t.insert(
        "english_katakana".into(),
        Value::Boolean(o.english_katakana),
    );
    t.insert("shift_one_word".into(), Value::Boolean(o.shift_one_word));
    t.insert("auto_low_load".into(), Value::Boolean(o.auto_low_load));
    t.insert("numpad_direct".into(), Value::Boolean(o.numpad_direct));
    t
}

/// Parses [`Options`] from a TOML table (`[options]` or `[display]`).
pub fn options_from_table(t: &Table) -> Options {
    let mut o = Options::default();
    let mut selection_radius_seen = false;
    for (k, v) in t {
        match k.as_str() {
            "live_conversion" => {
                if let Some(b) = parse_bool(v) {
                    o.live_conversion = b;
                }
            }
            "live_debounce_ms" => {
                o.live_debounce_ms = parse_u64(v)
                    .map(|n| (n as u32).min(MAX_LIVE_DEBOUNCE_MS))
                    .unwrap_or(DEFAULT_LIVE_DEBOUNCE_MS);
            }
            "auto_commit_punctuation" => {
                if let Some(b) = parse_bool(v) {
                    o.auto_commit_punctuation = b;
                }
            }
            "auto_commit_symbols" => match v {
                Value::Array(arr) => {
                    let mut symbols = AutoCommitSymbols::NONE;
                    let mut recognized = arr.is_empty();
                    for item in arr {
                        if let Some(s) = item.as_str()
                            && let Some(parsed) = AutoCommitSymbols::parse(s)
                        {
                            for sym in AutoCommitSymbol::ALL {
                                if parsed.contains(sym) {
                                    symbols.set(sym, true);
                                }
                            }
                            recognized = true;
                        }
                    }
                    if recognized {
                        o.auto_commit_symbols = symbols;
                    }
                }
                Value::String(s) => {
                    o.auto_commit_symbols = AutoCommitSymbols::parse(s).unwrap_or_default();
                }
                _ => {}
            },
            "suggestions" => {
                if let Some(b) = parse_bool(v) {
                    o.suggestions = b;
                }
            }
            "halfwidth_space" => {
                if let Some(b) = parse_bool(v) {
                    o.halfwidth_space = b;
                }
            }
            "halfwidth_symbols" => {
                if let Some(b) = parse_bool(v) {
                    o.halfwidth_symbols = b;
                }
            }
            "stepwise_transliteration" => {
                if let Some(b) = parse_bool(v) {
                    o.stepwise_transliteration = b;
                }
            }
            "punctuation_style" => {
                if let Some(s) = v.as_str() {
                    o.punctuation_style = PunctuationStyle::from_id(s).unwrap_or_default();
                }
            }
            "always_show_suggestions" => {
                if let Some(b) = parse_bool(v) {
                    o.always_show_suggestions = b;
                }
            }
            "simeji_cloud" => {
                if let Some(b) = parse_bool(v) {
                    o.simeji_cloud = b;
                }
            }
            "google_cloud" => {
                if let Some(b) = parse_bool(v) {
                    o.google_cloud = b;
                }
            }
            "show_typed_input" => {
                if let Some(b) = parse_bool(v) {
                    o.show_typed_input = b;
                }
            }
            "typed_input_style" => {
                if let Some(style) = v.as_str().and_then(TypedInputStyle::from_id) {
                    o.typed_input_style = style;
                }
            }
            "neural" => {
                if let Some(b) = parse_bool(v) {
                    o.neural = b;
                }
            }
            "learning" => {
                if let Some(b) = parse_bool(v) {
                    o.learning = b;
                }
            }
            "private_mode" => {
                if let Some(b) = parse_bool(v) {
                    o.private_mode = b;
                }
            }
            "mode_indicator" => {
                if let Some(b) = parse_bool(v) {
                    o.mode_indicator = b;
                }
            }
            "mode_icon_style" => {
                if let Some(s) = v.as_str() {
                    o.mode_icon_style = crate::ModeIconStyle::from_id(s).unwrap_or_default();
                }
            }
            "app_icon_style" => {
                if let Some(s) = v.as_str() {
                    o.app_icon_style = crate::AppIconStyle::from_id(s).unwrap_or_default();
                }
            }
            "theme" => {
                if let Some(s) = v.as_str() {
                    o.theme = Theme::from_id(s).unwrap_or_default();
                }
            }
            "window_fade" => {
                if let Some(b) = parse_bool(v) {
                    o.window_fade = b;
                }
            }
            "animation_speed" => {
                if let Some(s) = v.as_str() {
                    o.animation_speed = AnimationSpeed::from_id(s).unwrap_or_default();
                }
            }
            "gaming_mode" => {
                if let Some(b) = parse_bool(v) {
                    o.gaming_mode = b;
                }
            }
            "candidate_corner_radius" => {
                if let Some(n) = parse_u64(v) {
                    o.candidate_corner_radius = n.min(16) as u8;
                }
            }
            "candidate_selection_corner_radius" => {
                if let Some(x) = parse_f64(v) {
                    o.candidate_selection_corner_radius =
                        (x * 10.0).round().clamp(0.0, 160.0) as u16;
                    selection_radius_seen = true;
                }
            }
            "candidate_row_gap" => {
                if let Some(x) = parse_f64(v) {
                    o.candidate_row_gap = (x * 10.0).round().clamp(0.0, 160.0) as u16;
                }
            }
            "candidate_separator" => {
                if let Some(b) = parse_bool(v) {
                    o.candidate_separator = b;
                }
            }
            "candidate_segment_preview" => {
                if let Some(b) = parse_bool(v) {
                    o.candidate_segment_preview = b;
                }
            }
            "candidate_number_label_style" => {
                if let Some(s) = v.as_str() {
                    o.candidate_number_label_style =
                        CandidateNumberLabelStyle::from_id(s).unwrap_or_default();
                }
            }
            "candidate_font_weight" => {
                if let Some(s) = v.as_str() {
                    o.candidate_font_weight = CandidateFontWeight::from_id(s).unwrap_or_default();
                }
            }
            "candidate_accent_bar" => {
                if let Some(b) = parse_bool(v) {
                    o.candidate_accent_bar = b;
                }
            }
            "candidate_accent_bar_width" => {
                if let Some(x) = parse_f64(v) {
                    o.candidate_accent_bar_width = (x * 10.0).round().clamp(10.0, 80.0) as u16;
                }
            }
            "candidate_reading_size" => {
                if let Some(x) = parse_f64(v) {
                    o.candidate_reading_size = (x * 100.0).round().clamp(50.0, 200.0) as u16;
                }
            }
            "candidate_reading_color" => {
                if let Some(s) = v.as_str() {
                    o.candidate_reading_color = ReadingColor::from_id(s).unwrap_or_default();
                }
            }
            "candidate_border_width" => {
                if let Some(x) = parse_f64(v) {
                    o.candidate_border_width = (x * 10.0).round().clamp(5.0, 30.0) as u16;
                }
            }
            "candidate_shadow" => {
                if let Some(x) = parse_f64(v) {
                    o.candidate_shadow = (x * 100.0).round().clamp(0.0, 200.0) as u16;
                }
            }
            "candidate_gaming_border_width" => {
                if let Some(x) = parse_f64(v) {
                    o.candidate_gaming_border_width = (x * 10.0).round().clamp(5.0, 30.0) as u16;
                }
            }
            "update_check" => {
                if let Some(b) = parse_bool(v) {
                    o.update_check = b;
                }
            }
            "dates" => {
                if let Some(b) = parse_bool(v) {
                    o.dates = b;
                }
            }
            "emoji" => {
                if let Some(b) = parse_bool(v) {
                    o.emoji = b;
                }
            }
            "calculator" => {
                if let Some(b) = parse_bool(v) {
                    o.calculator = b;
                }
            }
            "undo_commit" => {
                if let Some(b) = parse_bool(v) {
                    o.undo_commit = b;
                }
            }
            "private_fields" => {
                if let Some(b) = parse_bool(v) {
                    o.private_fields = b;
                }
            }
            "english_words" => {
                if let Some(b) = parse_bool(v) {
                    o.english_words = b;
                }
            }
            "english_katakana" => {
                if let Some(b) = parse_bool(v) {
                    o.english_katakana = b;
                }
            }
            "shift_one_word" => {
                if let Some(b) = parse_bool(v) {
                    o.shift_one_word = b;
                }
            }
            "auto_low_load" => {
                if let Some(b) = parse_bool(v) {
                    o.auto_low_load = b;
                }
            }
            "numpad_direct" => {
                if let Some(b) = parse_bool(v) {
                    o.numpad_direct = b;
                }
            }
            _ => {}
        }
    }
    if !selection_radius_seen {
        o.candidate_selection_corner_radius = (o.candidate_corner_radius as u16 * 25 / 4).min(50);
    }
    o
}

/// Serializes [`UserTheme`] into a TOML table.
pub fn user_theme_to_table(theme: &UserTheme) -> Table {
    let hex = |c: [u8; 3]| format!("#{}", fmt_hex(c));
    let mut t = Table::new();
    t.insert("bg".into(), Value::String(hex(theme.bg)));
    t.insert("text".into(), Value::String(hex(theme.text)));
    t.insert("sub".into(), Value::String(hex(theme.sub)));
    t.insert("hover".into(), Value::String(hex(theme.hover)));
    t.insert(
        "hover_alpha".into(),
        Value::Float(round2_f64(theme.hover_alpha.clamp(0.0, 1.0))),
    );
    t.insert("accent".into(), Value::String(hex(theme.accent)));
    t.insert("border".into(), Value::String(hex(theme.border)));
    t.insert(
        "bg_alpha".into(),
        Value::Float(round2_f64(theme.bg_alpha.clamp(MIN_BG_ALPHA, 1.0))),
    );
    t.insert(
        "panel_padding".into(),
        Value::Integer(i64::from(
            theme
                .panel_padding
                .clamp(MIN_PANEL_PADDING, MAX_PANEL_PADDING),
        )),
    );
    t.insert("dark".into(), Value::Boolean(theme.dark));
    t.insert("acrylic".into(), Value::Boolean(theme.acrylic));
    t.insert(
        "acrylic_blur".into(),
        Value::String(theme.acrylic_blur.id().into()),
    );
    t
}

/// Parses [`UserTheme`] from a TOML table.
pub fn user_theme_from_table(t: &Table) -> UserTheme {
    let mut out = UserTheme::default();
    for (k, v) in t {
        match k.as_str() {
            "bg" => {
                if let Some(c) = v.as_str().and_then(parse_hex) {
                    out.bg = c;
                }
            }
            "text" => {
                if let Some(c) = v.as_str().and_then(parse_hex) {
                    out.text = c;
                }
            }
            "sub" => {
                if let Some(c) = v.as_str().and_then(parse_hex) {
                    out.sub = c;
                }
            }
            "hover" => {
                if let Some(c) = v.as_str().and_then(parse_hex) {
                    out.hover = c;
                }
            }
            "accent" => {
                if let Some(c) = v.as_str().and_then(parse_hex) {
                    out.accent = c;
                }
            }
            "border" => {
                if let Some(c) = v.as_str().and_then(parse_hex) {
                    out.border = c;
                }
            }
            "bg_alpha" => {
                if let Some(a) = parse_f64(v) {
                    out.bg_alpha = (a as f32).clamp(MIN_BG_ALPHA, 1.0);
                }
            }
            "hover_alpha" => {
                if let Some(a) = parse_f64(v) {
                    out.hover_alpha = (a as f32).clamp(0.0, 1.0);
                }
            }
            "panel_padding" => {
                if let Some(p) = parse_u64(v) {
                    out.panel_padding = (p.min(u64::from(u8::MAX)) as u8)
                        .clamp(MIN_PANEL_PADDING, MAX_PANEL_PADDING);
                }
            }
            "acrylic_blur" => {
                if let Some(s) = v.as_str() {
                    out.acrylic_blur = match s.trim() {
                        "fine" => AcrylicBlur::Fine,
                        "coarse" => AcrylicBlur::Coarse,
                        _ => AcrylicBlur::Standard,
                    };
                }
            }
            "acrylic" => {
                if let Some(b) = parse_bool(v) {
                    out.acrylic = b;
                }
            }
            "dark" => {
                if let Some(b) = parse_bool(v) {
                    out.dark = b;
                }
            }
            _ => {}
        }
    }
    out
}

/// Serializes saved user-theme presets into a TOML array of tables.
pub fn saved_user_themes_to_value(themes: &[SavedUserTheme]) -> Value {
    let mut arr = Vec::new();
    for entry in themes {
        let name = sanitize_theme_name(&entry.name);
        if name.is_empty() {
            continue;
        }
        let mut t = Table::new();
        t.insert("name".into(), Value::String(name));
        for (k, v) in user_theme_to_table(&entry.theme) {
            t.insert(k, v);
        }
        arr.push(Value::Table(t));
    }
    Value::Array(arr)
}

/// Parses saved user-theme presets from a TOML array of tables.
pub fn saved_user_themes_from_value(v: &Value) -> Vec<SavedUserTheme> {
    let Some(arr) = v.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr {
        let Some(t) = item.as_table() else {
            continue;
        };
        let Some(name) = t.get("name").and_then(Value::as_str) else {
            continue;
        };
        let name = sanitize_theme_name(name);
        if name.is_empty() {
            continue;
        }
        out.push(SavedUserTheme {
            name,
            theme: user_theme_from_table(t),
        });
    }
    out
}

/// Serializes [`Keymap`] into a TOML table (`[keymap]`).
pub fn keymap_to_table(keymap: &Keymap) -> Table {
    let mut t = Table::new();
    t.insert("version".into(), Value::Integer(i64::from(KEYMAP_VERSION)));
    let mut bindings = Vec::with_capacity(keymap.bindings.len());
    for b in &keymap.bindings {
        let action = ACTIONS
            .iter()
            .find(|a| a.2 == b.action)
            .map_or("?", |a| a.0);
        let mut entry = Table::new();
        entry.insert("key".into(), Value::String(b.chord.to_text()));
        entry.insert("action".into(), Value::String(action.into()));
        if b.when != When::Always {
            let when = WHENS
                .iter()
                .find(|x| x.2 == b.when)
                .map_or("always", |x| x.0);
            entry.insert("when".into(), Value::String(when.into()));
        }
        bindings.push(Value::Table(entry));
    }
    t.insert("bindings".into(), Value::Array(bindings));
    t
}

/// Parses [`Keymap`] from a TOML table (`[keymap]`).
pub fn keymap_from_table(t: &Table) -> Keymap {
    let version = t
        .get("version")
        .and_then(parse_u64)
        .map(|n| n.min(u64::from(u32::MAX)) as u32)
        .unwrap_or(1);
    let mut bindings = Vec::new();
    if let Some(arr) = t.get("bindings").and_then(Value::as_array) {
        for item in arr {
            let Some(entry) = item.as_table() else {
                continue;
            };
            let Some(chord) = entry
                .get("key")
                .and_then(Value::as_str)
                .and_then(Chord::parse)
            else {
                continue;
            };
            let Some(action_name) = entry.get("action").and_then(Value::as_str) else {
                continue;
            };
            let Some(action) = ACTIONS.iter().find(|a| a.0 == action_name).map(|a| a.2) else {
                continue;
            };
            let when = match entry.get("when").and_then(Value::as_str) {
                None => When::Always,
                Some(w) => match WHENS.iter().find(|x| x.0 == w) {
                    Some(x) => x.2,
                    None => continue,
                },
            };
            bindings.push(Binding {
                chord,
                action,
                when,
            });
        }
    }
    let mut map = Keymap { bindings };
    map.upgrade(version);
    map
}

/// Serializes [`AppModes`] into a TOML table (`[apps]`).
pub fn app_modes_to_table(modes: &AppModes) -> Table {
    let mut t = Table::new();
    if modes.default != AppMode::Normal {
        t.insert("default".into(), Value::String(modes.default.id().into()));
    }
    let mut entries = Table::new();
    for (exe, mode) in &modes.entries {
        if !exe.is_empty() {
            entries.insert(exe.clone(), Value::String(mode.id().into()));
        }
    }
    if !entries.is_empty() {
        t.insert("entries".into(), Value::Table(entries));
    }
    t
}

/// Parses [`AppModes`] from a TOML table (`[apps]`).
pub fn app_modes_from_table(t: &Table) -> AppModes {
    let mut out = AppModes::default();
    if let Some(s) = t.get("default").and_then(Value::as_str)
        && let Some(mode) = AppMode::from_id(s)
        && mode != AppMode::Off
    {
        out.default = mode;
    }
    if let Some(entries) = t.get("entries").and_then(Value::as_table) {
        for (exe, v) in entries {
            if !exe.is_empty()
                && let Some(s) = v.as_str()
                && let Some(mode) = AppMode::from_id(s)
            {
                out.entries.push((exe.clone(), mode));
            }
        }
    }
    out
}

/// Parses `[dictionaries]` disabled list from a TOML table.
pub fn disabled_dictionaries_from_table(t: &Table) -> HashSet<String> {
    t.get("disabled")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Serializes disabled external dictionary names into `[dictionaries]`.
pub fn disabled_dictionaries_to_table(names: &HashSet<String>) -> Table {
    let mut sorted: Vec<_> = names.iter().cloned().collect();
    sorted.sort();
    let mut t = Table::new();
    t.insert(
        "disabled".into(),
        Value::Array(sorted.into_iter().map(Value::String).collect()),
    );
    t
}

/// Parses `[update]` state from a TOML table.
pub fn update_state_from_table(t: &Table) -> UpdateState {
    UpdateState {
        last_check: t.get("last_check").and_then(parse_u64).unwrap_or(0),
        skip: t
            .get("skip")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        channel: t
            .get("channel")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
    }
}

/// Serializes [`UpdateState`] into `[update]`.
pub fn update_state_to_table(state: &UpdateState) -> Table {
    let mut t = Table::new();
    t.insert("last_check".into(), Value::Integer(state.last_check as i64));
    t.insert("skip".into(), Value::String(state.skip.clone()));
    if let Some(ch) = &state.channel
        && !ch.is_empty()
    {
        t.insert("channel".into(), Value::String(ch.clone()));
    }
    t
}

/// Parses `[settings_app]` sidebar compact flag from a TOML table.
pub fn sidebar_compact_from_table(t: &Table) -> bool {
    t.get("sidebar")
        .and_then(Value::as_str)
        .is_some_and(|s| s.trim() == "compact")
}

fn parse_legacy_sidebar_compact(text: &str) -> bool {
    text.lines().any(|line| {
        let line = line.split('#').next().unwrap_or_default();
        let mut parts = line.splitn(2, '=').map(str::trim);
        parts.next() == Some("sidebar") && parts.next() == Some("compact")
    })
}

fn parse_legacy_update_state(text: &str) -> UpdateState {
    let mut r = UpdateState::default();
    for line in text.lines() {
        match line.split_once('=').map(|(k, v)| (k.trim(), v.trim())) {
            Some(("last_check", v)) => r.last_check = v.parse().unwrap_or(0),
            Some(("skip", v)) => r.skip = v.to_owned(),
            Some(("channel", v)) if !v.is_empty() => r.channel = Some(v.to_owned()),
            _ => {}
        }
    }
    r
}

fn parse_legacy_disabled_dicts(text: &str) -> HashSet<String> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned)
        .collect()
}

/// Parses a `config.toml` string into a root [`Table`].
pub fn parse_table(text: &str) -> io::Result<Table> {
    toml::from_str::<Table>(text)
        .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("invalid config.toml: {e}")))
}

/// Formats a root [`Table`] as pretty TOML with a leading comment.
pub fn format_table(table: &Table) -> io::Result<String> {
    let body = toml::to_string_pretty(table)
        .map_err(|e| io::Error::other(format!("serialize config.toml: {e}")))?;
    Ok(format!("# Sweet IME settings\n\n{body}"))
}

/// Reads `config.toml` from an explicit file path (without migrating sibling
/// legacy files). Returns `Ok(Table::new())` if the file does not exist.
pub fn read_table_file(path: &Path) -> io::Result<Table> {
    match read_limited_utf8(path, MAX_CONFIG_BYTES) {
        Ok(text) => parse_table(&text),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(Table::new()),
        Err(e) => Err(e),
    }
}

/// Reads and merges any legacy `.txt` files found in `dir` into `table`
/// (without overwriting sections already present in `table`).
/// Returns the list of legacy file names that were found and merged.
fn merge_legacy_files_into(dir: &Path, table: &mut Table) -> Vec<&'static str> {
    let mut found = Vec::new();
    for name in LEGACY_FILES {
        let path = dir.join(name);
        let limit = if name == "user_themes.txt" {
            MAX_CONFIG_BYTES
        } else {
            MAX_LEGACY_SETTING_BYTES
        };
        let Ok(text) = read_limited_utf8(&path, limit) else {
            continue;
        };
        found.push(name);
        match name {
            "config.txt" => {
                if !table.contains_key("options") {
                    let opts = Options::parse(&text);
                    table.insert("options".into(), Value::Table(options_to_table(&opts)));
                }
            }
            "keymap.txt" => {
                if !table.contains_key("keymap") {
                    let km = Keymap::parse(&text);
                    table.insert("keymap".into(), Value::Table(keymap_to_table(&km)));
                }
            }
            "apps.txt" => {
                if !table.contains_key("apps") {
                    let modes = AppModes::parse(&text);
                    table.insert("apps".into(), Value::Table(app_modes_to_table(&modes)));
                }
            }
            "candidate-font.txt" => {
                let already_set = table
                    .get("candidate")
                    .and_then(Value::as_table)
                    .is_some_and(|c| c.contains_key("font"));
                if !already_set {
                    let font = text
                        .lines()
                        .next()
                        .map(str::trim)
                        .unwrap_or_default()
                        .to_owned();
                    let cand = table
                        .entry("candidate".to_owned())
                        .or_insert_with(|| Value::Table(Table::new()));
                    if let Some(c) = cand.as_table_mut() {
                        c.insert("font".into(), Value::String(font));
                    }
                }
            }
            "user_theme.txt" => {
                if !table.contains_key("user_theme") {
                    let ut = UserTheme::parse(&text);
                    table.insert("user_theme".into(), Value::Table(user_theme_to_table(&ut)));
                }
            }
            "user_themes.txt" => {
                if !table.contains_key("user_themes") {
                    let themes = crate::theme::parse_saved_user_themes(&text);
                    if !themes.is_empty() {
                        table.insert("user_themes".into(), saved_user_themes_to_value(&themes));
                    }
                }
            }
            "dictionaries.txt" => {
                if !table.contains_key("dictionaries") {
                    let disabled = parse_legacy_disabled_dicts(&text);
                    if !disabled.is_empty() {
                        table.insert(
                            "dictionaries".into(),
                            Value::Table(disabled_dictionaries_to_table(&disabled)),
                        );
                    }
                }
            }
            "alpha-feedback-consent.txt" => {
                let already_set = table
                    .get("feedback")
                    .and_then(Value::as_table)
                    .is_some_and(|f| f.contains_key("consent"));
                if !already_set && !text.is_empty() {
                    let fb = table
                        .entry("feedback".to_owned())
                        .or_insert_with(|| Value::Table(Table::new()));
                    if let Some(f) = fb.as_table_mut() {
                        f.insert("consent".into(), Value::String(text));
                    }
                }
            }
            "settings-app.txt" => {
                if !table.contains_key("settings_app") {
                    let compact = parse_legacy_sidebar_compact(&text);
                    let mut sa = Table::new();
                    sa.insert(
                        "sidebar".into(),
                        Value::String(if compact { "compact" } else { "full" }.into()),
                    );
                    table.insert("settings_app".into(), Value::Table(sa));
                }
            }
            "update.txt" if !table.contains_key("update") => {
                let st = parse_legacy_update_state(&text);
                table.insert("update".into(), Value::Table(update_state_to_table(&st)));
            }
            _ => {}
        }
    }
    found
}

fn archive_legacy_files(dir: &Path, names: &[&str]) {
    if names.is_empty() {
        return;
    }
    let legacy_dir = dir.join(LEGACY_DIR_NAME);
    if std::fs::create_dir_all(&legacy_dir).is_err() {
        return;
    }
    for name in names {
        let src = dir.join(name);
        let dst = legacy_dir.join(name);
        if dst.exists() {
            let _ = std::fs::remove_file(&dst);
        }
        if std::fs::rename(&src, &dst).is_err() {
            // Best-effort fallback if rename fails across a mount or lock.
            if std::fs::copy(&src, &dst).is_ok() {
                let _ = std::fs::remove_file(&src);
            }
        }
    }
}

fn any_legacy_exists(dir: &Path) -> bool {
    LEGACY_FILES.iter().any(|name| dir.join(name).exists())
}

/// Loads the unified configuration table from `dir`, automatically migrating
/// any legacy `.txt` files into `dir/config.toml` and archiving them into
/// `dir/legacy/` when `dir` is writable.
///
/// Returns `(table, migrated)` where `migrated` is `true` if `config.toml` was
/// written during this call.
pub fn load_table_in(dir: &Path) -> (Table, bool) {
    let config_path = dir.join(CONFIG_FILE_NAME);
    // Fast path: config.toml exists and no legacy .txt files remain.
    if !any_legacy_exists(dir) {
        let table = read_table_file(&config_path).unwrap_or_default();
        return (table, false);
    }

    let _guard = config_lock().lock().unwrap_or_else(|e| e.into_inner());
    let (mut table, config_unreadable) = match read_table_file(&config_path) {
        Ok(t) => (t, false),
        Err(_) => (Table::new(), true),
    };
    let found = merge_legacy_files_into(dir, &mut table);
    if found.is_empty() || config_unreadable {
        return (table, false);
    }
    // Persist config.toml and archive legacy files if `dir` is writable.
    if let Ok(text) = format_table(&table)
        && std::fs::create_dir_all(dir).is_ok()
        && crate::user_file::write_bytes_synced(&config_path, text.as_bytes()).is_ok()
    {
        archive_legacy_files(dir, &found);
        return (table, true);
    }
    (table, false)
}

/// Reads the unified configuration table from `dir` without writing or
/// archiving anything (used for read-only fallbacks such as Windows
/// AppContainer shared copies).
pub fn load_table_readonly(dir: &Path) -> Table {
    let config_path = dir.join(CONFIG_FILE_NAME);
    let mut table = read_table_file(&config_path).unwrap_or_default();
    if any_legacy_exists(dir) {
        let _ = merge_legacy_files_into(dir, &mut table);
    }
    table
}

/// Atomically updates `dir/config.toml`, migrating any pending legacy `.txt`
/// files first and preserving all unrelated sections and unknown keys.
///
/// Fails if `dir/config.toml` already exists but cannot be read or parsed, so
/// a locked or temporarily unreadable file is never overwritten with defaults.
pub fn update_in(dir: &Path, f: impl FnOnce(&mut Table)) -> io::Result<()> {
    let _guard = config_lock().lock().unwrap_or_else(|e| e.into_inner());
    let config_path = dir.join(CONFIG_FILE_NAME);
    let mut table = read_table_file(&config_path)?;
    let found = merge_legacy_files_into(dir, &mut table);
    f(&mut table);
    std::fs::create_dir_all(dir)?;
    let text = format_table(&table)?;
    crate::user_file::write_bytes_synced(&config_path, text.as_bytes())?;
    archive_legacy_files(dir, &found);
    Ok(())
}

/// Atomically updates an explicit TOML file path (e.g. a test or custom
/// settings path).
pub fn update_file(path: &Path, f: impl FnOnce(&mut Table)) -> io::Result<()> {
    let _guard = config_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut table = read_table_file(path)?;
    f(&mut table);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let text = format_table(&table)?;
    crate::user_file::write_bytes_synced(path, text.as_bytes())
}

/// Updates a single `[options]` entry (`key = value`) in `path` (migrating
/// sibling legacy `.txt` files when `path` is `config.toml`).
pub fn set_option_in_file(path: &Path, key: &str, value: &str) -> io::Result<()> {
    if key.contains(['\n', '\r', '=']) || value.contains(['\n', '\r']) {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "invalid option key or value",
        ));
    }
    let update = |t: &mut Table| {
        let current = t
            .get("options")
            .and_then(Value::as_table)
            .map(options_from_table)
            .unwrap_or_default();
        let combined = format!("{}\n{key} = {value}\n", current.to_text());
        let updated = Options::parse(&combined);
        t.insert("options".into(), Value::Table(options_to_table(&updated)));
    };
    if path.file_name().is_some_and(|n| n == CONFIG_FILE_NAME)
        && let Some(dir) = path.parent()
    {
        update_in(dir, update)
    } else {
        update_file(path, update)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sweet-ime-toml-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn options_toml_round_trip() {
        let o = Options {
            live_conversion: false,
            live_debounce_ms: 140,
            auto_commit_punctuation: true,
            auto_commit_symbols: AutoCommitSymbols::NONE
                .with(AutoCommitSymbol::Period)
                .with(AutoCommitSymbol::OpenCorner)
                .with(AutoCommitSymbol::CloseCorner)
                .with(AutoCommitSymbol::Exclamation),
            suggestions: true,
            always_show_suggestions: true,
            halfwidth_space: true,
            halfwidth_symbols: true,
            stepwise_transliteration: true,
            punctuation_style: PunctuationStyle::JapanesePeriod,
            simeji_cloud: true,
            google_cloud: true,
            show_typed_input: true,
            typed_input_style: TypedInputStyle::Reading,
            neural: false,
            learning: true,
            private_mode: true,
            mode_indicator: false,
            mode_icon_style: crate::ModeIconStyle::Circle,
            app_icon_style: crate::AppIconStyle::Lavender,
            theme: Theme::Sakura,
            window_fade: false,
            animation_speed: AnimationSpeed::Slow,
            gaming_mode: true,
            candidate_corner_radius: 12,
            candidate_selection_corner_radius: 123,
            candidate_row_gap: 145,
            candidate_separator: true,
            candidate_segment_preview: true,
            candidate_number_label_style: CandidateNumberLabelStyle::Bracket,
            candidate_font_weight: CandidateFontWeight::Bold,
            candidate_accent_bar: false,
            candidate_accent_bar_width: 45,
            candidate_reading_size: 150,
            candidate_reading_color: ReadingColor::Accent,
            candidate_border_width: 20,
            candidate_shadow: 50,
            candidate_gaming_border_width: 25,
            update_check: false,
            dates: false,
            emoji: true,
            calculator: false,
            undo_commit: false,
            private_fields: false,
            english_words: true,
            english_katakana: false,
            shift_one_word: false,
            auto_low_load: false,
            numpad_direct: true,
        };
        let table = options_to_table(&o);
        let serialized = toml::to_string_pretty(&table).unwrap();
        let parsed: Table = toml::from_str(&serialized).unwrap();
        assert_eq!(options_from_table(&parsed), o);
    }

    #[test]
    fn migrates_all_ten_legacy_files_and_archives_them() {
        let dir = temp_dir("migrate-all");
        std::fs::write(
            dir.join("config.txt"),
            "live_conversion = off\ntheme = dracula\n",
        )
        .unwrap();
        std::fs::write(dir.join("candidate-font.txt"), "Yu Gothic UI\n").unwrap();
        std::fs::write(dir.join("apps.txt"), "* = english\ncode.exe = off\n").unwrap();
        let mut km = Keymap::default();
        km.bindings.push(Binding {
            chord: Chord {
                vk: 0x20,
                ctrl: true,
                shift: false,
                alt: false,
            },
            action: crate::keymap::Action::ImeToggle,
            when: When::Always,
        });
        std::fs::write(dir.join("keymap.txt"), km.to_text()).unwrap();
        let ut = UserTheme::from_colors(Theme::Sakura.colors(true));
        std::fs::write(dir.join("user_theme.txt"), ut.to_text()).unwrap();
        let presets = vec![SavedUserTheme {
            name: "My Preset".into(),
            theme: ut,
        }];
        std::fs::write(
            dir.join("user_themes.txt"),
            crate::theme::format_saved_user_themes(&presets),
        )
        .unwrap();
        std::fs::write(dir.join("dictionaries.txt"), "extra.dict\n").unwrap();
        std::fs::write(
            dir.join("alpha-feedback-consent.txt"),
            "policy 2\nhttps://example.com/v1/batches\n12345",
        )
        .unwrap();
        std::fs::write(dir.join("settings-app.txt"), "sidebar = compact\n").unwrap();
        std::fs::write(
            dir.join("update.txt"),
            "last_check = 42\nskip = 1.9.0\nchannel = beta\n",
        )
        .unwrap();

        let (table, migrated) = load_table_in(&dir);
        assert!(migrated);
        assert!(dir.join(CONFIG_FILE_NAME).is_file());
        for name in LEGACY_FILES {
            assert!(
                !dir.join(name).exists(),
                "{name} should be moved to legacy/"
            );
            assert!(
                dir.join(LEGACY_DIR_NAME).join(name).is_file(),
                "{name} should exist in legacy/"
            );
        }

        let opts = options_from_table(table.get("options").unwrap().as_table().unwrap());
        assert!(!opts.live_conversion);
        assert_eq!(opts.theme, Theme::Dracula);
        assert_eq!(table["candidate"]["font"].as_str(), Some("Yu Gothic UI"));
        assert_eq!(
            app_modes_from_table(table["apps"].as_table().unwrap()).mode_for("code.exe"),
            AppMode::Off
        );
        assert_eq!(keymap_from_table(table["keymap"].as_table().unwrap()), km);
        assert_eq!(
            user_theme_from_table(table["user_theme"].as_table().unwrap()),
            ut
        );
        assert_eq!(saved_user_themes_from_value(&table["user_themes"]), presets);
        assert!(
            disabled_dictionaries_from_table(table["dictionaries"].as_table().unwrap())
                .contains("extra.dict")
        );
        assert_eq!(
            table["feedback"]["consent"].as_str(),
            Some("policy 2\nhttps://example.com/v1/batches\n12345")
        );
        assert!(sidebar_compact_from_table(
            table["settings_app"].as_table().unwrap()
        ));
        assert_eq!(
            update_state_from_table(table["update"].as_table().unwrap()),
            UpdateState {
                last_check: 42,
                skip: "1.9.0".into(),
                channel: Some("beta".into()),
            }
        );

        // Second load takes the fast path without re-writing.
        let (_, migrated_again) = load_table_in(&dir);
        assert!(!migrated_again);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn partial_update_preserves_other_sections_and_unknown_keys() {
        let dir = temp_dir("preserve-unknown");
        std::fs::write(
            dir.join(CONFIG_FILE_NAME),
            "[custom]\nfuture_key = \"keep\"\n\n[options]\nlive_conversion = false\n",
        )
        .unwrap();

        update_in(&dir, |t| {
            t.insert(
                "update".into(),
                Value::Table(update_state_to_table(&UpdateState {
                    last_check: 99,
                    skip: String::new(),
                    channel: Some("stable".into()),
                })),
            );
        })
        .unwrap();

        let (table, _) = load_table_in(&dir);
        assert_eq!(table["custom"]["future_key"].as_str(), Some("keep"));
        assert!(!options_from_table(table["options"].as_table().unwrap()).live_conversion);
        assert_eq!(
            update_state_from_table(table["update"].as_table().unwrap()).last_check,
            99
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_toml_section_takes_precedence_over_legacy_txt() {
        let dir = temp_dir("precedence");
        std::fs::write(
            dir.join(CONFIG_FILE_NAME),
            "[options]\nlive_conversion = false\ntheme = \"sakura\"\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("config.txt"),
            "live_conversion = on\ntheme = dracula\n",
        )
        .unwrap();
        std::fs::write(dir.join("settings-app.txt"), "sidebar = compact\n").unwrap();

        let (table, migrated) = load_table_in(&dir);
        assert!(migrated);
        let opts = options_from_table(table["options"].as_table().unwrap());
        assert!(!opts.live_conversion);
        assert_eq!(opts.theme, Theme::Sakura);
        // Unmigrated section from settings-app.txt is merged in.
        assert!(sidebar_compact_from_table(
            table["settings_app"].as_table().unwrap()
        ));
        assert!(dir.join(LEGACY_DIR_NAME).join("config.txt").is_file());
        assert!(dir.join(LEGACY_DIR_NAME).join("settings-app.txt").is_file());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn set_option_in_file_migrates_and_updates_single_key() {
        let dir = temp_dir("set-opt");
        std::fs::write(dir.join("config.txt"), "theme = midnight\n").unwrap();
        let cfg = dir.join(CONFIG_FILE_NAME);

        set_option_in_file(&cfg, "live_conversion", "off").unwrap();
        assert!(cfg.is_file());
        assert!(dir.join(LEGACY_DIR_NAME).join("config.txt").is_file());
        let (table, _) = load_table_in(&dir);
        let opts = options_from_table(table["options"].as_table().unwrap());
        assert_eq!(opts.theme, Theme::Midnight);
        assert!(!opts.live_conversion);

        // Readonly loader reads without creating files.
        let ro_dir = temp_dir("readonly");
        std::fs::write(ro_dir.join("config.txt"), "private_mode = on\n").unwrap();
        let ro_table = load_table_readonly(&ro_dir);
        assert!(options_from_table(ro_table["options"].as_table().unwrap()).private_mode);
        assert!(!ro_dir.join(CONFIG_FILE_NAME).exists());

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&ro_dir);
    }
}
