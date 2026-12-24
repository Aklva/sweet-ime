//! sweet-ime conversion engine.

#[cfg(any(windows, target_os = "android", target_os = "linux"))]
pub mod alpha_feedback;
pub mod app_modes;
pub mod cancel;
pub mod config_toml;
pub mod converter;
pub mod dict;
mod engine_v2;
pub mod english;
pub mod external_dict;
pub mod keymap;
pub mod learning;
pub mod live;
pub mod net;
pub mod number;
pub mod paths;
pub mod reports;
pub mod rerank_scores;
pub mod romaji;
pub mod session;
pub mod simeji;
pub mod special;
pub mod system_load;
pub mod text_file;
pub mod theme;
pub mod theme_bundle;
pub mod trust;
pub mod typo;
pub mod user_dict;
pub mod user_file;
pub mod width;
mod word_keys;

pub use converter::{
    Conversion, Converter, ConverterApi, FastDecision, LiveStepResult, Reranker, Segment, Word,
};
pub use dict::Dictionary;
pub use keymap::{Keymap, KeymapPreset};
pub use learning::UserHistory;
pub use session::{
    AnimationSpeed, AppIconStyle, AutoCommitSymbol, AutoCommitSymbols, CandidateFontWeight,
    CandidateList, CandidateListRef, CandidateNumberLabelStyle, KanaForm, Key, ListKind,
    ModeIconStyle, Options, Preedit, PunctuationStyle, ReadingColor, Session, SpanAttr,
    TypedInputStyle,
};
pub use theme::{Theme, UserTheme};
pub use user_dict::UserDictionary;
