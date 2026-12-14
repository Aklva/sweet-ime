//! `SettingsWatch` against real files (its own process, since the settings
//! directory override applies to the whole process).

use sweet_engine::paths::{self, SettingsWatch};

#[test]
fn settings_watch_notices_a_saved_file_once() {
    let dir = std::env::temp_dir().join(format!("sweet-settings-watch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    paths::set_config_dir_override(dir.clone());

    let mut watch = SettingsWatch::default();
    watch.loaded();
    assert!(!watch.changed(true), "nothing was saved");
    std::fs::write(dir.join("config.toml"), "[options]\nprivate_mode = true\n").unwrap();
    assert!(!watch.changed(false), "checked within the interval");
    assert!(watch.changed(true), "the new file is noticed");
    assert!(
        !watch.changed(true),
        "the reload it asked for counts as loading"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
