fn main() {
    check_release_keys();
    embed_icon("sweet-ime.ico");
}

/// A release build must embed all manifest public keys. Otherwise the updater
/// would silently fall back to the GitHub API digest. The release workflow
/// sets `SWEET_IME_RELEASE=1` for tag builds.
fn check_release_keys() {
    for key in [
        "SWEET_IME_RELEASE",
        "SWEET_IME_MANIFEST_PUBKEY",
        "SWEET_IME_P384_PUBKEY",
        "SWEET_IME_MLDSA_PUBKEY",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    if std::env::var("SWEET_IME_RELEASE").as_deref() != Ok("1") {
        return;
    }
    for key in [
        "SWEET_IME_MANIFEST_PUBKEY",
        "SWEET_IME_P384_PUBKEY",
        "SWEET_IME_MLDSA_PUBKEY",
    ] {
        if std::env::var(key).map_or(true, |value| value.is_empty()) {
            panic!("{key} must be set for a release build");
        }
    }
}

/// Embeds `assets/icon/<name>` as icon resource 1 in Windows builds.
fn embed_icon(name: &str) {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/icon");
    let ico = dir.join(name).canonicalize().expect("icon file");
    let path = ico
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .replace('\\', "/");
    let rc = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("icon.rc");
    std::fs::write(&rc, format!("1 ICON \"{path}\"\n")).unwrap();
    println!("cargo:rerun-if-changed={}", ico.display());
    embed_resource::compile(&rc, embed_resource::NONE)
        .manifest_optional()
        .unwrap();
}
