#[cfg(windows)]
use std::collections::HashMap;

#[cfg(not(any(windows, target_os = "macos")))]
use super::linux::{LinuxInstall, linux_install_from};
#[cfg(windows)]
use super::verify::sha256_file;
use super::verify::{
    manifest_keys_configured, parse_manifest, verify_manifest, verify_manifest_signatures,
};
use super::*;

#[test]
fn disconnected_update_worker_leaves_the_busy_state() {
    let (tx, rx) = channel();
    let mut updater = Updater {
        state: State::Checking,
        channel: Channel::Stable,
        rx: Some(rx),
        download_path: None,
        manifest_ready: Arc::default(),
    };
    let ctx = egui::Context::default();
    updater.poll(&ctx);
    assert!(updater.busy());
    drop(tx);
    updater.poll(&ctx);
    assert!(matches!(updater.state, State::Failed(_)));
    assert!(!updater.busy());
}

#[test]
fn manifest_is_not_fetched_without_a_key() {
    if manifest_keys_configured() {
        return;
    }
    assert!(matches!(fetch_manifest("v0.0.0"), Ok(None)));
}

#[test]
fn release_files_get_more_time_and_retries() {
    // A slow release host (#342) took 30 seconds for a 4 KB signature,
    // past the 20 seconds API calls get.
    let args = release_file_args("https://example.invalid/SHA256SUMS");
    let value = |flag: &str| {
        let at = args.iter().position(|a| *a == flag).unwrap();
        args[at + 1]
    };
    assert_eq!(value("--max-time"), "120");
    assert_eq!(value("--proto"), "=https");
    // A retry inside curl would append to the partial body on stdout.
    assert!(!args.contains(&"--retry"));
    assert_eq!(args.last(), Some(&"https://example.invalid/SHA256SUMS"));
}

#[test]
fn retry_returns_only_the_successful_attempt() {
    let mut calls = 0;
    let result = retry(3, Duration::ZERO, || {
        calls += 1;
        if calls == 1 {
            Err("curl: (28) timed out".to_string())
        } else {
            Ok(vec![calls])
        }
    });
    assert_eq!(result, Ok(vec![2]));
    assert_eq!(calls, 2);
}

#[test]
fn retry_gives_up_with_the_last_error() {
    let mut calls = 0;
    let result: Result<(), String> = retry(3, Duration::ZERO, || {
        calls += 1;
        Err(format!("attempt {calls}"))
    });
    assert_eq!(result, Err("attempt 3".to_string()));
    assert_eq!(calls, 3);
}

#[test]
fn staging_directory_names_are_unpredictable_and_fresh() {
    let a = staging_dir();
    let b = staging_dir();
    assert_ne!(a, b);
    assert_eq!(a.parent(), Some(std::env::temp_dir().as_path()));
    // Creating it twice must not reuse an existing directory.
    let _ = std::fs::remove_dir(&a);
    create_staging_dir(&a).unwrap();
    assert!(create_staging_dir(&a).is_err());
    let _ = std::fs::remove_dir(&a);
}

#[test]
fn rejects_unsafe_release_tags() {
    assert!(valid_tag("v1.2.3"));
    assert!(valid_tag("1.2.3-beta.1"));
    assert!(!valid_tag("v1.2"));
    assert!(!valid_tag("v1.2.3/../../x"));
    assert!(!valid_tag("v1.2.3\\x"));
    assert!(!valid_tag("v1.2.3:stream"));
    assert!(!valid_tag("v1.2.3-alpha/../../x"));
}

#[test]
fn compares_versions() {
    assert!(is_newer("v0.1.3", "0.1.2"));
    assert!(is_newer("0.2.0", "0.1.9"));
    assert!(is_newer("1.0", "0.9.9"));
    assert!(is_newer("0.1.10", "0.1.9"));
    assert!(!is_newer("v0.1.2", "0.1.2"));
    assert!(!is_newer("0.1.1", "0.1.2"));
    assert!(!is_newer("0.1.2-rc1", "0.1.2"));
    assert!(is_newer("0.5.0", "0.5.0-alpha.1"));
    assert!(!is_newer("0.5.0+build-info", "0.5.0"));
    assert!(is_newer("1.0.0-beta.5", "1.0.0-beta.4"));
    assert!(is_newer("1.0.0-beta.10", "1.0.0-beta.9"));
    assert!(!is_newer("1.0.0-beta.4", "1.0.0-beta.5"));
    assert!(is_newer("1.0.0-beta.1", "1.0.0-alpha.3"));
    assert!(is_newer("1.0.0-beta.1", "1.0.0-beta"));
    assert!(is_newer("1.0.0-rc.1", "1.0.0-beta.11"));
    assert!(is_newer("1.0.1-beta.1", "1.0.0"));
    assert!(!is_newer("1.0.0-beta.6", "1.0.0"));
}

#[test]
fn picks_the_newest_release_with_an_installer() {
    let release = |tag: &str, draft: bool, with_installer: bool| {
        let assets = if with_installer {
            let name = installer();
            format!(
                r#"[{{"name": "{name}", "size": 1, "browser_download_url": "https://github.com/{REPO}/releases/download/{tag}/{name}"}}]"#
            )
        } else {
            "[]".to_string()
        };
        format!(r#"{{"tag_name": "{tag}", "draft": {draft}, "assets": {assets}}}"#)
    };
    let json = format!(
        "[{}, {}, {}, {}, {}]",
        release("v1.1.0-alpha.1", false, true),
        release("v1.0.0-beta.10", true, true),
        release("v1.0.0-beta.9", false, false),
        release("v1.0.0-beta.8", false, true),
        release("v0.9.0", false, true),
    );
    let newest = |channel| newest_release(json.as_bytes(), channel).unwrap().version;
    assert_eq!(newest(Channel::Alpha), "1.1.0-alpha.1");
    assert_eq!(newest(Channel::Beta), "1.0.0-beta.8");
    assert_eq!(newest(Channel::Stable), "0.9.0");
    let json = format!("[{}]", release("v1.0.0-beta.9", false, false));
    assert_eq!(
        newest_release(json.as_bytes(), Channel::Beta)
            .unwrap()
            .version,
        "1.0.0-beta.9"
    );
    assert!(newest_release(json.as_bytes(), Channel::Stable).is_err());
}

#[test]
fn sorts_versions_into_channels() {
    assert_eq!(Channel::of("v1.0.0"), Channel::Stable);
    assert_eq!(Channel::of("1.0.0+build"), Channel::Stable);
    assert_eq!(Channel::of("1.0.0-beta.5"), Channel::Beta);
    assert_eq!(Channel::of("1.0.0-rc.1"), Channel::Beta);
    assert_eq!(Channel::of("1.0.0-alpha.9"), Channel::Alpha);
    assert!(Channel::Beta.offers("1.0.0"));
    assert!(!Channel::Beta.offers("1.1.0-alpha.1"));
    assert!(!Channel::Stable.offers("1.0.0-beta.5"));
    assert!(Channel::Alpha.offers("1.0.0-beta.5"));
}

#[test]
fn parses_release_json() {
    let json = r###"{
            "tag_name": "v0.2.0",
            "html_url": "https://github.com/frost-1256/sweet-ime/releases/tag/v0.2.0",
            "body": "## What's Changed\n* Things\n",
            "assets": [
                {"name": "other.zip", "size": 1, "browser_download_url": "https://github.com/frost-1256/sweet-ime/releases/download/v0.2.0/other.zip"},
                {"name": "@installer@", "size": 123, "digest": "sha256:ABCDEF",
                 "browser_download_url": "https://github.com/frost-1256/sweet-ime/releases/download/v0.2.0/@installer@"}
            ]
        }"###.replace("@installer@", &installer());
    let r = parse_release(json.as_bytes()).unwrap();
    assert_eq!(r.version, "0.2.0");
    assert_eq!(r.notes, "## What's Changed\n* Things");
    let a = r.installer.unwrap();
    assert_eq!(a.size, 123);
    assert_eq!(a.sha256.as_deref(), Some("abcdef"));
}

/// Talks to GitHub: `cargo test -p sweet-settings -- --ignored`.
#[test]
#[ignore]
fn fetches_latest_release() {
    let r = fetch_latest(Channel::Stable).unwrap();
    assert!(!parse_version(&r.version).is_empty());
    let a = r.installer.expect("installer asset");
    assert!(a.size > 1_000_000);
    assert_eq!(a.sha256.as_ref().map(String::len), Some(64));
}

/// Talks to GitHub: `cargo test -p sweet-settings -- --ignored`.
#[test]
#[ignore]
fn fetches_newest_release_with_betas() {
    let newest = fetch_latest(Channel::Beta).unwrap();
    let latest = fetch_latest(Channel::Stable).unwrap();
    assert!(!is_newer(&latest.version, &newest.version));
    assert!(newest.installer.is_some());
}

/// Downloads the current installer (about 30 MB) and checks its hash.
#[test]
#[ignore]
fn downloads_and_verifies_installer() {
    let a = fetch_latest(Channel::Stable).unwrap().installer.unwrap();
    let dest = std::env::temp_dir().join(format!("sweet-update-test-{}", installer()));
    download(&a, &dest, None).unwrap();
    let _ = std::fs::remove_file(&dest);
    let bad = Asset {
        sha256: Some("0".repeat(64)),
        ..a
    };
    assert!(download(&bad, &dest, None).is_err());
    assert!(!dest.exists());
}

#[test]
fn refuses_installs_without_a_published_hash() {
    let path = std::env::temp_dir().join(format!("sweet-verify-{}", std::process::id()));
    std::fs::write(&path, b"installer").unwrap();
    let asset = Asset {
        url: "https://example.com/installer".into(),
        name: "installer".into(),
        size: 9,
        sha256: None,
    };
    assert!(verify_asset(&asset, &path, None).is_err());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn verifies_an_ed25519_manifest_signature() {
    use base64::Engine as _;
    // RFC 8032 test vector for an empty message.
    let public_key: [u8; 32] = [
        0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b, 0xfe, 0xd3, 0xc9, 0x64, 0x07,
        0x3a, 0x0e, 0xe1, 0x72, 0xf3, 0xda, 0xa6, 0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68, 0xf7, 0x07,
        0x51, 0x1a,
    ];
    let signature: [u8; 64] = [
        0xe5, 0x56, 0x43, 0x00, 0xc3, 0x60, 0xac, 0x72, 0x90, 0x86, 0xe2, 0xcc, 0x80, 0x6e, 0x82,
        0x8a, 0x84, 0x87, 0x7f, 0x1e, 0xb8, 0xe5, 0xd9, 0x74, 0xd8, 0x73, 0xe0, 0x65, 0x22, 0x49,
        0x01, 0x55, 0x5f, 0xb8, 0x82, 0x15, 0x90, 0xa3, 0x3b, 0xac, 0xc6, 0x1e, 0x39, 0x70, 0x1c,
        0xf9, 0xb4, 0x6b, 0xd2, 0x5b, 0xf5, 0xf0, 0x59, 0x5b, 0xbe, 0x24, 0x65, 0x51, 0x41, 0x43,
        0x8e, 0x7a, 0x10, 0x0b,
    ];
    let engine = base64::engine::general_purpose::STANDARD;
    let public_key = engine.encode(public_key);
    let signature = engine.encode(signature);
    assert!(verify_manifest(&public_key, b"", &signature).is_ok());
    assert!(verify_manifest(&public_key, b"x", &signature).is_err());
}

#[test]
fn verifies_an_mldsa_manifest_signature() {
    let seed = sweet_sign::generate_seed();
    let public_key = sweet_sign::public_key_for_seed(&seed);
    let data = b"# sweet-ime-release v1.2.3\n";
    let signature = sweet_sign::sign(&seed, data);
    let key = sweet_sign::decode_public_key(&public_key).unwrap();
    assert!(sweet_sign::verify(&key, data, &signature).is_ok());
    assert!(sweet_sign::verify(&key, b"# sweet-ime-release v1.2.4\n", &signature).is_err());
}

#[test]
fn requires_all_configured_manifest_signatures() {
    use base64::Engine as _;
    use ed25519_dalek::Signer as _;
    let engine = base64::engine::general_purpose::STANDARD;
    let ed = ed25519_dalek::SigningKey::from_bytes(&[7u8; 32]);
    let ed_pub = engine.encode(ed.verifying_key().to_bytes());
    let ed_sig = engine.encode(ed.sign(b"manifest").to_bytes());
    let (p384_secret, p384_pub) = sweet_sign::p384_generate();
    let p384_sig = sweet_sign::p384_sign(&p384_secret, b"manifest").unwrap();
    let seed = sweet_sign::generate_seed();
    let ml_pub = sweet_sign::public_key_for_seed(&seed);
    let ml_sig = sweet_sign::sign(&seed, b"manifest");
    assert!(
        verify_manifest_signatures(
            Some(&ed_pub),
            Some(&p384_pub),
            Some(&ml_pub),
            b"manifest",
            Some(&ed_sig),
            Some(&p384_sig),
            Some(&ml_sig)
        )
        .is_ok()
    );
    assert!(
        verify_manifest_signatures(
            Some(&ed_pub),
            Some(&p384_pub),
            Some(&ml_pub),
            b"manifest",
            Some(&ed_sig),
            None,
            Some(&ml_sig)
        )
        .is_err()
    );
    assert!(
        verify_manifest_signatures(
            Some(&ed_pub),
            Some(&p384_pub),
            Some(&ml_pub),
            b"manifest",
            Some(&ed_sig),
            Some(&p384_sig),
            None
        )
        .is_err()
    );
    assert!(
        verify_manifest_signatures(
            Some(&ed_pub),
            Some(&p384_pub),
            Some(&ml_pub),
            b"manifest",
            None,
            Some(&p384_sig),
            Some(&ml_sig)
        )
        .is_err()
    );
    assert!(
        verify_manifest_signatures(
            Some(&ed_pub),
            Some(&p384_pub),
            Some(&ml_pub),
            b"other",
            Some(&ed_sig),
            Some(&p384_sig),
            Some(&ml_sig)
        )
        .is_err()
    );
}

#[test]
fn manifest_is_bound_to_its_release_tag() {
    let hash = "a".repeat(64);
    let sums = format!("# sweet-ime-release v1.2.3\n{hash}  SweetIME-Setup.exe\n");
    let manifest = parse_manifest("v1.2.3", &sums).unwrap();
    assert_eq!(manifest.hashes.get("SweetIME-Setup.exe"), Some(&hash));
    assert!(parse_manifest("v1.2.4", &sums).is_none());
    assert!(parse_manifest("v1.2.3", "no header\n").is_none());
}

#[cfg(not(any(windows, target_os = "macos")))]
#[test]
fn finds_how_the_linux_archive_was_installed() {
    let exe = Path::new("/usr/local/bin/sweet-settings");
    assert_eq!(
        linux_install_from(exe, None, false),
        Ok(LinuxInstall { args: vec![] })
    );
    let record = "PREFIX=/usr/local\nADDON_DIR=/usr/lib/x86_64-linux-gnu/fcitx5\n";
    assert_eq!(
        linux_install_from(exe, Some(record), false).unwrap().args,
        [
            "--prefix",
            "/usr/local",
            "--addon-dir",
            "/usr/lib/x86_64-linux-gnu/fcitx5"
        ]
    );
    let opt = Path::new("/opt/sweet/bin/sweet-settings");
    assert!(linux_install_from(opt, None, false).is_err());
    assert!(linux_install_from(opt, Some("PREFIX=/opt/sweet\n"), false).is_ok());
    // The record must describe this copy.
    assert!(linux_install_from(opt, Some(record), false).is_err());
    assert!(linux_install_from(exe, Some("PREFIX=relative\n"), false).is_err());
    // A duplicate would let install.sh use a different prefix.
    assert!(linux_install_from(exe, Some("PREFIX=/usr/local\nPREFIX=/etc\n"), false).is_err());
    assert!(
        linux_install_from(
            exe,
            Some("PREFIX=/usr/local\nADDON_DIR=/usr/lib/fcitx5\nADDON_DIR=/etc\n"),
            false
        )
        .is_err()
    );
    let record = "PREFIX=/usr/local\nIBUS_COMPONENT_DIR=/usr/share/ibus/component\n";
    assert_eq!(
        linux_install_from(exe, Some(record), false).unwrap().args,
        [
            "--prefix",
            "/usr/local",
            "--ibus-component-dir",
            "/usr/share/ibus/component"
        ]
    );
    let duplicate = format!("{record}IBUS_COMPONENT_DIR=/etc\n");
    assert!(linux_install_from(exe, Some(&duplicate), false).is_err());
    let nix = Path::new("/nix/store/abc-sweet-ime/bin/.sweet-settings-wrapped");
    assert!(
        linux_install_from(nix, None, false)
            .unwrap_err()
            .contains("NixOS")
    );
    // Nix builds say so even outside /nix/store.
    assert!(
        linux_install_from(exe, None, true)
            .unwrap_err()
            .contains("NixOS")
    );
    let package = Path::new("/usr/bin/sweet-settings");
    assert!(linux_install_from(package, None, false).is_err());
}

#[test]
fn ignores_installers_hosted_elsewhere() {
    let json = r#"{"tag_name": "v9.0.0", "assets": [
            {"name": "@installer@", "size": 1, "browser_download_url": "https://example.com/@installer@"}]}"#
        .replace("@installer@", &installer());
    assert!(parse_release(json.as_bytes()).unwrap().installer.is_none());
}

#[cfg(windows)]
#[test]
fn verify_and_lock_windows_asset_blocks_modification_and_deletion() {
    let dir = std::env::temp_dir().join(format!(
        "sweet-ime-lock-test-{}-{}",
        std::process::id(),
        now()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("SweetIME-Setup-test.exe");
    let payload = b"sweet-ime-installer-payload";
    std::fs::write(&path, payload).unwrap();
    let hash = sha256_file(&path).unwrap();
    let asset = Asset {
        name: "SweetIME-Setup.exe".into(),
        url: "https://github.com/frost-1256/sweet-ime/releases/download/v1.0.0/SweetIME-Setup.exe"
            .into(),
        size: payload.len() as u64,
        sha256: Some(hash.clone()),
    };
    let manifest = Manifest {
        hashes: HashMap::from([(asset.name.clone(), hash)]),
    };

    let lock = verify_and_lock_windows_asset(&asset, &path, Some(&manifest)).unwrap();
    // While locked with FILE_SHARE_READ only, writing and deleting must fail,
    // while read-only opening (as CreateProcess needs) still succeeds.
    assert!(std::fs::OpenOptions::new().write(true).open(&path).is_err());
    assert!(std::fs::remove_file(&path).is_err());
    assert!(std::fs::File::open(&path).is_ok());

    drop(lock);
    std::fs::remove_file(&path).unwrap();
    let _ = std::fs::remove_dir(&dir);
}

#[test]
fn pins_release_page_url_and_rejects_stable_prereleases() {
    let json = r#"{
            "tag_name": "v1.2.3",
            "html_url": "file:///C:/Windows/System32/calc.exe",
            "body": "notes",
            "assets": []
        }"#;
    let release = parse_release(json.as_bytes()).unwrap();
    assert_eq!(
        release.page,
        format!("https://github.com/{REPO}/releases/tag/v1.2.3")
    );

    let pre_tag = r#"{"tag_name": "v1.2.3-rc.1", "assets": []}"#;
    assert!(parse_release(pre_tag.as_bytes()).is_err());

    let pre_flag = r#"{"tag_name": "v1.2.3", "prerelease": true, "assets": []}"#;
    assert!(parse_release(pre_flag.as_bytes()).is_err());

    let draft_flag = r#"{"tag_name": "v1.2.3", "draft": true, "assets": []}"#;
    assert!(parse_release(draft_flag.as_bytes()).is_err());
}

#[test]
fn current_from_scopes_and_validates_override() {
    assert_eq!(current_from("1.6.1", false, true, Some("0.0.0")), "1.6.1");
    assert_eq!(
        current_from("2.0.0-alpha.1", false, false, Some("0.0.0")),
        "2.0.0-alpha.1"
    );
    assert_eq!(
        current_from("2.0.0-alpha.1", false, true, Some("0.0.0")),
        "0.0.0"
    );
    assert_eq!(current_from("1.6.1", true, false, Some("foo")), "1.6.1");
    assert_eq!(current_from("1.6.1", true, false, Some("v0.1.0")), "0.1.0");
}

#[test]
fn select_channel_ignored_while_downloading() {
    let release = Release {
        tag: "v9.9.9".into(),
        version: "9.9.9".into(),
        notes: String::new(),
        page: String::new(),
        installer: None,
    };
    let mut updater = Updater {
        state: State::Downloading(release),
        channel: Channel::Stable,
        rx: None,
        download_path: None,
        manifest_ready: Arc::default(),
    };
    let ctx = egui::Context::default();
    updater.select_channel(Channel::Alpha, &ctx);
    assert_eq!(updater.channel, Channel::Stable);
    assert!(matches!(updater.state, State::Downloading(_)));
}
