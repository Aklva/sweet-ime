//! The signed checksum manifest of a release and the hashes of its assets.

use std::collections::HashMap;
use std::path::Path;

use super::{Asset, REPO, get_release_file};

/// The signed checksum list, its Ed25519 signature and its ML-DSA-65
/// signature in each release.
const MANIFEST: &str = "SHA256SUMS";
const MANIFEST_SIG: &str = "SHA256SUMS.sig";
const MANIFEST_P384: &str = "SHA256SUMS.p384";
const MANIFEST_MLDSA: &str = "SHA256SUMS.mldsa";

#[cfg(windows)]
pub(super) fn sha256_reader(mut r: impl std::io::Read) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    let mut buf = vec![0; 1 << 16];
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

pub(super) fn sha256_file(path: &Path) -> std::io::Result<String> {
    sweet_engine::trust::sha256_file(path)
}

/// The signed list of release asset hashes (`sha256sum` format).
#[derive(Clone, Debug)]
pub(super) struct Manifest {
    pub(super) hashes: HashMap<String, String>,
}

/// The first line of a manifest, which binds it to one release tag.
const MANIFEST_HEADER: &str = "# sweet-ime-release ";

/// Parses a manifest only when its signed header names `tag`, so an older
/// signed checksum list cannot authorize a downgrade under a newer tag.
pub(super) fn parse_manifest(tag: &str, text: &str) -> Option<Manifest> {
    let mut lines = text.lines();
    let signed_tag = lines.next()?.strip_prefix(MANIFEST_HEADER)?.trim();
    if signed_tag != tag {
        return None;
    }
    Some(Manifest {
        hashes: lines
            .filter_map(|line| {
                let mut fields = line.split_whitespace();
                let hash = fields.next()?;
                let name = fields.next()?;
                (hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
                    .then(|| (name.to_string(), hash.to_ascii_lowercase()))
            })
            .collect(),
    })
}

/// The Ed25519 public key (base64) compiled into the updater, if any.
fn manifest_key() -> Option<&'static str> {
    option_env!("SWEET_IME_MANIFEST_PUBKEY").filter(|key| !key.is_empty())
}

/// The ML-DSA-65 public key (base64) compiled into the updater, if any.
fn mldsa_key() -> Option<&'static str> {
    option_env!("SWEET_IME_MLDSA_PUBKEY").filter(|key| !key.is_empty())
}

/// The P-384 public key (base64, uncompressed SEC1 point) compiled into the
/// updater, if any.
fn p384_key() -> Option<&'static str> {
    option_env!("SWEET_IME_P384_PUBKEY").filter(|key| !key.is_empty())
}

/// Whether this build expects a signed manifest. With any key configured a
/// release without the matching signatures is refused, never silently checked
/// against the GitHub API digest alone.
pub(super) fn manifest_keys_configured() -> bool {
    manifest_key().is_some() || p384_key().is_some() || mldsa_key().is_some()
}

/// Downloads and verifies `SHA256SUMS` and its signatures for `tag`.
///
/// Every configured signature must verify: Ed25519, P-384 and ML-DSA-65.
/// `Ok(None)` means this build has no key. With a key, a manifest that cannot
/// be downloaded or verified is an error that says why, and nothing is
/// installed, so a missing or invalid signature cannot silently fall back to
/// an API digest.
pub(super) fn fetch_manifest(tag: &str) -> Result<Option<Manifest>, String> {
    let ed25519 = manifest_key();
    let p384 = p384_key();
    let mldsa = mldsa_key();
    if ed25519.is_none() && p384.is_none() && mldsa.is_none() {
        return Ok(None);
    }
    let base = format!("https://github.com/{REPO}/releases/download/{tag}");
    let fetch = |name: &str| {
        get_release_file(&format!("{base}/{name}"))
            .map_err(|e| format!("署名マニフェスト（{name}）を取得できません: {e}"))
    };
    let text =
        |name: &str| String::from_utf8(fetch(name)?).map_err(|_| format!("{name} を読めません"));
    let data = fetch(MANIFEST)?;
    let ed_sig = ed25519.map(|_| text(MANIFEST_SIG)).transpose()?;
    let p384_sig = p384.map(|_| text(MANIFEST_P384)).transpose()?;
    let ml_sig = mldsa.map(|_| text(MANIFEST_MLDSA)).transpose()?;
    verify_manifest_signatures(
        ed25519,
        p384,
        mldsa,
        &data,
        ed_sig.as_deref(),
        p384_sig.as_deref(),
        ml_sig.as_deref(),
    )
    .map_err(|e| format!("署名マニフェストの署名を確認できません: {e}"))?;
    let data = String::from_utf8(data).map_err(|_| format!("{MANIFEST} を読めません"))?;
    parse_manifest(tag, &data)
        .map(Some)
        .ok_or_else(|| format!("署名マニフェストが {tag} のものではありません"))
}

/// Verifies every configured signature. Each must be present and valid when
/// its public key is compiled in; a missing half is an error, never a silent
/// fallback.
pub(super) fn verify_manifest_signatures(
    ed25519: Option<&str>,
    p384: Option<&str>,
    mldsa: Option<&str>,
    data: &[u8],
    ed25519_signature: Option<&str>,
    p384_signature: Option<&str>,
    mldsa_signature: Option<&str>,
) -> Result<(), String> {
    if let Some(key) = ed25519 {
        let signature = ed25519_signature.ok_or_else(|| "Ed25519 署名がありません".to_string())?;
        verify_manifest(key, data, signature)?;
    }
    if let Some(key) = p384 {
        let signature = p384_signature.ok_or_else(|| "P-384 署名がありません".to_string())?;
        let key = sweet_sign::decode_p384_public_key(key)?;
        sweet_sign::p384_verify(&key, data, signature)?;
    }
    if let Some(key) = mldsa {
        let signature = mldsa_signature.ok_or_else(|| "ML-DSA 署名がありません".to_string())?;
        let key = sweet_sign::decode_public_key(key)?;
        sweet_sign::verify(&key, data, signature)?;
    }
    Ok(())
}

pub(super) fn verify_manifest(
    public_key: &str,
    data: &[u8],
    signature: &str,
) -> Result<(), String> {
    use base64::Engine as _;
    use ed25519_dalek::{Signature, VerifyingKey};
    let key = base64::engine::general_purpose::STANDARD
        .decode(public_key.trim())
        .map_err(|e| format!("公開鍵を読めません: {e}"))?;
    let key: [u8; 32] = key
        .try_into()
        .map_err(|_| "公開鍵の長さが違います".to_string())?;
    let verifying = VerifyingKey::from_bytes(&key).map_err(|e| format!("公開鍵が不正です: {e}"))?;
    let signature = base64::engine::general_purpose::STANDARD
        .decode(signature.trim())
        .map_err(|e| format!("署名を読めません: {e}"))?;
    let signature: [u8; 64] = signature
        .try_into()
        .map_err(|_| "署名の長さが違います".to_string())?;
    verifying
        .verify_strict(data, &Signature::from_bytes(&signature))
        .map_err(|_| "署名が一致しません".to_string())
}

/// The trusted SHA-256 for an asset. With a signed manifest, the manifest's
/// hash is the trust anchor; otherwise the GitHub API digest is used.
pub(super) fn expected_hash(asset: &Asset, manifest: Option<&Manifest>) -> Result<String, String> {
    if let Some(manifest) = manifest {
        manifest
            .hashes
            .get(&asset.name)
            .cloned()
            .ok_or_else(|| "署名マニフェストにこのファイルがありません".to_string())
    } else if manifest_keys_configured() {
        Err("このリリースには署名マニフェストがないため検証できません".into())
    } else {
        asset
            .sha256
            .clone()
            .ok_or_else(|| "このリリースはハッシュが公開されていないため検証できません".to_string())
    }
}

/// Checks the downloaded file's size and SHA-256 against [`expected_hash`].
pub(super) fn verify_asset(
    asset: &Asset,
    path: &Path,
    manifest: Option<&Manifest>,
) -> Result<(), String> {
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if asset.size != 0 && size != asset.size {
        return Err(format!(
            "ダウンロードしたファイルのサイズが違います({size} / {} バイト)",
            asset.size
        ));
    }
    let want = expected_hash(asset, manifest)?;
    let got = sha256_file(path).map_err(|e| e.to_string())?;
    if got != want {
        return Err("ダウンロードしたファイルのハッシュが一致しません".into());
    }
    Ok(())
}
