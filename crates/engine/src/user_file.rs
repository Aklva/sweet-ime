//! Reading and writing user files (`history.tsv`, the user dictionary,
//! settings, and conversion reports), including encrypted files.
//!
//! [`write_protected`] encrypts user data with DPAPI on Windows, and on macOS
//! and Linux with ChaCha20-Poly1305 under a random key in the login keychain
//! or the Secret Service. Plain files use [`write`] / [`write_bytes`], and
//! [`unprotect_existing`] converts legacy encrypted files back to plain text.
//!
//! An encrypted file starts with [`MAGIC`], a format byte and a scheme byte.
//! A file that is encrypted but cannot be decrypted is an error with
//! [`io::ErrorKind::PermissionDenied`], and the callers keep it untouched
//! instead of saving over it.

use std::fs::OpenOptions;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// How long conversion trusts a user file's last check before it looks at
/// the file's time again. A keystroke converts several times, and on Windows
/// each check opens the file. Edits from other processes (another app's
/// input method, the settings app) show up within this time.
pub(crate) const RECHECK_AFTER: std::time::Duration = std::time::Duration::from_millis(500);

const MAGIC: &[u8; 12] = b"SWEETIME\0ENC";
const FORMAT: u8 = 1;
#[cfg(any(windows, test))]
const SCHEME_DPAPI: u8 = 1;
#[cfg(any(target_os = "macos", target_os = "linux", test))]
const SCHEME_KEY_STORE: u8 = 2;
const HEADER_LEN: usize = MAGIC.len() + 2;

/// Lets this process read the key that v1.0.0-beta.8 kept in the system key
/// store, which macOS and Linux need to decrypt its files. Frontends and the
/// settings app call it; tests and tools that do not call it never wait on a
/// keychain prompt. The key is only fetched for an encrypted file.
pub fn enable_key_store() {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    key_store::enable();
}

/// Enables the key store and fetches (creating on first run if absent) the
/// user-data key into memory once. Sandboxed core servers call this before
/// dropping D-Bus / Keychain access so protected history reads and writes keep
/// working inside the sandbox. Returns whether protected writes are ready.
pub fn warm_key_store() -> bool {
    enable_key_store();
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        key_store::key(true).is_some()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        true
    }
}

/// Whether `bytes` are an encrypted user file.
pub fn is_encrypted_bytes(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

/// The largest user file this app loads (history, dictionary, reports).
const MAX_USER_FILE_BYTES: u64 = 8 * 1024 * 1024;

/// Opens a regular file and checks the object that was actually opened, not
/// the pathname. On Unix the nonblocking flag avoids waiting on a FIFO that
/// replaced the file after a path check.
pub(crate) fn open_regular(path: &Path) -> io::Result<std::fs::File> {
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        const O_NONBLOCK: i32 = 0o4000;
        #[cfg(target_os = "macos")]
        const O_NONBLOCK: i32 = 0x0004;
        #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
        const O_NONBLOCK: i32 = 0;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NONBLOCK)
            .open(path)?
    };
    #[cfg(not(unix))]
    let file = std::fs::File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the user file is not a regular file",
        ));
    }
    Ok(file)
}

/// The text of a user file, decrypted if needed.
pub fn read(path: &Path) -> io::Result<String> {
    let file = open_regular(path)?;
    let size = file.metadata()?.len().min(MAX_USER_FILE_BYTES);
    let mut bytes = Vec::with_capacity(size as usize + 1);
    file.take(MAX_USER_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_USER_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the user file is larger than 8 MiB",
        ));
    }
    if is_encrypted_bytes(&bytes) {
        decode(&bytes)
    } else {
        utf8(bytes)
    }
}

/// The text of user file contents, decrypted if needed. Plain text must be
/// UTF-8.
pub fn decode(bytes: &[u8]) -> io::Result<String> {
    let plain = if is_encrypted_bytes(bytes) {
        decrypt(bytes)?
    } else {
        bytes.to_vec()
    };
    utf8(plain)
}

fn utf8(plain: Vec<u8>) -> io::Result<String> {
    String::from_utf8(plain)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "the file is not UTF-8"))
}

/// Writes `text` to `path` through a temporary file, so readers never see
/// half a file.
pub fn write(path: &Path, text: &str) -> io::Result<()> {
    write_bytes(path, text.as_bytes())
}

/// Writes `text` encrypted for this user: DPAPI on Windows, the login keychain
/// or Secret Service on macOS and Linux (v2.0.0). Android keeps the current
/// app-private plain file.
#[cfg(target_os = "android")]
pub fn write_protected(path: &Path, text: &str) -> io::Result<()> {
    write(path, text)
}

#[cfg(windows)]
pub fn write_protected(path: &Path, text: &str) -> io::Result<()> {
    if text.len() as u64 > MAX_USER_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the user file would be larger than 8 MiB",
        ));
    }
    let mut bytes = header(SCHEME_DPAPI).to_vec();
    bytes.extend_from_slice(&dpapi::protect(text.as_bytes())?);
    write_bytes(path, &bytes)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn write_protected(path: &Path, text: &str) -> io::Result<()> {
    if text.len() as u64 > MAX_USER_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the user file would be larger than 8 MiB",
        ));
    }
    let Some(key) = key_store::key(true) else {
        // Debug builds and tests run without a keychain. Release builds fail
        // closed instead of silently writing plain text.
        if cfg!(debug_assertions) {
            return write(path, text);
        }
        return Err(key_unavailable());
    };
    let mut bytes = header(SCHEME_KEY_STORE).to_vec();
    bytes.extend_from_slice(&seal(&key, &header(SCHEME_KEY_STORE), text.as_bytes())?);
    write_bytes(path, &bytes)
}

/// Writes raw `bytes` to `path` atomically via a temporary file without
/// forcing a disk flush on every write (safe for hot paths such as learning).
pub fn write_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_bytes_impl(path, bytes, false)
}

/// Writes raw `bytes` to `path` atomically via a temporary file and flushes it
/// to storage with `sync_all` before replacing the destination.
pub fn write_bytes_synced(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_bytes_impl(path, bytes, true)
}

fn write_bytes_impl(path: &Path, bytes: &[u8], sync: bool) -> io::Result<()> {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    // A file this large could not be read back, so refuse to replace the
    // saved copy with one.
    if bytes.len() as u64 > MAX_USER_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the user file would be larger than 8 MiB",
        ));
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let (tmp, mut file) = loop {
        let mut name = path.as_os_str().to_os_string();
        let sequence = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        name.push(format!(".tmp{}-{sequence}", std::process::id()));
        let tmp = std::path::PathBuf::from(name);
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let written = file
        .write_all(bytes)
        .and_then(|()| if sync { file.sync_all() } else { Ok(()) });
    // Close the temporary file before replacing the destination on Windows.
    drop(file);
    if let Err(e) = written.and_then(|()| std::fs::rename(&tmp, path)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Rewrites an encrypted file as plain text. Returns whether it did. A file
/// that cannot be decrypted is an error and stays as it is.
pub fn unprotect_existing(path: &Path) -> io::Result<bool> {
    let mut file = match open_regular(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) if e.kind() == io::ErrorKind::InvalidData => return Ok(false),
        Err(e) => return Err(e),
    };
    // Only inspect the header first: plain files may be large, and callers run
    // this for every user file on startup.
    let mut head = [0u8; HEADER_LEN];
    let mut n = 0;
    while n < HEADER_LEN {
        match file.read(&mut head[n..]) {
            Ok(0) => break,
            Ok(read) => n += read,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    if !is_encrypted_bytes(&head[..n]) {
        return Ok(false);
    }
    if file.metadata()?.len() > MAX_USER_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the user file is larger than 8 MiB",
        ));
    }
    let mut bytes = head[..n].to_vec();
    file.take(MAX_USER_FILE_BYTES + 1 - n as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_USER_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the user file is larger than 8 MiB",
        ));
    }
    let plain = decrypt(&bytes)?;
    let text = String::from_utf8(plain)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "the file is not UTF-8"))?;
    write(path, &text)?;
    Ok(true)
}

#[cfg_attr(not(test), allow(dead_code))]
fn header(scheme: u8) -> [u8; HEADER_LEN] {
    let mut h = [0; HEADER_LEN];
    h[..MAGIC.len()].copy_from_slice(MAGIC);
    h[MAGIC.len()] = FORMAT;
    h[MAGIC.len() + 1] = scheme;
    h
}

fn decrypt(bytes: &[u8]) -> io::Result<Vec<u8>> {
    if bytes.len() < HEADER_LEN || bytes[MAGIC.len()] != FORMAT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the file is encrypted in a format this version cannot read",
        ));
    }
    let (head, body) = bytes.split_at(HEADER_LEN);
    match head[MAGIC.len() + 1] {
        #[cfg(windows)]
        SCHEME_DPAPI => dpapi::unprotect(body),
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        SCHEME_KEY_STORE => {
            let key = key_store::key(false).ok_or_else(key_unavailable)?;
            match open(&key, head, body) {
                Ok(plain) => Ok(plain),
                // The key may have changed since it was cached.
                Err(_) => {
                    let key = key_store::reload().ok_or_else(key_unavailable)?;
                    open(&key, head, body)
                }
            }
        }
        _ => {
            let _ = body;
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the file was encrypted on another kind of system",
            ))
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn key_unavailable() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "the file is encrypted and its key is not available; unlock the keychain or keyring",
    )
}

/// ChaCha20-Poly1305 with a random nonce in front of the ciphertext, as
/// v1.0.0-beta.8 wrote it. Tests use it to make encrypted files.
#[cfg(any(test, target_os = "macos", target_os = "linux"))]
fn seal(key: &[u8; 32], aad: &[u8], plain: &[u8]) -> io::Result<Vec<u8>> {
    use chacha20poly1305::aead::{Aead, KeyInit, Payload};
    let cipher = chacha20poly1305::ChaCha20Poly1305::new(key.into());
    let mut nonce = [0u8; 12];
    getrandom::fill(&mut nonce).map_err(|e| io::Error::other(e.to_string()))?;
    let sealed = cipher
        .encrypt((&nonce).into(), Payload { msg: plain, aad })
        .map_err(|_| io::Error::other("encryption failed"))?;
    Ok([nonce.as_slice(), &sealed].concat())
}

#[cfg(any(target_os = "macos", target_os = "linux", test))]
fn open(key: &[u8; 32], aad: &[u8], body: &[u8]) -> io::Result<Vec<u8>> {
    use chacha20poly1305::aead::{Aead, KeyInit, Payload};
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "the encrypted file is damaged or uses another key",
        )
    };
    if body.len() < 12 {
        return Err(invalid());
    }
    let (nonce, sealed) = body.split_at(12);
    let cipher = chacha20poly1305::ChaCha20Poly1305::new(key.into());
    cipher
        .decrypt(nonce.into(), Payload { msg: sealed, aad })
        .map_err(|_| invalid())
}

#[cfg(windows)]
mod dpapi {
    use std::io;
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptUnprotectData,
    };

    /// The optional entropy v1.0.0-beta.8 passed to DPAPI.
    const ENTROPY: &[u8] = b"Sweet IME user data";

    fn blob(data: &[u8]) -> CRYPT_INTEGER_BLOB {
        CRYPT_INTEGER_BLOB {
            cbData: data.len() as u32,
            pbData: data.as_ptr() as *mut u8,
        }
    }

    pub(super) fn take(out: CRYPT_INTEGER_BLOB) -> Vec<u8> {
        // SAFETY: DPAPI returned `cbData` bytes at `pbData`, allocated with
        // LocalAlloc, which we zero and free after copying them.
        unsafe {
            if out.pbData.is_null() {
                return Vec::new();
            }
            let len = out.cbData as usize;
            let bytes = if len == 0 {
                Vec::new()
            } else {
                let slice = std::slice::from_raw_parts_mut(out.pbData, len);
                let copied = slice.to_vec();
                for byte in slice.iter_mut() {
                    std::ptr::write_volatile(byte, 0);
                }
                std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
                copied
            };
            LocalFree(out.pbData.cast());
            bytes
        }
    }

    /// Encrypts like v1.0.0-beta.8; v2.0.0 uses it for protected history.
    pub fn protect(plain: &[u8]) -> io::Result<Vec<u8>> {
        use windows_sys::Win32::Security::Cryptography::CryptProtectData;
        let mut out = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: std::ptr::null_mut(),
        };
        // SAFETY: the input blobs point at live slices, and `out` receives a
        // buffer that `take` frees.
        let ok = unsafe {
            CryptProtectData(
                &blob(plain),
                std::ptr::null(),
                &blob(ENTROPY),
                std::ptr::null(),
                std::ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(take(out))
    }

    pub fn unprotect(sealed: &[u8]) -> io::Result<Vec<u8>> {
        let mut out = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: std::ptr::null_mut(),
        };
        // SAFETY: the input blobs point at live slices, and `out` receives a
        // buffer that `take` frees.
        let ok = unsafe {
            CryptUnprotectData(
                &blob(sealed),
                std::ptr::null_mut(),
                &blob(ENTROPY),
                std::ptr::null(),
                std::ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        };
        if ok == 0 {
            let error = io::Error::last_os_error();
            // Another user's or another computer's file.
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("the file was encrypted for another Windows user or computer: {error}"),
            ));
        }
        Ok(take(out))
    }
}

/// The per-user key kept in the system key store (macOS login keychain or
/// Linux Secret Service), cached for the process. Created on first protected
/// write when the key store is unlocked and reachable.
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod key_store {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    /// How long to wait before asking an unavailable key store again.
    const RETRY: Duration = Duration::from_secs(30);

    struct State {
        enabled: bool,
        key: Option<[u8; 32]>,
        failed_at: Option<Instant>,
    }

    static STATE: Mutex<State> = Mutex::new(State {
        enabled: false,
        key: None,
        failed_at: None,
    });

    fn clear_key(slot: &mut Option<[u8; 32]>) {
        if let Some(key) = slot.as_mut() {
            for byte in key.iter_mut() {
                // SAFETY: exclusive mutable reference to key bytes.
                unsafe { std::ptr::write_volatile(byte, 0) };
            }
            std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        }
        *slot = None;
    }

    pub fn enable() {
        STATE.lock().unwrap_or_else(|e| e.into_inner()).enabled = true;
    }

    /// Returns the cached key, looking it up (and creating it when `create` is
    /// true and no entry exists yet) from the system key store.
    pub fn key(create: bool) -> Option<[u8; 32]> {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if !state.enabled {
            return None;
        }
        if state.key.is_some() {
            return state.key;
        }
        if state.failed_at.is_some_and(|at| at.elapsed() < RETRY) {
            return None;
        }
        match fetch(create) {
            Ok(Some(key)) => {
                state.key = Some(key);
                state.failed_at = None;
            }
            Ok(None) => {}
            Err(()) => state.failed_at = Some(Instant::now()),
        }
        state.key
    }

    /// Fetches the key again, bypassing the cache.
    pub fn reload() -> Option<[u8; 32]> {
        {
            let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
            clear_key(&mut state.key);
            state.failed_at = None;
        }
        key(false)
    }

    fn new_key() -> Result<[u8; 32], ()> {
        let mut key = [0; 32];
        getrandom::fill(&mut key).map_err(|_| ())?;
        Ok(key)
    }

    fn to_key(bytes: &[u8]) -> Result<[u8; 32], ()> {
        bytes.try_into().map_err(|_| ())
    }

    const SERVICE: &str = "Sweet IME";
    const ACCOUNT: &str = "user-data-key";

    /// The login keychain entry. Adding fails when another process added
    /// the key first, and then that key is used, so every process agrees.
    #[cfg(target_os = "macos")]
    fn fetch(create: bool) -> Result<Option<[u8; 32]>, ()> {
        use security_framework::os::macos::keychain::SecKeychain;
        use security_framework::os::macos::passwords::find_generic_password;
        const NOT_FOUND: i32 = -25300;
        const DUPLICATE: i32 = -25299;
        match find_generic_password(None, SERVICE, ACCOUNT) {
            Ok((password, _)) => return to_key(password.as_ref()).map(Some),
            Err(e) if e.code() == NOT_FOUND && create => {}
            Err(e) if e.code() == NOT_FOUND => return Ok(None),
            Err(_) => return Err(()),
        }
        let key = new_key()?;
        let keychain = SecKeychain::default().map_err(|_| ())?;
        match keychain.add_generic_password(SERVICE, ACCOUNT, &key) {
            Ok(()) => Ok(Some(key)),
            Err(e) if e.code() == DUPLICATE => {
                let (password, _) =
                    find_generic_password(None, SERVICE, ACCOUNT).map_err(|_| ())?;
                to_key(password.as_ref()).map(Some)
            }
            Err(_) => Err(()),
        }
    }

    /// The item in the default collection; the oldest one when two
    /// processes created a key at once. A locked collection counts as
    /// unavailable, so the IME never raises an unlock prompt.
    #[cfg(target_os = "linux")]
    fn fetch(create: bool) -> Result<Option<[u8; 32]>, ()> {
        use secret_service::EncryptionType;
        use secret_service::blocking::SecretService;
        use std::collections::HashMap;
        let attributes = || HashMap::from([("application", "sweet-ime"), ("purpose", ACCOUNT)]);
        let service = SecretService::connect(EncryptionType::Dh).map_err(|_| ())?;
        let collection = service.get_default_collection().map_err(|_| ())?;
        if collection.is_locked().map_err(|_| ())? {
            return Err(());
        }
        let oldest = |items: Vec<secret_service::blocking::Item>| -> Result<Option<[u8; 32]>, ()> {
            let mut found: Option<(u64, [u8; 32])> = None;
            for item in items {
                if item.is_locked().unwrap_or(true) {
                    continue;
                }
                let (Ok(created), Ok(secret)) = (item.get_created(), item.get_secret()) else {
                    continue;
                };
                let Ok(key) = to_key(&secret) else { continue };
                if found.is_none_or(|f| (created, key) < f) {
                    found = Some((created, key));
                }
            }
            Ok(found.map(|(_, key)| key))
        };
        if let Some(key) = oldest(collection.search_items(attributes()).map_err(|_| ())?)? {
            return Ok(Some(key));
        }
        if !create {
            return Ok(None);
        }
        let key = new_key()?;
        collection
            .create_item(
                SERVICE,
                attributes(),
                &key,
                false,
                "application/octet-stream",
            )
            .map_err(|_| ())?;
        oldest(collection.search_items(attributes()).map_err(|_| ())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("sweet-ime-user-file-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("data.tsv")
    }

    #[test]
    fn reads_and_writes_plain_text() {
        let path = temp("plain");
        std::fs::write(&path, "よみ\t読み\n").unwrap();
        assert_eq!(read(&path).unwrap(), "よみ\t読み\n");
        write(&path, "かき\t書き\n").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "かき\t書き\n");
        assert!(!unprotect_existing(&path).unwrap());
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn protected_write_roundtrips_through_dpapi() {
        let path = temp("protected");
        write_protected(&path, "あ\t亜\n").unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.starts_with(MAGIC));
        assert_eq!(bytes[MAGIC.len() + 1], SCHEME_DPAPI);
        assert_eq!(read(&path).unwrap(), "あ\t亜\n");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_damaged_and_foreign_files() {
        let mut bytes = header(SCHEME_KEY_STORE + 40).to_vec();
        bytes.extend(b"xxxx");
        assert_eq!(
            decode(&bytes).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        let mut newer = header(SCHEME_DPAPI).to_vec();
        newer[MAGIC.len()] = FORMAT + 1;
        assert_eq!(
            decode(&newer).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(
            decode(&[0xff, 0xfe]).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn keeps_a_file_it_cannot_decrypt() {
        let path = temp("undecryptable");
        let mut bytes = header(SCHEME_KEY_STORE + 40).to_vec();
        bytes.extend(b"sealed");
        std::fs::write(&path, &bytes).unwrap();
        assert!(unprotect_existing(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn sealed_text_needs_the_same_key_and_header() {
        let key = [7; 32];
        let head = header(SCHEME_KEY_STORE);
        let sealed = seal(&key, &head, "ひみつ".as_bytes()).unwrap();
        assert_eq!(open(&key, &head, &sealed).unwrap(), "ひみつ".as_bytes());
        assert!(open(&[8; 32], &head, &sealed).is_err());
        assert!(open(&key, &header(SCHEME_DPAPI), &sealed).is_err());
        let mut tampered = sealed.clone();
        *tampered.last_mut().unwrap() ^= 1;
        assert!(open(&key, &head, &tampered).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn turns_a_dpapi_file_back_into_plain_text() {
        let path = temp("dpapi");
        let mut bytes = header(SCHEME_DPAPI).to_vec();
        bytes.extend(dpapi::protect("ひみつ\t秘密\n".as_bytes()).unwrap());
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(read(&path).unwrap(), "ひみつ\t秘密\n");
        assert!(unprotect_existing(&path).unwrap());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "ひみつ\t秘密\n");
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn refuses_to_write_a_file_it_could_not_read_back() {
        let path = temp("too-large");
        std::fs::write(&path, "old").unwrap();
        let over = "x".repeat(MAX_USER_FILE_BYTES as usize + 1);
        assert!(write(&path, &over).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "old");

        let exact = "y".repeat(MAX_USER_FILE_BYTES as usize);
        write(&path, &exact).unwrap();
        assert_eq!(read(&path).unwrap().len(), exact.len());
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn dpapi_handles_empty_payload_safely() {
        let sealed = dpapi::protect(b"").unwrap();
        assert!(dpapi::unprotect(&sealed).unwrap().is_empty());
        assert!(
            dpapi::take(
                windows_sys::Win32::Security::Cryptography::CRYPT_INTEGER_BLOB {
                    cbData: 0,
                    pbData: std::ptr::null_mut(),
                }
            )
            .is_empty()
        );
    }
}
