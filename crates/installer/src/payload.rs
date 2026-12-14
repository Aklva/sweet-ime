//! The files to install, compressed and appended to the installer exe.
//!
//! Layout of a bundled installer:
//!   <plain sweet-setup.exe> <payload> <payload length: u64 LE> <FOOTER_MAGIC>
//! Payload:
//!   PAYLOAD_MAGIC, count: u32, then per file:
//!   name_len: u16, name (UTF-8, `\`-separated relative path),
//!   size: u64, compressed_len: u64, deflate data.
//!
//! The plain exe (everything before the payload) doubles as the
//! uninstaller, so it is small.

use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use sha2::{Digest, Sha256};

const PAYLOAD_MAGIC: &[u8; 8] = b"SWPAY001";
const FOOTER_MAGIC: &[u8; 8] = b"SWSETUP1";

pub struct Entry {
    pub name: String,
    pub data: Vec<u8>,
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// This program's file, opened once in `main` and kept for the life of the
/// process. `relaunch_elevated` starts another copy of this exe after a UAC
/// prompt, and the elevated copy reads its payload through this handle rather
/// than a path that another process could replace meanwhile. The handle is
/// opened with `FILE_SHARE_READ` only, so writes, deletes and renames fail
/// while it is held.
static SELF: OnceLock<Mutex<Option<std::fs::File>>> = OnceLock::new();

/// The bytes read by [`verify`], used by every later read so a writer cannot
/// change the file between the checksum check and the payload parse.
static VERIFIED: OnceLock<Vec<u8>> = OnceLock::new();

fn open_self_file() -> io::Result<std::fs::File> {
    let path = std::env::current_exe()?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 0x1;
        std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(path)
    }
    #[cfg(not(windows))]
    {
        std::fs::File::open(path)
    }
}

/// Opens this program once and keeps the handle. Call first thing in `main`,
/// before arguments are handled: every later payload read then uses the same
/// file even if the path is replaced.
pub fn lock_self() -> io::Result<()> {
    if SELF.get().is_some() {
        return Ok(());
    }
    let _ = SELF.set(Mutex::new(Some(open_self_file()?)));
    Ok(())
}

/// Releases the handle from [`lock_self`]. The uninstaller runs from the
/// folder it deletes, and Windows refuses to rename `uninstall.exe` while
/// this handle is open. Call it once the payload is verified and no further
/// self reads are needed; later payload reads then fail instead of reopening
/// the path.
pub fn unlock_self() {
    if let Some(file) = SELF.get() {
        *file.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[cfg(windows)]
fn handle_final_path(file: &std::fs::File) -> io::Result<PathBuf> {
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Storage::FileSystem::{FILE_NAME_NORMALIZED, GetFinalPathNameByHandleW};

    let handle = HANDLE(file.as_raw_handle());
    let mut buf = vec![0u16; 512];
    loop {
        let len = unsafe { GetFinalPathNameByHandleW(handle, &mut buf, FILE_NAME_NORMALIZED) };
        if len == 0 {
            return Err(io::Error::last_os_error());
        }
        let len = len as usize;
        if len < buf.len() {
            let raw = String::from_utf16(&buf[..len])
                .map_err(|_| invalid("installer path is not valid UTF-16"))?;
            let normalized = if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
                format!(r"\\{unc}")
            } else {
                raw.strip_prefix(r"\\?\").unwrap_or(&raw).to_string()
            };
            return Ok(PathBuf::from(normalized));
        }
        buf.resize(len + 1, 0);
    }
}

/// Returns the canonical filesystem path resolved from the locked self handle
/// so re-launching elevated cannot follow a swapped junction or symlink.
pub fn locked_self_path() -> io::Result<PathBuf> {
    #[cfg(windows)]
    {
        match SELF.get() {
            Some(_) => with_self(|f| handle_final_path(f)),
            None => std::env::current_exe(),
        }
    }
    #[cfg(not(windows))]
    {
        std::env::current_exe()
    }
}

/// Runs `f` on this program's file, positioned at the start. Falls back to a
/// fresh open when `lock_self` was not called (tests and tools).
fn with_self<T>(f: impl FnOnce(&mut std::fs::File) -> io::Result<T>) -> io::Result<T> {
    match SELF.get() {
        Some(file) => {
            let mut file = file.lock().unwrap_or_else(|e| e.into_inner());
            let file = file
                .as_mut()
                .ok_or_else(|| io::Error::other("the setup file was released"))?;
            file.seek(SeekFrom::Start(0))?;
            f(file)
        }
        None => {
            let mut file = open_self_file()?;
            f(&mut file)
        }
    }
}

/// Reads this program once and checks its whole-file SHA-256 against
/// `expected` (lowercase or uppercase hex), as the settings app passes from
/// the signed release manifest. The bytes are kept for later reads, so a
/// process that can still write the file cannot change what we install after
/// the check.
pub fn verify(expected: Option<&str>) -> io::Result<()> {
    let bytes = with_self(|f| {
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes)?;
        Ok(bytes)
    })?;
    if let Some(want) = expected {
        let want = want.trim();
        let hex = hex_sha256(&bytes);
        if hex.len() != want.len() || !hex.eq_ignore_ascii_case(want) {
            return Err(invalid("installer checksum mismatch"));
        }
    }
    let _ = VERIFIED.set(bytes);
    Ok(())
}

fn self_bytes() -> io::Result<Vec<u8>> {
    with_self_bytes(|bytes| Ok(bytes.to_vec()))
}

/// Runs `f` on the verified bytes without copying the whole image. The
/// installer builds are large, and `has_payload` is called on every repaint.
fn with_self_bytes<T>(f: impl FnOnce(&[u8]) -> io::Result<T>) -> io::Result<T> {
    match VERIFIED.get() {
        Some(bytes) => f(bytes),
        None => with_self(|file| {
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)?;
            f(&bytes)
        }),
    }
}

fn hex_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            collect(&p, out)?;
        } else {
            out.push(p);
        }
    }
    Ok(())
}

/// Writes `<exe without payload><payload of dir><footer>` to `out`.
pub fn bundle(dir: &Path, out: &Path) -> io::Result<()> {
    let plain = plain_exe()?;
    let mut files = Vec::new();
    collect(dir, &mut files)?;
    files.sort();
    if files.len() > u32::MAX as usize {
        return Err(invalid("too many files"));
    }
    let mut payload = Vec::new();
    payload.extend_from_slice(PAYLOAD_MAGIC);
    payload.extend_from_slice(&(files.len() as u32).to_le_bytes());
    for f in &files {
        let rel = f.strip_prefix(dir).map_err(|_| invalid("path"))?;
        let name = rel.to_string_lossy().replace('/', "\\");
        if name.len() > u16::MAX as usize {
            return Err(invalid("file name too long"));
        }
        let data = std::fs::read(f)?;
        let comp = miniz_oxide::deflate::compress_to_vec(&data, 6);
        println!("  {name}: {} -> {} bytes", data.len(), comp.len());
        payload.extend_from_slice(&(name.len() as u16).to_le_bytes());
        payload.extend_from_slice(name.as_bytes());
        payload.extend_from_slice(&(data.len() as u64).to_le_bytes());
        payload.extend_from_slice(&(comp.len() as u64).to_le_bytes());
        payload.extend_from_slice(&comp);
    }
    let mut w = io::BufWriter::new(std::fs::File::create(out)?);
    w.write_all(&plain)?;
    w.write_all(&payload)?;
    w.write_all(&(payload.len() as u64).to_le_bytes())?;
    w.write_all(FOOTER_MAGIC)?;
    w.flush()
}

/// (offset, length) of the payload in this exe's bytes, if bundled.
fn locate_bytes(bytes: &[u8]) -> io::Result<Option<(usize, usize)>> {
    let len = bytes.len();
    if len < 16 {
        return Ok(None);
    }
    let tail = &bytes[len - 16..];
    if &tail[8..] != FOOTER_MAGIC {
        return Ok(None);
    }
    let plen = u64::from_le_bytes(tail[..8].try_into().unwrap());
    let total = 16u64
        .checked_add(plen)
        .ok_or_else(|| invalid("payload length"))?;
    let start = (len as u64)
        .checked_sub(total)
        .ok_or_else(|| invalid("payload length"))?;
    let start = usize::try_from(start).map_err(|_| invalid("payload offset too large"))?;
    let plen = usize::try_from(plen).map_err(|_| invalid("payload length too large"))?;
    Ok(Some((start, plen)))
}

/// This exe's bytes without any payload.
pub fn plain_exe() -> io::Result<Vec<u8>> {
    let bytes = self_bytes()?;
    let end = match locate_bytes(&bytes)? {
        Some((start, _)) => start,
        None => bytes.len(),
    };
    Ok(bytes[..end].to_vec())
}

/// Whether this exe carries files to install.
pub fn has_payload() -> bool {
    with_self_bytes(|bytes| Ok(locate_bytes(bytes)?.is_some())).unwrap_or(false)
}

/// A payload name must be a plain relative path: no absolute paths, `..`,
/// drive letters, alternate data streams or NUL.
fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('\0')
        && !name
            .split(['\\', '/'])
            .any(|component| component.contains(':'))
        && Path::new(name)
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
}

fn take<'a>(data: &'a [u8], pos: &mut usize, n: usize) -> io::Result<&'a [u8]> {
    let end = pos
        .checked_add(n)
        .ok_or_else(|| invalid("truncated payload"))?;
    let s = data
        .get(*pos..end)
        .ok_or_else(|| invalid("truncated payload"))?;
    *pos = end;
    Ok(s)
}

fn take_array<const N: usize>(data: &[u8], pos: &mut usize) -> io::Result<[u8; N]> {
    take(data, pos, N)?
        .first_chunk()
        .copied()
        .ok_or_else(|| invalid("truncated payload"))
}

/// Reads and decompresses the payload.
pub fn read() -> io::Result<Vec<Entry>> {
    with_self_bytes(|bytes| {
        let (start, len) = locate_bytes(bytes)?.ok_or_else(|| invalid("no payload"))?;
        let p = bytes
            .get(start..start + len)
            .ok_or_else(|| invalid("truncated payload"))?;
        if p.len() < 12 || &p[..8] != PAYLOAD_MAGIC {
            return Err(invalid("bad payload"));
        }
        let mut pos = 8;
        let count = u32::from_le_bytes(take_array(p, &mut pos)?) as usize;
        // Each entry needs at least 18 bytes (name length, size, compressed
        // length, and the name/data themselves). Reject a count that cannot fit
        // before reserving memory for it.
        if count > (p.len() - 12) / 18 {
            return Err(invalid("bad payload entry count"));
        }
        let mut out = Vec::new();
        out.try_reserve(count)
            .map_err(|_| invalid("payload entry count too large"))?;
        for _ in 0..count {
            let nlen = u16::from_le_bytes(take_array(p, &mut pos)?) as usize;
            let name = String::from_utf8(take(p, &mut pos, nlen)?.to_vec())
                .map_err(|_| invalid("name"))?;
            let size = usize::try_from(u64::from_le_bytes(take_array(p, &mut pos)?))
                .map_err(|_| invalid("payload entry too large"))?;
            let clen = usize::try_from(u64::from_le_bytes(take_array(p, &mut pos)?))
                .map_err(|_| invalid("payload entry too large"))?;
            let data =
                miniz_oxide::inflate::decompress_to_vec_with_limit(take(p, &mut pos, clen)?, size)
                    .map_err(|_| invalid("corrupt file data"))?;
            if data.len() != size || !valid_name(&name) {
                return Err(invalid("corrupt payload entry"));
            }
            out.push(Entry { name, data });
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_names_must_be_plain_relative_paths() {
        assert!(valid_name("x64\\sweet_tsf.dll"));
        assert!(valid_name("licenses/sweet-ime.txt"));
        assert!(!valid_name(""));
        assert!(!valid_name("..\\evil"));
        assert!(!valid_name("C:\\evil"));
        assert!(!valid_name("x64\\sweet_tsf.dll:stream"));
        assert!(!valid_name("x64\\a\0b"));
    }

    #[test]
    fn take_rejects_length_overflow() {
        let data = [0u8; 4];
        let mut pos = 1;
        assert!(take(&data, &mut pos, usize::MAX).is_err());
        let mut pos = 0;
        assert_eq!(take(&data, &mut pos, 2).unwrap(), &[0, 0]);
        assert_eq!(pos, 2);
    }

    #[test]
    fn locks_this_exe_for_reading() {
        lock_self().unwrap();
        assert!(!plain_exe().unwrap().is_empty());
        let path = locked_self_path().unwrap();
        assert!(path.is_file());
        assert!(!path.to_string_lossy().starts_with(r"\\?\"));
        // The test binary has no payload, but the read goes through the same
        // locked handle.
        assert!(read().is_err());
    }

    #[test]
    fn locate_bytes_rejects_overflowing_length() {
        let mut bad = vec![0u8; 32];
        bad[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        bad[24..32].copy_from_slice(FOOTER_MAGIC);
        assert!(locate_bytes(&bad).is_err());
    }
}
