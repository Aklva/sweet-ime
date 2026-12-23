//! Checks on the other end of a connection: the same user and session,
//! the expected server image, and the pipe's access control on Windows.

use std::io;
use std::path::{Path, PathBuf};

use interprocess::local_socket::Stream;

#[cfg(windows)]
use crate::{ConnectError, PeerAuth, raw_handle};

/// The server rejects a connection from another user or session, even if the
/// pipe DACL was misconfigured.
pub(crate) fn check_peer(stream: &Stream) -> io::Result<()> {
    #[cfg(unix)]
    {
        use interprocess::local_socket::traits::StreamCommon;
        let euid = unsafe { libc::geteuid() };
        if stream.peer_creds()?.euid() != Some(euid) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the core client belongs to another user",
            ));
        }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Pipes::GetNamedPipeClientSessionId;
        let expected_session = current_process_session_id()?;
        let mut client_session = 0u32;
        if unsafe { GetNamedPipeClientSessionId(raw_handle(stream), &mut client_session) } == 0 {
            return Err(io::Error::last_os_error());
        }
        if client_session != expected_session {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the core client belongs to another session",
            ));
        }
    }
    Ok(())
}

/// On Windows, the client verifies that the pipe belongs to the image it
/// expects, not to a squatter that owns the random pipe name.
#[cfg(windows)]
pub(crate) fn check_server_image(stream: &Stream, expected: &Path) -> Result<(), ConnectError> {
    use interprocess::local_socket::traits::StreamCommon;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
    };

    let pid = stream
        .peer_creds()
        .map_err(ConnectError::ImageUnreadable)?
        .pid()
        .ok_or_else(|| {
            ConnectError::ImageUnreadable(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "no core server pid",
            ))
        })?;
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return Err(ConnectError::ImageUnreadable(io::Error::last_os_error()));
    }
    let mut buffer = [0u16; 1024];
    let mut len = buffer.len() as u32;
    let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buffer.as_mut_ptr(), &mut len) };
    unsafe { CloseHandle(handle) };
    if ok == 0 {
        return Err(ConnectError::ImageUnreadable(io::Error::last_os_error()));
    }
    let actual = PathBuf::from(String::from_utf16_lossy(&buffer[..len as usize]));
    if !same_path(&actual, expected) {
        return Err(ConnectError::ImageMismatch);
    }
    Ok(())
}

#[cfg(windows)]
fn same_path(a: &Path, b: &Path) -> bool {
    let normalize = |text: String| {
        let text = text.replace('/', "\\");
        let text = text.strip_prefix(r"\\?\").unwrap_or(&text);
        text.to_ascii_lowercase()
    };
    if normalize(a.to_string_lossy().into_owned()) == normalize(b.to_string_lossy().into_owned()) {
        return true;
    }
    let clean = |p: &Path| {
        let resolved = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        normalize(resolved.to_string_lossy().into_owned())
    };
    clean(a) == clean(b)
}

#[cfg(target_os = "macos")]
pub(crate) fn set_nosigpipe(stream: &Stream) {
    use std::os::fd::AsRawFd;
    let Stream::UdSocket(uds) = stream;
    let one: libc::c_int = 1;
    unsafe {
        let _ = libc::setsockopt(
            uds.inner().as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_NOSIGPIPE,
            (&one as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn macos_peer_pid(stream: &Stream) -> Option<u32> {
    use std::os::fd::AsRawFd;
    const SOL_LOCAL: libc::c_int = 0;
    let Stream::UdSocket(uds) = stream;
    let mut pid: libc::pid_t = 0;
    let mut len = std::mem::size_of::<libc::pid_t>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            uds.inner().as_raw_fd(),
            SOL_LOCAL,
            libc::LOCAL_PEERPID,
            (&mut pid as *mut libc::pid_t).cast(),
            &mut len,
        )
    };
    if rc == 0 && pid > 0 {
        u32::try_from(pid).ok()
    } else {
        None
    }
}

#[cfg(unix)]
pub(crate) fn check_server_uid(stream: &Stream, expected: &Path) -> io::Result<()> {
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let _ = expected;
    use interprocess::local_socket::traits::StreamCommon;
    let euid = unsafe { libc::geteuid() };
    if stream.peer_creds()?.euid() != Some(euid) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "the core server belongs to another user",
        ));
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::ffi::OsStrExt;
        let pid = stream
            .peer_creds()?
            .pid()
            .ok_or_else(|| io::Error::new(io::ErrorKind::PermissionDenied, "no core server pid"))?;
        let raw_exe = std::fs::read_link(format!("/proc/{pid}/exe"))?;
        let actual = raw_exe
            .as_os_str()
            .as_bytes()
            .strip_suffix(b" (deleted)")
            .map(|stripped| PathBuf::from(std::ffi::OsStr::from_bytes(stripped)))
            .unwrap_or(raw_exe);
        if !same_file(&actual, expected) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the core socket belongs to another program",
            ));
        }
    }
    #[cfg(target_os = "macos")]
    {
        let pid = macos_peer_pid(stream)
            .ok_or_else(|| io::Error::new(io::ErrorKind::PermissionDenied, "no core server pid"))?;
        let actual = macos_pid_path(pid as libc::c_int)?;
        if !same_file(&actual, expected) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the core socket belongs to another program",
            ));
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn macos_pid_path(pid: libc::c_int) -> io::Result<PathBuf> {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    unsafe extern "C" {
        fn proc_pidpath(
            pid: libc::c_int,
            buffer: *mut libc::c_void,
            buffersize: u32,
        ) -> libc::c_int;
    }
    // `PROC_PIDPATHINFO_MAXSIZE` is `4 * MAXPATHLEN` (4096 bytes) on macOS.
    let mut buf = vec![0u8; 4096];
    let len = unsafe { proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if len <= 0 {
        return Err(io::Error::last_os_error());
    }
    buf.truncate(len as usize);
    Ok(PathBuf::from(OsString::from_vec(buf)))
}

#[cfg(unix)]
fn same_file(a: &Path, b: &Path) -> bool {
    let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    canon(a) == canon(b)
}

#[cfg(windows)]
fn current_process_session_id() -> io::Result<u32> {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::Security::{GetTokenInformation, TOKEN_QUERY, TokenSessionId};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    static SESSION_ID: OnceLock<u32> = OnceLock::new();
    if let Some(&session) = SESSION_ID.get() {
        return Ok(session);
    }

    let mut token = std::ptr::null_mut();
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let mut session = 0u32;
    let mut needed = 0u32;
    let ok = unsafe {
        GetTokenInformation(
            token,
            TokenSessionId,
            (&mut session as *mut u32).cast(),
            std::mem::size_of::<u32>() as u32,
            &mut needed,
        )
    };
    unsafe { CloseHandle(token) };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        let _ = SESSION_ID.set(session);
        Ok(session)
    }
}

#[cfg(windows)]
fn token_user_buffer(token: windows_sys::Win32::Foundation::HANDLE) -> io::Result<Box<[u8]>> {
    use windows_sys::Win32::Security::{GetTokenInformation, TokenUser};

    let mut needed = 0u32;
    unsafe {
        GetTokenInformation(token, TokenUser, std::ptr::null_mut(), 0, &mut needed);
    }
    if needed == 0 {
        return Err(io::Error::last_os_error());
    }
    // Allocate the boxed slice before filling it so the self-referential
    // `TOKEN_USER.User.Sid` pointer inside the buffer never moves.
    let mut buffer = vec![0u8; needed as usize].into_boxed_slice();
    let ok = unsafe {
        GetTokenInformation(
            token,
            TokenUser,
            buffer.as_mut_ptr().cast(),
            needed,
            &mut needed,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(buffer)
}

#[cfg(windows)]
fn current_process_user_buffer() -> io::Result<&'static [u8]> {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::Security::TOKEN_QUERY;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    static USER_BUF: OnceLock<Box<[u8]>> = OnceLock::new();
    if let Some(buf) = USER_BUF.get() {
        return Ok(buf);
    }

    let mut token = std::ptr::null_mut();
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let buffer = token_user_buffer(token);
    unsafe { CloseHandle(token) };
    let buffer = buffer?;
    Ok(USER_BUF.get_or_init(|| buffer))
}

#[cfg(windows)]
pub(crate) fn authenticate_windows_pipe_peer(
    pipe: std::os::windows::io::RawHandle,
) -> io::Result<PeerAuth> {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::Security::{
        EqualSid, GetTokenInformation, RevertToSelf, TOKEN_QUERY, TOKEN_USER, TokenIsAppContainer,
    };
    use windows_sys::Win32::System::Pipes::ImpersonateNamedPipeClient;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, OpenThreadToken};

    struct HandleGuard(HANDLE);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    struct RevertGuard;
    impl Drop for RevertGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = RevertToSelf();
            }
        }
    }

    let our_user = current_process_user_buffer()?;

    if unsafe { ImpersonateNamedPipeClient(pipe as HANDLE) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let revert = RevertGuard;
    let mut client_token = std::ptr::null_mut();
    let opened = unsafe { OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, 1, &mut client_token) };
    let open_err = io::Error::last_os_error();
    drop(revert);
    if opened == 0 {
        return Err(open_err);
    }
    let client_token = HandleGuard(client_token);

    let peer_user = token_user_buffer(client_token.0)?;
    let our_sid = unsafe { &*(our_user.as_ptr() as *const TOKEN_USER) }
        .User
        .Sid;
    let peer_sid = unsafe { &*(peer_user.as_ptr() as *const TOKEN_USER) }
        .User
        .Sid;
    if unsafe { EqualSid(our_sid, peer_sid) } == 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "the core client belongs to another user",
        ));
    }

    let mut is_ac = 0u32;
    let mut needed = 0u32;
    let ok = unsafe {
        GetTokenInformation(
            client_token.0,
            TokenIsAppContainer,
            (&mut is_ac as *mut u32).cast(),
            std::mem::size_of::<u32>() as u32,
            &mut needed,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(PeerAuth {
        is_app_container: is_ac != 0,
    })
}

#[cfg(windows)]
pub(crate) fn current_user_sid() -> io::Result<String> {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Authorization::ConvertSidToStringSidW;
    use windows_sys::Win32::Security::TOKEN_USER;

    static USER_SID: OnceLock<String> = OnceLock::new();
    if let Some(sid) = USER_SID.get() {
        return Ok(sid.clone());
    }

    let buffer = current_process_user_buffer()?;
    let user = unsafe { &*(buffer.as_ptr() as *const TOKEN_USER) };
    let mut sid_string = std::ptr::null_mut();
    if unsafe { ConvertSidToStringSidW(user.User.Sid, &mut sid_string) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let sid = unsafe { widestring::U16CStr::from_ptr_str(sid_string) }.to_string_lossy();
    unsafe { LocalFree(sid_string as *mut _) };
    Ok(USER_SID.get_or_init(|| sid).clone())
}

#[cfg(windows)]
pub(crate) fn pipe_security_descriptor(
    app_container: bool,
) -> io::Result<interprocess::os::windows::security_descriptor::SecurityDescriptor> {
    let sid = current_user_sid()?;
    let sddl = pipe_sddl(&sid, app_container);
    let wide = widestring::U16CString::from_str(&sddl)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    interprocess::os::windows::security_descriptor::SecurityDescriptor::deserialize(&wide)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
}

#[cfg(windows)]
pub(crate) fn pipe_sddl(sid: &str, app_container: bool) -> String {
    let mut sddl = format!("D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GA;;;{sid})");
    if app_container {
        // WAI / UWP hosts run in an AppContainer; the WAI-free core does not
        // grant this, so a sandboxed process cannot reach it. Grant ONLY
        // client read/write rights (`0x0012019b`: excludes
        // `FILE_CREATE_PIPE_INSTANCE` `0x0004`, `WRITE_DAC`, and `WRITE_OWNER`)
        // so a malicious AppContainer cannot register a competing pipe
        // instance (MITM) or modify the DACL. The low label lets sandboxed
        // hosts write to the pipe.
        sddl.push_str("(A;;0x0012019b;;;AC)S:(ML;;NW;;;LW)");
    }
    sddl
}
