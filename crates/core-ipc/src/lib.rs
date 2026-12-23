//! The v2.0.0 core protocol and its per-user local transport.
//!
//! One request per connection, length-prefixed JSON, a 5 second budget and a
//! 1 MiB frame limit. On Windows the pipe DACL grants the current user,
//! SYSTEM, administrators and `ALL APPLICATION PACKAGES` (for UWP /
//! AppContainer hosts), and the client checks the server's image path. On Unix the server
//! checks the peer's effective UID and, on Linux, the server image path.

pub mod sandbox;

mod deadline;
mod peer;
mod queue;
pub use queue::RequestQueue;
#[cfg(test)]
mod tests;
#[cfg(unix)]
mod unix_stdio;

#[cfg(windows)]
pub use deadline::deadline_handle;
pub use deadline::{Deadline, deadline_after};
use peer::check_peer;
#[cfg(unix)]
use peer::check_server_uid;
#[cfg(windows)]
use peer::{
    authenticate_windows_pipe_peer, check_server_image, current_user_sid, pipe_security_descriptor,
};
#[cfg(target_os = "macos")]
use peer::{macos_peer_pid, set_nosigpipe};
#[cfg(unix)]
pub use unix_stdio::{UnixStdioCanceller, UnixStdioClient};

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[cfg(target_os = "macos")]
use interprocess::local_socket::GenericFilePath;
#[cfg(not(target_os = "macos"))]
use interprocess::local_socket::GenericNamespaced;
#[cfg(unix)]
use interprocess::local_socket::ListenerNonblockingMode;
use interprocess::local_socket::{ListenerOptions, Stream, prelude::*};
use serde::{Deserialize, Serialize};

use sweet_engine::{Conversion, Options, Segment};

/// The largest request or response frame.
pub const MAX_FRAME: usize = 1 << 20;
/// Budget for one request. A watchdog cancels blocking I/O on the server or
/// broker thread when it expires, so a stalled peer cannot hold it forever.
pub const CALL_TIMEOUT: Duration = Duration::from_secs(5);
/// A client has this long to send a request after connecting. This is shorter
/// than `CALL_TIMEOUT` so idle connections cannot occupy the broker for long.
pub const READ_TIMEOUT: Duration = Duration::from_secs(2);
/// The endpoint file name under the user's data directory.
const ENDPOINT_FILE: &str = "core-endpoint.json";
const LOCK_FILE: &str = "core.lock";

/// Shared slot limiter for concurrent reader threads in `core-server` and `core-broker`.
pub struct ReaderSlot(Arc<AtomicUsize>);

impl ReaderSlot {
    pub fn try_acquire(counter: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        let mut current = counter.load(Ordering::Relaxed);
        while current < limit {
            match counter.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Self(Arc::clone(counter))),
                Err(actual) => current = actual,
            }
        }
        None
    }
}

impl Drop for ReaderSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Endpoint {
    pub token: String,
    pub server: PathBuf,
}

/// Validates an IPC token so pipe/socket names cannot contain path traversal
/// or unexpected separators.
pub fn is_valid_token(token: &str) -> bool {
    !token.is_empty()
        && token.len() <= 64
        && token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Why a checked client connection did not reach a trusted server.
#[derive(Debug)]
pub enum ConnectError {
    /// The pipe itself could not be opened.
    Io(io::Error),
    /// The server image could not be inspected. This is expected for an
    /// AppContainer client talking to a medium-IL broker.
    ImageUnreadable(io::Error),
    /// The pipe server was inspected and is not the expected executable.
    ImageMismatch,
}

impl ConnectError {
    pub fn into_io(self) -> io::Error {
        match self {
            Self::Io(error) | Self::ImageUnreadable(error) => error,
            Self::ImageMismatch => io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the core pipe belongs to another program",
            ),
        }
    }
}

impl std::fmt::Display for ConnectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) | Self::ImageUnreadable(error) => error.fmt(f),
            Self::ImageMismatch => f.write_str("the core pipe belongs to another program"),
        }
    }
}

impl std::error::Error for ConnectError {}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CoreOptions {
    pub private_mode: bool,
    pub neural: bool,
    pub learning: bool,
    pub english_words: bool,
    pub english_katakana: bool,
    pub auto_low_load: bool,
}

impl CoreOptions {
    pub fn from_options(options: &Options) -> Self {
        Self {
            private_mode: options.private_mode,
            neural: options.neural,
            learning: options.learning,
            english_words: options.english_words,
            english_katakana: options.english_katakana,
            auto_low_load: options.auto_low_load,
        }
    }

    pub fn apply_to(self, options: &mut Options) {
        options.private_mode = self.private_mode;
        options.neural = self.neural;
        options.learning = self.learning;
        options.english_words = self.english_words;
        options.english_katakana = self.english_katakana;
        options.auto_low_load = self.auto_low_load;
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Request {
    Hello,
    Status,
    Convert {
        text: String,
        boundaries: Vec<usize>,
        n: usize,
    },
    ConvertBest {
        text: String,
        boundaries: Vec<usize>,
        left_context: String,
        /// Optional random non-zero ID that lets the client cancel an
        /// in-flight live conversion via [`Request::Cancel`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cancel_id: Option<u64>,
    },
    /// Requests cooperative cancellation of an in-flight `ConvertBest` with
    /// matching `cancel_id`. On `--serve` pipes/sockets this returns
    /// [`Response::Ok`]; on `--stdio` streams it is a one-way notification
    /// with no response frame so stdout remains strictly 1:1 with requests.
    Cancel {
        id: u64,
    },
    Bunsetsu {
        conversion: Conversion,
    },
    SegmentCandidates {
        reading: String,
        n: usize,
    },
    AppendExactCandidates {
        reading: String,
        candidates: Vec<String>,
    },
    ConvertWithSpans {
        text: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        left_context: String,
        min_step_cost: i32,
    },
    LiveStep {
        text: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        left_context: String,
        min_step_cost: i32,
        suggest_limit: usize,
        min_tail_chars: usize,
    },
    PredictWithConversion {
        text: String,
        n: usize,
        best: Option<Conversion>,
        min_tail_chars: usize,
    },
    Abbreviations {
        reading: String,
    },
    EnglishWordsEnabled,
    LoanwordFor {
        word: String,
    },
    NoteTypedWord {
        reading: String,
        word: String,
    },
    TypoCosts {
        readings: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        budget_ms: Option<u32>,
    },
    SuspiciousKanaSpans {
        text: String,
        min_step_cost: i32,
    },
    Learn {
        reading: String,
        surface: String,
    },
    ApplyOptions(CoreOptions),
    ReleaseMemory,
    Shutdown,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Response {
    Ok,
    Bool(bool),
    Strings(Vec<String>),
    Conversions(Vec<Conversion>),
    Segments(Vec<Segment>),
    ConversionWithSpans(Option<Conversion>, Vec<(usize, usize)>),
    LiveStep {
        conversion: Option<Conversion>,
        spans: Vec<(usize, usize)>,
        predictions: Option<Vec<String>>,
    },
    Costs(Vec<i32>),
    Spans(Vec<(usize, usize)>),
    OptionalString(Option<String>),
    Status {
        reranker: bool,
        version: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        english_words: Option<bool>,
    },
    Error(String),
}

pub fn endpoint_path() -> io::Result<PathBuf> {
    sweet_engine::paths::data_dir()
        .map(|dir| dir.join(ENDPOINT_FILE))
        .ok_or_else(|| io::Error::other("no user data directory"))
}

pub fn read_endpoint() -> io::Result<Endpoint> {
    read_endpoint_at(&endpoint_path()?)
}

pub fn read_endpoint_at(path: &Path) -> io::Result<Endpoint> {
    let file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(64 * 1024 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > 64 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the core endpoint file is too large",
        ));
    }
    let endpoint: Endpoint = serde_json::from_slice(&bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if !is_valid_token(&endpoint.token) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid core endpoint token",
        ));
    }
    Ok(endpoint)
}

fn write_endpoint_at(dir: &Path, endpoint: &Endpoint) -> io::Result<()> {
    let path = dir.join(ENDPOINT_FILE);
    std::fs::create_dir_all(dir)?;
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let bytes =
        serde_json::to_vec(endpoint).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&tmp)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

fn remove_endpoint_at(dir: &Path, token: &str) {
    let path = dir.join(ENDPOINT_FILE);
    if read_endpoint_at(&path).is_ok_and(|endpoint| endpoint.token == token) {
        let _ = std::fs::remove_file(path);
    }
}

/// A second server loses the lock file. Windows reports this as
/// `ERROR_SHARING_VIOLATION` or `ERROR_LOCK_VIOLATION`, not `WouldBlock`.
fn lock_conflict(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::WouldBlock
        || (cfg!(windows) && matches!(error.raw_os_error(), Some(32) | Some(33)))
}

/// A server-side listener. Only one exists per user thanks to the lock file.
pub struct Server {
    dir: PathBuf,
    listener: interprocess::local_socket::Listener,
    endpoint: Endpoint,
    _lock: std::fs::File,
    #[cfg(unix)]
    wake_read: std::os::fd::OwnedFd,
    #[cfg(unix)]
    wake_write: Arc<std::os::fd::OwnedFd>,
}

/// Handle that wakes a blocked [`Server::accept`] call on shutdown without
/// creating a new client socket inside Unix seccomp sandboxes.
#[derive(Clone)]
pub struct ServerWaker {
    #[cfg(unix)]
    wake_write: Arc<std::os::fd::OwnedFd>,
    #[cfg(windows)]
    endpoint: Endpoint,
}

impl ServerWaker {
    pub fn wake(&self) {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let byte = [1u8; 1];
            unsafe {
                let _ = libc::write(self.wake_write.as_raw_fd(), byte.as_ptr().cast(), 1);
            }
        }
        #[cfg(windows)]
        {
            let _ = Client::connect_app_container(&self.endpoint);
        }
    }
}

/// Result of authenticating the remote client on a connected IPC channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerAuth {
    pub is_app_container: bool,
}

impl Server {
    pub fn bind() -> io::Result<Self> {
        let path = endpoint_path()?;
        let dir = path
            .parent()
            .ok_or_else(|| io::Error::other("no endpoint directory"))?;
        Self::bind_in(dir)
    }

    /// The WAI broker version: also lets AppContainer hosts connect.
    pub fn bind_for_app_container() -> io::Result<Self> {
        let path = endpoint_path()?;
        let dir = path
            .parent()
            .ok_or_else(|| io::Error::other("no endpoint directory"))?;
        Self::bind_in_mode_with_token(dir, true, None)
    }

    pub fn bind_in(dir: &Path) -> io::Result<Self> {
        Self::bind_in_mode_with_token(dir, false, None)
    }

    /// Binds an isolated listener using an explicit token (for tests that must
    /// not collide with an installed per-user core).
    pub fn bind_in_with_token(dir: &Path, token: &str) -> io::Result<Self> {
        Self::bind_in_mode_with_token(dir, false, Some(token.to_string()))
    }

    #[cfg(all(test, windows))]
    pub(crate) fn bind_for_app_container_with_token(dir: &Path, token: &str) -> io::Result<Self> {
        Self::bind_in_mode_with_token(dir, true, Some(token.to_string()))
    }

    fn bind_in_mode_with_token(
        dir: &Path,
        app_container: bool,
        token: Option<String>,
    ) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;

        let lock = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join(LOCK_FILE))?;
        match fs2::FileExt::try_lock_exclusive(&lock) {
            Ok(()) => {}
            Err(e) if lock_conflict(&e) => {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "another core server is running",
                ));
            }
            Err(e) => return Err(e),
        }

        let token = match token.or_else(default_token) {
            Some(token) => token,
            None => random_token()?,
        };
        if !is_valid_token(&token) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid core socket token",
            ));
        }
        #[cfg(target_os = "macos")]
        let sock_path = macos_socket_path(&token, true)?;
        #[cfg(target_os = "macos")]
        let name = sock_path
            .as_path()
            .to_fs_name::<GenericFilePath>()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        #[cfg(not(target_os = "macos"))]
        let name_text = format!("sweet-ime-core-{token}");
        #[cfg(not(target_os = "macos"))]
        let name = name_text
            .as_str()
            .to_ns_name::<GenericNamespaced>()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let mut options = ListenerOptions::new().name(name);
        #[cfg(windows)]
        {
            use interprocess::os::windows::local_socket::ListenerOptionsExt;
            options = options.security_descriptor(pipe_security_descriptor(app_container)?);
        }
        #[cfg(unix)]
        {
            options = options.nonblocking(ListenerNonblockingMode::Accept);
        }
        #[cfg(not(windows))]
        let _ = app_container;
        let listener = options.create_sync()?;
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(sock) = macos_socket_path(&token, false) {
                let _ = std::fs::set_permissions(&sock, std::fs::Permissions::from_mode(0o600));
            }
        }
        #[cfg(unix)]
        let (wake_read, wake_write) = create_wakeup_pipe()?;

        let server = std::env::current_exe()?;
        let endpoint = Endpoint { token, server };
        write_endpoint_at(dir, &endpoint)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            listener,
            endpoint,
            _lock: lock,
            #[cfg(unix)]
            wake_read,
            #[cfg(unix)]
            wake_write: Arc::new(wake_write),
        })
    }

    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    pub fn waker(&self) -> ServerWaker {
        ServerWaker {
            #[cfg(unix)]
            wake_write: Arc::clone(&self.wake_write),
            #[cfg(windows)]
            endpoint: self.endpoint.clone(),
        }
    }

    /// The filesystem socket path on platforms that bind Unix domain sockets
    /// in a per-user `0700` directory (macOS). Linux uses abstract namespace
    /// sockets (`None`).
    pub fn socket_path(&self) -> Option<PathBuf> {
        #[cfg(target_os = "macos")]
        {
            macos_socket_path(&self.endpoint.token, false).ok()
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }

    pub fn accept(&self) -> io::Result<Connection> {
        #[cfg(unix)]
        let stream = {
            use std::os::fd::AsFd;
            use std::os::fd::AsRawFd;
            let interprocess::local_socket::Listener::UdSocket(uds) = &self.listener;
            let listener_fd = uds.as_fd().as_raw_fd();
            let wake_fd = self.wake_read.as_raw_fd();
            loop {
                let mut fds = [
                    libc::pollfd {
                        fd: listener_fd,
                        events: libc::POLLIN,
                        revents: 0,
                    },
                    libc::pollfd {
                        fd: wake_fd,
                        events: libc::POLLIN,
                        revents: 0,
                    },
                ];
                let ready = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
                if ready < 0 {
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(err);
                }
                if (fds[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "server shutting down",
                    ));
                }
                match self.listener.accept() {
                    Ok(stream) => break stream,
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                        ) =>
                    {
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        #[cfg(windows)]
        let stream = self.listener.accept()?;
        check_peer(&stream)?;
        #[cfg(target_os = "macos")]
        set_nosigpipe(&stream);
        #[cfg(unix)]
        {
            let _ = stream.set_recv_timeout(Some(READ_TIMEOUT));
            let _ = stream.set_send_timeout(Some(CALL_TIMEOUT));
        }
        Ok(Connection { stream })
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        remove_endpoint_at(&self.dir, &self.endpoint.token);
        if let Some(sock) = self.socket_path() {
            let _ = std::fs::remove_file(sock);
        }
    }
}

pub struct Connection {
    stream: Stream,
}

impl Connection {
    pub fn receive(&mut self) -> io::Result<Request> {
        self.receive_with_timeout(READ_TIMEOUT)
    }

    pub fn receive_with_timeout(&mut self, timeout: Duration) -> io::Result<Request> {
        read_message(&mut self.stream, timeout)
    }

    pub fn receive_raw(&mut self) -> io::Result<Vec<u8>> {
        self.receive_raw_with_timeout(READ_TIMEOUT)
    }

    pub fn receive_raw_with_timeout(&mut self, timeout: Duration) -> io::Result<Vec<u8>> {
        read_raw_message(&mut self.stream, timeout)
    }

    pub fn respond(&mut self, response: &Response) -> io::Result<()> {
        write_message(&mut self.stream, response, CALL_TIMEOUT)?;
        self.finish_response();
        Ok(())
    }

    pub fn respond_raw(&mut self, body: &[u8]) -> io::Result<()> {
        write_raw_message(&mut self.stream, body, CALL_TIMEOUT)?;
        self.finish_response();
        Ok(())
    }

    fn finish_response(&self) {
        #[cfg(windows)]
        {
            // Flush briefly with a bounded deadline so normal clients see the
            // response before close while stalled clients cannot wedge `linger_pool`.
            let _flush_deadline = deadline_after(Duration::from_millis(250));
            let _ = unsafe {
                windows_sys::Win32::Storage::FileSystem::FlushFileBuffers(raw_handle(&self.stream))
            };
            evade_limbo(&self.stream);
        }
    }

    /// Verifies the client's security context. On Windows this must be called
    /// after reading the request frame so `ImpersonateNamedPipeClient` can inspect
    /// the real token rather than a spoofable/dead PID.
    pub fn authenticate_peer(&self) -> io::Result<PeerAuth> {
        #[cfg(windows)]
        {
            authenticate_windows_pipe_peer(self.raw_handle())
        }
        #[cfg(not(windows))]
        {
            Ok(PeerAuth {
                is_app_container: false,
            })
        }
    }

    /// The process at the other end of the pipe, when the platform reports it.
    pub fn peer_pid(&self) -> Option<u32> {
        #[cfg(target_os = "macos")]
        {
            macos_peer_pid(&self.stream)
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            use interprocess::local_socket::traits::StreamCommon;
            let pid = self.stream.peer_creds().ok()?.pid()?;
            u32::try_from(pid).ok()
        }
        #[cfg(windows)]
        {
            use interprocess::local_socket::traits::StreamCommon;
            self.stream.peer_creds().ok()?.pid()
        }
    }

    /// The raw pipe handle, used by `deadline_handle` to cancel pending I/O.
    #[cfg(windows)]
    pub fn raw_handle(&self) -> std::os::windows::io::RawHandle {
        raw_handle(&self.stream)
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        #[cfg(windows)]
        evade_limbo(&self.stream);
    }
}

pub struct Client {
    stream: Stream,
}

impl Client {
    pub fn connect(endpoint: &Endpoint) -> io::Result<Self> {
        Self::connect_inner(endpoint, true)
    }

    /// Like `connect`, but reports why the image check failed so an
    /// AppContainer client can fall back only when the broker cannot be
    /// inspected, never when the image is readable but wrong.
    #[cfg(windows)]
    pub fn connect_checked(endpoint: &Endpoint) -> Result<Self, ConnectError> {
        let stream = open_stream(endpoint).map_err(ConnectError::Io)?;
        check_server_image(&stream, &endpoint.server)?;
        Ok(Self { stream })
    }

    /// An AppContainer host may not be allowed to open the medium-IL broker
    /// process for `check_server_image`. This skips the check; the caller must
    /// only use it after `connect_checked` returned `ImageUnreadable`.
    pub fn connect_app_container(endpoint: &Endpoint) -> io::Result<Self> {
        Self::connect_inner(endpoint, false)
    }

    fn connect_inner(endpoint: &Endpoint, check_image: bool) -> io::Result<Self> {
        let stream = open_stream(endpoint)?;
        #[cfg(windows)]
        if check_image {
            check_server_image(&stream, &endpoint.server).map_err(ConnectError::into_io)?;
        }
        #[cfg(target_os = "macos")]
        set_nosigpipe(&stream);
        #[cfg(unix)]
        {
            let _ = check_image;
            check_server_uid(&stream, &endpoint.server)?;
            let _ = stream.set_recv_timeout(Some(CALL_TIMEOUT));
            let _ = stream.set_send_timeout(Some(CALL_TIMEOUT));
        }
        Ok(Self { stream })
    }

    pub fn connect_file() -> io::Result<Self> {
        Self::connect(&read_endpoint()?)
    }

    /// The raw pipe handle, used by `deadline_handle` to cancel pending I/O.
    #[cfg(windows)]
    pub fn raw_handle(&self) -> std::os::windows::io::RawHandle {
        raw_handle(&self.stream)
    }

    pub fn call(&mut self, request: &Request) -> io::Result<Response> {
        self.call_with_timeout(request, CALL_TIMEOUT)
    }

    pub fn call_with_timeout(
        &mut self,
        request: &Request,
        timeout: Duration,
    ) -> io::Result<Response> {
        write_message(&mut self.stream, request, timeout)?;
        read_message(&mut self.stream, timeout)
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        #[cfg(windows)]
        evade_limbo(&self.stream);
    }
}

#[cfg(windows)]
fn evade_limbo(stream: &Stream) {
    let Stream::NamedPipe(pipe) = stream;
    pipe.inner().assume_flushed();
}

#[cfg(unix)]
fn create_wakeup_pipe() -> io::Result<(std::os::fd::OwnedFd, std::os::fd::OwnedFd)> {
    use std::os::fd::FromRawFd;

    let mut fds = [-1 as libc::c_int; 2];
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let read_fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(fds[0]) };
    let write_fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(fds[1]) };
    for fd in [fds[0], fds[1]] {
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags >= 0 {
            let _ = unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
        }
        let status = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if status >= 0 {
            let _ = unsafe { libc::fcntl(fd, libc::F_SETFL, status | libc::O_NONBLOCK) };
        }
    }
    Ok((read_fd, write_fd))
}

#[cfg(windows)]
fn raw_handle(stream: &Stream) -> std::os::windows::io::RawHandle {
    use std::os::windows::io::{AsHandle, AsRawHandle};
    match stream {
        Stream::NamedPipe(pipe) => pipe.as_handle().as_raw_handle(),
        #[allow(unreachable_patterns)]
        _ => std::ptr::null_mut(),
    }
}

#[cfg(windows)]
fn open_stream(endpoint: &Endpoint) -> io::Result<Stream> {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows_sys::Win32::Foundation::{ERROR_PIPE_BUSY, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_OVERLAPPED, FILE_READ_ATTRIBUTES, FILE_READ_DATA, FILE_SHARE_READ,
        FILE_SHARE_WRITE, FILE_WRITE_ATTRIBUTES, FILE_WRITE_DATA, OPEN_EXISTING,
        SECURITY_IDENTIFICATION, SECURITY_SQOS_PRESENT, SYNCHRONIZE,
    };
    use windows_sys::Win32::System::Pipes::WaitNamedPipeW;

    // Request client read/write rights explicitly without `GENERIC_WRITE`
    // (which includes `FILE_CREATE_PIPE_INSTANCE`), so AppContainer clients
    // work under a least-privilege pipe DACL that forbids creating rogue pipe
    // instances. `SECURITY_IDENTIFICATION` prevents a rogue server from
    // impersonating an elevated client's token.
    const CLIENT_ACCESS: u32 = FILE_READ_DATA
        | FILE_WRITE_DATA
        | FILE_READ_ATTRIBUTES
        | FILE_WRITE_ATTRIBUTES
        | SYNCHRONIZE;
    const CLIENT_FLAGS: u32 =
        FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION;

    if !is_valid_token(&endpoint.token) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid core socket token",
        ));
    }
    let path_text = format!(r"\\.\pipe\sweet-ime-core-{}", endpoint.token);
    let wide = widestring::U16CString::from_str(&path_text)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let handle = unsafe {
            CreateFileW(
                wide.as_ptr(),
                CLIENT_ACCESS,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                CLIENT_FLAGS,
                std::ptr::null_mut(),
            )
        };
        if handle != INVALID_HANDLE_VALUE {
            let owned = unsafe { OwnedHandle::from_raw_handle(handle as _) };
            let pipe =
                interprocess::os::windows::named_pipe::local_socket::Stream::try_from(owned)?;
            return Ok(Stream::NamedPipe(pipe));
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(ERROR_PIPE_BUSY as i32) && Instant::now() < deadline {
            let remaining_ms = deadline
                .saturating_duration_since(Instant::now())
                .as_millis()
                .clamp(1, 1000) as u32;
            unsafe {
                let _ = WaitNamedPipeW(wide.as_ptr(), remaining_ms);
            }
            continue;
        }
        return Err(err);
    }
}

#[cfg(target_os = "macos")]
fn macos_socket_path(token: &str, create_dir: bool) -> io::Result<PathBuf> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};

    if !is_valid_token(token) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid core socket token",
        ));
    }
    let euid = unsafe { libc::geteuid() };
    let file_name = format!("core-{token}");
    let dir = std::env::var_os("TMPDIR")
        .filter(|value| value.as_encoded_bytes().starts_with(b"/"))
        .map(PathBuf::from)
        .map(|base| {
            let trimmed = base.to_string_lossy();
            PathBuf::from(trimmed.trim_end_matches('/')).join("sweet-ime")
        })
        // `sockaddr_un::sun_path` is 104 bytes on macOS (103 + NUL).
        .filter(|candidate| candidate.join(&file_name).as_os_str().len() <= 103)
        .unwrap_or_else(|| PathBuf::from(format!("/tmp/sweet-ime-{euid}")));
    if create_dir && !dir.exists() {
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        let _ = builder.create(&dir);
    }
    let meta = std::fs::symlink_metadata(&dir)?;
    if !meta.file_type().is_dir() || meta.uid() != euid {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "core socket directory has unexpected owner or type",
        ));
    }
    if meta.mode() & 0o077 != 0 {
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(dir.join(file_name))
}

#[cfg(not(windows))]
fn open_stream(endpoint: &Endpoint) -> io::Result<Stream> {
    if !is_valid_token(&endpoint.token) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid core socket token",
        ));
    }
    #[cfg(target_os = "macos")]
    {
        let sock = macos_socket_path(&endpoint.token, false)?;
        let name = sock
            .to_fs_name::<GenericFilePath>()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        Stream::connect(name)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let name_text = format!("sweet-ime-core-{}", endpoint.token);
        let name = name_text
            .as_str()
            .to_ns_name::<GenericNamespaced>()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        Stream::connect(name)
    }
}

/// Generates a random non-zero 64-bit cancellation token so an AppContainer
/// client cannot guess another process's in-flight conversion ID.
pub fn random_cancel_id() -> u64 {
    let mut bytes = [0u8; 8];
    for _ in 0..8 {
        if getrandom::fill(&mut bytes).is_ok() {
            let id = u64::from_ne_bytes(bytes);
            if id != 0 {
                return id;
            }
        }
    }
    static FALLBACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn random_token() -> io::Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e| io::Error::other(e.to_string()))?;
    let mut out = String::with_capacity(32);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    Ok(out)
}

pub fn write_raw_frame<W: Write>(writer: &mut W, body: &[u8]) -> io::Result<()> {
    if body.is_empty() || body.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid core frame length",
        ));
    }
    let mut frame = Vec::with_capacity(4 + body.len());
    frame.extend_from_slice(&(body.len() as u32).to_le_bytes());
    frame.extend_from_slice(body);
    writer.write_all(&frame)?;
    writer.flush()
}

pub fn read_raw_frame<R: Read>(reader: &mut R) -> io::Result<Vec<u8>> {
    let mut head = [0u8; 4];
    reader.read_exact(&mut head)?;
    let len = u32::from_le_bytes(head) as usize;
    if len == 0 || len > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid core frame length",
        ));
    }
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body)?;
    Ok(body)
}

pub fn write_json<W: Write, T: Serialize>(writer: &mut W, value: &T) -> io::Result<()> {
    let body =
        serde_json::to_vec(value).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if body.len() > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "the core request is too large",
        ));
    }
    write_raw_frame(writer, &body)
}

pub fn decode_json<T: for<'de> Deserialize<'de>>(body: &[u8]) -> io::Result<T> {
    serde_json::from_slice(body).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

pub fn read_json<R: Read, T: for<'de> Deserialize<'de>>(reader: &mut R) -> io::Result<T> {
    let body = read_raw_frame(reader)?;
    decode_json(&body)
}

struct DeadlineStream<'a> {
    stream: &'a mut Stream,
    deadline: Instant,
}

impl<'a> DeadlineStream<'a> {
    fn new(stream: &'a mut Stream, timeout: Duration) -> Self {
        Self {
            stream,
            deadline: Instant::now() + timeout,
        }
    }

    fn remaining(&self) -> io::Result<Duration> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            Err(io::Error::new(io::ErrorKind::TimedOut, "core IPC timeout"))
        } else {
            Ok(remaining)
        }
    }
}

impl Read for DeadlineStream<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            let remaining = self.remaining()?;
            #[cfg(unix)]
            {
                let _ = self
                    .stream
                    .set_recv_timeout(Some(remaining.max(Duration::from_millis(1))));
            }
            #[cfg(not(unix))]
            let _ = remaining;
            match self.stream.read(buf) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if Instant::now() >= self.deadline {
                        return Err(io::Error::new(io::ErrorKind::TimedOut, "core read timeout"));
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(e) => return Err(e),
            }
        }
    }
}

impl Write for DeadlineStream<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        loop {
            let remaining = self.remaining()?;
            #[cfg(unix)]
            {
                let _ = self
                    .stream
                    .set_send_timeout(Some(remaining.max(Duration::from_millis(1))));
            }
            #[cfg(not(unix))]
            let _ = remaining;
            #[cfg(target_os = "linux")]
            let result = {
                use std::os::fd::AsRawFd;
                let Stream::UdSocket(uds) = &*self.stream;
                let n = unsafe {
                    libc::send(
                        uds.inner().as_raw_fd(),
                        buf.as_ptr().cast(),
                        buf.len(),
                        libc::MSG_NOSIGNAL,
                    )
                };
                if n >= 0 {
                    Ok(n as usize)
                } else {
                    Err(io::Error::last_os_error())
                }
            };
            #[cfg(not(target_os = "linux"))]
            let result = self.stream.write(buf);
            match result {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if Instant::now() >= self.deadline {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "core write timeout",
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

fn write_raw_message(stream: &mut Stream, body: &[u8], timeout: Duration) -> io::Result<()> {
    let mut wrapped = DeadlineStream::new(stream, timeout);
    write_raw_frame(&mut wrapped, body)
}

fn read_raw_message(stream: &mut Stream, timeout: Duration) -> io::Result<Vec<u8>> {
    let mut wrapped = DeadlineStream::new(stream, timeout);
    read_raw_frame(&mut wrapped)
}

fn write_message<T: Serialize>(
    stream: &mut Stream,
    value: &T,
    timeout: Duration,
) -> io::Result<()> {
    let mut wrapped = DeadlineStream::new(stream, timeout);
    write_json(&mut wrapped, value)
}

fn read_message<T: for<'de> Deserialize<'de>>(
    stream: &mut Stream,
    timeout: Duration,
) -> io::Result<T> {
    let mut wrapped = DeadlineStream::new(stream, timeout);
    read_json(&mut wrapped)
}

/// Whether `pid` belongs to an AppContainer process. `None` means the process
/// could not be inspected (for example, an elevated desktop client from a
/// medium-IL broker); callers must not treat that as an AppContainer.
#[cfg(windows)]
pub use sandbox::is_process_app_container as is_app_container_process;

/// The pipe name is stable per user so an AppContainer TIP (whose
/// `%LOCALAPPDATA%` is redirected) can find it without reading the endpoint
/// file. The DACL and the server image check are the security boundary.
#[cfg(windows)]
pub fn default_token() -> Option<String> {
    use sha2::{Digest, Sha256};

    let sid = current_user_sid().ok()?;
    let mut hasher = Sha256::new();
    hasher.update(b"SweetIME.Core");
    hasher.update(sid.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(32);
    for byte in digest.iter().take(16) {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    Some(out)
}

#[cfg(not(windows))]
pub fn default_token() -> Option<String> {
    None
}
