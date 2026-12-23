//! Client for the v2.0.0 out-of-process core.
//!
//! The TSF still owns the composition UI, but every dictionary/zenz touch
//! goes through this client. If the core is missing, calls return empty
//! results instead of loading a second dictionary in the host app.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use sweet_core_ipc::{Client, CoreOptions, Endpoint, Request, Response};
use sweet_engine::{Conversion, ConverterApi, Options, Segment};

enum Transport {
    Socket(Mutex<Option<Endpoint>>),
    #[cfg(unix)]
    Stdio(Mutex<Option<sweet_core_ipc::UnixStdioClient>>),
}

#[cfg(unix)]
const STDIO_STARTUP_TIMEOUT: Duration = Duration::from_secs(10);
#[cfg(unix)]
const STDIO_CALL_TIMEOUT: Duration = Duration::from_secs(6);

enum CancelTarget {
    Socket(Endpoint),
    #[cfg(unix)]
    Stdio(sweet_core_ipc::UnixStdioCanceller),
}

impl CancelTarget {
    fn send_cancel(&self, id: u64) {
        match self {
            Self::Socket(endpoint) => {
                if let Ok(mut client) = RemoteConverter::connect(endpoint) {
                    let _ = RemoteConverter::call_with_timeout(
                        &mut client,
                        &Request::Cancel { id },
                        Duration::from_secs(1),
                    );
                }
            }
            #[cfg(unix)]
            Self::Stdio(canceller) => {
                let _ = canceller.cancel(id);
            }
        }
    }
}

struct CancelTask {
    id: u64,
    cancel: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    target: CancelTarget,
}

fn run_cancel_task(task: CancelTask) {
    if sweet_engine::cancel::wait_until(&task.cancel, &task.done) {
        task.target.send_cancel(task.id);
    }
}

#[derive(Default)]
struct WatcherState {
    task: Option<CancelTask>,
    busy: bool,
    stop: bool,
}

struct CancelWatcher {
    state: Arc<(Mutex<WatcherState>, Condvar)>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl CancelWatcher {
    fn new() -> Self {
        Self {
            state: Arc::new((Mutex::new(WatcherState::default()), Condvar::new())),
            worker: Mutex::new(None),
        }
    }

    fn ensure_started(&self) -> bool {
        let mut worker = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        if worker.is_some() {
            return true;
        }
        let shared = Arc::clone(&self.state);
        *worker = std::thread::Builder::new()
            .name("sweet-core-cancel".into())
            .spawn(move || {
                let (lock, cv) = &*shared;
                loop {
                    let task = {
                        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(task) = state.task.take() {
                                state.busy = true;
                                break task;
                            }
                            if state.stop {
                                return;
                            }
                            state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    run_cancel_task(task);
                    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                    state.busy = false;
                }
            })
            .ok();
        worker.is_some()
    }

    fn arm(&self, id: u64, cancel: Arc<AtomicBool>, target: CancelTarget) -> CancelGuard {
        let done = Arc::new(AtomicBool::new(false));
        let task = CancelTask {
            id,
            cancel,
            done: Arc::clone(&done),
            target,
        };
        let started = self.ensure_started();
        let (lock, cv) = &*self.state;
        let fallback = {
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            if started && !state.stop && !state.busy && state.task.is_none() {
                state.task = Some(task);
                cv.notify_one();
                None
            } else {
                Some(task)
            }
        };
        if let Some(task) = fallback {
            let _ = std::thread::Builder::new()
                .name("sweet-core-cancel-once".into())
                .spawn(move || run_cancel_task(task));
        }
        CancelGuard { done }
    }
}

impl Drop for CancelWatcher {
    fn drop(&mut self) {
        let (lock, cv) = &*self.state;
        {
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            state.stop = true;
            if let Some(task) = state.task.take() {
                task.done.store(true, Ordering::Release);
            }
            cv.notify_all();
        }
        sweet_engine::cancel::wake();
        if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

struct CancelGuard {
    done: Arc<AtomicBool>,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        sweet_engine::cancel::wake();
    }
}

/// How a Linux or macOS input method runs the conversion core, from
/// `SWEET_IME_CORE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreMode {
    /// A private sandboxed server when one is installed, otherwise in the
    /// input method's process (the default).
    Auto,
    /// Always in the input method's process (`inproc`, `local`).
    InProcess,
    /// Only a server: a private sandboxed child (`remote`, `sandbox`, `wai`,
    /// `stdio`) or the shared per-user socket (`serve`, `socket`).
    Server { shared_socket: bool },
}

/// Where [`CoreMode::connect`] says to convert.
pub enum CoreChoice {
    Server(RemoteConverter),
    /// Load the dictionary in this process.
    InProcess,
    /// The mode requires a server that could not be started.
    Unavailable,
}

impl CoreMode {
    pub fn from_env() -> Self {
        std::env::var("SWEET_IME_CORE").map_or(Self::Auto, |value| Self::parse(&value))
    }

    pub fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "inproc" | "local" => Self::InProcess,
            "remote" | "sandbox" | "wai" | "stdio" => Self::Server {
                shared_socket: false,
            },
            "serve" | "socket" => Self::Server {
                shared_socket: true,
            },
            _ => Self::Auto,
        }
    }

    /// Starts the server this mode asks for. `server` finds the
    /// `sweet-core-server` executable; `dict` is the dictionary it opens.
    pub fn connect(
        self,
        server: impl FnOnce() -> Option<PathBuf>,
        dict: Option<PathBuf>,
    ) -> CoreChoice {
        let shared_socket = match self {
            Self::InProcess => return CoreChoice::InProcess,
            Self::Auto => false,
            Self::Server { shared_socket } => shared_socket,
        };
        if let Some(server) = server() {
            let remote = if shared_socket {
                RemoteConverter::with_server_and_dict(server, dict)
            } else {
                RemoteConverter::with_stdio_server(server, dict)
            };
            if remote.is_available() {
                return CoreChoice::Server(remote);
            }
        }
        if self == Self::Auto {
            CoreChoice::InProcess
        } else {
            CoreChoice::Unavailable
        }
    }
}

/// The remote core used by the TSF when `SWEET_IME_CORE=remote` (medium-IL
/// core) or `wai` (medium-IL broker + AppContainer core), and by Linux/macOS
/// frontends over a private `--stdio` `socketpair`.
pub struct RemoteConverter {
    transport: Transport,
    cancel_watcher: CancelWatcher,
    server_path: PathBuf,
    dict_path: Option<PathBuf>,
    last_options: Mutex<Option<CoreOptions>>,
    reranker: AtomicBool,
    english_words: AtomicBool,
    available: AtomicBool,
}

/// The protocol version the client and server share. An installed update can
/// leave the previous core running, so the client replaces it on first use.
const CORE_VERSION: &str = env!("CARGO_PKG_VERSION");

impl RemoteConverter {
    pub fn new() -> Self {
        Self::with_server_path(server_path())
    }

    /// The TSF passes the installed server path; it is next to the core DLL,
    /// not next to the host application that loaded the DLL.
    pub fn with_server_path(server_path: PathBuf) -> Self {
        Self::with_server_and_dict(server_path, None)
    }

    /// Like [`Self::with_server_path`], also forwarding `--dict <path>` when
    /// spawning the server in shared listening-socket (`--serve`) mode.
    pub fn with_server_and_dict(server_path: PathBuf, dict_path: Option<PathBuf>) -> Self {
        let converter = Self {
            transport: Transport::Socket(Mutex::new(None)),
            cancel_watcher: CancelWatcher::new(),
            server_path,
            dict_path,
            last_options: Mutex::new(None),
            reranker: AtomicBool::new(false),
            english_words: AtomicBool::new(true),
            available: AtomicBool::new(false),
        };
        converter.initialize();
        converter
    }

    /// Spawns a private sandboxed `sweet-core-server --stdio` child over an
    /// unnamed `AF_UNIX` `socketpair` on Unix (zero listening socket, full
    /// network denial in seccomp/Seatbelt, persistent low-latency transport).
    /// On Windows, falls back to [`Self::with_server_and_dict`].
    pub fn with_stdio_server(server_path: PathBuf, dict_path: Option<PathBuf>) -> Self {
        #[cfg(unix)]
        {
            let converter = Self {
                transport: Transport::Stdio(Mutex::new(None)),
                cancel_watcher: CancelWatcher::new(),
                server_path,
                dict_path,
                last_options: Mutex::new(None),
                reranker: AtomicBool::new(false),
                english_words: AtomicBool::new(true),
                available: AtomicBool::new(false),
            };
            converter.initialize();
            converter
        }
        #[cfg(not(unix))]
        {
            Self::with_server_and_dict(server_path, dict_path)
        }
    }

    fn initialize(&self) {
        let Some(Response::Status {
            reranker,
            version,
            english_words,
        }) = self.request(&Request::Hello)
        else {
            return;
        };
        if version != CORE_VERSION && !is_app_container() && !is_elevated() {
            // The DLLs were updated while the old core kept running. Stop it
            // and start the matching one; a WAI host cannot spawn the broker,
            // and an elevated host must not start an administrator-rights core.
            self.restart_stale_core();
            if let Some(Response::Status {
                reranker,
                english_words,
                ..
            }) = self.request(&Request::Hello)
            {
                self.reranker.store(reranker, Ordering::Relaxed);
                if let Some(en) = english_words {
                    self.english_words.store(en, Ordering::Relaxed);
                }
                self.available.store(true, Ordering::Relaxed);
            }
            return;
        }
        self.reranker.store(reranker, Ordering::Relaxed);
        if let Some(en) = english_words {
            self.english_words.store(en, Ordering::Relaxed);
        }
        self.available.store(true, Ordering::Relaxed);
    }

    fn restart_stale_core(&self) {
        let _ = self.request(&Request::Shutdown);
        match &self.transport {
            Transport::Socket(endpoint_lock) => {
                if let Some(endpoint) = self.current_endpoint() {
                    // The installer waits for the same pipe; wait here too so the
                    // replacement can take the lock and pipe name.
                    let deadline = Instant::now() + Duration::from_secs(3);
                    while Instant::now() < deadline {
                        if Client::connect(&endpoint).is_err() {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                }
                *endpoint_lock.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            #[cfg(unix)]
            Transport::Stdio(client_lock) => {
                *client_lock.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
        }
    }

    pub fn is_available(&self) -> bool {
        self.available.load(Ordering::Relaxed)
    }

    /// On Windows the name is derived from the user SID, so an AppContainer
    /// client can connect without reading the medium-IL endpoint file.
    ///
    /// Always pins `server` to our trusted `self.server_path` so a tampered
    /// `core-endpoint.json` cannot redirect the server image check.
    fn current_endpoint(&self) -> Option<Endpoint> {
        if let Some(token) = sweet_core_ipc::default_token() {
            return Some(Endpoint {
                token,
                server: self.server_path.clone(),
            });
        }
        let mut endpoint = sweet_core_ipc::read_endpoint().ok()?;
        endpoint.server = self.server_path.clone();
        Some(endpoint)
    }

    /// One request with a hard timeout. The broker gives up after
    /// `CALL_TIMEOUT`; this is slightly longer so the broker's error arrives
    /// before the client cancels the pipe.
    fn call(client: &mut Client, request: &Request) -> io::Result<Response> {
        Self::call_with_timeout(client, request, Duration::from_secs(6))
    }

    fn call_with_timeout(
        client: &mut Client,
        request: &Request,
        timeout: Duration,
    ) -> io::Result<Response> {
        #[cfg(windows)]
        let _deadline = sweet_core_ipc::deadline_handle(client.raw_handle(), timeout);
        client.call_with_timeout(request, timeout)
    }

    /// AppContainer hosts may not be allowed to inspect the medium-IL pipe
    /// server's image; fall back to the pipe DACL only when the image is
    /// unreadable. A readable but mismatched image must not fall back.
    fn connect(endpoint: &Endpoint) -> io::Result<Client> {
        #[cfg(windows)]
        {
            use sweet_core_ipc::ConnectError;
            match Client::connect_checked(endpoint) {
                Ok(client) => Ok(client),
                Err(ConnectError::ImageUnreadable(_)) if is_app_container() => {
                    Client::connect_app_container(endpoint)
                }
                Err(error) => Err(error.into_io()),
            }
        }
        #[cfg(not(windows))]
        {
            Client::connect(endpoint)
        }
    }

    /// Asks the core to exit. Used by the prototype tests; the installed
    /// server normally runs until the user signs out.
    pub fn shutdown(&self) {
        let _ = self.request(&Request::Shutdown);
    }

    fn request(&self, request: &Request) -> Option<Response> {
        self.request_cancellable(request, None)
    }

    fn request_cancellable(
        &self,
        request: &Request,
        cancel: Option<(u64, Arc<AtomicBool>)>,
    ) -> Option<Response> {
        let response = match &self.transport {
            Transport::Socket(endpoint_lock) => self.request_socket(endpoint_lock, request, cancel),
            #[cfg(unix)]
            Transport::Stdio(client_lock) => self.request_stdio(client_lock, request, cancel),
        };
        if let Some(Response::Status {
            reranker,
            english_words,
            ..
        }) = &response
        {
            self.reranker.store(*reranker, Ordering::Relaxed);
            if let Some(en) = english_words {
                self.english_words.store(*en, Ordering::Relaxed);
            }
        }
        response
    }

    fn saved_options(&self) -> Option<CoreOptions> {
        *self.last_options.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(unix)]
    fn request_stdio(
        &self,
        client_lock: &Mutex<Option<sweet_core_ipc::UnixStdioClient>>,
        request: &Request,
        cancel: Option<(u64, Arc<AtomicBool>)>,
    ) -> Option<Response> {
        let mut guard = client_lock.lock().unwrap_or_else(|e| e.into_inner());
        let shutdown = matches!(request, Request::Shutdown);
        if let Some(client) = guard.as_mut() {
            let _cancel_guard = cancel.as_ref().map(|(id, flag)| {
                self.cancel_watcher.arm(
                    *id,
                    Arc::clone(flag),
                    CancelTarget::Stdio(client.canceller()),
                )
            });
            if let Ok(response) = client.call(request) {
                if shutdown {
                    *guard = None;
                    self.available.store(false, Ordering::Relaxed);
                } else {
                    self.available.store(true, Ordering::Relaxed);
                }
                return Some(response);
            }
            *guard = None;
        }
        self.available.store(false, Ordering::Relaxed);
        if shutdown
            || cancel
                .as_ref()
                .is_some_and(|(_, flag)| flag.load(Ordering::Acquire))
        {
            return None;
        }
        let mut child = sweet_core_ipc::UnixStdioClient::spawn(
            &self.server_path,
            self.dict_path.as_deref(),
            STDIO_STARTUP_TIMEOUT,
        )
        .ok()?;
        if let Some(opts) = self.saved_options()
            && !matches!(request, Request::ApplyOptions(_))
        {
            let _ = child.call(&Request::ApplyOptions(opts));
        }
        let _cancel_guard = cancel.as_ref().map(|(id, flag)| {
            self.cancel_watcher.arm(
                *id,
                Arc::clone(flag),
                CancelTarget::Stdio(child.canceller()),
            )
        });
        let response = child.call(request).ok()?;
        let _ = child.set_timeout(STDIO_CALL_TIMEOUT);
        *guard = Some(child);
        self.available.store(true, Ordering::Relaxed);
        Some(response)
    }

    fn call_endpoint(
        &self,
        endpoint: &Endpoint,
        request: &Request,
        cancel: Option<&(u64, Arc<AtomicBool>)>,
    ) -> io::Result<Response> {
        let mut client = Self::connect(endpoint)?;
        let _cancel_guard = cancel.map(|(id, flag)| {
            self.cancel_watcher.arm(
                *id,
                Arc::clone(flag),
                CancelTarget::Socket(endpoint.clone()),
            )
        });
        Self::call(&mut client, request)
    }

    fn request_socket(
        &self,
        endpoint_lock: &Mutex<Option<Endpoint>>,
        request: &Request,
        cancel: Option<(u64, Arc<AtomicBool>)>,
    ) -> Option<Response> {
        let mut last_error: Option<io::Error> = None;
        let cached = endpoint_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(current) = cached.as_ref() {
            match self.call_endpoint(current, request, cancel.as_ref()) {
                Ok(response) => {
                    self.available.store(true, Ordering::Relaxed);
                    return Some(response);
                }
                Err(error) => last_error = Some(error),
            }
        }
        if cancel
            .as_ref()
            .is_some_and(|(_, flag)| flag.load(Ordering::Acquire))
        {
            return None;
        }
        let refreshed = self.current_endpoint();
        *endpoint_lock.lock().unwrap_or_else(|e| e.into_inner()) = refreshed.clone();
        if let Some(current) = refreshed.as_ref()
            && Some(current) != cached.as_ref()
        {
            match self.call_endpoint(current, request, cancel.as_ref()) {
                Ok(response) => {
                    self.available.store(true, Ordering::Relaxed);
                    return Some(response);
                }
                Err(error) => last_error = Some(error),
            }
        }
        self.available.store(false, Ordering::Relaxed);
        if matches!(request, Request::Shutdown)
            || cancel
                .as_ref()
                .is_some_and(|(_, flag)| flag.load(Ordering::Acquire))
            || last_error.as_ref().is_some_and(|error| {
                matches!(
                    error.kind(),
                    io::ErrorKind::PermissionDenied | io::ErrorKind::TimedOut
                )
            })
        {
            return None;
        }
        // Starting the core from an elevated host would give the dictionary
        // parser administrator rights. The login task starts it at medium IL;
        // an elevated app waits for that core instead of spawning its own.
        if is_app_container()
            || is_elevated()
            || !spawn_server(&self.server_path, self.dict_path.as_deref())
        {
            return None;
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if cancel
                .as_ref()
                .is_some_and(|(_, flag)| flag.load(Ordering::Acquire))
            {
                return None;
            }
            if let Some(found) = self.current_endpoint() {
                if let Some(opts) = self.saved_options()
                    && !matches!(request, Request::ApplyOptions(_))
                {
                    let _ = self.call_endpoint(&found, &Request::ApplyOptions(opts), None);
                }
                if let Ok(response) = self.call_endpoint(&found, request, cancel.as_ref()) {
                    *endpoint_lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(found);
                    self.available.store(true, Ordering::Relaxed);
                    return Some(response);
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        None
    }
}

impl Default for RemoteConverter {
    fn default() -> Self {
        Self::new()
    }
}

impl ConverterApi for RemoteConverter {
    fn convert(&self, text: &str, boundaries: &[usize], n: usize) -> Vec<Conversion> {
        match self.request(&Request::Convert {
            text: text.to_string(),
            boundaries: boundaries.to_vec(),
            n,
        }) {
            Some(Response::Conversions(items)) => items,
            _ => Vec::new(),
        }
    }

    fn convert_best(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
    ) -> Vec<Conversion> {
        match self.request(&Request::ConvertBest {
            text: text.to_string(),
            boundaries: boundaries.to_vec(),
            left_context: left_context.to_string(),
            cancel_id: None,
        }) {
            Some(Response::Conversions(items)) => items,
            _ => Vec::new(),
        }
    }

    fn convert_best_while(
        &self,
        text: &str,
        boundaries: &[usize],
        left_context: &str,
        still_needed: &dyn Fn() -> bool,
    ) -> Vec<Conversion> {
        if !still_needed() {
            return Vec::new();
        }
        let cancel = sweet_engine::cancel::current();
        if cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return Vec::new();
        }
        let cancel_id = cancel.as_ref().map(|_| sweet_core_ipc::random_cancel_id());
        let request = Request::ConvertBest {
            text: text.to_string(),
            boundaries: boundaries.to_vec(),
            left_context: left_context.to_string(),
            cancel_id,
        };
        let response = match (cancel_id, cancel.as_ref()) {
            (Some(id), Some(flag)) => {
                self.request_cancellable(&request, Some((id, Arc::clone(flag))))
            }
            _ => self.request(&request),
        };
        if !still_needed()
            || cancel
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return Vec::new();
        }
        match response {
            Some(Response::Conversions(items)) => items,
            _ => Vec::new(),
        }
    }

    fn bunsetsu(&self, c: &Conversion) -> Vec<Segment> {
        match self.request(&Request::Bunsetsu {
            conversion: c.clone(),
        }) {
            Some(Response::Segments(items)) => items,
            _ => Vec::new(),
        }
    }

    fn segment_candidates(&self, reading: &str, n: usize) -> Vec<String> {
        match self.request(&Request::SegmentCandidates {
            reading: reading.to_string(),
            n,
        }) {
            Some(Response::Strings(items)) => items,
            _ => Vec::new(),
        }
    }

    fn append_exact_candidates(&self, reading: &str, candidates: &mut Vec<String>) {
        if let Some(Response::Strings(items)) = self.request(&Request::AppendExactCandidates {
            reading: reading.to_string(),
            candidates: candidates.clone(),
        }) {
            *candidates = items;
        }
    }

    fn convert_with_suspicious_spans(
        &self,
        text: &str,
        min_step_cost: i32,
    ) -> (Option<Conversion>, Vec<(usize, usize)>) {
        let (conversion, spans, _) =
            self.convert_with_suspicious_spans_in_context(text, "", min_step_cost);
        (conversion, spans)
    }

    fn convert_with_suspicious_spans_in_context(
        &self,
        text: &str,
        left_context: &str,
        min_step_cost: i32,
    ) -> (Option<Conversion>, Vec<(usize, usize)>, bool) {
        match self.request(&Request::ConvertWithSpans {
            text: text.to_string(),
            left_context: left_context.to_string(),
            min_step_cost,
        }) {
            Some(Response::ConversionWithSpans(conversion, spans)) => (conversion, spans, true),
            _ => (None, Vec::new(), false),
        }
    }

    fn convert_live_step(
        &self,
        text: &str,
        left_context: &str,
        min_step_cost: i32,
        suggest_limit: usize,
        min_tail_chars: usize,
    ) -> (
        Option<Conversion>,
        Vec<(usize, usize)>,
        Option<Vec<String>>,
        bool,
    ) {
        match self.request(&Request::LiveStep {
            text: text.to_string(),
            left_context: left_context.to_string(),
            min_step_cost,
            suggest_limit,
            min_tail_chars,
        }) {
            Some(Response::LiveStep {
                conversion,
                spans,
                predictions,
            }) => (conversion, spans, predictions, true),
            _ => (None, Vec::new(), None, false),
        }
    }

    fn predict_with_conversion(
        &self,
        text: &str,
        n: usize,
        best: Option<&Conversion>,
        min_tail_chars: usize,
    ) -> Vec<String> {
        match self.request(&Request::PredictWithConversion {
            text: text.to_string(),
            n,
            best: best.cloned(),
            min_tail_chars,
        }) {
            Some(Response::Strings(items)) => items,
            _ => Vec::new(),
        }
    }

    fn abbreviations(&self, reading: &str) -> Vec<String> {
        match self.request(&Request::Abbreviations {
            reading: reading.to_string(),
        }) {
            Some(Response::Strings(items)) => items,
            _ => Vec::new(),
        }
    }

    fn english_words_enabled(&self) -> bool {
        self.available.load(Ordering::Relaxed) && self.english_words.load(Ordering::Relaxed)
    }

    fn loanword_for(&self, word: &str) -> Option<String> {
        match self.request(&Request::LoanwordFor {
            word: word.to_string(),
        }) {
            Some(Response::OptionalString(value)) => value,
            _ => None,
        }
    }

    fn note_typed_word(&self, reading: &str, word: &str) {
        let _ = self.request(&Request::NoteTypedWord {
            reading: reading.to_string(),
            word: word.to_string(),
        });
    }

    fn typo_cost(&self, reading: &str) -> i32 {
        self.typo_costs(&[reading.to_string()])
            .first()
            .copied()
            .unwrap_or(0)
    }

    fn typo_costs(&self, readings: &[String]) -> Vec<i32> {
        match self.request(&Request::TypoCosts {
            readings: readings.to_vec(),
            budget_ms: None,
        }) {
            Some(Response::Costs(costs)) => costs,
            _ => Vec::new(),
        }
    }

    fn typo_choose(
        &self,
        typed: &str,
        readings: &[String],
        penalties: &[i32],
        min_gains: &[i64],
        budget: Duration,
    ) -> Option<(usize, i64)> {
        let mut all = Vec::with_capacity(readings.len() + 1);
        all.push(typed.to_string());
        all.extend(readings.iter().cloned());
        let budget_ms = (!budget.is_zero())
            .then(|| u32::try_from(budget.as_millis().clamp(1, u32::MAX as u128)).unwrap_or(1));
        let request = Request::TypoCosts {
            readings: all,
            budget_ms,
        };
        let costs = match self.request(&request) {
            Some(Response::Costs(costs)) => costs,
            _ => return None,
        };
        if costs.is_empty() {
            return None;
        }
        let base = costs[0];
        let scored = readings.len().min(costs.len().saturating_sub(1));
        let mut best = None;
        let mut best_gain = i64::MIN;
        for index in 0..scored {
            let gain = i64::from(base)
                - i64::from(costs[index + 1])
                - i64::from(penalties.get(index).copied().unwrap_or(0));
            if gain > min_gains.get(index).copied().unwrap_or(i64::MAX) && gain > best_gain {
                best_gain = gain;
                best = Some((index, gain));
            }
        }
        best
    }

    fn suspicious_kana_spans(&self, text: &str, min_step_cost: i32) -> Vec<(usize, usize)> {
        match self.request(&Request::SuspiciousKanaSpans {
            text: text.to_string(),
            min_step_cost,
        }) {
            Some(Response::Spans(spans)) => spans,
            _ => Vec::new(),
        }
    }

    fn learn(&self, reading: &str, surface: &str) {
        let _ = self.request(&Request::Learn {
            reading: reading.to_string(),
            surface: surface.to_string(),
        });
    }

    fn apply_options(&self, options: &Options) {
        let core = CoreOptions::from_options(options);
        *self.last_options.lock().unwrap_or_else(|e| e.into_inner()) = Some(core);
        self.english_words
            .store(options.english_words, Ordering::Relaxed);
        let _ = self.request(&Request::ApplyOptions(core));
    }

    fn has_reranker(&self) -> bool {
        self.reranker.load(Ordering::Relaxed)
    }

    fn release_memory(&self) {
        let _ = self.request(&Request::ReleaseMemory);
    }
}

fn server_path() -> PathBuf {
    if let Some(path) = std::env::var_os("SWEET_IME_CORE_SERVER") {
        return PathBuf::from(path);
    }
    let wai = std::env::var("SWEET_IME_CORE").is_ok_and(|value| value.eq_ignore_ascii_case("wai"));
    let name = if cfg!(windows) && wai {
        "sweet-core-broker.exe"
    } else if cfg!(windows) {
        "sweet-core-server.exe"
    } else {
        "sweet-core-server"
    };
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return candidate;
        }
    }
    sweet_engine::paths::data_dir()
        .map(|dir| dir.join(name))
        .unwrap_or_else(|| PathBuf::from(name))
}

fn spawn_server(path: &Path, dict: Option<&Path>) -> bool {
    if !path.is_file() {
        return false;
    }
    let mut command = std::process::Command::new(path);
    command.arg("--serve");
    if let Some(dict_path) = dict {
        command.arg("--dict").arg(dict_path);
    }
    command.stdin(std::process::Stdio::null());
    command.stdout(std::process::Stdio::null());
    command.stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    match command.spawn() {
        Ok(mut child) => {
            #[cfg(unix)]
            let _ = std::thread::Builder::new()
                .name("sweet-core-reap".into())
                .spawn(move || {
                    let _ = child.wait();
                });
            #[cfg(not(unix))]
            let _ = &mut child;
            true
        }
        Err(_) => false,
    }
}

/// Whether the current process is running inside a Windows AppContainer.
pub use sweet_core_ipc::sandbox::is_current_process_app_container as is_app_container;

/// Whether this process runs with an elevated administrator token. An
/// elevated host must not start the core itself; it waits for the medium-IL
/// core started at sign-in.
pub use sweet_core_ipc::sandbox::is_current_process_elevated as is_elevated;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn core_mode_reads_the_environment_names() {
        assert_eq!(CoreMode::parse(""), CoreMode::Auto);
        assert_eq!(CoreMode::parse("unknown"), CoreMode::Auto);
        assert_eq!(CoreMode::parse(" InProc "), CoreMode::InProcess);
        assert_eq!(CoreMode::parse("local"), CoreMode::InProcess);
        for name in ["remote", "sandbox", "wai", "stdio"] {
            assert_eq!(
                CoreMode::parse(name),
                CoreMode::Server {
                    shared_socket: false
                }
            );
        }
        for name in ["serve", "SOCKET"] {
            assert_eq!(
                CoreMode::parse(name),
                CoreMode::Server {
                    shared_socket: true
                }
            );
        }
    }

    #[test]
    fn core_mode_without_a_server_falls_back_only_when_automatic() {
        let choice = |mode: CoreMode| mode.connect(|| None, None);
        assert!(matches!(choice(CoreMode::Auto), CoreChoice::InProcess));
        assert!(matches!(choice(CoreMode::InProcess), CoreChoice::InProcess));
        assert!(matches!(
            choice(CoreMode::Server {
                shared_socket: false
            }),
            CoreChoice::Unavailable
        ));
    }

    #[test]
    fn convert_best_while_sends_cancel_over_ipc() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "sweet-core-client-cancel-{}-{nanos}",
            std::process::id()
        ));
        let server = sweet_core_ipc::Server::bind_in_with_token(&dir, "test-cancel").unwrap();
        let endpoint = server.endpoint().clone();
        let (started_tx, started_rx) = mpsc::channel::<u64>();
        let (cancelled_tx, cancelled_rx) = mpsc::channel::<u64>();

        let server_thread = std::thread::spawn(move || {
            // 1. Accept ConvertBest and pause until Cancel arrives.
            let mut conv_conn = server.accept().unwrap();
            let req = conv_conn.receive().unwrap();
            let expected_id = match req {
                Request::ConvertBest {
                    cancel_id: Some(id),
                    ..
                } => id,
                other => panic!("expected cancellable ConvertBest, got {other:?}"),
            };
            started_tx.send(expected_id).unwrap();

            // 2. Accept the out-of-band Cancel request on a second connection.
            let mut cancel_conn = server.accept().unwrap();
            match cancel_conn.receive().unwrap() {
                Request::Cancel { id } => {
                    assert_eq!(id, expected_id);
                    cancel_conn.respond(&Response::Ok).unwrap();
                    cancelled_tx.send(id).unwrap();
                }
                other => panic!("expected Cancel, got {other:?}"),
            }

            // 3. Respond to the cancelled ConvertBest with empty conversions.
            conv_conn
                .respond(&Response::Conversions(Vec::new()))
                .unwrap();
        });

        let converter = RemoteConverter {
            transport: Transport::Socket(Mutex::new(Some(endpoint))),
            cancel_watcher: CancelWatcher::new(),
            server_path: std::env::current_exe().unwrap(),
            dict_path: None,
            last_options: Mutex::new(None),
            reranker: AtomicBool::new(true),
            english_words: AtomicBool::new(true),
            available: AtomicBool::new(true),
        };

        let flag = Arc::new(AtomicBool::new(false));
        let trigger_flag = Arc::clone(&flag);
        let trigger = std::thread::spawn(move || {
            let id = started_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("ConvertBest did not reach server");
            assert_ne!(id, 0);
            sweet_engine::cancel::signal(&trigger_flag);
            id
        });

        let start = Instant::now();
        let result = sweet_engine::cancel::with_flag(&flag, || {
            converter.convert_best_while("かな", &[], "", &|| !flag.load(Ordering::Acquire))
        });
        assert!(result.is_empty());
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "cancellation took too long: {:?}",
            start.elapsed()
        );

        let sent_id = trigger.join().unwrap();
        let recv_id = cancelled_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("server did not receive Cancel");
        assert_eq!(sent_id, recv_id);

        server_thread.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shutdown_does_not_spawn_server_when_offline() {
        let marker = std::env::temp_dir().join(format!(
            "sweet-core-client-no-spawn-{}.flag",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&marker);
        let dead_server = std::env::temp_dir().join(format!(
            "sweet-core-client-missing-server-{}.exe",
            std::process::id()
        ));
        let converter = RemoteConverter {
            transport: Transport::Socket(Mutex::new(Some(Endpoint {
                token: format!("missing-{}", std::process::id()),
                server: dead_server.clone(),
            }))),
            cancel_watcher: CancelWatcher::new(),
            server_path: dead_server,
            dict_path: None,
            last_options: Mutex::new(None),
            reranker: AtomicBool::new(false),
            english_words: AtomicBool::new(true),
            available: AtomicBool::new(false),
        };
        let opts = Options::default();
        converter.apply_options(&opts);
        assert!(converter.saved_options().is_some());
        converter.shutdown();
        assert!(!marker.exists());
    }

    #[test]
    fn live_step_convert_with_context_and_cached_english_words_round_trip() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "sweet-core-client-livestep-{}-{nanos}",
            std::process::id()
        ));
        let server = sweet_core_ipc::Server::bind_in_with_token(&dir, "test-livestep").unwrap();
        let endpoint = server.endpoint().clone();

        let server_thread = std::thread::spawn(move || {
            let mut hello = server.accept().unwrap();
            assert!(matches!(hello.receive().unwrap(), Request::Hello));
            hello
                .respond(&Response::Status {
                    reranker: true,
                    version: CORE_VERSION.to_string(),
                    english_words: Some(false),
                })
                .unwrap();

            let mut spans_conn = server.accept().unwrap();
            match spans_conn.receive().unwrap() {
                Request::ConvertWithSpans {
                    text,
                    left_context,
                    min_step_cost,
                } => {
                    assert_eq!(text, "かな");
                    assert_eq!(left_context, "文脈");
                    assert_eq!(min_step_cost, 3800);
                }
                other => panic!("expected ConvertWithSpans, got {other:?}"),
            }
            spans_conn
                .respond(&Response::ConversionWithSpans(None, vec![(0, 3)]))
                .unwrap();

            let mut live_conn = server.accept().unwrap();
            match live_conn.receive().unwrap() {
                Request::LiveStep {
                    text,
                    left_context,
                    min_step_cost,
                    suggest_limit,
                    min_tail_chars,
                } => {
                    assert_eq!(text, "きょうは");
                    assert_eq!(left_context, "あした");
                    assert_eq!(min_step_cost, 4800);
                    assert_eq!(suggest_limit, 5);
                    assert_eq!(min_tail_chars, 2);
                }
                other => panic!("expected LiveStep, got {other:?}"),
            }
            live_conn
                .respond(&Response::LiveStep {
                    conversion: None,
                    spans: Vec::new(),
                    predictions: Some(vec!["今日は".into()]),
                })
                .unwrap();
        });

        let converter = RemoteConverter {
            transport: Transport::Socket(Mutex::new(Some(endpoint))),
            cancel_watcher: CancelWatcher::new(),
            server_path: std::env::current_exe().unwrap(),
            dict_path: None,
            last_options: Mutex::new(None),
            reranker: AtomicBool::new(false),
            english_words: AtomicBool::new(true),
            available: AtomicBool::new(false),
        };
        converter.initialize();
        assert!(converter.is_available());
        assert!(converter.has_reranker());
        assert!(!converter.english_words_enabled());

        let (conv, spans, applied) =
            converter.convert_with_suspicious_spans_in_context("かな", "文脈", 3800);
        assert!(conv.is_none());
        assert_eq!(spans, vec![(0, 3)]);
        assert!(applied);

        let (conv, spans, preds, applied) =
            converter.convert_live_step("きょうは", "あした", 4800, 5, 2);
        assert!(conv.is_none());
        assert!(spans.is_empty());
        assert_eq!(preds, Some(vec!["今日は".to_string()]));
        assert!(applied);

        server_thread.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
