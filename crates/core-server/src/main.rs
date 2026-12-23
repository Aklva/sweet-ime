//! The v2.0.0 out-of-process core: dictionary, user data and zenz live here,
//! so the TSF client only sends requests and renders the results.
//!
//! `sweet-core-server --serve` binds the per-user local socket described in
//! `sweet-core-ipc`. `--stdio` is the maximally isolated mode: on Windows the
//! broker launches this process in an AppContainer, and on Linux/macOS the
//! frontend spawns it over a private `socketpair` with all network/socket
//! syscalls denied.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sweet_core_ipc::sandbox::{self, SandboxPaths};

use sweet_core_ipc::{
    CALL_TIMEOUT, Client, Connection, Endpoint, READ_TIMEOUT, Request, RequestQueue, Response,
    Server, deadline_after, default_token, read_endpoint, read_json, write_json,
};
use sweet_engine::{Converter, ConverterApi, Dictionary, Options, paths};

fn require_path_arg(args: &mut impl Iterator<Item = String>, flag: &str) -> PathBuf {
    let Some(val) = args.next() else {
        log(&format!("missing value after {flag}"));
        std::process::exit(2);
    };
    PathBuf::from(val)
}

fn require_sandbox_if_configured(sb: &sandbox::SandboxStatus) {
    let required = std::env::var_os("SWEET_IME_REQUIRE_SANDBOX")
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if required && !sb.seccomp && !sb.seatbelt && !sb.app_container {
        log(&format!(
            "sandbox enforcement required but inactive: {}",
            sb.summary()
        ));
        std::process::exit(1);
    }
}

fn main() {
    let mut stdio = false;
    let mut shutdown = false;
    let mut dict = None;
    let mut data_dir = None;
    let mut config_dir = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--version" => {
                println!("sweet-core-server {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--stdio" => stdio = true,
            "--shutdown" => shutdown = true,
            "--dict" => dict = Some(require_path_arg(&mut args, "--dict")),
            "--data-dir" => data_dir = Some(require_path_arg(&mut args, "--data-dir")),
            "--config-dir" => config_dir = Some(require_path_arg(&mut args, "--config-dir")),
            "--serve" => {}
            other => {
                log(&format!("unknown argument {other}"));
                std::process::exit(2);
            }
        }
    }
    if let Some(path) = config_dir {
        paths::set_config_dir_override(path);
    }
    if let Some(path) = data_dir {
        paths::set_data_dir_override(path);
    }
    if shutdown {
        std::process::exit(shutdown_running());
    }

    if stdio {
        let protected_ready = sweet_engine::user_file::warm_key_store();
        let sb = sandbox::apply(&collect_sandbox_paths(dict.as_ref(), None, false));
        log_start("stdio");
        log(&format!(
            "sandbox {} key_store={}",
            sb.summary(),
            if protected_ready { "ok" } else { "unavailable" }
        ));
        require_sandbox_if_configured(&sb);
        serve_stdio(&load_or_exit(dict));
        return;
    }
    // Take the per-user lock before loading the dictionary and model: a
    // duplicate start (login task and a TSF racing) must fail cheaply.
    let server = match Server::bind() {
        Ok(server) => server,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => return,
        Err(error) => {
            log(&format!(
                "cannot bind: {:?} (os error {:?})",
                error.kind(),
                error.raw_os_error()
            ));
            std::process::exit(1);
        }
    };
    let protected_ready = sweet_engine::user_file::warm_key_store();
    let sb = sandbox::apply(&collect_sandbox_paths(
        dict.as_ref(),
        server.socket_path(),
        true,
    ));
    log_start("pipe");
    log(&format!(
        "sandbox {} key_store={}",
        sb.summary(),
        if protected_ready { "ok" } else { "unavailable" }
    ));
    require_sandbox_if_configured(&sb);
    serve_pipe(server, &load_or_exit(dict));
}

fn collect_sandbox_paths(
    dict: Option<&PathBuf>,
    unix_socket: Option<PathBuf>,
    allow_unix_socket: bool,
) -> SandboxPaths {
    let mut read_only = Vec::new();
    let mut read_write = Vec::new();
    let push_unique = |list: &mut Vec<PathBuf>, path: PathBuf| {
        if !list.iter().any(|p| p == &path) {
            list.push(path);
        }
    };

    if let Some(dir) = paths::data_dir() {
        let _ = std::fs::create_dir_all(&dir);
        if allow_unix_socket {
            // `--serve` manages `core.lock` and `core-endpoint.json` in `data_dir`.
            push_unique(&mut read_write, dir);
        } else {
            // `--stdio` never touches `core.lock` or `core-endpoint.json`: keep
            // `data_dir` read-only and grant RW only to `zenz_cache_dir` and
            // the pre-created `core-server.log` file.
            push_unique(&mut read_only, dir.clone());
            let log_file = dir.join("core-server.log");
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log_file);
            push_unique(&mut read_write, log_file);
        }
    }
    if let Some(dir) = paths::config_dir() {
        // Learning history (`history.tsv`) is atomically renamed inside `config_dir`.
        let _ = std::fs::create_dir_all(&dir);
        push_unique(&mut read_write, dir);
    }
    if let Some(dir) = paths::zenz_cache_dir() {
        let _ = std::fs::create_dir_all(&dir);
        push_unique(&mut read_write, dir);
    }
    if let Some(dir) = paths::external_dict_dir() {
        push_unique(&mut read_only, dir);
    }
    for path in dictionary_paths(dict.cloned()) {
        if path.exists() {
            let sidecar = sweet_engine::trust::sidecar_path(&path);
            if sidecar.exists() {
                push_unique(&mut read_only, sidecar);
            }
            push_unique(&mut read_only, path);
        }
    }
    for path in zenz_paths() {
        if path.exists() {
            let sidecar = sweet_engine::trust::sidecar_path(&path);
            if sidecar.exists() {
                push_unique(&mut read_only, sidecar);
            }
            push_unique(&mut read_only, path);
        }
    }

    SandboxPaths {
        read_only,
        read_write,
        unix_socket,
        allow_unix_socket,
    }
}

fn log_start(mode: &str) {
    log(&format!(
        "start version={} pid={} mode={mode}",
        env!("CARGO_PKG_VERSION"),
        std::process::id()
    ));
}

fn load_or_exit(dict: Option<PathBuf>) -> Arc<Converter> {
    match load_converter(dict) {
        Ok(converter) => Arc::new(converter),
        Err(error) => {
            log(&format!("error: {error}"));
            std::process::exit(1);
        }
    }
}

/// Asks the running server to exit and waits for its pipe to disappear.
/// Installers use this before replacing files, so the new core takes over
/// without waiting for sign-out.
fn shutdown_running() -> i32 {
    let token = match read_endpoint() {
        Ok(ep) => ep.token,
        Err(_) => match default_token() {
            Some(token) => token,
            None => {
                log("shutdown: no endpoint");
                return 0;
            }
        },
    };
    let Ok(exe) = std::env::current_exe() else {
        log("shutdown: cannot locate executable");
        return 1;
    };
    let mut servers = Vec::new();
    if cfg!(windows)
        && let Some(dir) = exe.parent()
    {
        servers.push(dir.join("sweet-core-broker.exe"));
        servers.push(dir.join("sweet-core-server.exe"));
    }
    if !servers.contains(&exe) {
        servers.push(exe);
    }

    let mut matched: Option<(Endpoint, Client)> = None;
    for server in servers {
        let ep = Endpoint {
            token: token.clone(),
            server,
        };
        if let Ok(client) = Client::connect(&ep) {
            matched = Some((ep, client));
            break;
        }
    }
    let Some((endpoint, mut client)) = matched else {
        log("shutdown: not running");
        return 0;
    };
    #[cfg(windows)]
    let _deadline = sweet_core_ipc::deadline_handle(client.raw_handle(), CALL_TIMEOUT);
    let _ = client.call_with_timeout(&Request::Shutdown, CALL_TIMEOUT);
    drop(client);

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if Client::connect(&endpoint).is_err() {
            log("shutdown: stopped");
            return 0;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    log("shutdown: still running");
    1
}

/// The release build has no console, so startup failures go to the user data
/// folder where the settings app can point at them.
fn log(message: &str) {
    #[cfg(debug_assertions)]
    eprintln!("sweet-core-server: {message}");
    let Some(dir) = paths::data_dir() else {
        return;
    };
    let _ = std::fs::create_dir_all(&dir);
    append_log_line(&dir.join("core-server.log"), message);
}

fn append_log_line(path: &std::path::Path, message: &str) {
    // Truncate in-place with a write (non-append) handle so Windows grants
    // `FILE_WRITE_DATA` for truncation without requiring delete permission on
    // the read-only parent `data_dir`.
    if std::fs::metadata(path).is_ok_and(|m| m.len() > 512 * 1024) {
        let _ = std::fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(path);
    }
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    else {
        return;
    };
    // Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI, which turns the
    // localized Windows error text into mojibake.
    if file.metadata().is_ok_and(|m| m.len() == 0) {
        let _ = file.write_all(&[0xef, 0xbb, 0xbf]);
    }
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let _ = writeln!(file, "{secs} {message}");
}

/// Windows named pipes use overlapped I/O, so the handle deadline is the one
/// that can cancel a read or write. Other platforms keep the no-op guard.
#[cfg(windows)]
fn pipe_deadline(
    connection: &sweet_core_ipc::Connection,
    timeout: Duration,
) -> sweet_core_ipc::Deadline {
    sweet_core_ipc::deadline_handle(connection.raw_handle(), timeout)
}

#[cfg(not(windows))]
fn pipe_deadline(_: &sweet_core_ipc::Connection, timeout: Duration) -> sweet_core_ipc::Deadline {
    deadline_after(timeout)
}

/// Tracks cooperative cancellation flags for in-flight `ConvertBest` requests.
///
/// A `Cancel` may race ahead of its matching `ConvertBest` when queued on a
/// channel or over a second connection, so unmatched IDs are kept in a small
/// bounded ring buffer (`early`) and immediately cancel the matching request
/// when it registers.
#[derive(Default)]
struct CancelRegistry {
    active: Mutex<HashMap<u64, Arc<AtomicBool>>>,
    early: Mutex<VecDeque<u64>>,
}

impl CancelRegistry {
    const MAX_EARLY: usize = 64;

    fn register(&self, id: u64) -> Arc<AtomicBool> {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let mut early = self.early.lock().unwrap_or_else(|e| e.into_inner());
        let pre_cancelled = if let Some(pos) = early.iter().position(|&item| item == id) {
            early.remove(pos);
            true
        } else {
            false
        };
        let flag = Arc::new(AtomicBool::new(pre_cancelled));
        active.insert(id, Arc::clone(&flag));
        flag
    }

    fn cancel(&self, id: u64) {
        if id == 0 {
            return;
        }
        let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(flag) = active.get(&id) {
            flag.store(true, Ordering::Relaxed);
            return;
        }
        let mut early = self.early.lock().unwrap_or_else(|e| e.into_inner());
        if !early.contains(&id) {
            if early.len() >= Self::MAX_EARLY {
                early.pop_front();
            }
            early.push_back(id);
        }
    }

    fn cancel_all(&self) {
        let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        for flag in active.values() {
            flag.store(true, Ordering::Relaxed);
        }
    }

    fn unregister(&self, id: u64) {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        active.remove(&id);
    }
}

struct CancelGuard<'a> {
    cancels: &'a CancelRegistry,
    id: u64,
}

impl Drop for CancelGuard<'_> {
    fn drop(&mut self) {
        self.cancels.unregister(self.id);
    }
}

const MAX_PIPE_READERS: usize = 16;
const PIPE_READER_THREADS: usize = 4;

fn serve_pipe(server: Server, converter: &Arc<Converter>) {
    let waker = server.waker();
    let cancels = Arc::new(CancelRegistry::default());
    let queue = Arc::new(RequestQueue::core());
    let worker_converter = Arc::clone(converter);
    let worker_cancels = Arc::clone(&cancels);
    let worker_queue = Arc::clone(&queue);
    let worker = std::thread::Builder::new()
        .name("sweet-core-pipe-worker".into())
        .spawn(move || {
            while let Some((mut connection, request)) = worker_queue.pop() {
                let shutdown = matches!(request, Request::Shutdown);
                let response = handle_guarded(&worker_converter, &worker_cancels, request);
                {
                    let _write_deadline = pipe_deadline(&connection, CALL_TIMEOUT);
                    let _ = connection.respond(&response);
                }
                if shutdown {
                    log("shutdown by client");
                    return;
                }
            }
        })
        .expect("spawn pipe worker");

    let shutting_down = Arc::new(AtomicBool::new(false));
    let (conn_tx, conn_rx) = mpsc::sync_channel::<Connection>(MAX_PIPE_READERS);
    let conn_rx = Arc::new(Mutex::new(conn_rx));
    let mut readers = Vec::with_capacity(PIPE_READER_THREADS);
    for idx in 0..PIPE_READER_THREADS {
        let rx = Arc::clone(&conn_rx);
        let queue_clone = Arc::clone(&queue);
        let cancels = Arc::clone(&cancels);
        let shutting_down = Arc::clone(&shutting_down);
        let waker = waker.clone();
        readers.push(
            std::thread::Builder::new()
                .name(format!("sweet-core-pipe-read-{idx}"))
                .spawn(move || {
                    loop {
                        let mut connection = {
                            let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                            match guard.recv() {
                                Ok(connection) => connection,
                                Err(_) => return,
                            }
                        };
                        let request = {
                            let _read_deadline = pipe_deadline(&connection, READ_TIMEOUT);
                            match connection.receive() {
                                Ok(request) => request,
                                Err(_) => continue,
                            }
                        };
                        if connection.authenticate_peer().is_err() {
                            continue;
                        }
                        if let Request::Cancel { id } = request {
                            cancels.cancel(id);
                            let _write_deadline = pipe_deadline(&connection, CALL_TIMEOUT);
                            let _ = connection.respond(&Response::Ok);
                            continue;
                        }
                        if matches!(request, Request::Shutdown) {
                            shutting_down.store(true, Ordering::Release);
                            cancels.cancel_all();
                            queue_clone.push_shutdown(connection);
                            waker.wake();
                            continue;
                        }
                        if let Err((mut connection, message)) =
                            queue_clone.push_normal(connection, request)
                        {
                            let _write_deadline = pipe_deadline(&connection, CALL_TIMEOUT);
                            let _ = connection.respond(&Response::Error(message.into()));
                        }
                    }
                })
                .expect("spawn pipe reader"),
        );
    }

    loop {
        if shutting_down.load(Ordering::Acquire) {
            break;
        }
        let connection = match server.accept() {
            Ok(connection) => connection,
            Err(_) => continue,
        };
        if shutting_down.load(Ordering::Acquire) {
            break;
        }
        let _ = conn_tx.try_send(connection);
    }
    drop(conn_tx);
    queue.close();
    let _ = worker.join();
    for reader in readers {
        let _ = reader.join();
    }
}

fn serve_stdio(converter: &Arc<Converter>) {
    let cancels = Arc::new(CancelRegistry::default());
    let (tx, rx) = mpsc::sync_channel::<Request>(8);
    let worker_converter = Arc::clone(converter);
    let worker_cancels = Arc::clone(&cancels);
    let worker = std::thread::Builder::new()
        .name("sweet-core-stdio-worker".into())
        .spawn(move || {
            let stdout = std::io::stdout();
            let mut output = stdout.lock();
            for request in rx {
                let shutdown = matches!(request, Request::Shutdown);
                let response = handle_guarded(&worker_converter, &worker_cancels, request);
                let written = {
                    let _write_deadline = deadline_after(CALL_TIMEOUT);
                    write_json(&mut output, &response)
                };
                if written.is_err() || shutdown {
                    log("stdio shutdown");
                    return;
                }
            }
        })
        .expect("spawn stdio worker");

    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    loop {
        // The parent owns the other end and may be idle between keystrokes;
        // a read deadline here would shut down an idle core.
        let request: Request = match read_json(&mut input) {
            Ok(request) => request,
            Err(_) => {
                log("stdio closed");
                cancels.cancel_all();
                break;
            }
        };
        // `Cancel` over stdio is a one-way notification so stdout responses
        // stay strictly 1:1 with requests while cancellation runs out-of-band.
        if let Request::Cancel { id } = request {
            cancels.cancel(id);
            continue;
        }
        let shutdown = matches!(request, Request::Shutdown);
        if shutdown {
            cancels.cancel_all();
        }
        if tx.send(request).is_err() || shutdown {
            break;
        }
    }
    drop(tx);
    let _ = worker.join();
}

fn handle_guarded(
    converter: &Arc<Converter>,
    cancels: &CancelRegistry,
    request: Request,
) -> Response {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        handle(converter, cancels, request)
    }))
    .unwrap_or_else(|_| Response::Error("the core failed while handling the request".into()))
}

fn load_converter(dict: Option<PathBuf>) -> Result<Converter, String> {
    let dictionary = dictionary_paths(dict)
        .into_iter()
        .find_map(|path| Dictionary::open(&path).ok())
        .ok_or_else(|| "no system.dict found".to_string())?;
    let converter = paths::with_user_data(Converter::new(dictionary));
    let converter = match load_zenz() {
        Some(reranker) => converter.with_reranker(Box::new(reranker)),
        None => converter,
    };
    converter.apply_options(&paths::load_options());
    Ok(converter)
}

fn dictionary_paths(explicit: Option<PathBuf>) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(path) = explicit {
        paths.push(path);
    }
    if let Ok(path) = std::env::var("SWEET_IME_DICT") {
        paths.push(PathBuf::from(path));
    }
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|dir| dir.to_path_buf()))
    {
        paths.push(dir.join("system.dict"));
        paths.push(dir.join("data").join("system.dict"));
        // macOS app bundle: Sweet IME.app/Contents/MacOS/sweet-core-server -> ../Resources/system.dict
        if let Some(contents) = dir.parent() {
            paths.push(contents.join("Resources").join("system.dict"));
            // Standard Unix prefix: <prefix>/bin/sweet-core-server -> <prefix>/share/sweet-ime/system.dict
            paths.push(contents.join("share").join("sweet-ime").join("system.dict"));
        }
    }
    if let Some(dir) = paths::data_dir() {
        paths.push(dir.join("system.dict"));
    }
    if let Some(dir) = option_env!("SWEET_IME_DATADIR") {
        paths.push(PathBuf::from(dir).join("system.dict"));
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let dirs =
            std::env::var("XDG_DATA_DIRS").unwrap_or_else(|_| "/usr/local/share:/usr/share".into());
        for d in dirs.split(':').filter(|d| !d.is_empty()) {
            paths.push(PathBuf::from(d).join("sweet-ime").join("system.dict"));
        }
    }
    paths
}

fn zenz_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(path) = std::env::var("SWEET_IME_ZENZ") {
        paths.push(PathBuf::from(path));
    }
    if let Some(path) = paths::zenz_file() {
        paths.push(path);
    }
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|dir| dir.to_path_buf()))
    {
        paths.push(dir.join("zenz.swz"));
        paths.push(dir.join("data").join("zenz.swz"));
        if let Some(contents) = dir.parent() {
            paths.push(contents.join("Resources").join("zenz.swz"));
        }
    }
    paths
}

fn load_zenz() -> Option<sweet_zenz::ZenzReranker> {
    let cache = paths::zenz_cache_dir();
    zenz_paths().into_iter().find_map(|path| {
        if let Err(err) = sweet_engine::trust::verify_sidecar(&path) {
            log(&format!("skipping {}: {err}", path.display()));
            return None;
        }
        sweet_zenz::Zenz::load_with_cache(&path, cache.as_deref())
            .ok()
            .map(sweet_zenz::ZenzReranker::new)
    })
}

/// Input size limits enforced before touching the lattice or neural reranker
/// so a hostile or buggy client cannot trigger OOM or multi-second CPU DoS.
const MAX_TEXT_CHARS: usize = 512;
const MAX_CONTEXT_CHARS: usize = 512;
const MAX_CANDIDATES: usize = 200;
const MAX_BOUNDARIES: usize = 128;
const MAX_READINGS: usize = 128;
const MAX_CONVERSION_SEGMENTS: usize = 128;
const MAX_WORDS_PER_SEGMENT: usize = 64;
const MAX_TOTAL_WORDS: usize = 512;
const MAX_CONVERSION_CHARS: usize = MAX_TEXT_CHARS * 2;

fn check_conversion(conversion: &sweet_engine::Conversion) -> Result<(), &'static str> {
    if conversion.segments.len() > MAX_CONVERSION_SEGMENTS {
        return Err("conversion exceeds segment limit");
    }
    let mut total_words = 0usize;
    let mut total_chars = 0usize;
    for segment in &conversion.segments {
        check_text(&segment.reading, MAX_TEXT_CHARS)?;
        check_text(&segment.surface, MAX_TEXT_CHARS)?;
        if segment.words.len() > MAX_WORDS_PER_SEGMENT {
            return Err("conversion segment exceeds word limit");
        }
        total_words = total_words.saturating_add(segment.words.len());
        if total_words > MAX_TOTAL_WORDS {
            return Err("conversion exceeds total word limit");
        }
        let seg_reading_chars = segment.reading.chars().count();
        let seg_surface_chars = segment.surface.chars().count();
        let mut words_reading_chars = 0usize;
        let mut words_surface_chars = 0usize;
        let mut concat_reading = String::new();
        for word in &segment.words {
            check_text(&word.reading, MAX_TEXT_CHARS)?;
            check_text(&word.surface, MAX_TEXT_CHARS)?;
            words_reading_chars = words_reading_chars.saturating_add(word.reading.chars().count());
            words_surface_chars = words_surface_chars.saturating_add(word.surface.chars().count());
            concat_reading.push_str(&word.reading);
        }
        total_chars = total_chars
            .saturating_add(seg_reading_chars.max(words_reading_chars))
            .saturating_add(seg_surface_chars.max(words_surface_chars));
        if total_chars > MAX_CONVERSION_CHARS {
            return Err("conversion text exceeds safety limit");
        }
        if !segment.words.is_empty() && concat_reading != segment.reading {
            return Err("segment word readings do not match segment reading");
        }
    }
    Ok(())
}

fn check_text(text: &str, max_chars: usize) -> Result<(), &'static str> {
    if text.chars().count() > max_chars {
        Err("input text exceeds safety limit")
    } else {
        Ok(())
    }
}

fn check_boundaries(text: &str, boundaries: &[usize]) -> Result<(), &'static str> {
    if boundaries.len() > MAX_BOUNDARIES {
        return Err("boundaries exceed safety limit");
    }
    if boundaries
        .iter()
        .any(|&b| b > text.len() || !text.is_char_boundary(b))
    {
        return Err("boundary is not a valid UTF-8 offset");
    }
    Ok(())
}

fn sanitize_request(request: Request) -> Result<Request, &'static str> {
    match request {
        Request::Convert {
            text,
            boundaries,
            n,
        } => {
            check_text(&text, MAX_TEXT_CHARS)?;
            check_boundaries(&text, &boundaries)?;
            Ok(Request::Convert {
                text,
                boundaries,
                n: n.min(MAX_CANDIDATES),
            })
        }
        Request::ConvertBest {
            text,
            boundaries,
            left_context,
            cancel_id,
        } => {
            check_text(&text, MAX_TEXT_CHARS)?;
            check_text(&left_context, MAX_CONTEXT_CHARS)?;
            check_boundaries(&text, &boundaries)?;
            Ok(Request::ConvertBest {
                text,
                boundaries,
                left_context,
                cancel_id,
            })
        }
        Request::Bunsetsu { conversion } => {
            check_conversion(&conversion)?;
            Ok(Request::Bunsetsu { conversion })
        }
        Request::SegmentCandidates { reading, n } => {
            check_text(&reading, MAX_TEXT_CHARS)?;
            Ok(Request::SegmentCandidates {
                reading,
                n: n.min(MAX_CANDIDATES),
            })
        }
        Request::AppendExactCandidates {
            reading,
            candidates,
        } => {
            check_text(&reading, MAX_TEXT_CHARS)?;
            if candidates.len() > MAX_CANDIDATES
                || candidates
                    .iter()
                    .any(|c| check_text(c, MAX_TEXT_CHARS).is_err())
            {
                return Err("candidate list exceeds safety limit");
            }
            Ok(Request::AppendExactCandidates {
                reading,
                candidates,
            })
        }
        Request::ConvertWithSpans {
            text,
            left_context,
            min_step_cost,
        } => {
            check_text(&text, MAX_TEXT_CHARS)?;
            check_text(&left_context, MAX_CONTEXT_CHARS)?;
            Ok(Request::ConvertWithSpans {
                text,
                left_context,
                min_step_cost,
            })
        }
        Request::LiveStep {
            text,
            left_context,
            min_step_cost,
            suggest_limit,
            min_tail_chars,
        } => {
            check_text(&text, MAX_TEXT_CHARS)?;
            check_text(&left_context, MAX_CONTEXT_CHARS)?;
            Ok(Request::LiveStep {
                text,
                left_context,
                min_step_cost,
                suggest_limit: suggest_limit.min(MAX_CANDIDATES),
                min_tail_chars,
            })
        }
        Request::PredictWithConversion {
            text,
            n,
            best,
            min_tail_chars,
        } => {
            check_text(&text, MAX_TEXT_CHARS)?;
            if let Some(conversion) = best.as_ref() {
                check_conversion(conversion)?;
            }
            Ok(Request::PredictWithConversion {
                text,
                n: n.min(MAX_CANDIDATES),
                best,
                min_tail_chars,
            })
        }
        Request::Abbreviations { reading } => {
            check_text(&reading, MAX_TEXT_CHARS)?;
            Ok(Request::Abbreviations { reading })
        }
        Request::LoanwordFor { word } => {
            check_text(&word, MAX_TEXT_CHARS)?;
            Ok(Request::LoanwordFor { word })
        }
        Request::NoteTypedWord { reading, word } => {
            check_text(&reading, MAX_TEXT_CHARS)?;
            check_text(&word, MAX_TEXT_CHARS)?;
            Ok(Request::NoteTypedWord { reading, word })
        }
        Request::TypoCosts {
            readings,
            budget_ms,
        } => {
            if readings.len() > MAX_READINGS
                || readings
                    .iter()
                    .any(|r| check_text(r, MAX_TEXT_CHARS).is_err())
            {
                return Err("readings list exceeds safety limit");
            }
            Ok(Request::TypoCosts {
                readings,
                budget_ms: budget_ms.map(|ms| ms.min(500)),
            })
        }
        Request::SuspiciousKanaSpans {
            text,
            min_step_cost,
        } => {
            check_text(&text, MAX_TEXT_CHARS)?;
            Ok(Request::SuspiciousKanaSpans {
                text,
                min_step_cost,
            })
        }
        Request::Learn { reading, surface } => {
            check_text(&reading, MAX_TEXT_CHARS)?;
            check_text(&surface, MAX_TEXT_CHARS)?;
            Ok(Request::Learn { reading, surface })
        }
        other => Ok(other),
    }
}

fn handle(converter: &Arc<Converter>, cancels: &CancelRegistry, request: Request) -> Response {
    let request = match sanitize_request(request) {
        Ok(request) => request,
        Err(reason) => return Response::Error(reason.into()),
    };
    match request {
        Request::Hello | Request::Status => Response::Status {
            reranker: converter.has_reranker(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            english_words: Some(converter.english_words_enabled()),
        },
        Request::Convert {
            text,
            boundaries,
            n,
        } => Response::Conversions(converter.convert(&text, &boundaries, n)),
        Request::ConvertBest {
            text,
            boundaries,
            left_context,
            cancel_id,
        } => {
            if let Some(id) = cancel_id {
                let flag = cancels.register(id);
                let _guard = CancelGuard { cancels, id };
                if flag.load(Ordering::Relaxed) {
                    return Response::Conversions(Vec::new());
                }
                let still_needed = || !flag.load(Ordering::Relaxed);
                let conversions = sweet_engine::cancel::with_flag(&flag, || {
                    converter.convert_best_while(&text, &boundaries, &left_context, &still_needed)
                });
                Response::Conversions(conversions)
            } else {
                Response::Conversions(converter.convert_best(&text, &boundaries, &left_context))
            }
        }
        Request::Cancel { id } => {
            cancels.cancel(id);
            Response::Ok
        }
        Request::Bunsetsu { conversion } => Response::Segments(converter.bunsetsu(&conversion)),
        Request::SegmentCandidates { reading, n } => {
            Response::Strings(converter.segment_candidates(&reading, n))
        }
        Request::AppendExactCandidates {
            reading,
            mut candidates,
        } => {
            converter.append_exact_candidates(&reading, &mut candidates);
            Response::Strings(candidates)
        }
        Request::ConvertWithSpans {
            text,
            left_context,
            min_step_cost,
        } => {
            let (conversion, spans, _) = converter.convert_with_suspicious_spans_in_context(
                &text,
                &left_context,
                min_step_cost,
            );
            Response::ConversionWithSpans(conversion, spans)
        }
        Request::LiveStep {
            text,
            left_context,
            min_step_cost,
            suggest_limit,
            min_tail_chars,
        } => {
            let (conversion, spans, _) = converter.convert_with_suspicious_spans_in_context(
                &text,
                &left_context,
                min_step_cost,
            );
            let predictions = (suggest_limit > 0 && spans.is_empty()).then(|| {
                converter.predict_with_conversion(
                    &text,
                    suggest_limit,
                    conversion.as_ref(),
                    min_tail_chars,
                )
            });
            Response::LiveStep {
                conversion,
                spans,
                predictions,
            }
        }
        Request::PredictWithConversion {
            text,
            n,
            best,
            min_tail_chars,
        } => Response::Strings(converter.predict_with_conversion(
            &text,
            n,
            best.as_ref(),
            min_tail_chars,
        )),
        Request::Abbreviations { reading } => Response::Strings(converter.abbreviations(&reading)),
        Request::EnglishWordsEnabled => Response::Bool(converter.english_words_enabled()),
        Request::LoanwordFor { word } => Response::OptionalString(converter.loanword_for(&word)),
        Request::NoteTypedWord { reading, word } => {
            converter.note_typed_word(&reading, &word);
            Response::Ok
        }
        Request::TypoCosts {
            readings,
            budget_ms,
        } => {
            let budget = budget_ms
                .map(|ms| Duration::from_millis(u64::from(ms)))
                .unwrap_or(Duration::ZERO);
            Response::Costs(converter.typo_costs_within(&readings, budget))
        }
        Request::SuspiciousKanaSpans {
            text,
            min_step_cost,
        } => Response::Spans(converter.suspicious_kana_spans(&text, min_step_cost)),
        Request::Learn { reading, surface } => {
            converter.learn(&reading, &surface);
            Response::Ok
        }
        Request::ApplyOptions(options) => {
            let mut engine_options = Options::default();
            options.apply_to(&mut engine_options);
            converter.apply_options(&engine_options);
            Response::Ok
        }
        Request::ReleaseMemory => {
            converter.release_memory();
            Response::Ok
        }
        Request::Shutdown => Response::Ok,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_registry_handles_active_early_and_cancel_all() {
        let reg = CancelRegistry::default();
        let active = reg.register(101);
        assert!(!active.load(Ordering::Relaxed));
        reg.cancel(101);
        assert!(active.load(Ordering::Relaxed));
        reg.unregister(101);

        // Early cancel arriving before registration pre-cancels the request.
        reg.cancel(202);
        let early = reg.register(202);
        assert!(early.load(Ordering::Relaxed));
        reg.unregister(202);

        // Second registration of the same ID is fresh once consumed.
        let fresh = reg.register(202);
        assert!(!fresh.load(Ordering::Relaxed));

        let other = reg.register(303);
        reg.cancel_all();
        assert!(fresh.load(Ordering::Relaxed));
        assert!(other.load(Ordering::Relaxed));
    }

    #[test]
    fn sanitize_request_rejects_oversized_and_invalid_inputs_and_clamps_n() {
        assert!(
            sanitize_request(Request::Convert {
                text: "あ".repeat(MAX_TEXT_CHARS + 1),
                boundaries: Vec::new(),
                n: 5,
            })
            .is_err()
        );
        // Byte offset 1 splits the 3-byte UTF-8 character 'あ'.
        assert!(
            sanitize_request(Request::Convert {
                text: "あ".into(),
                boundaries: vec![1],
                n: 5,
            })
            .is_err()
        );
        assert!(
            sanitize_request(Request::TypoCosts {
                readings: vec!["かな".into(); MAX_READINGS + 1],
                budget_ms: None,
            })
            .is_err()
        );
        match sanitize_request(Request::Convert {
            text: "かな".into(),
            boundaries: vec![3],
            n: usize::MAX,
        })
        .unwrap()
        {
            Request::Convert { n, .. } => assert_eq!(n, MAX_CANDIDATES),
            other => panic!("unexpected {other:?}"),
        }

        let mut bad_conv = sweet_engine::Conversion {
            segments: vec![sweet_engine::Segment {
                reading: "かな".into(),
                surface: "仮名".into(),
                words: vec![sweet_engine::Word {
                    reading: "ちがう".into(),
                    surface: "違う".into(),
                    lid: 0,
                    rid: 0,
                    cost: 0,
                    learned: false,
                    user: false,
                }],
            }],
            cost: 0,
        };
        assert!(
            sanitize_request(Request::Bunsetsu {
                conversion: bad_conv.clone()
            })
            .is_err()
        );
        bad_conv.segments[0].words[0].reading = "かな".into();
        assert!(
            sanitize_request(Request::Bunsetsu {
                conversion: bad_conv
            })
            .is_ok()
        );

        let long_conv = sweet_engine::Conversion {
            segments: vec![sweet_engine::Segment {
                reading: "あ".repeat(400),
                surface: "亜".repeat(400),
                words: vec![sweet_engine::Word {
                    reading: "あ".repeat(400),
                    surface: "亜".repeat(400),
                    lid: 0,
                    rid: 0,
                    cost: 0,
                    learned: false,
                    user: false,
                }],
            }],
            cost: 0,
        };
        assert!(
            sanitize_request(Request::Bunsetsu {
                conversion: long_conv
            })
            .is_ok()
        );

        let huge_word_conv = sweet_engine::Conversion {
            segments: vec![sweet_engine::Segment {
                reading: "あ".repeat(10),
                surface: "ア".into(),
                words: vec![sweet_engine::Word {
                    reading: "あ".repeat(MAX_TEXT_CHARS + 1),
                    surface: "ア".into(),
                    lid: 0,
                    rid: 0,
                    cost: 0,
                    learned: false,
                    user: false,
                }],
            }],
            cost: 0,
        };
        assert!(
            sanitize_request(Request::PredictWithConversion {
                text: "あ".into(),
                n: 3,
                best: Some(huge_word_conv),
                min_tail_chars: 1,
            })
            .is_err()
        );
    }

    #[test]
    fn append_log_line_truncates_oversized_log_in_place() {
        let path = std::env::temp_dir().join(format!(
            "sweet-core-server-log-cap-{}.log",
            std::process::id()
        ));
        std::fs::write(&path, vec![b'x'; 600 * 1024]).unwrap();
        append_log_line(&path, "after-cap");
        let content = std::fs::read_to_string(&path).unwrap();
        assert!(
            content.len() < 1024,
            "log was not truncated: {}",
            content.len()
        );
        assert!(content.contains("after-cap"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn sanitize_live_step_and_convert_with_spans_checks_context_and_clamps_limit() {
        assert!(
            sanitize_request(Request::ConvertWithSpans {
                text: "かな".into(),
                left_context: "あ".repeat(MAX_CONTEXT_CHARS + 1),
                min_step_cost: 3800,
            })
            .is_err()
        );
        assert!(
            sanitize_request(Request::LiveStep {
                text: "かな".into(),
                left_context: "あ".repeat(MAX_CONTEXT_CHARS + 1),
                min_step_cost: 3800,
                suggest_limit: 5,
                min_tail_chars: 2,
            })
            .is_err()
        );
        match sanitize_request(Request::LiveStep {
            text: "かな".into(),
            left_context: "まえ".into(),
            min_step_cost: 3800,
            suggest_limit: usize::MAX,
            min_tail_chars: 2,
        })
        .unwrap()
        {
            Request::LiveStep { suggest_limit, .. } => assert_eq!(suggest_limit, MAX_CANDIDATES),
            other => panic!("unexpected {other:?}"),
        }
    }
}
