//! The AppContainer-backed v2.0.0 core broker: a medium-IL broker owns the named
//! pipe and forwards framed requests to an AppContainer `sweet-core-server
//! --stdio`. The broker never parses dictionaries or models.
//!
//! AppContainer creation, least-privilege ACL grants, and Job-object process
//! management live in [`sweet_core_ipc::sandbox::windows_app_container`].

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(not(windows))]
fn main() {
    eprintln!("sweet-core-broker is Windows-only");
    std::process::exit(1);
}

#[cfg(windows)]
fn main() {
    if std::env::args().skip(1).any(|arg| arg == "--version") {
        println!("sweet-core-broker {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if let Err(error) = run() {
        eprintln!("sweet-core-broker: {error}");
        std::process::exit(1);
    }
}

#[cfg(windows)]
mod win {
    use std::ffi::OsStr;
    use std::fs::File;
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    use sweet_core_ipc::sandbox::{
        SandboxPaths,
        windows_app_container::{AppContainerProcess, spawn_app_container},
    };
    use sweet_core_ipc::{
        CALL_TIMEOUT, Connection, CoreOptions, READ_TIMEOUT, Request, RequestQueue, Response,
        Server, ServerWaker, deadline_after, deadline_handle, decode_json,
        is_app_container_process, read_json, read_raw_frame, write_json, write_raw_frame,
    };

    const MAX_DESKTOP_READERS: usize = 16;
    const MAX_APP_CONTAINER_READERS: usize = 4;
    const DESKTOP_READER_THREADS: usize = 4;
    const APP_CONTAINER_READER_THREADS: usize = 2;

    fn parse_args() -> Result<Option<PathBuf>, String> {
        let mut dict = None;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--serve" => {}
                "--dict" => {
                    let Some(path) = args.next() else {
                        return Err("missing path after --dict".into());
                    };
                    dict = Some(PathBuf::from(path));
                }
                other => return Err(format!("unknown argument {other}")),
            }
        }
        Ok(dict)
    }

    pub fn run() -> io::Result<()> {
        let dict = match parse_args() {
            Ok(dict) => dict,
            Err(message) => {
                crate::log(&message);
                eprintln!("sweet-core-broker: {message}");
                std::process::exit(2);
            }
        };
        let server = match Server::bind_for_app_container() {
            Ok(server) => server,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => return Ok(()),
            Err(error) => return Err(error),
        };
        let waker = server.waker();

        let (ready_tx, ready_rx) = mpsc::sync_channel::<io::Result<()>>(1);
        let queue = Arc::new(RequestQueue::broker());
        let cancel_sink: Arc<Mutex<Option<Arc<Mutex<File>>>>> = Arc::new(Mutex::new(None));
        let core_poisoned = Arc::new(AtomicBool::new(false));
        let active_cancel_id = Arc::new(AtomicU64::new(0));

        let worker_queue = Arc::clone(&queue);
        let worker_sink = Arc::clone(&cancel_sink);
        let worker_poisoned = Arc::clone(&core_poisoned);
        let worker_active_id = Arc::clone(&active_cancel_id);
        let worker_dict = dict.clone();

        // Spawn and own the AppContainer child on the worker thread while
        // sharing only its `stdin` pipe so reader threads can forward
        // `Request::Cancel` out-of-band without waiting on an in-flight read.
        let worker = std::thread::Builder::new()
            .name("sweet-broker-worker".into())
            .spawn(move || -> io::Result<()> {
                let mut core = match spawn_core(worker_dict.as_deref()) {
                    Ok(core) => {
                        *worker_sink.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(Arc::clone(&core.stdin));
                        let _ = ready_tx.send(Ok(()));
                        Some(core)
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return Ok(());
                    }
                };
                let mut last_options: Option<CoreOptions> = None;

                while let Some((mut connection, request, raw_req)) = worker_queue.pop_raw() {
                    let shutdown = matches!(request, Request::Shutdown);
                    let applied_options = match &request {
                        Request::ApplyOptions(opts) => Some(*opts),
                        _ => None,
                    };
                    let current_cancel_id = match &request {
                        Request::ConvertBest {
                            cancel_id: Some(id),
                            ..
                        } => *id,
                        _ => 0,
                    };

                    if worker_poisoned.swap(false, Ordering::AcqRel) {
                        *worker_sink.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        core = None;
                    }

                    if core.is_none() && !shutdown {
                        core = restart_core(worker_dict.as_deref(), last_options, &worker_sink);
                    }

                    let mut replace_core = false;
                    let mut raw_response: Option<Vec<u8>> = None;
                    let response = match core.as_mut() {
                        Some(running) => {
                            if current_cancel_id != 0 {
                                worker_active_id.store(current_cancel_id, Ordering::Release);
                            }
                            let core_deadline = deadline_after(CALL_TIMEOUT);
                            let res = match raw_req.as_deref() {
                                Some(raw) => running.request_raw(raw).map(Err),
                                None => running.request(&request).map(Ok),
                            };
                            let timed_out = core_deadline.expired();
                            drop(core_deadline);
                            worker_active_id.store(0, Ordering::Release);
                            match res {
                                Ok(Err(raw_resp)) => {
                                    if let Some(opts) = applied_options
                                        && (raw_resp == b"\"Ok\""
                                            || matches!(
                                                decode_json::<Response>(&raw_resp),
                                                Ok(Response::Ok)
                                            ))
                                    {
                                        last_options = Some(opts);
                                    }
                                    raw_response = Some(raw_resp);
                                    Response::Ok
                                }
                                Ok(Ok(resp)) => {
                                    if let Some(opts) = applied_options
                                        && matches!(resp, Response::Ok)
                                    {
                                        last_options = Some(opts);
                                    }
                                    resp
                                }
                                Err(error) if timed_out => {
                                    replace_core = true;
                                    Response::Error(format!("AppContainer core timed out: {error}"))
                                }
                                Err(error) => {
                                    replace_core = true;
                                    Response::Error(format!("AppContainer core: {error}"))
                                }
                            }
                        }
                        None if shutdown => Response::Ok,
                        None => Response::Error("AppContainer core unavailable".into()),
                    };

                    let write_deadline = deadline_handle(connection.raw_handle(), CALL_TIMEOUT);
                    if let Some(raw_resp) = raw_response {
                        let _ = connection.respond_raw(&raw_resp);
                    } else {
                        let _ = connection.respond(&response);
                    }
                    drop(write_deadline);
                    if shutdown {
                        *worker_sink.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        drop(core);
                        return Ok(());
                    }
                    if replace_core {
                        crate::log("AppContainer core failed or timed out; restarting it");
                        *worker_sink.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        drop(core.take());
                        core = restart_core(worker_dict.as_deref(), last_options, &worker_sink);
                    }
                }
                *worker_sink.lock().unwrap_or_else(|e| e.into_inner()) = None;
                Ok(())
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                queue.close();
                let _ = worker.join();
                return Err(error);
            }
            Err(_) => {
                queue.close();
                let _ = worker.join();
                return Err(io::Error::other("broker worker exited during startup"));
            }
        }

        let shutting_down = Arc::new(AtomicBool::new(false));
        let (desktop_tx, desktop_rx) = mpsc::sync_channel::<Connection>(MAX_DESKTOP_READERS);
        let (ac_tx, ac_rx) = mpsc::sync_channel::<Connection>(MAX_APP_CONTAINER_READERS);
        let desktop_rx = Arc::new(Mutex::new(desktop_rx));
        let ac_rx = Arc::new(Mutex::new(ac_rx));
        let mut reader_threads =
            Vec::with_capacity(DESKTOP_READER_THREADS + APP_CONTAINER_READER_THREADS);

        let spawn_readers =
            |threads: &mut Vec<std::thread::JoinHandle<()>>,
             prefix: &str,
             count: usize,
             rx: &Arc<Mutex<mpsc::Receiver<Connection>>>| {
                for idx in 0..count {
                    let rx = Arc::clone(rx);
                    let queue_clone = Arc::clone(&queue);
                    let cancel_sink = Arc::clone(&cancel_sink);
                    let poisoned = Arc::clone(&core_poisoned);
                    let active_id = Arc::clone(&active_cancel_id);
                    let shutting_down = Arc::clone(&shutting_down);
                    let waker = waker.clone();
                    if let Ok(handle) = std::thread::Builder::new()
                        .name(format!("{prefix}-{idx}"))
                        .spawn(move || {
                            loop {
                                let connection = {
                                    let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                                    match guard.recv() {
                                        Ok(connection) => connection,
                                        Err(_) => return,
                                    }
                                };
                                handle_broker_connection(
                                    connection,
                                    &queue_clone,
                                    &cancel_sink,
                                    &poisoned,
                                    &active_id,
                                    &shutting_down,
                                    &waker,
                                );
                            }
                        })
                    {
                        threads.push(handle);
                    }
                }
            };
        spawn_readers(
            &mut reader_threads,
            "sweet-broker-desk",
            DESKTOP_READER_THREADS,
            &desktop_rx,
        );
        spawn_readers(
            &mut reader_threads,
            "sweet-broker-ac",
            APP_CONTAINER_READER_THREADS,
            &ac_rx,
        );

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

            // Classify conservatively before reading so an uninspectable or exited
            // client can never consume trusted desktop reader slots.
            let preliminary_ac = connection
                .peer_pid()
                .and_then(is_app_container_process)
                .unwrap_or(true);
            let sent = if preliminary_ac {
                ac_tx.try_send(connection)
            } else {
                desktop_tx.try_send(connection)
            };
            if sent.is_err() {
                crate::log("broker client: dropped connection because reader slots are full");
            }
        }
        drop(desktop_tx);
        drop(ac_tx);
        queue.close();
        let worker_result = match worker.join() {
            Ok(result) => result,
            Err(_) => Err(io::Error::other("broker worker panicked")),
        };
        for handle in reader_threads {
            let _ = handle.join();
        }
        worker_result
    }

    fn handle_broker_connection(
        mut connection: Connection,
        queue: &Arc<RequestQueue>,
        cancel_sink: &Arc<Mutex<Option<Arc<Mutex<File>>>>>,
        poisoned: &Arc<AtomicBool>,
        active_id: &Arc<AtomicU64>,
        shutting_down: &Arc<AtomicBool>,
        waker: &ServerWaker,
    ) {
        let read_deadline = deadline_handle(connection.raw_handle(), READ_TIMEOUT);
        let raw = match connection.receive_raw() {
            Ok(raw) => raw,
            Err(error) => {
                crate::log(&format!("broker client read: {error}"));
                return;
            }
        };
        drop(read_deadline);

        let request: Request = match decode_json(&raw) {
            Ok(request) => request,
            Err(error) => {
                crate::log(&format!("broker client parse: {error}"));
                return;
            }
        };

        let peer = match connection.authenticate_peer() {
            Ok(peer) => peer,
            Err(error) => {
                crate::log(&format!("broker client auth: {error}"));
                return;
            }
        };

        if peer.is_app_container && sensitive_for_app_container(&request) {
            let write_deadline = deadline_handle(connection.raw_handle(), CALL_TIMEOUT);
            let _ = connection.respond(&Response::Error(
                "this request is not permitted for an AppContainer client".into(),
            ));
            drop(write_deadline);
            crate::log("broker client: rejected a sensitive request from an AppContainer");
            return;
        }

        if let Request::Cancel { id } = request {
            if id != 0 {
                send_cancel(cancel_sink, poisoned, id);
            }
            let write_deadline = deadline_handle(connection.raw_handle(), CALL_TIMEOUT);
            let _ = connection.respond(&Response::Ok);
            drop(write_deadline);
            return;
        }

        if matches!(request, Request::Shutdown) {
            shutting_down.store(true, Ordering::Release);
            let id = active_id.load(Ordering::Acquire);
            if id != 0 {
                send_cancel(cancel_sink, poisoned, id);
            }
            queue.push_shutdown(connection);
            waker.wake();
            return;
        }

        if let Err((mut connection, message)) = queue.push_normal_raw(connection, request, raw) {
            let write_deadline = deadline_handle(connection.raw_handle(), CALL_TIMEOUT);
            let _ = connection.respond(&Response::Error(message.into()));
            drop(write_deadline);
        }
    }

    fn send_cancel(
        cancel_sink: &Arc<Mutex<Option<Arc<Mutex<File>>>>>,
        core_poisoned: &Arc<AtomicBool>,
        id: u64,
    ) {
        let Some(stdin) = cancel_sink
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        else {
            return;
        };
        let cancel_deadline = deadline_after(Duration::from_secs(1));
        let mut guard = stdin.lock().unwrap_or_else(|e| e.into_inner());
        let written = write_json(&mut *guard, &Request::Cancel { id });
        if cancel_deadline.expired() || written.is_err() {
            core_poisoned.store(true, Ordering::Release);
        }
    }

    fn restart_core(
        explicit_dict: Option<&Path>,
        last_options: Option<CoreOptions>,
        cancel_sink: &Arc<Mutex<Option<Arc<Mutex<File>>>>>,
    ) -> Option<Core> {
        let mut core = match spawn_core(explicit_dict) {
            Ok(core) => core,
            Err(error) => {
                crate::log(&format!("broker respawn failed: {error}"));
                return None;
            }
        };
        if let Some(opts) = last_options {
            let deadline = deadline_after(CALL_TIMEOUT);
            let applied = core.request(&Request::ApplyOptions(opts));
            if deadline.expired() || applied.is_err() {
                crate::log("broker respawn options replay failed");
                return None;
            }
        }
        *cancel_sink.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&core.stdin));
        Some(core)
    }

    /// Requests that an AppContainer must not send. Because the pipe DACL
    /// grants every AppContainer (`ALL APPLICATION PACKAGES`), any UWP app can
    /// reach the broker; keep AppContainer clients strictly read-only
    /// (conversions, metadata queries, and own-nonce `Cancel`).
    pub(crate) fn sensitive_for_app_container(request: &Request) -> bool {
        matches!(
            request,
            Request::Shutdown
                | Request::Learn { .. }
                | Request::NoteTypedWord { .. }
                | Request::ApplyOptions(_)
                | Request::ReleaseMemory
        )
    }

    struct Core {
        stdin: Arc<Mutex<File>>,
        stdout: File,
        _process: AppContainerProcess,
    }

    impl Core {
        fn request(&mut self, request: &Request) -> io::Result<Response> {
            {
                let mut stdin = self.stdin.lock().unwrap_or_else(|e| e.into_inner());
                write_json(&mut *stdin, request)?;
            }
            read_json(&mut self.stdout)
        }

        fn request_raw(&mut self, raw: &[u8]) -> io::Result<Vec<u8>> {
            {
                let mut stdin = self.stdin.lock().unwrap_or_else(|e| e.into_inner());
                write_raw_frame(&mut *stdin, raw)?;
            }
            read_raw_frame(&mut self.stdout)
        }
    }

    fn spawn_core(explicit_dict: Option<&Path>) -> io::Result<Core> {
        let config = sweet_engine::paths::config_dir()
            .ok_or_else(|| io::Error::other("no config directory"))?;
        let data =
            sweet_engine::paths::data_dir().ok_or_else(|| io::Error::other("no data directory"))?;
        let dictionary = dictionary_paths(explicit_dict)
            .into_iter()
            .find(|path| path.is_file())
            .ok_or_else(|| io::Error::other("no system.dict found"))?;
        let core = core_path()?;

        let mut read_only = Vec::new();
        let mut push_ro = |p: PathBuf| {
            if p.exists() && !read_only.contains(&p) {
                read_only.push(p);
            }
        };
        push_ro(dictionary.clone());
        push_ro(sweet_engine::trust::sidecar_path(&dictionary));
        // Optional context statistics downloaded into the data directory
        // (see paths::with_user_data).
        push_ro(data.join("system.ctx"));
        if let Some(dir) = core.parent() {
            push_ro(dir.to_path_buf());
        }
        if let Ok(zenz) = std::env::var("SWEET_IME_ZENZ") {
            let zp = PathBuf::from(zenz);
            push_ro(zp.clone());
            push_ro(sweet_engine::trust::sidecar_path(&zp));
        }
        if let Some(zp) = sweet_engine::paths::zenz_file() {
            push_ro(zp.clone());
            push_ro(sweet_engine::trust::sidecar_path(&zp));
        }
        if let Some(dir) = sweet_engine::paths::external_dict_dir() {
            push_ro(dir);
        }
        let _ = std::fs::create_dir_all(&data);
        let log_file = data.join("core-server.log");
        let _ = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_file);
        let mut read_write = vec![config.clone(), log_file];
        if let Some(cache) = sweet_engine::paths::zenz_cache_dir()
            && !read_write.contains(&cache)
        {
            read_write.push(cache);
        }
        let sandbox_paths = SandboxPaths {
            read_only,
            read_write,
            unix_socket: None,
            allow_unix_socket: false,
        };
        let args = [
            OsStr::new("--stdio"),
            OsStr::new("--dict"),
            dictionary.as_os_str(),
            OsStr::new("--data-dir"),
            data.as_os_str(),
            OsStr::new("--config-dir"),
            config.as_os_str(),
        ];
        let (stdin, stdout, process) =
            spawn_app_container(&core, &args, &sandbox_paths)?.into_parts();
        Ok(Core {
            stdin: Arc::new(Mutex::new(stdin)),
            stdout,
            _process: process,
        })
    }

    fn core_path() -> io::Result<PathBuf> {
        if let Some(path) = std::env::var_os("SWEET_IME_CORE_BINARY") {
            return Ok(PathBuf::from(path));
        }
        let exe = std::env::current_exe()?;
        let dir = exe
            .parent()
            .ok_or_else(|| io::Error::other("no broker directory"))?;
        let path = dir.join("sweet-core-server.exe");
        if path.is_file() {
            Ok(path)
        } else {
            Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("missing {}", path.display()),
            ))
        }
    }

    fn dictionary_paths(explicit: Option<&Path>) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        if let Some(path) = explicit {
            paths.push(path.to_path_buf());
        }
        if let Ok(path) = std::env::var("SWEET_IME_DICT") {
            paths.push(PathBuf::from(path));
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            paths.push(dir.join("system.dict"));
            paths.push(dir.join("data").join("system.dict"));
        }
        if let Some(dir) = sweet_engine::paths::data_dir() {
            paths.push(dir.join("system.dict"));
        }
        if let Some(dir) = option_env!("SWEET_IME_DATADIR") {
            paths.push(PathBuf::from(dir).join("system.dict"));
        }
        paths
    }
}

#[cfg(windows)]
fn log(message: &str) {
    use std::io::Write;

    #[cfg(debug_assertions)]
    eprintln!("sweet-core-broker: {message}");
    let Some(dir) = sweet_engine::paths::data_dir() else {
        return;
    };
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("core-broker.log");
    if std::fs::metadata(&path).is_ok_and(|m| m.len() > 256 * 1024) {
        let _ = std::fs::remove_file(&path);
    }
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(file, "{message}");
    }
}

#[cfg(windows)]
use win::run;

#[cfg(all(test, windows))]
mod tests {
    use super::win::sensitive_for_app_container;
    use sweet_core_ipc::{CoreOptions, Request};

    fn options() -> CoreOptions {
        CoreOptions {
            private_mode: false,
            neural: true,
            learning: true,
            english_words: true,
            english_katakana: true,
            auto_low_load: false,
        }
    }

    #[test]
    fn app_container_cannot_stop_or_teach_the_core() {
        assert!(sensitive_for_app_container(&Request::Shutdown));
        assert!(sensitive_for_app_container(&Request::Learn {
            reading: "かな".into(),
            surface: "仮名".into(),
        }));
        assert!(sensitive_for_app_container(&Request::NoteTypedWord {
            reading: "かな".into(),
            word: "仮名".into(),
        }));
        assert!(sensitive_for_app_container(&Request::ApplyOptions(
            options()
        )));
        assert!(sensitive_for_app_container(&Request::ReleaseMemory));
        assert!(!sensitive_for_app_container(&Request::Hello));
        assert!(!sensitive_for_app_container(&Request::Status));
        assert!(!sensitive_for_app_container(&Request::Convert {
            text: "kana".into(),
            boundaries: Vec::new(),
            n: 1,
        }));
        assert!(!sensitive_for_app_container(&Request::LiveStep {
            text: "kana".into(),
            left_context: String::new(),
            min_step_cost: 3800,
            suggest_limit: 5,
            min_tail_chars: 2,
        }));
        assert!(!sensitive_for_app_container(&Request::Cancel { id: 42 }));
    }

    #[test]
    fn spawns_real_core_server_in_hardened_app_container() {
        use std::ffi::OsStr;
        use std::path::PathBuf;
        use sweet_core_ipc::sandbox::{SandboxPaths, windows_app_container::spawn_app_container};
        use sweet_core_ipc::{Response, read_json, write_json};

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dict = root.join("data/system.dict");
        let server = root.join("target/debug/sweet-core-server.exe");
        if !dict.is_file() || !server.is_file() {
            return;
        }
        let temp = std::env::temp_dir().join(format!("sweet-broker-ac-e2e-{}", std::process::id()));
        let data = temp.join("data");
        let config = temp.join("config");
        let cache = data.join("cache");
        let _ = std::fs::create_dir_all(&data);
        let log_file = data.join("core-server.log");
        let _ = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_file);
        let sandbox_paths = SandboxPaths {
            read_only: vec![dict.clone(), server.clone(), data.clone()],
            read_write: vec![config.clone(), cache, log_file],
            unix_socket: None,
            allow_unix_socket: false,
        };
        let args = [
            OsStr::new("--stdio"),
            OsStr::new("--dict"),
            dict.as_os_str(),
            OsStr::new("--data-dir"),
            data.as_os_str(),
            OsStr::new("--config-dir"),
            config.as_os_str(),
        ];
        let mut child =
            spawn_app_container(&server, &args, &sandbox_paths).expect("spawn core in AC");
        assert_eq!(
            sweet_core_ipc::is_app_container_process(child.pid()),
            Some(true)
        );
        write_json(&mut child.stdin, &Request::Hello).unwrap();
        let hello: Response = read_json(&mut child.stdout).unwrap();
        assert!(matches!(hello, Response::Status { .. }), "got {hello:?}");

        write_json(
            &mut child.stdin,
            &Request::Convert {
                text: "かな".into(),
                boundaries: Vec::new(),
                n: 3,
            },
        )
        .unwrap();
        let conv: Response = read_json(&mut child.stdout).unwrap();
        match conv {
            Response::Conversions(items) => assert!(!items.is_empty()),
            other => panic!("expected conversions, got {other:?}"),
        }

        // One-way Cancel before ConvertBest must cancel the conversion and
        // preserve 1:1 request/response framing on stdout.
        write_json(&mut child.stdin, &Request::Cancel { id: 99 }).unwrap();
        write_json(
            &mut child.stdin,
            &Request::ConvertBest {
                text: "かな".into(),
                boundaries: Vec::new(),
                left_context: String::new(),
                cancel_id: Some(99),
            },
        )
        .unwrap();
        let cancelled: Response = read_json(&mut child.stdout).unwrap();
        match cancelled {
            Response::Conversions(items) => assert!(items.is_empty()),
            other => panic!("expected empty cancelled conversions, got {other:?}"),
        }

        // Verify DPAPI-protected learning history persists from inside the
        // hardened AppContainer.
        write_json(
            &mut child.stdin,
            &Request::Learn {
                reading: "かな".into(),
                surface: "仮名".into(),
            },
        )
        .unwrap();
        let learned: Response = read_json(&mut child.stdout).unwrap();
        assert!(matches!(learned, Response::Ok), "got {learned:?}");
        let history_bytes =
            std::fs::read(config.join("history.tsv")).expect("history.tsv not written in AC");
        assert!(
            sweet_engine::user_file::is_encrypted_bytes(&history_bytes),
            "AppContainer history.tsv must be DPAPI-encrypted"
        );

        write_json(&mut child.stdin, &Request::Shutdown).unwrap();
        let _: Response = read_json(&mut child.stdout).unwrap();
        drop(child);
        let _ = std::fs::remove_dir_all(&temp);
    }
}
