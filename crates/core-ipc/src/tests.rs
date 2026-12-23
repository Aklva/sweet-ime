use super::*;
#[cfg(windows)]
use crate::peer::pipe_sddl;
#[cfg(unix)]
use crate::unix_stdio::NoSigpipeUnixStream;
use std::time::{SystemTime, UNIX_EPOCH};

fn test_dir(name: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "sweet-core-ipc-{name}-{}-{nanos}",
        std::process::id()
    ))
}

#[test]
fn shutdown_preempts_a_full_request_queue() {
    let dir = test_dir("queue");
    let server = Server::bind_in_with_token(&dir, "test-queue").unwrap();
    for queue in [RequestQueue::core(), RequestQueue::broker()] {
        let endpoint = server.endpoint().clone();
        let waker = server.waker();
        let clients = std::thread::spawn(move || {
            (0..18)
                .map(|_| {
                    Client::connect(&endpoint)
                        .inspect_err(|_| waker.wake())
                        .unwrap()
                })
                .collect::<Vec<_>>()
        });
        for _ in 0..16 {
            assert!(
                queue
                    .push_normal(server.accept().unwrap(), Request::Status)
                    .is_ok()
            );
        }
        assert!(
            queue
                .push_normal(server.accept().unwrap(), Request::Hello)
                .is_err()
        );
        queue.push_shutdown(server.accept().unwrap());
        let _clients = clients.join().unwrap();
        assert!(matches!(queue.pop(), Some((_, Request::Shutdown))));
        queue.close();
        for _ in 0..16 {
            assert!(matches!(queue.pop(), Some((_, Request::Status))));
        }
        assert!(queue.pop().is_none());
    }
    drop(server);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn round_trips_a_request_over_the_per_user_transport() {
    let dir = test_dir("test");
    // A developer machine may already run the installed per-user core.
    // Use a test token so this listener does not collide with it.
    let server = Server::bind_in_with_token(&dir, "test-round-trip").unwrap();
    let endpoint = server.endpoint().clone();
    let handle = std::thread::spawn(move || {
        let mut connection = server.accept().unwrap();
        assert_eq!(connection.peer_pid(), Some(std::process::id()));
        let request = connection.receive().unwrap();
        assert!(matches!(request, Request::Status));
        connection.respond(&Response::Ok).unwrap();
    });
    let mut client = Client::connect(&endpoint).unwrap();
    assert!(matches!(client.call(&Request::Status), Ok(Response::Ok)));
    handle.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn queue_preserves_raw_request_bytes() {
    let dir = test_dir("raw-queue");
    let server = Server::bind_in_with_token(&dir, "test-raw-queue").unwrap();
    let endpoint = server.endpoint().clone();
    let client_thread = std::thread::spawn(move || {
        let mut client = Client::connect(&endpoint).unwrap();
        assert!(matches!(client.call(&Request::Status), Ok(Response::Ok)));
    });
    let mut conn = server.accept().unwrap();
    let raw = conn.receive_raw().unwrap();
    let req: Request = serde_json::from_slice(&raw).unwrap();
    let queue = RequestQueue::broker();
    assert!(queue.push_normal_raw(conn, req, raw.clone()).is_ok());
    let (mut popped_conn, popped_req, popped_raw) = queue.pop_raw().unwrap();
    assert!(matches!(popped_req, Request::Status));
    assert_eq!(popped_raw, Some(raw));
    popped_conn.respond_raw(br#""Ok""#).unwrap();
    client_thread.join().unwrap();
    drop(server);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn wai_free_pipe_does_not_grant_app_containers() {
    let sid = "S-1-5-21-1";
    let desktop = pipe_sddl(sid, false);
    assert!(desktop.contains(sid));
    assert!(!desktop.contains(";;;AC)"));
    assert!(!desktop.contains("ML;;NW"));
    let wai = pipe_sddl(sid, true);
    assert!(wai.contains("(A;;0x0012019b;;;AC)"));
    assert!(!wai.contains("(A;;GA;;;AC)"));
    assert!(wai.contains("S:(ML;;NW;;;LW)"));
}

#[cfg(windows)]
#[test]
fn a_stalled_client_does_not_block_the_next_connection() {
    let dir = test_dir("stall");
    let server = Server::bind_in_with_token(&dir, "test-stall").unwrap();
    let endpoint = server.endpoint().clone();
    let handle = std::thread::spawn(move || {
        let mut stalled = server.accept().unwrap();
        let deadline = deadline_handle(stalled.raw_handle(), Duration::from_millis(100));
        assert!(stalled.receive().is_err());
        assert!(deadline.expired());
        drop(stalled);

        let mut next = server.accept().unwrap();
        assert!(matches!(next.receive(), Ok(Request::Status)));
        next.respond(&Response::Ok).unwrap();
    });

    let stalled = Client::connect(&endpoint).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    let mut client = Client::connect(&endpoint).unwrap();
    assert!(matches!(client.call(&Request::Status), Ok(Response::Ok)));
    drop(stalled);
    handle.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn a_client_deadline_cancels_a_stalled_response() {
    let dir = test_dir("stalled-response");
    let server = Server::bind_in_with_token(&dir, "test-stalled-response").unwrap();
    let endpoint = server.endpoint().clone();
    let handle = std::thread::spawn(move || {
        let mut connection = server.accept().unwrap();
        assert!(matches!(connection.receive(), Ok(Request::Status)));
        std::thread::sleep(Duration::from_millis(400));
        drop(connection);
    });

    let mut client = Client::connect(&endpoint).unwrap();
    let deadline = deadline_handle(client.raw_handle(), Duration::from_millis(100));
    assert!(client.call(&Request::Status).is_err());
    assert!(deadline.expired());
    handle.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn deadline_cancels_a_blocking_anonymous_pipe_read() {
    use std::os::windows::io::FromRawHandle;

    let mut read = std::ptr::null_mut();
    let mut write = std::ptr::null_mut();
    let created = unsafe {
        windows_sys::Win32::System::Pipes::CreatePipe(&mut read, &mut write, std::ptr::null(), 0)
    };
    assert_ne!(created, 0);
    let mut file = unsafe { std::fs::File::from_raw_handle(read) };
    let reader = std::thread::spawn(move || {
        let deadline = deadline_after(Duration::from_millis(100));
        let mut byte = [0u8; 1];
        let result = std::io::Read::read(&mut file, &mut byte);
        assert!(result.is_err());
        assert!(deadline.expired());
    });
    // The write end stays open, so the read blocks until the deadline.
    std::thread::sleep(Duration::from_millis(300));
    reader.join().unwrap();
    unsafe {
        let _ = windows_sys::Win32::Foundation::CloseHandle(write);
    }
}

#[cfg(windows)]
#[test]
fn deadline_expires_and_disarms() {
    let deadline = deadline_after(Duration::from_millis(50));
    std::thread::sleep(Duration::from_millis(200));
    assert!(deadline.expired());

    let deadline = deadline_after(Duration::from_secs(2));
    std::thread::sleep(Duration::from_millis(20));
    assert!(!deadline.expired());
}

#[cfg(windows)]
#[test]
fn checked_connect_rejects_an_image_mismatch() {
    let dir = test_dir("mismatch");
    let server = Server::bind_in_with_token(&dir, "test-mismatch").unwrap();
    let mut endpoint = server.endpoint().clone();
    endpoint.server = PathBuf::from(r"C:\definitely-not-this\core.exe");
    let result = Client::connect_checked(&endpoint);
    assert!(matches!(result, Err(ConnectError::ImageMismatch)));
    drop(server);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn current_process_is_not_an_app_container() {
    assert_eq!(is_app_container_process(std::process::id()), Some(false));
}

#[cfg(windows)]
#[test]
fn app_container_connect_skips_the_server_image_check() {
    let dir = test_dir("skip-image");
    let server = Server::bind_in_with_token(&dir, "test-app-container").unwrap();
    let mut endpoint = server.endpoint().clone();
    endpoint.server = std::path::PathBuf::from(r"C:\definitely-not-this\core.exe");
    let handle = std::thread::spawn(move || {
        let mut connection = server.accept().unwrap();
        let request = connection.receive().unwrap();
        assert!(matches!(request, Request::Status));
        connection.respond(&Response::Ok).unwrap();
    });
    let mut client = Client::connect_app_container(&endpoint).unwrap();
    assert!(matches!(client.call(&Request::Status), Ok(Response::Ok)));
    handle.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lock_conflicts_mean_another_server_is_running() {
    assert!(lock_conflict(&io::Error::from(io::ErrorKind::WouldBlock)));
    assert!(!lock_conflict(&io::Error::from(
        io::ErrorKind::PermissionDenied
    )));
    if cfg!(windows) {
        assert!(lock_conflict(&io::Error::from_raw_os_error(32)));
        assert!(lock_conflict(&io::Error::from_raw_os_error(33)));
    }
}

#[cfg(windows)]
#[test]
#[ignore]
fn app_container_pipe_dacl_probe() {
    use std::io::Write;
    use windows_sys::Win32::Foundation::{ERROR_ACCESS_DENIED, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::PIPE_ACCESS_DUPLEX;
    use windows_sys::Win32::System::Pipes::{
        CreateNamedPipeW, PIPE_READMODE_BYTE, PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
    };

    assert!(sandbox::is_current_process_app_container());
    let token = std::env::var("SWEET_TEST_PIPE_TOKEN").expect("missing SWEET_TEST_PIPE_TOKEN");
    let pipe_path = format!(r"\\.\pipe\sweet-ime-core-{token}");
    let wide = widestring::U16CString::from_str(&pipe_path).unwrap();

    // 1. Creating a competing pipe instance from an AppContainer must fail
    //    with ERROR_ACCESS_DENIED (`0x0012019b` omits FILE_CREATE_PIPE_INSTANCE).
    let rogue = unsafe {
        CreateNamedPipeW(
            wide.as_ptr(),
            PIPE_ACCESS_DUPLEX,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
            PIPE_UNLIMITED_INSTANCES,
            4096,
            4096,
            0,
            std::ptr::null(),
        )
    };
    assert_eq!(
        rogue, INVALID_HANDLE_VALUE,
        "AppContainer created rogue pipe"
    );
    assert_eq!(
        io::Error::last_os_error().raw_os_error(),
        Some(ERROR_ACCESS_DENIED as i32)
    );

    // 2. Normal client connection from the same AppContainer must succeed.
    let endpoint = Endpoint {
        token,
        server: PathBuf::from(r"C:\nonexistent\broker.exe"),
    };
    let mut client =
        Client::connect_app_container(&endpoint).expect("AppContainer client connect failed");
    assert!(matches!(client.call(&Request::Status), Ok(Response::Ok)));

    let mut stdout = io::stdout().lock();
    stdout.write_all(b"dacl-ok\n").unwrap();
    stdout.flush().unwrap();
}

#[cfg(windows)]
#[test]
fn app_container_can_connect_but_cannot_hijack_wai_pipe() {
    use std::ffi::OsStr;
    use std::io::Read;

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let token = format!("test-ac-dacl-{}-{nanos}", std::process::id());
    let dir = std::env::temp_dir().join(format!("sweet-core-ipc-ac-dacl-{token}"));
    let server = Server::bind_for_app_container_with_token(&dir, &token).unwrap();

    let accept_thread = std::thread::spawn(move || {
        let mut conn = server.accept().unwrap();
        assert_eq!(
            conn.peer_pid().and_then(is_app_container_process),
            Some(true)
        );
        assert!(matches!(conn.receive(), Ok(Request::Status)));
        assert_eq!(
            conn.authenticate_peer().unwrap(),
            PeerAuth {
                is_app_container: true
            }
        );
        conn.respond(&Response::Ok).unwrap();
    });

    let exe = std::env::current_exe().unwrap();
    let paths = sandbox::SandboxPaths {
        read_only: vec![exe.clone()],
        read_write: Vec::new(),
        unix_socket: None,
        allow_unix_socket: false,
    };
    // Pass the test pipe token via the process environment inherited by the child.
    unsafe { std::env::set_var("SWEET_TEST_PIPE_TOKEN", &token) };
    let mut child = sandbox::windows_app_container::spawn_app_container(
        &exe,
        &[
            OsStr::new("--exact"),
            OsStr::new("tests::app_container_pipe_dacl_probe"),
            OsStr::new("--ignored"),
            OsStr::new("--nocapture"),
        ],
        &paths,
    )
    .expect("spawn AppContainer DACL probe");
    unsafe { std::env::remove_var("SWEET_TEST_PIPE_TOKEN") };

    let mut output = String::new();
    child.stdout.read_to_string(&mut output).unwrap();
    assert!(
        output.contains("dacl-ok"),
        "AppContainer DACL probe failed: {output:?}"
    );
    accept_thread.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn unix_socketpair_round_trips_times_out_and_avoids_sigpipe() {
    use std::os::unix::net::UnixStream;

    let (mut parent, mut child) = UnixStream::pair().unwrap();
    parent
        .set_read_timeout(Some(Duration::from_millis(100)))
        .unwrap();
    parent
        .set_write_timeout(Some(Duration::from_millis(100)))
        .unwrap();
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        let one: libc::c_int = 1;
        unsafe {
            libc::setsockopt(
                parent.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_NOSIGPIPE,
                (&one as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }
    }

    // Persistent multi-request round trip over one socketpair.
    let handle = std::thread::spawn(move || {
        for _ in 0..2 {
            let req: Request = read_json(&mut child).unwrap();
            assert!(matches!(req, Request::Status));
            write_json(&mut child, &Response::Ok).unwrap();
        }
        // Third request: stall past the parent's read timeout, then exit.
        let _req: Request = read_json(&mut child).unwrap();
        std::thread::sleep(Duration::from_millis(250));
    });

    for _ in 0..2 {
        let mut io = NoSigpipeUnixStream(&mut parent);
        write_json(&mut io, &Request::Status).unwrap();
        let resp: Response = read_json(&mut io).unwrap();
        assert!(matches!(resp, Response::Ok));
    }

    {
        let mut io = NoSigpipeUnixStream(&mut parent);
        write_json(&mut io, &Request::Status).unwrap();
        let err = read_json::<_, Response>(&mut io).unwrap_err();
        assert!(matches!(
            err.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        ));
    }

    handle.join().unwrap();

    // Peer is closed now; writing must return an error rather than SIGPIPE.
    let mut io = NoSigpipeUnixStream(&mut parent);
    assert!(write_json(&mut io, &Request::Status).is_err());
}

#[test]
fn rejects_invalid_tokens_and_oversized_endpoint_files() {
    assert!(!is_valid_token(""));
    assert!(!is_valid_token("..\\evil"));
    assert!(!is_valid_token("bad/token"));
    assert!(!is_valid_token(&"a".repeat(65)));
    assert!(is_valid_token("abc-123_DEF"));

    let dir = std::env::temp_dir().join(format!("sweet-endpoint-cap-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let big = dir.join("big.json");
    std::fs::write(&big, vec![b' '; 64 * 1024 + 10]).unwrap();
    assert!(read_endpoint_at(&big).is_err());

    let bad_tok = dir.join("bad.json");
    std::fs::write(&bad_tok, r#"{"token":"../escape","server":"x"}"#).unwrap();
    assert!(read_endpoint_at(&bad_tok).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn server_respond_does_not_hang_when_client_never_reads() {
    let dir = test_dir("no-linger");
    let server = Server::bind_in_with_token(&dir, "test-no-linger").unwrap();
    let endpoint = server.endpoint().clone();
    let _client = Client::connect(&endpoint).unwrap();
    let mut conn = server.accept().unwrap();
    let start = Instant::now();
    // Responding to an unread client cancels flush after 250ms and evades linger_pool.
    let _ = conn.respond(&Response::Ok);
    drop(conn);
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "respond + drop hung for {:?}",
        start.elapsed()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn authenticate_peer_succeeds_for_current_user_and_recognizes_app_container() {
    let dir = test_dir("auth");
    let server = Server::bind_in_with_token(&dir, "test-auth").unwrap();
    let endpoint = server.endpoint().clone();
    let handle = std::thread::spawn(move || {
        let mut conn = server.accept().unwrap();
        let req = conn.receive().unwrap();
        assert!(matches!(req, Request::Status));
        let auth = conn.authenticate_peer().unwrap();
        assert!(!auth.is_app_container);
        conn.respond(&Response::Ok).unwrap();
    });
    let mut client = Client::connect(&endpoint).unwrap();
    assert!(matches!(client.call(&Request::Status), Ok(Response::Ok)));
    handle.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
