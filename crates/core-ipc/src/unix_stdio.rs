//! The private stdio connection to a child core server on Unix.

use std::io::{self, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::{Request, Response, read_json, write_json};

/// Private parent-owned bidirectional connection to a child `sweet-core-server
/// --stdio` over an unnamed `AF_UNIX` `socketpair`.
///
/// No filesystem path or abstract name is bound, so no other process (even
/// under the same UID) can connect to or spoof requests against the core.
/// Because the connection is persistent, each keystroke pays a single framed
/// read/write instead of a per-request connect handshake.
pub struct UnixStdioClient {
    reader: std::os::unix::net::UnixStream,
    writer: std::sync::Arc<std::sync::Mutex<std::os::unix::net::UnixStream>>,
    child: std::process::Child,
    failed: bool,
}

/// Cloneable sender that can write a one-way [`Request::Cancel`] to a running
/// `sweet-core-server --stdio` child while another thread waits on a response.
#[derive(Clone)]
pub struct UnixStdioCanceller {
    writer: std::sync::Arc<std::sync::Mutex<std::os::unix::net::UnixStream>>,
}

impl UnixStdioCanceller {
    pub fn cancel(&self, id: u64) -> io::Result<()> {
        let mut stream = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let mut transport = NoSigpipeUnixStream(&mut stream);
        write_json(&mut transport, &Request::Cancel { id })
    }
}

impl UnixStdioClient {
    /// Spawns `server_path --stdio [--dict <dict_path>]` wired to a private
    /// `socketpair` with `SO_RCVTIMEO`/`SO_SNDTIMEO` set to `timeout`.
    pub fn spawn(
        server_path: &Path,
        dict_path: Option<&Path>,
        timeout: Duration,
    ) -> io::Result<Self> {
        use std::os::fd::OwnedFd;
        use std::os::unix::net::UnixStream;
        use std::process::{Command, Stdio};

        if !server_path.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("missing {}", server_path.display()),
            ));
        }

        let (parent, child_end) = UnixStream::pair()?;
        parent.set_read_timeout(Some(timeout))?;
        parent.set_write_timeout(Some(timeout))?;
        #[cfg(target_os = "macos")]
        {
            use std::os::fd::AsRawFd;
            let one: libc::c_int = 1;
            let _ = unsafe {
                libc::setsockopt(
                    parent.as_raw_fd(),
                    libc::SOL_SOCKET,
                    libc::SO_NOSIGPIPE,
                    (&one as *const libc::c_int).cast(),
                    std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                )
            };
        }

        let parent_writer = parent.try_clone()?;
        let child_in = child_end.try_clone()?;
        let mut command = Command::new(server_path);
        command.arg("--stdio");
        if let Some(dict) = dict_path {
            command.arg("--dict").arg(dict);
        }
        command.stdin(Stdio::from(OwnedFd::from(child_in)));
        command.stdout(Stdio::from(OwnedFd::from(child_end)));
        command.stderr(Stdio::null());

        let child = command.spawn()?;
        Ok(Self {
            reader: parent,
            writer: std::sync::Arc::new(std::sync::Mutex::new(parent_writer)),
            child,
            failed: false,
        })
    }

    /// Returns a handle that can send one-way `Request::Cancel` frames without
    /// blocking on an in-flight response read.
    pub fn canceller(&self) -> UnixStdioCanceller {
        UnixStdioCanceller {
            writer: std::sync::Arc::clone(&self.writer),
        }
    }

    /// Updates both read and write timeouts on the private socketpair.
    pub fn set_timeout(&self, timeout: Duration) -> io::Result<()> {
        self.reader.set_read_timeout(Some(timeout))?;
        self.reader.set_write_timeout(Some(timeout))?;
        let writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        writer.set_read_timeout(Some(timeout))?;
        writer.set_write_timeout(Some(timeout))
    }

    /// Sends one framed request and waits for the matching framed response.
    pub fn call(&mut self, request: &Request) -> io::Result<Response> {
        {
            let mut stream = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            let mut transport = NoSigpipeUnixStream(&mut stream);
            if let Err(err) = write_json(&mut transport, request) {
                self.failed = true;
                return Err(err);
            }
        }
        let mut transport = NoSigpipeUnixStream(&mut self.reader);
        let result = read_json(&mut transport);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}

impl Drop for UnixStdioClient {
    fn drop(&mut self) {
        let _ = self.reader.shutdown(std::net::Shutdown::Both);
        if !self.failed {
            let deadline = Instant::now() + Duration::from_millis(200);
            loop {
                match self.child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    _ => break,
                }
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Wrapper around `UnixStream` that avoids `SIGPIPE` in shared-library hosts
/// (`fcitx5`, `ibus`, macOS IMK) without mutating process-wide signal handlers.
pub(crate) struct NoSigpipeUnixStream<'a>(pub(crate) &'a mut std::os::unix::net::UnixStream);

impl Read for NoSigpipeUnixStream<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            match self.0.read(buf) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                other => return other,
            }
        }
    }
}

impl Write for NoSigpipeUnixStream<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            loop {
                let n = unsafe {
                    libc::send(
                        self.0.as_raw_fd(),
                        buf.as_ptr().cast(),
                        buf.len(),
                        libc::MSG_NOSIGNAL,
                    )
                };
                if n >= 0 {
                    return Ok(n as usize);
                }
                let err = io::Error::last_os_error();
                if err.kind() != io::ErrorKind::Interrupted {
                    return Err(err);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.0.write(buf)
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
