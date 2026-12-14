//! Hard deadlines for blocking IPC operations.

#[cfg(windows)]
use std::sync::Arc;
use std::time::Duration;

/// A hard deadline for one blocking IPC operation on the current thread or handle.
///
/// Backed by a single lazy watchdog timer thread that periodically re-cancels
/// stalled I/O until disarmed by dropping the guard.
#[cfg(windows)]
mod watchdog {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::IO::{CancelIoEx, CancelSynchronousIo};

    const RETRY_INTERVAL: Duration = Duration::from_millis(15);

    pub(super) enum WatchdogOp {
        Thread(usize),
        Handle(usize),
    }

    struct WatchdogEntry {
        id: u64,
        op: WatchdogOp,
        next_fire: Instant,
        expired: Arc<AtomicBool>,
    }

    #[derive(Default)]
    struct WatchdogState {
        next_id: u64,
        entries: Vec<WatchdogEntry>,
        started: bool,
    }

    struct Watchdog {
        lock: Mutex<WatchdogState>,
        cv: Condvar,
    }

    static WATCHDOG: OnceLock<Watchdog> = OnceLock::new();

    fn instance() -> &'static Watchdog {
        WATCHDOG.get_or_init(|| Watchdog {
            lock: Mutex::new(WatchdogState::default()),
            cv: Condvar::new(),
        })
    }

    fn watchdog_loop() {
        let watchdog = instance();
        let mut state = watchdog.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let Some(earliest) = state.entries.iter().map(|e| e.next_fire).min() else {
                state = watchdog.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            let now = Instant::now();
            if earliest > now {
                let (next_state, _) = watchdog
                    .cv
                    .wait_timeout(state, earliest - now)
                    .unwrap_or_else(|e| e.into_inner());
                state = next_state;
                continue;
            }
            for entry in &mut state.entries {
                if entry.next_fire <= now {
                    entry.expired.store(true, Ordering::Release);
                    unsafe {
                        match entry.op {
                            WatchdogOp::Thread(handle) => {
                                let _ = CancelSynchronousIo(handle as HANDLE);
                            }
                            WatchdogOp::Handle(handle) => {
                                let _ = CancelIoEx(handle as HANDLE, std::ptr::null());
                            }
                        }
                    }
                    entry.next_fire = now + RETRY_INTERVAL;
                }
            }
            state = watchdog
                .cv
                .wait_timeout(state, RETRY_INTERVAL)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    pub(super) fn register(
        op: WatchdogOp,
        timeout: Duration,
        expired: Arc<AtomicBool>,
    ) -> Option<u64> {
        let watchdog = instance();
        let mut state = watchdog.lock.lock().unwrap_or_else(|e| e.into_inner());
        if !state.started {
            if std::thread::Builder::new()
                .name("sweet-ime-watchdog".into())
                .spawn(watchdog_loop)
                .is_err()
            {
                return None;
            }
            state.started = true;
        }
        let id = state.next_id;
        state.next_id = state.next_id.wrapping_add(1);
        state.entries.push(WatchdogEntry {
            id,
            op,
            next_fire: Instant::now() + timeout,
            expired,
        });
        watchdog.cv.notify_one();
        Some(id)
    }

    pub(super) fn unregister(id: u64) {
        let watchdog = instance();
        let mut state = watchdog.lock.lock().unwrap_or_else(|e| e.into_inner());
        state.entries.retain(|entry| entry.id != id);
        watchdog.cv.notify_one();
    }

    pub(super) fn close_handle(handle: usize) {
        if handle != 0 {
            unsafe {
                let _ = CloseHandle(handle as HANDLE);
            }
        }
    }
}

#[cfg(windows)]
pub struct Deadline {
    id: Option<u64>,
    owned_thread: usize,
    expired: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(windows)]
impl Deadline {
    /// Whether the watchdog cancelled the operation.
    pub fn expired(&self) -> bool {
        self.expired.load(std::sync::atomic::Ordering::Acquire)
    }
}

#[cfg(windows)]
impl Drop for Deadline {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            watchdog::unregister(id);
        }
        if self.owned_thread != 0 {
            watchdog::close_handle(self.owned_thread);
        }
    }
}

#[cfg(windows)]
pub fn deadline_after(timeout: Duration) -> Deadline {
    use std::sync::atomic::AtomicBool;
    use windows_sys::Win32::System::Threading::{GetCurrentThreadId, OpenThread, THREAD_TERMINATE};

    let expired = Arc::new(AtomicBool::new(false));
    let thread = unsafe { OpenThread(THREAD_TERMINATE, 0, GetCurrentThreadId()) };
    if thread.is_null() {
        return Deadline {
            id: None,
            owned_thread: 0,
            expired,
        };
    }
    let thread = thread as usize;
    let Some(id) = watchdog::register(
        watchdog::WatchdogOp::Thread(thread),
        timeout,
        expired.clone(),
    ) else {
        watchdog::close_handle(thread);
        return Deadline {
            id: None,
            owned_thread: 0,
            expired,
        };
    };
    Deadline {
        id: Some(id),
        owned_thread: thread,
        expired,
    }
}

/// A deadline for pending overlapped I/O on a named-pipe handle.
///
/// `interprocess` opens Windows named pipes in overlapped mode, so
/// `CancelSynchronousIo` does not reach their reads. `CancelIoEx` does.
/// The caller must keep the handle open until the guard is dropped.
#[cfg(windows)]
pub fn deadline_handle(handle: std::os::windows::io::RawHandle, timeout: Duration) -> Deadline {
    use std::sync::atomic::AtomicBool;

    let expired = Arc::new(AtomicBool::new(false));
    let id = watchdog::register(
        watchdog::WatchdogOp::Handle(handle as usize),
        timeout,
        expired.clone(),
    );
    Deadline {
        id,
        owned_thread: 0,
        expired,
    }
}

#[cfg(not(windows))]
pub struct Deadline;

#[cfg(not(windows))]
impl Deadline {
    pub fn expired(&self) -> bool {
        false
    }
}

#[cfg(not(windows))]
pub fn deadline_after(_: Duration) -> Deadline {
    Deadline
}
