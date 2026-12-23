use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

use super::{Connection, Request};

const CAPACITY: usize = 16;

#[derive(Default)]
struct RequestQueueState {
    items: VecDeque<(Connection, Request, Option<Vec<u8>>)>,
    shutdown: Option<Connection>,
    closed: bool,
}

/// Bounded FIFO shared by the core and broker. Shutdown has a dedicated
/// slot so it takes priority even when the normal queue is full.
pub struct RequestQueue {
    closing: &'static str,
    full: &'static str,
    lock: Mutex<RequestQueueState>,
    cv: Condvar,
}

impl RequestQueue {
    pub fn core() -> Self {
        Self::new("the core is shutting down", "the core queue is full")
    }

    pub fn broker() -> Self {
        Self::new("core broker is shutting down", "core broker queue is full")
    }

    fn new(closing: &'static str, full: &'static str) -> Self {
        Self {
            closing,
            full,
            lock: Mutex::new(RequestQueueState::default()),
            cv: Condvar::new(),
        }
    }

    pub fn push_normal(
        &self,
        conn: Connection,
        req: Request,
    ) -> Result<(), (Connection, &'static str)> {
        self.push_entry(conn, req, None)
    }

    pub fn push_normal_raw(
        &self,
        conn: Connection,
        req: Request,
        raw: Vec<u8>,
    ) -> Result<(), (Connection, &'static str)> {
        self.push_entry(conn, req, Some(raw))
    }

    fn push_entry(
        &self,
        conn: Connection,
        req: Request,
        raw: Option<Vec<u8>>,
    ) -> Result<(), (Connection, &'static str)> {
        let mut state = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed || state.shutdown.is_some() {
            return Err((conn, self.closing));
        }
        if state.items.len() >= CAPACITY {
            return Err((conn, self.full));
        }
        state.items.push_back((conn, req, raw));
        self.cv.notify_one();
        Ok(())
    }

    pub fn push_shutdown(&self, conn: Connection) {
        let mut state = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if state.shutdown.is_none() {
            state.shutdown = Some(conn);
        }
        self.cv.notify_all();
    }

    pub fn close(&self) {
        let mut state = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        self.cv.notify_all();
    }

    pub fn pop(&self) -> Option<(Connection, Request)> {
        self.pop_raw().map(|(conn, req, _)| (conn, req))
    }

    pub fn pop_raw(&self) -> Option<(Connection, Request, Option<Vec<u8>>)> {
        let mut state = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(conn) = state.shutdown.take() {
                return Some((conn, Request::Shutdown, None));
            }
            if let Some(item) = state.items.pop_front() {
                return Some(item);
            }
            if state.closed {
                return None;
            }
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
}
