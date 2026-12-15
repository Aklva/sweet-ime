//! Background refinement shared by desktop input frontends.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::{Conversion, Converter, ConverterApi};

impl Conversion {
    /// UTF-8 offset in the requested reading, independent of the displayed text.
    pub fn last_segment_start_byte(&self, reading: &str) -> Option<usize> {
        let last = self.segments.last()?;
        if last.reading.is_empty() || last.surface.is_empty() {
            return None;
        }
        reading.strip_suffix(&last.reading).map(str::len)
    }
}

/// Default settle window before running neural live refinement (0 = off).
const DEFAULT_LIVE_DEBOUNCE: Duration = Duration::ZERO;

type Completion = Box<dyn FnOnce(String, Conversion) + Send>;

struct Job {
    window: Option<isize>,
    converter: &'static (dyn ConverterApi + Send + Sync),
    reading: String,
    left_context: String,
    debounce: Duration,
    done: Completion,
    submitted_at: Instant,
    /// Set when a newer request for the same window replaces this one while
    /// it runs, so the reranker can stop before finishing.
    cancel: Arc<AtomicBool>,
}

impl Job {
    fn replaced_by(&self, newer: &Job) -> bool {
        self.window.is_some()
            && newer.window == self.window
            && (newer.reading != self.reading || newer.left_context != self.left_context)
    }
}

/// The request being converted: its window, reading, left context and flag.
type Running = (Option<isize>, String, String, Arc<AtomicBool>);

struct PendingState {
    started: bool,
    job: Option<Job>,
    generation: u64,
    running: Option<Running>,
}

/// A process-lifetime worker that retains only the latest pending request.
pub struct LiveConversionWorker {
    pending: Mutex<PendingState>,
    ready: Condvar,
}

impl Default for LiveConversionWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveConversionWorker {
    pub const fn new() -> Self {
        Self {
            pending: Mutex::new(PendingState {
                started: false,
                job: None,
                generation: 0,
                running: None,
            }),
            ready: Condvar::new(),
        }
    }

    /// Replaces any pending request using the default debounce window. The
    /// callback receives the reading and refined result on the worker thread.
    pub fn submit(
        &'static self,
        converter: &'static (dyn ConverterApi + Send + Sync),
        reading: String,
        left_context: String,
        done: impl FnOnce(String, Conversion) + Send + 'static,
    ) {
        self.submit_with_debounce(
            converter,
            reading,
            left_context,
            DEFAULT_LIVE_DEBOUNCE,
            done,
        );
    }

    /// Replaces any pending request with a caller-chosen settle delay.
    /// `Duration::ZERO` runs immediately without waiting.
    pub fn submit_with_debounce(
        &'static self,
        converter: &'static (dyn ConverterApi + Send + Sync),
        reading: String,
        left_context: String,
        debounce: Duration,
        done: impl FnOnce(String, Conversion) + Send + 'static,
    ) {
        self.enqueue(Job {
            window: None,
            converter,
            reading,
            left_context,
            debounce,
            done: Box::new(done),
            submitted_at: Instant::now(),
            cancel: Arc::default(),
        });
    }

    /// Refines a window's current reading. A different request for that same
    /// window can stop obsolete work between conversion stages.
    pub fn submit_for_window(
        &'static self,
        window: isize,
        converter: &'static (dyn ConverterApi + Send + Sync),
        reading: String,
        left_context: String,
        debounce: Duration,
        done: impl FnOnce(String, Conversion) + Send + 'static,
    ) {
        self.enqueue(Job {
            window: Some(window),
            converter,
            reading,
            left_context,
            debounce,
            done: Box::new(done),
            submitted_at: Instant::now(),
            cancel: Arc::default(),
        });
    }

    /// Cancels any active or queued live conversion belonging to `window`.
    pub fn cancel_window(&self, window: isize) {
        let dropped = {
            let mut state = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((running_window, _, _, cancel)) = &state.running
                && *running_window == Some(window)
            {
                crate::cancel::signal(cancel);
            }
            if state
                .job
                .as_ref()
                .is_some_and(|job| job.window == Some(window))
            {
                state.generation = state.generation.wrapping_add(1);
                state.job.take()
            } else {
                None
            }
        };
        self.ready.notify_one();
        drop(dropped);
    }

    fn enqueue(&'static self, job: Job) {
        let replaced = {
            let mut state = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if !state.started
                && std::thread::Builder::new()
                    .name("sweet-ime-live".into())
                    .spawn(|| self.run())
                    .is_ok()
            {
                state.started = true;
            }
            if let Some((window, reading, left_context, cancel)) = &state.running
                && job.window.is_some()
                && job.window == *window
                && (job.reading != *reading || job.left_context != *left_context)
            {
                crate::cancel::signal(cancel);
            }
            state.generation = state.generation.wrapping_add(1);
            state.job.replace(job)
        };
        self.ready.notify_one();
        drop(replaced);
    }

    fn run(&self) {
        loop {
            let job = {
                let mut state = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    state = self
                        .ready
                        .wait_while(state, |s| s.job.is_none())
                        .unwrap_or_else(|e| e.into_inner());
                    let generation = state.generation;
                    let Some(job) = state.job.as_ref() else {
                        continue;
                    };
                    let (debounce, elapsed) = (job.debounce, job.submitted_at.elapsed());
                    if !debounce.is_zero()
                        && let Some(wait) = debounce.checked_sub(elapsed)
                    {
                        let (next_state, _) = self
                            .ready
                            .wait_timeout_while(state, wait, |s| s.generation == generation)
                            .unwrap_or_else(|e| e.into_inner());
                        state = next_state;
                        if state.generation != generation {
                            continue;
                        }
                    }
                    if let Some(job) = state.job.take() {
                        state.running = Some((
                            job.window,
                            job.reading.clone(),
                            job.left_context.clone(),
                            Arc::clone(&job.cancel),
                        ));
                        break job;
                    }
                }
            };
            let still_needed = || {
                !job.cancel.load(Ordering::Relaxed)
                    && !self
                        .pending
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .job
                        .as_ref()
                        .is_some_and(|pending| job.replaced_by(pending))
            };
            let result = catch_unwind(AssertUnwindSafe(|| {
                crate::cancel::with_flag(&job.cancel, || {
                    job.converter
                        .convert_best_while(&job.reading, &[], &job.left_context, &still_needed)
                        .into_iter()
                        .next()
                })
            }));
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .running = None;
            if let Ok(Some(refinement)) = result
                && still_needed()
            {
                (job.done)(job.reading, refinement);
            }
        }
    }
}

impl Converter {
    /// Refines the whole reading with the current reranker settings.
    pub fn refine_live(&self, reading: &str, left_context: &str) -> Option<String> {
        self.convert_best(reading, &[], left_context)
            .first()
            .map(|conversion| conversion.surface())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::time::Duration;

    use crate::Dictionary;

    use super::*;

    #[test]
    fn newer_reading_for_the_same_window_skips_obsolete_generation() {
        struct PausedReranker {
            started: Sender<()>,
            release: Mutex<Receiver<()>>,
            generated: Sender<String>,
        }

        impl crate::Reranker for PausedReranker {
            fn choose(&self, reading: &str, _: &str, _: &[crate::Conversion]) -> Option<usize> {
                if reading == "こうえん" {
                    self.started.send(()).unwrap();
                    self.release.lock().unwrap().recv().unwrap();
                }
                None
            }

            fn generate(&self, reading: &str, _: &str, _: &crate::Conversion) -> Option<String> {
                self.generated.send(reading.to_owned()).unwrap();
                None
            }
        }

        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/system.dict");
        let Ok(dictionary) = Dictionary::open(path) else {
            return;
        };
        static WORKER: LiveConversionWorker = LiveConversionWorker::new();
        let (started_tx, started_rx) = channel();
        let (release_tx, release_rx) = channel();
        let (generated_tx, generated_rx) = channel();
        let converter = Box::leak(Box::new(Converter::new(dictionary).with_reranker(
            Box::new(PausedReranker {
                started: started_tx,
                release: Mutex::new(release_rx),
                generated: generated_tx,
            }),
        )));
        let timeout = Duration::from_secs(5);
        let (done_tx, done_rx) = channel();
        let old_done = done_tx.clone();
        WORKER.submit_for_window(
            1,
            converter,
            "こうえん".into(),
            String::new(),
            Duration::ZERO,
            move |reading, _| old_done.send(reading).unwrap(),
        );
        started_rx.recv_timeout(timeout).unwrap();
        let latest = "こうえんにいく";
        WORKER.submit_for_window(
            1,
            converter,
            latest.into(),
            String::new(),
            Duration::ZERO,
            move |reading, _| done_tx.send(reading).unwrap(),
        );
        release_tx.send(()).unwrap();

        assert_eq!(done_rx.recv_timeout(timeout).unwrap(), latest);
        assert_eq!(generated_rx.try_recv().unwrap(), latest);
        assert!(generated_rx.try_recv().is_err());
    }

    #[test]
    fn newer_reading_for_the_same_window_cancels_the_running_conversion() {
        struct PausedReranker {
            started: Sender<()>,
            release: Mutex<Receiver<()>>,
            cancelled: Sender<(String, bool)>,
        }

        impl crate::Reranker for PausedReranker {
            fn choose(&self, reading: &str, _: &str, _: &[crate::Conversion]) -> Option<usize> {
                if reading == "こうえん" {
                    self.started.send(()).unwrap();
                    self.release.lock().unwrap().recv().unwrap();
                }
                let cancelled = crate::cancel::is_cancelled();
                self.cancelled
                    .send((reading.to_owned(), cancelled))
                    .unwrap();
                None
            }
        }

        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/system.dict");
        let Ok(dictionary) = Dictionary::open(path) else {
            return;
        };
        static WORKER: LiveConversionWorker = LiveConversionWorker::new();
        let (started_tx, started_rx) = channel();
        let (release_tx, release_rx) = channel();
        let (cancelled_tx, cancelled_rx) = channel();
        let converter = Box::leak(Box::new(Converter::new(dictionary).with_reranker(
            Box::new(PausedReranker {
                started: started_tx,
                release: Mutex::new(release_rx),
                cancelled: cancelled_tx,
            }),
        )));
        let timeout = Duration::from_secs(5);
        let (done_tx, done_rx) = channel();
        let old_done = done_tx.clone();
        WORKER.submit_for_window(
            1,
            converter,
            "こうえん".into(),
            String::new(),
            Duration::ZERO,
            move |reading, _| old_done.send(reading).unwrap(),
        );
        started_rx.recv_timeout(timeout).unwrap();
        let latest = "こうえんにいく";
        WORKER.submit_for_window(
            1,
            converter,
            latest.into(),
            String::new(),
            Duration::ZERO,
            move |reading, _| done_tx.send(reading).unwrap(),
        );
        release_tx.send(()).unwrap();

        assert_eq!(done_rx.recv_timeout(timeout).unwrap(), latest);
        let seen: Vec<_> = cancelled_rx.try_iter().collect();
        assert!(seen.contains(&("こうえん".into(), true)), "{seen:?}");
        assert!(
            seen.iter()
                .filter(|(reading, _)| reading == latest)
                .all(|&(_, cancelled)| !cancelled),
            "{seen:?}"
        );
        assert!(!crate::cancel::is_cancelled());
    }

    #[test]
    fn keeps_only_the_latest_pending_reading() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/system.dict");
        let Ok(dictionary) = Dictionary::open(path) else {
            return;
        };
        static WORKER: LiveConversionWorker = LiveConversionWorker::new();
        let converter = Box::leak(Box::new(Converter::new(dictionary)));
        let timeout = Duration::from_secs(5);
        let (started_tx, started_rx) = channel();
        let (release_tx, release_rx) = channel();
        WORKER.submit(converter, "きょう".into(), String::new(), move |_, _| {
            let _ = started_tx.send(());
            let _ = release_rx.recv_timeout(timeout);
        });
        started_rx.recv_timeout(timeout).unwrap();

        let (result_tx, result_rx) = channel();
        let superseded = result_tx.clone();
        WORKER.submit(
            converter,
            "あした".into(),
            String::new(),
            move |reading, refinement| {
                let _ = superseded.send((reading, refinement));
            },
        );
        let reading = "にほんご";
        let expected = converter.convert_best(reading, &[], "").remove(0);
        WORKER.submit(
            converter,
            reading.into(),
            String::new(),
            move |reading, refinement| {
                let _ = result_tx.send((reading, refinement));
            },
        );
        release_tx.send(()).unwrap();

        assert_eq!(
            result_rx.recv_timeout(timeout).unwrap(),
            (reading.into(), expected)
        );
        assert!(result_rx.try_recv().is_err());
    }

    #[test]
    fn cancel_window_cancels_active_and_drops_pending_for_target_window() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/system.dict");
        let Ok(dictionary) = Dictionary::open(path) else {
            return;
        };
        struct CancelReranker {
            started: std::sync::mpsc::Sender<()>,
            release: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
            saw_cancelled: Mutex<Option<std::sync::mpsc::Sender<bool>>>,
        }
        impl crate::Reranker for CancelReranker {
            fn candidates(&self) -> usize {
                2
            }
            fn choose(&self, _: &str, _: &str, _: &[crate::Conversion]) -> Option<usize> {
                let _ = self.started.send(());
                if let Some(rx) = self.release.lock().unwrap().take() {
                    let _ = rx.recv_timeout(Duration::from_secs(5));
                }
                if let Some(tx) = self.saw_cancelled.lock().unwrap().take() {
                    let _ = tx.send(crate::cancel::is_cancelled());
                }
                None
            }
        }
        let (started_tx, started_rx) = channel();
        let (release_tx, release_rx) = channel();
        let (cancelled_tx, cancelled_rx) = channel();
        static WORKER: LiveConversionWorker = LiveConversionWorker::new();
        let converter = Box::leak(Box::new(Converter::new(dictionary).with_reranker(
            Box::new(CancelReranker {
                started: started_tx,
                release: Mutex::new(Some(release_rx)),
                saw_cancelled: Mutex::new(Some(cancelled_tx)),
            }),
        )));
        let (done_tx, done_rx) = channel();
        WORKER.submit_for_window(
            7,
            converter,
            "こうえん".into(),
            String::new(),
            Duration::ZERO,
            move |reading, _| {
                let _ = done_tx.send(reading);
            },
        );
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        // Queue a second pending job for the same window, then cancel the window.
        let (pending_tx, pending_rx) = channel();
        WORKER.submit_for_window(
            7,
            converter,
            "こうえん".into(),
            String::new(),
            Duration::from_secs(1),
            move |reading, _| {
                let _ = pending_tx.send(reading);
            },
        );
        WORKER.cancel_window(7);
        release_tx.send(()).unwrap();
        assert!(cancelled_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        let _ = done_rx.recv_timeout(Duration::from_secs(5));
        assert!(pending_rx.try_recv().is_err());
    }
}
