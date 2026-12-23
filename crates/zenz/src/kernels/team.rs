use std::sync::OnceLock;

pub(crate) fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let avail = std::thread::available_parallelism().map_or(1, |n| n.get());
        // Leave headroom for OS/UI threads while allowing multi-row batches to
        // use enough hardware prefetch streams to saturate L3/DRAM bandwidth.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let n = if avail > 8 {
            (avail * 2 / 3).clamp(6, 8)
        } else {
            avail.clamp(1, 8)
        };
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let n = if avail > 8 {
            (avail - 2).clamp(6, 10)
        } else {
            avail.clamp(1, 8)
        };
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("sweet-zenz-{i}"))
            .build()
            .expect("thread pool")
    })
}

// Keep the frequently written arrival count off the cache line polled by
// waiting peers. The last arrival publishes the completed phase just once.
#[repr(align(64))]
struct Arrivals(std::sync::atomic::AtomicUsize);

/// Sense-reversing spin barrier with a parking fallback on preemption.
pub(crate) struct TeamBarrier {
    threads: usize,
    state: Arrivals,
    released: std::sync::atomic::AtomicUsize,
    aborted: std::sync::atomic::AtomicBool,
    park_mu: std::sync::Mutex<()>,
    park_cv: std::sync::Condvar,
}

impl TeamBarrier {
    const COUNT_MASK: usize = 0x7f;
    const PARKED_BIT: usize = 0x80;

    pub(crate) fn new(threads: usize) -> Self {
        debug_assert!(threads <= Self::COUNT_MASK);
        Self {
            threads,
            state: Arrivals(std::sync::atomic::AtomicUsize::new(0)),
            released: std::sync::atomic::AtomicUsize::new(0),
            aborted: std::sync::atomic::AtomicBool::new(false),
            park_mu: std::sync::Mutex::new(()),
            park_cv: std::sync::Condvar::new(),
        }
    }

    /// Wakes every peer waiting on this barrier if a worker unwinds on panic.
    #[cold]
    pub(crate) fn abort(&self) {
        use std::sync::atomic::Ordering::Release;
        let guard = self.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.aborted.store(true, Release);
        drop(guard);
        self.park_cv.notify_all();
    }

    #[inline]
    pub(crate) fn wait(&self) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        if self.threads <= 1 || self.aborted.load(Acquire) {
            return;
        }
        let prev = self.state.0.fetch_add(1, AcqRel);
        let epoch = prev >> 8;
        let next_state = epoch.wrapping_add(1) << 8;
        let arrived = (prev & Self::COUNT_MASK) + 1;
        if arrived == self.threads {
            let guard = (prev & Self::PARKED_BIT != 0)
                .then(|| self.park_mu.lock().unwrap_or_else(|e| e.into_inner()));
            self.state.0.store(next_state, Release);
            self.released.store(next_state, Release);
            if let Some(guard) = guard {
                drop(guard);
                self.park_cv.notify_all();
            }
            return;
        }
        for _ in 0..8192 {
            // A slow waiter can observe the state reset just before publication.
            // Match the exact target so it cannot mistake a stale phase for release.
            if self.released.load(Acquire) == next_state || self.aborted.load(Acquire) {
                return;
            }
            std::hint::spin_loop();
        }
        self.wait_slow(epoch);
    }

    #[cold]
    fn wait_slow(&self, epoch: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        loop {
            let mut guard = self.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            let mut all_arrived = false;
            loop {
                if self.aborted.load(Acquire) {
                    return;
                }
                let cur = self.state.0.load(Acquire);
                if (cur >> 8) != epoch {
                    return;
                }
                if (cur & Self::COUNT_MASK) == self.threads {
                    all_arrived = true;
                    break;
                }
                if (cur & Self::PARKED_BIT) != 0
                    || self
                        .state
                        .0
                        .compare_exchange_weak(cur, cur | Self::PARKED_BIT, AcqRel, Acquire)
                        .is_ok()
                {
                    break;
                }
            }
            if all_arrived {
                drop(guard);
                std::thread::yield_now();
                if (self.state.0.load(Acquire) >> 8) != epoch || self.aborted.load(Acquire) {
                    return;
                }
                continue;
            }
            while (self.state.0.load(Acquire) >> 8) == epoch && !self.aborted.load(Acquire) {
                guard = self.park_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            return;
        }
    }

    #[inline]
    pub(crate) fn sync_with(&self, tid: usize, setup: impl FnOnce()) {
        self.wait();
        if tid == 0 {
            setup();
        }
        self.wait();
    }
}

static TEAM_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct TeamActiveGuard;
impl Drop for TeamActiveGuard {
    fn drop(&mut self) {
        TEAM_ACTIVE.store(false, std::sync::atomic::Ordering::Release);
    }
}

struct BarrierAbortGuard<'a> {
    barrier: &'a TeamBarrier,
    armed: bool,
}

impl Drop for BarrierAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.barrier.abort();
        }
    }
}

pub(crate) fn team_threads(t: usize, e: usize) -> usize {
    if t == 0 || t.saturating_mul(e).saturating_mul(e) < (1 << 18) {
        return 1;
    }
    team_limit(
        t,
        pool().current_num_threads(),
        sweet_engine::system_load::state(),
    )
}

fn team_limit(t: usize, n: usize, load: sweet_engine::system_load::LoadState) -> usize {
    // The forward pass already runs in this pool. Workers split the same
    // weights and scratch buffers, so memory pressure alone doesn't require
    // serializing every projection. Still back off when CPU is busy too.
    if load.high_memory {
        return if load.high_cpu { 1 } else { n.min(4) };
    }
    let cap = if t == 1 {
        n.min(4)
    } else if t <= 8 {
        n.min(6)
    } else {
        n
    };
    if load.high_cpu { cap.min(2) } else { cap }
}

pub(crate) fn run_team(max_threads: usize, f: impl Fn(usize, usize, &TeamBarrier) + Sync) {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    let n = max_threads.min(pool().current_num_threads());
    if n <= 1
        || TEAM_ACTIVE
            .compare_exchange(false, true, Acquire, Relaxed)
            .is_err()
    {
        let b = TeamBarrier::new(1);
        f(0, 1, &b);
        return;
    }
    let _guard = TeamActiveGuard;
    let b = TeamBarrier::new(n);
    // `broadcast` guarantees every pool worker runs concurrently, so `n`
    // participants always reach the barrier without depending on work stealing.
    pool().broadcast(|ctx| {
        let tid = ctx.index();
        if tid < n {
            let mut abort_guard = BarrierAbortGuard {
                barrier: &b,
                armed: true,
            };
            f(tid, n, &b);
            abort_guard.armed = false;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_team_respects_pool_and_load_limits() {
        use sweet_engine::system_load::LoadState;
        for (high_cpu, high_memory, single, medium, batch) in [
            (false, false, 4, 6, 8),
            (true, false, 2, 2, 2),
            (false, true, 4, 4, 4),
            (true, true, 1, 1, 1),
        ] {
            let load = LoadState {
                high_cpu,
                high_memory,
            };
            for n in 1..=8 {
                assert_eq!(team_limit(1, n, load), n.min(single));
                assert_eq!(team_limit(5, n, load), n.min(medium));
                assert_eq!(team_limit(12, n, load), n.min(batch));
            }
        }
    }
    #[test]
    fn team_barrier_synchronizes_subset_and_full_pool() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool_n = pool().current_num_threads();
        for want in [1, 2.min(pool_n), pool_n] {
            let phase1 = AtomicUsize::new(0);
            let phase2 = AtomicUsize::new(0);
            run_team(want, |tid, threads, barrier| {
                assert_eq!(threads, want);
                phase1.fetch_add(1, Ordering::Relaxed);
                barrier.wait();
                assert_eq!(phase1.load(Ordering::Acquire), want);
                if tid == 0 {
                    phase2.store(42, Ordering::Release);
                }
                barrier.wait();
                assert_eq!(phase2.load(Ordering::Acquire), 42);
            });
        }
    }

    #[test]
    fn team_barrier_publishes_every_phase_across_wraparound() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let barrier = TeamBarrier::new(4);
        let start = usize::MAX << 8;
        barrier.state.0.store(start, Ordering::Relaxed);
        barrier.released.store(start, Ordering::Relaxed);
        let counts = [const { AtomicUsize::new(0) }; 4];
        std::thread::scope(|scope| {
            for (tid, count) in counts.iter().enumerate() {
                let barrier = &barrier;
                let counts = &counts;
                scope.spawn(move || {
                    let mut guard = BarrierAbortGuard {
                        barrier,
                        armed: true,
                    };
                    for phase in 1..=512 {
                        if phase % 128 == tid {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                        count.store(phase, Ordering::Relaxed);
                        barrier.wait();
                        for peer in counts {
                            assert_eq!(peer.load(Ordering::Relaxed), phase);
                        }
                        barrier.wait();
                    }
                    guard.armed = false;
                });
            }
        });
    }

    #[test]
    fn team_barrier_abort_unblocks_parked_peer() {
        let barrier = std::sync::Arc::new(TeamBarrier::new(2));
        let peer = std::sync::Arc::clone(&barrier);
        let handle = std::thread::spawn(move || {
            peer.wait();
        });
        std::thread::sleep(std::time::Duration::from_millis(2));
        barrier.abort();
        handle.join().expect("peer thread should unblock on abort");
    }
}
