//! Conversion policy, v2 by default. `SWEET_ENGINE=v1` selects the
//! previous policy. Selected once so cached paths cannot cross between
//! engines. No probing hardware on the keystroke hot path.
use crate::system_load::LoadState;
use std::sync::OnceLock;

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SWEET_ENGINE").as_deref() != Ok("v1"))
}

fn slots(threads: usize, load: LoadState, base: usize) -> usize {
    if load.high_memory {
        return (base / 4).max(1);
    }
    if threads <= 2 {
        return (base / 2).max(1);
    }
    if load.high_cpu || threads >= 8 {
        return base * 2;
    }
    base
}

pub(crate) fn cache_slots(base: usize) -> usize {
    if !enabled() {
        return base;
    }
    static THREADS: OnceLock<usize> = OnceLock::new();
    let threads =
        *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from));
    slots(threads, crate::system_load::state(), base)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn memory_pressure_wins_over_cpu_and_core_count() {
        let mut load = LoadState::NORMAL;
        assert_eq!(slots(2, load, 16), 8);
        assert_eq!(slots(4, load, 16), 16);
        assert_eq!(slots(12, load, 16), 32);
        load.high_cpu = true;
        assert_eq!(slots(4, load, 16), 32);
        load.high_memory = true;
        assert_eq!(slots(12, load, 16), 4);
    }
}
