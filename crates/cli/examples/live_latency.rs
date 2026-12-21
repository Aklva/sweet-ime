//! Measure synchronous key handling separately from live refinements.
//! Run with cargo run --release -p sweet-cli --example live_latency.
//! Set SWEET_ZENZ to the local model and SWEET_ZENZ_SIMD to select a CPU path.
//! Set SWEET_ZENZ_CACHE to a cache directory to measure shared Q8 weights.
//! Pass -- --dump to compare each pass against the first and write the
//! last pass's preedits and suggestions to stdout. With --fresh, release
//! conversion caches between passes while keeping the same loaded model.
use std::time::Instant;
use sweet_engine::{Converter, Dictionary, Key, Session, romaji};
use sweet_zenz::{Zenz, ZenzReranker};

fn everyday_keys() -> Vec<String> {
    let rules = romaji::default_rules();
    include_str!("../../../eval/everyday.tsv")
        .lines()
        .filter(|line| line.starts_with("OK:"))
        .map(|line| {
            // Omit the final question mark, which needs a shifted key.
            let reading = line.split('\t').nth(1).unwrap().trim_end_matches('？');
            let mut rest = reading;
            let mut keys = String::new();
            while !rest.is_empty() {
                if let Some(tail) = rest.strip_prefix('、') {
                    keys.push(',');
                    rest = tail;
                    continue;
                }
                let rule = rules
                    .iter()
                    .filter(|r| {
                        r.next.is_empty()
                            && !r.output.is_empty()
                            && rest.starts_with(&r.output)
                            && r.input != "n"
                    })
                    .min_by_key(|r| (std::cmp::Reverse(r.output.len()), r.input.len()))
                    .unwrap_or_else(|| panic!("no romaji for {rest}"));
                keys.push_str(&rule.input);
                rest = &rest[rule.output.len()..];
            }
            assert_eq!(romaji::to_hiragana(&keys), reading);
            keys
        })
        .collect()
}

fn stats(name: &str, mut times: Vec<u128>) {
    if times.is_empty() {
        return;
    }
    times.sort_unstable();
    let n = times.len();
    let mean = times.iter().sum::<u128>() as f64 / n as f64 / 1000.;
    let percentile = |p: usize| times[(n * p).div_ceil(100) - 1] as f64 / 1000.;
    eprintln!(
        "{name} n={n} mean {mean:.2} p50 {:.2} p95 {:.2} p99 {:.2} us",
        percentile(50),
        percentile(95),
        percentile(99)
    );
}

fn main() -> anyhow::Result<()> {
    let texts = everyday_keys();
    let dump = std::env::args().any(|arg| arg == "--dump");
    let fresh = std::env::args().any(|arg| arg == "--fresh");
    let mut initial = Vec::new();
    let mut converter = Converter::new(Dictionary::open("data/system.dict")?);
    if let Some(path) = std::env::var_os("SWEET_ZENZ") {
        let cache = std::env::var_os("SWEET_ZENZ_CACHE").map(std::path::PathBuf::from);
        converter = converter.with_reranker(Box::new(ZenzReranker::new(Zenz::load_with_cache(
            path,
            cache.as_deref(),
        )?)));
    }
    for pass in 0..4 {
        if fresh && pass > 0 {
            converter.release_memory();
        }
        let mut keys = Vec::new();
        let mut refinements = Vec::new();
        let mut settled = Vec::new();
        let mut trace = Vec::new();
        for text in &texts {
            let mut session = Session::new();
            session.options.auto_low_load = false;
            let mut previous = String::new();
            for (offset, ch) in text.char_indices() {
                let start = Instant::now();
                session.handle(&converter, Key::Char(ch));
                keys.push(start.elapsed().as_nanos());
                // Complete each changed reading before the next key for
                // reproducible measurements, without UI scheduling or cancellation.
                if converter.has_reranker()
                    && let Some((reading, context)) = session.live_request()
                    && reading != previous
                {
                    let start = Instant::now();
                    if let Some(best) = converter.convert_best(&reading, &[], &context).first() {
                        session.apply_live_for(&reading, &context, best);
                    }
                    refinements.push(start.elapsed().as_nanos());
                    previous = reading;
                }
                settled.push(start.elapsed().as_nanos());
                if dump {
                    trace.push(format!(
                        "{} {:?} {:?}",
                        &text[..offset + ch.len_utf8()],
                        session.preedit().text,
                        session.candidate_list().map(|list| list.items)
                    ));
                }
            }
        }
        let condition = if pass == 0 {
            "first pass"
        } else if fresh {
            "caches released"
        } else {
            "replay"
        };
        eprintln!("pass {pass} ({condition})");
        stats("keys", keys);
        stats("refinements", refinements);
        stats("keys including serial refinement", settled);
        if dump && pass == 0 {
            initial = trace;
        } else if dump {
            let changed = initial.iter().zip(&trace).filter(|(a, b)| a != b).count();
            eprintln!("changed preedits or candidate lists vs first pass: {changed}");
            if pass == 3 {
                for line in trace {
                    println!("{line}");
                }
            }
        }
    }
    Ok(())
}
