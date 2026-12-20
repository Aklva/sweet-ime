//! Independent requests, with the dictionary and model loaded but conversion,
//! prefix, KV, and workspace state released outside each timed interval.
//! Set SWEET_ZENZ to measure model inference. Pass --dump to compare the
//! best paths, sampled logits, and all scores on stderr between builds.
use std::{hint::black_box, time::Instant};
use sweet_engine::{Converter, Dictionary};
use sweet_zenz::Zenz;

fn report(label: &str, mut ns: Vec<u128>) {
    ns.sort_unstable();
    let n = ns.len();
    println!(
        "{label} n={n} mean {} median {} p95 {} ns",
        ns.iter().sum::<u128>() / n as u128,
        ns[n / 2],
        ns[(95 * n).div_ceil(100) - 1]
    );
}
fn main() -> anyhow::Result<()> {
    let dump = std::env::args().any(|a| a == "--dump");
    let conv = Converter::new(Dictionary::open("data/system.dict")?);
    let readings: Vec<_> = include_str!("../../../eval/everyday.tsv")
        .lines()
        .filter(|l| l.starts_with("OK:"))
        .filter_map(|l| l.split('\t').nth(1))
        .collect();
    let mut ns = Vec::new();
    for pass in 0..8 {
        for &r in &readings {
            conv.release_memory();
            let t = Instant::now();
            let best = black_box(conv.convert(r, &[], 1));
            ns.push(t.elapsed().as_nanos());
            if dump && pass == 0 {
                eprintln!("{r} {best:?}");
            }
        }
    }
    report("single best", ns);
    if let Some(p) = std::env::var_os("SWEET_ZENZ") {
        let z = Zenz::load(p)?;
        for (count, all) in [
            (1, true),
            (5, true),
            (15, true),
            (30, true),
            (5, false),
            (15, false),
            (30, false),
        ] {
            let mode = if all { "all" } else { "last" };
            let mut ns = Vec::new();
            for i in 0..50 {
                let ids: Vec<_> = (300 + i..300 + i + count).collect();
                let mut kv = z.model.new_cache();
                z.release_memory();
                let t = Instant::now();
                let logits = black_box(z.model.forward(&ids, &mut kv, all));
                ns.push(t.elapsed().as_nanos());
                if dump && i == 0 {
                    eprintln!("T={count} {mode} {logits:?}");
                }
            }
            report(&format!("forward {count} {mode}"), ns);
        }
        let mut ns = Vec::new();
        for &r in &readings {
            let prompt = Zenz::prompt(r, "");
            let candidates: Vec<_> = conv
                .convert(r, &[], 5)
                .iter()
                .map(|c| c.surface())
                .collect();
            z.release_memory();
            let t = Instant::now();
            let scores = black_box(z.score(&prompt, &candidates));
            ns.push(t.elapsed().as_nanos());
            if dump {
                eprintln!("{r} {scores:?}");
            }
        }
        report("score up to five", ns);
    }
    Ok(())
}
