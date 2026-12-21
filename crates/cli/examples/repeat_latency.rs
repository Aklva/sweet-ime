//! Measure adjacent identical requests separately from changing readings.
//! SWEET_ZENZ selects an optional local model.
use std::{hint::black_box, time::Instant};
use sweet_engine::{Converter, Dictionary};
use sweet_zenz::Zenz;

fn main() -> anyhow::Result<()> {
    let conv = Converter::new(Dictionary::open("data/system.dict")?);
    let readings: Vec<_> = include_str!("../../../eval/everyday.tsv")
        .lines()
        .filter(|l| l.starts_with("OK:"))
        .filter_map(|l| l.split('\t').nth(1))
        .collect();
    let mut changed = 0;
    let mut repeated = 0;
    const REPEATS: u128 = 100;
    for &reading in &readings {
        let t = Instant::now();
        let expected = conv.convert(reading, &[], 1);
        changed += t.elapsed().as_nanos();
        let t = Instant::now();
        for _ in 0..REPEATS {
            black_box(conv.convert(black_box(reading), &[], 1));
        }
        repeated += t.elapsed().as_nanos();
        assert_eq!(conv.convert(reading, &[], 1), expected);
    }
    let n = readings.len() as u128;
    println!(
        "lattice n={n} changing {} ns, adjacent repeat {} ns",
        changed / n,
        repeated / n / REPEATS
    );
    if let Some(path) = std::env::var_os("SWEET_ZENZ") {
        let z = Zenz::load(path)?;
        let mut first = 0;
        let mut again = 0;
        let mut count = 0;
        for &reading in readings.iter().take(40) {
            let candidates: Vec<_> = conv
                .convert(reading, &[], 5)
                .iter()
                .map(|c| c.surface())
                .collect();
            let prompt = Zenz::prompt(reading, "");
            let t = Instant::now();
            let scores = z.score(&prompt, &candidates);
            first += t.elapsed().as_nanos();
            let t = Instant::now();
            let next = z.score(&prompt, &candidates);
            again += t.elapsed().as_nanos();
            assert!(
                scores
                    .iter()
                    .zip(&next)
                    .all(|(a, b)| a == b || (a - b).abs() < 0.005)
            );
            count += 1;
        }
        println!(
            "AI n={count} changing {} ns, adjacent repeat {} ns",
            first / count,
            again / count
        );
    }
    Ok(())
}
