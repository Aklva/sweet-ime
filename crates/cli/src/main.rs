//! sweet-cli: interactive conversion REPL and accuracy/latency evaluation.
//!
//!   sweet-cli <dict> repl
//!   sweet-cli <dict> eval <evaluation.tsv>
//!   sweet-cli <dict> eval-ajimee <evaluation_items.json>
//!   sweet-cli <dict> eval-practical <practical.jsonl>
//!   sweet-cli <dict> dump-lattice [input.jsonl|input.tsv|-]
//!   sweet-cli <dict> bench
//!   sweet-cli <dict> audit [readings]   (with SWEET_ZENZ; see audit.rs)

use anyhow::{Result, bail};
use std::io::{BufRead, Write};
use std::time::Instant;
use sweet_engine::{Converter, Dictionary, romaji};

mod ajimee;
mod audit;
mod bunsetsu;
mod practical;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        bail!(
            "usage: sweet-cli <dict> (repl | eval <tsv> | eval-ajimee <json> | eval-practical <jsonl> | dump-lattice [path] | bench | audit [readings] | eval-bunsetsu <tsv> | dump-bunsetsu <file>)"
        );
    }
    // `eval` reads reports.tsv, which macOS and Linux encrypt with a key in
    // the key store. The key is only fetched for an encrypted file.
    sweet_engine::user_file::enable_key_store();
    let t0 = Instant::now();
    let mut conv = Converter::new(Dictionary::open(&args[1])?);
    if let Some(path) = std::env::var_os("SWEET_CONTEXT_STATS") {
        conv = conv.with_context_stats(path)?;
    }
    if let Ok(path) = std::env::var("SWEET_USER_DICT") {
        conv = conv.with_user_dict(sweet_engine::UserDictionary::with_file(path));
    }
    // A folder of external dictionaries (*.dict lexicons) to use.
    if let Ok(dir) = std::env::var("SWEET_EXTERNAL_DICTS") {
        let dir = std::path::PathBuf::from(dir);
        let settings = dir.join("dictionaries.txt");
        conv = conv.with_external_dictionaries(
            sweet_engine::external_dict::ExternalDictionaries::new(dir, settings),
        );
    }
    // audit compares the lattice alone with the model.
    let rerank = if args[2] == "audit" {
        None
    } else {
        std::env::var("SWEET_ZENZ").ok()
    };
    if let Some(path) = rerank {
        let t = Instant::now();
        let cache = std::env::var_os("SWEET_ZENZ_CACHE").map(std::path::PathBuf::from);
        let zenz = sweet_zenz::Zenz::load_with_cache(&path, cache.as_deref())?;
        let mut r = sweet_zenz::ZenzReranker::new(zenz);
        if let Some(n) = std::env::var("SWEET_RERANK_N")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            r.n = n;
            r.n_without_context = n;
        }
        if let Some(n) = std::env::var("SWEET_RERANK_N_VERY_LONG")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            r.n_very_long = n;
        }
        if let Some(m) = std::env::var("SWEET_MIX").ok().and_then(|v| v.parse().ok()) {
            r.mix = m;
        }
        if let Some(m) = std::env::var("SWEET_OVERRIDE_MARGIN")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            r.override_margin = m;
        }
        if let Some(m) = std::env::var("SWEET_SCRIPT_MARGIN")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            r.script_margin = m;
        }
        if let Some(n) = std::env::var("SWEET_GEN_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            r.generate_min_chars = n;
        }
        if let Some(m) = std::env::var("SWEET_GEN_MARGIN")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            r.generate_margin = m;
        }
        if let Some(m) = std::env::var("SWEET_GEN_MARGIN_LONG")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            r.generate_margin_long = m;
        }
        if let Some(m) = std::env::var("SWEET_GEN_SPELLED")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            r.generate_spelled_margin = m;
        }
        if let Some(n) = std::env::var("SWEET_GEN_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
        {
            r.generate_max_chars = n;
        }
        eprintln!("zenz model {path} loaded in {:.2?}", t.elapsed());
        conv = conv.with_reranker(Box::new(r));
    }
    eprintln!(
        "loaded {} entries in {:.2?}",
        conv.dictionary().entry_count(),
        t0.elapsed()
    );
    match args[2].as_str() {
        "repl" => repl(&conv),
        "eval" => eval(
            &conv,
            args.get(3).map(String::as_str).unwrap_or("evaluation.tsv"),
        ),
        "eval-ajimee" => {
            let Some(path) = args.get(3) else {
                bail!("usage: sweet-cli <dict> eval-ajimee <evaluation_items.json>");
            };
            ajimee::eval(&conv, path)
        }
        "eval-practical" => {
            let Some(path) = args.get(3) else {
                bail!("usage: sweet-cli <dict> eval-practical <jsonl>");
            };
            practical::eval(&conv, path)
        }
        "eval-bunsetsu" => {
            let Some(path) = args.get(3) else {
                bail!("usage: sweet-cli <dict> eval-bunsetsu <tsv>");
            };
            bunsetsu::eval(&conv, path)
        }
        "dump-bunsetsu" => {
            let Some(path) = args.get(3) else {
                bail!("usage: sweet-cli <dict> dump-bunsetsu <file>");
            };
            bunsetsu::dump(&conv, path)
        }
        "dump-lattice" => dump_lattice(&conv, args.get(3).map(String::as_str)),
        "bench" => bench(&conv),
        "audit" => audit::audit(&conv, args.get(3).and_then(|n| n.parse().ok())),
        other => bail!("unknown command {other}"),
    }
}

fn input_to_kana(line: &str) -> String {
    if line.is_ascii() {
        romaji::to_hiragana(line)
    } else {
        line.to_string()
    }
}

fn repl(conv: &Converter) -> Result<()> {
    let stdin = std::io::stdin();
    print!("> ");
    std::io::stdout().flush()?;
    for line in stdin.lock().lines() {
        let line = line?;
        let kana = input_to_kana(line.trim());
        let t = Instant::now();
        let res = conv.convert_best(&kana, &[], "");
        let el = t.elapsed();
        println!("{kana}  ({el:.2?})");
        for (i, c) in res.iter().enumerate() {
            let segs: Vec<String> = c.segments.iter().map(|s| s.surface.clone()).collect();
            println!(
                "  {i}: {}   [{}] cost={}",
                c.surface(),
                segs.join("|"),
                c.cost
            );
        }
        if let Some(best) = res.first() {
            for s in &best.segments {
                let cands = conv.segment_candidates(&s.reading, 8);
                println!("    {} -> {}", s.reading, cands.join(" / "));
            }
        }
        print!("> ");
        std::io::stdout().flush()?;
    }
    Ok(())
}

/// Opens the JSON Lines file named by `SWEET_DUMP` for per-item results.
pub(crate) fn dump_file() -> Result<Option<std::io::BufWriter<std::fs::File>>> {
    let Some(path) = std::env::var_os("SWEET_DUMP") else {
        return Ok(None);
    };
    Ok(Some(std::io::BufWriter::new(std::fs::File::create(path)?)))
}

pub(crate) fn dump_line(out: &mut impl Write, value: serde_json::Value) -> Result<()> {
    writeln!(out, "{value}")?;
    Ok(())
}

fn eval(conv: &Converter, path: &str) -> Result<()> {
    // evaluation.tsv columns: status (Mozc OSS result), input, Mozc output,
    // command, argument. Only conversion commands are scored.
    // Reports from the settings app are encrypted at rest.
    let text = sweet_engine::user_file::read(std::path::Path::new(path))?;
    let (mut cases, mut ok, mut mozc_ok, mut agree) = (0, 0, 0, 0);
    // [top-1 tests, top-N tests] x [cases, sweet ok, mozc ok]
    let mut split = [[0i32; 3]; 2];
    let mut worst = std::time::Duration::ZERO;
    let mut sum = std::time::Duration::ZERO;
    let verbose = std::env::var_os("SWEET_VERBOSE").is_some();
    let mut dump = dump_file()?;
    for line in text.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 5 || !f[3].starts_with("Conversion") {
            continue;
        }
        let (status, input, mozc_out, command, arg) = (f[0], f[1], f[2], f[3], f[4]);
        let top_n: usize = command
            .strip_prefix("Conversion Expected")
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or(1);
        let t = Instant::now();
        let mut res = conv.convert_best(input, &[], "");
        if top_n > 1 {
            // Candidate-list tests: best first, then the lattice N-best.
            for c in conv.convert(input, &[], top_n.min(50)) {
                if !res.iter().any(|r| r.surface() == c.surface()) {
                    res.push(c);
                }
            }
        }
        let el = t.elapsed();
        if std::env::var_os("SWEET_PROF").is_some() {
            eprintln!("case {:.2?}", el);
        }
        sum += el;
        worst = worst.max(el);
        cases += 1;
        let surfaces: Vec<String> = res.iter().map(|c| c.surface()).collect();
        let top = surfaces.first().cloned().unwrap_or_default();
        if status == "OK:" {
            mozc_ok += 1;
        }
        if top == mozc_out {
            agree += 1;
        }
        let pass = if command.starts_with("Conversion Expected") {
            surfaces.iter().take(top_n).any(|s| s == arg)
        } else {
            let re = regex::Regex::new(&format!("^(?:{arg})$"))?;
            match command {
                "Conversion Match" => re.is_match(&top),
                "Conversion Not Match" => !re.is_match(&top),
                _ => continue,
            }
        };
        let bucket = &mut split[(top_n > 1) as usize];
        bucket[0] += 1;
        bucket[1] += pass as i32;
        bucket[2] += (status == "OK:") as i32;
        if let Some(dump) = dump.as_mut() {
            dump_line(
                dump,
                serde_json::json!({
                    "command": command,
                    "expected": arg,
                    "input": input,
                    "output": top,
                    "candidates": surfaces.iter().take(top_n).collect::<Vec<_>>(),
                    "correct": pass,
                    "mozc_status": status,
                    "mozc_output": mozc_out,
                    "ms": el.as_secs_f64() * 1000.0,
                }),
            )?;
        }
        if pass {
            ok += 1;
        } else if verbose {
            println!("FAIL [{command}] {arg}  {input} -> {top}  (mozc {status} {mozc_out})");
        }
    }
    let pct = |a: i32| 100.0 * a as f64 / cases as f64;
    println!(
        "sweet pass: {ok}/{cases} ({:.1}%)   mozc-oss pass: {mozc_ok}/{cases} ({:.1}%)   top1 == mozc: {:.1}%",
        pct(ok),
        pct(mozc_ok),
        pct(agree)
    );
    for (name, b) in [("top-1 tests", split[0]), ("top-N tests", split[1])] {
        println!(
            "  {name}: sweet {}/{} ({:.1}%)  mozc {}/{} ({:.1}%)",
            b[1],
            b[0],
            100.0 * b[1] as f64 / b[0] as f64,
            b[2],
            b[0],
            100.0 * b[2] as f64 / b[0] as f64
        );
    }
    println!(
        "latency: mean {:.2?}, max {:.2?}",
        sum / cases as u32,
        worst
    );
    Ok(())
}

fn bench(conv: &Converter) -> Result<()> {
    let inputs = [
        "きょうはいいてんきですね",
        "わたしはにほんごのにゅうりょくほうしきをつくっています",
        "こうそくでせいかくなかなかんじへんかんをめざす",
        "とうきょうとっきょきょかきょく",
    ];
    for s in inputs {
        let t = Instant::now();
        let iters = 200;
        let mut r = Vec::new();
        for _ in 0..iters {
            r = conv.convert(s, &[], 10);
        }
        let el = t.elapsed() / iters;
        println!(
            "{el:>10.2?}  {} -> {}",
            s,
            r.first().map(|c| c.surface()).unwrap_or_default()
        );
    }
    Ok(())
}

/// Dumps lattice N-best candidates, dictionary costs, and Sweet IME's reranker
/// parameters as JSONL for offline margin-ranking training on non-eval corpora.
///
/// Accepts JSONL (`{"reading", "context"?, "expected"?}`) or TSV
/// (`reading[\tcontext[\texpected]]`) from `path` (or stdin when omitted/`-`).
fn dump_lattice(conv: &Converter, path: Option<&str>) -> Result<()> {
    let reader: Box<dyn BufRead> = match path {
        None | Some("-") => Box::new(std::io::stdin().lock()),
        Some(p) => Box::new(std::io::BufReader::new(std::fs::File::open(p)?)),
    };
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let (raw_reading, context, expected): (String, String, Option<String>) =
            if trimmed.starts_with('{') {
                let v: serde_json::Value = serde_json::from_str(trimmed)?;
                let r = v
                    .get("reading")
                    .or_else(|| v.get("input"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .to_string();
                let c = v
                    .get("context")
                    .or_else(|| v.get("context_text"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .to_string();
                let e = v
                    .get("expected")
                    .or_else(|| v.get("text"))
                    .and_then(|s| s.as_str())
                    .map(str::to_string);
                (r, c, e)
            } else {
                let mut parts = line.split('\t');
                let r = parts.next().unwrap_or("").trim().to_string();
                let c = parts.next().unwrap_or("").to_string();
                let e = parts.next().map(str::to_string).filter(|s| !s.is_empty());
                (r, c, e)
            };
        if raw_reading.is_empty() {
            continue;
        }
        let reading: String = raw_reading
            .chars()
            .map(|ch| match ch {
                'ァ'..='ヶ' | 'ヽ'..='ヾ' => char::from_u32(u32::from(ch) - 0x60).unwrap_or(ch),
                _ => ch,
            })
            .collect();
        let chars = reading.chars().count();
        let active_line = context.rsplit(['\n', '\r']).next().unwrap_or("");
        let has_context = !active_line.trim().is_empty();
        let trimmed_line = active_line.trim_end();
        let mid_sentence = !trimmed_line.is_empty()
            && !trimmed_line.ends_with(['。', '．', '！', '？', '.', '!', '?']);
        let n = if chars >= 24 {
            20
        } else if mid_sentence {
            8
        } else if chars >= 16 {
            10
        } else {
            8
        };
        let cost_window = if has_context { 3200 } else { 2000 };
        // Match the reranker's settings, including the SWEET_* overrides.
        let env_f32 = |name: &str, default: f32| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(default)
        };
        let mix = env_f32("SWEET_MIX", 0.70);
        let effective_mix = if mid_sentence {
            mix.min(0.20)
        } else if chars <= 3 {
            mix.max(0.85)
        } else {
            mix
        };
        let override_margin = if mid_sentence {
            0.0
        } else {
            env_f32("SWEET_OVERRIDE_MARGIN", 0.35)
        };
        let cands = conv.convert(&reading, &[], n);
        let best_cost = cands.iter().map(|c| c.cost).min().unwrap_or(0);
        let candidates: Vec<serde_json::Value> = cands
            .iter()
            .map(|c| {
                let delta = c.cost - best_cost;
                serde_json::json!({
                    "surface": c.surface(),
                    "cost": c.cost,
                    "delta_cost": delta,
                    "eligible": c.cost <= best_cost.saturating_add(cost_window),
                })
            })
            .collect();
        let mut record = serde_json::json!({
            "reading": reading,
            "context": context,
            "prompt": sweet_zenz::Zenz::prompt(&reading, &context),
            "mid_sentence": mid_sentence,
            "effective_mix": effective_mix,
            "override_margin": override_margin,
            "cost_window": cost_window,
            "n": n,
            "candidates": candidates,
        });
        if let Some(exp) = expected {
            record["expected"] = serde_json::Value::String(exp);
        }
        writeln!(out, "{record}")?;
    }
    out.flush()?;
    Ok(())
}
