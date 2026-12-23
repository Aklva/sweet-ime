//! Compiles the Mozc OSS dictionary sources, and optionally the SudachiDict
//! lexicon sources, into a sweet-ime dictionary, or a word list into an
//! external dictionary.
//!
//! Usage: sweet-dictc <dictionary_oss dir> <output.dict> [<sudachidict dir>]
//!        sweet-dictc --external <words.tsv> <output.dict>

use anyhow::{Context, Result, bail};
use std::fs;
use std::io::BufWriter;
use std::path::Path;
use sweet_engine::dict::{NET_SLANG, SourceEntry, TECH_TERMS, VRCHAT_TERMS, build};
use sweet_engine::romaji;

mod sudachi;

/// Compiles a word list in the user dictionary's format (also the exports of
/// Mozc, Google Japanese Input and Microsoft IME) into an external
/// dictionary.
fn external(input: &Path, output: &Path) -> Result<()> {
    let bytes = fs::read(input).with_context(|| input.display().to_string())?;
    let text = sweet_engine::text_file::decode_text(&bytes)
        .with_context(|| input.display().to_string())?;
    let (lexicon, count) =
        sweet_engine::external_dict::compile(&text).context("no words to add")?;
    fs::write(output, lexicon).with_context(|| output.display().to_string())?;
    eprintln!("{count} words -> {}", output.display());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--external") {
        if args.len() != 4 {
            bail!("usage: sweet-dictc --external <words.tsv> <output.dict>");
        }
        return external(Path::new(&args[2]), Path::new(&args[3]));
    }
    if !(3..=4).contains(&args.len()) {
        bail!(
            "usage: sweet-dictc <dictionary_oss dir> <output.dict> [<sudachidict dir>]\n       \
             sweet-dictc --external <words.tsv> <output.dict>"
        );
    }
    let src = Path::new(&args[1]);
    let t0 = std::time::Instant::now();

    let id_def = fs::read_to_string(src.join("id.def")).context("id.def")?;
    let mut features = Vec::new();
    for (i, line) in id_def.lines().enumerate() {
        let (id, feat) = line.split_once(' ').context("bad id.def line")?;
        if id.parse::<usize>()? != i {
            bail!("id.def is not dense at line {i}");
        }
        features.push(feat.to_string());
    }
    let dim = features.len();

    let conn = fs::read_to_string(src.join("connection_single_column.txt"))?;
    let mut it = conn.lines();
    let n: usize = it.next().context("empty matrix")?.trim().parse()?;
    if n != dim {
        bail!("matrix dim {n} != id.def count {dim}");
    }
    let matrix: Vec<i16> = it
        .map(|l| {
            l.trim()
                .parse::<i32>()
                .map(|v| v.clamp(i16::MIN as i32, i16::MAX as i32) as i16)
        })
        .collect::<Result<_, _>>()?;
    drop(conn);
    let expected_matrix = dim.checked_mul(dim).context("matrix dimension overflow")?;
    if dim == 0 || dim > usize::from(u16::MAX) {
        bail!("POS id count {dim} out of range");
    }
    if matrix.len() != expected_matrix {
        bail!(
            "matrix has {} values, expected {expected_matrix}",
            matrix.len()
        );
    }

    let mut entries = Vec::new();
    for i in 0..10 {
        let path = src.join(format!("dictionary{i:02}.txt"));
        let text = fs::read_to_string(&path).with_context(|| path.display().to_string())?;
        for (line_no, line) in text.lines().enumerate() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 5 {
                continue;
            }
            let lid: u16 = f[1].parse()?;
            let rid: u16 = f[2].parse()?;
            if usize::from(lid) >= dim || usize::from(rid) >= dim {
                bail!(
                    "{}:{}: POS id ({lid}, {rid}) out of range ({dim})",
                    path.display(),
                    line_no + 1
                );
            }
            entries.push(SourceEntry {
                reading: f[0].to_string(),
                lid,
                rid,
                cost: f[3].parse::<i32>()?.clamp(0, i16::MAX as i32) as i16,
                surface: f[4].to_string(),
            });
        }
    }
    // Mozc's aux dictionary: words that take the POS and cost of a base
    // entry, plus an offset (身に覚え from 見に覚え, -1), so that they win.
    if let Ok(aux) = fs::read_to_string(src.join("aux_dictionary.tsv")) {
        let mut added = Vec::new();
        for (i, line) in aux.lines().enumerate() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            let [key, value, base_key, base_value, offset] = f[..] else {
                bail!("aux_dictionary.tsv:{}: expected 5 fields", i + 1);
            };
            let offset: i32 = offset
                .parse()
                .with_context(|| format!("aux_dictionary.tsv:{}: invalid cost offset", i + 1))?;
            for e in entries
                .iter()
                .filter(|e| e.reading == base_key && e.surface == base_value)
            {
                added.push(SourceEntry {
                    reading: key.into(),
                    surface: value.into(),
                    cost: (e.cost as i32 + offset).clamp(0, i16::MAX as i32) as i16,
                    ..e.clone()
                });
            }
        }
        entries.extend(added);
    }
    normalize_mozc_entries(&mut entries, &features);
    add_compounds(&mut entries, &matrix, dim, include_str!("compounds.tsv"))?;
    if let Some(noun) = features.iter().position(|f| f == "名詞,一般,*,*,*,*,*") {
        let noun = u16::try_from(noun).context("noun POS id overflow")?;
        for (file, terms) in [
            ("vrchat.tsv", VRCHAT_TERMS),
            ("tech_terms.tsv", TECH_TERMS),
            ("net_slang.tsv", NET_SLANG),
        ] {
            for (i, line) in terms.lines().enumerate() {
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let mut fields = line.split('\t');
                let (Some(reading), Some(surface), Some(cost)) =
                    (fields.next(), fields.next(), fields.next())
                else {
                    bail!("{file}:{}: expected reading, surface and cost", i + 1);
                };
                let kana = fields.next();
                if fields.next().is_some() {
                    bail!(
                        "{file}:{}: expected at most one kana candidate per row",
                        i + 1
                    );
                }
                let entry = SourceEntry {
                    reading: reading.into(),
                    lid: noun,
                    rid: noun,
                    cost: cost
                        .parse()
                        .with_context(|| format!("{file}:{}: invalid cost", i + 1))?,
                    surface: surface.into(),
                };
                if let Some(kana) = kana.filter(|s| !s.is_empty()) {
                    let katakana = romaji::to_katakana(reading);
                    if katakana != reading && katakana != kana {
                        entries.push(SourceEntry {
                            reading: katakana,
                            ..entry.clone()
                        });
                    }
                    if kana != reading {
                        entries.push(SourceEntry {
                            reading: kana.into(),
                            ..entry.clone()
                        });
                    }
                }
                entries.push(entry);
            }
        }
    }
    if let Some(dir) = args.get(3) {
        let added = sudachi::words(Path::new(dir), &features, &entries)?;
        eprintln!("{} words from SudachiDict", added.len());
        entries.extend(added);
    }
    adjust_costs(&mut entries)?;
    let count = entries.len();
    let out = fs::File::create(&args[2])?;
    let mut w = BufWriter::new(out);
    build(&mut w, entries, &features, &matrix)?;
    drop(w);
    let size = fs::metadata(&args[2])?.len();
    eprintln!(
        "{count} entries, {dim} POS ids -> {} ({:.1} MiB) in {:.2?}",
        args[2],
        size as f64 / 1048576.0,
        t0.elapsed()
    );
    Ok(())
}

/// Applies systemic cost cleanups to Mozc entries before compound building.
fn normalize_mozc_entries(entries: &mut [SourceEntry], features: &[String]) {
    for e in entries {
        let feat = features[usize::from(e.lid)].as_str();
        // Mozc lists rendaku だか as an independent adjective, causing splits
        // such as えらんだかさ -> 選ん高さ.
        if e.reading == "だか" && e.surface == "高" && feat.starts_with("形容詞,自立,") {
            e.cost = (e.cost as i32 + 4000).clamp(0, i16::MAX as i32) as i16;
        }
        // Prefer un-dotted pure katakana common/sahen nouns when the user did
        // not type a middle dot; keep proper nouns (e.g. ハリー・ポッター) intact.
        if !e.reading.contains('・')
            && e.surface.contains('・')
            && e.surface
                .chars()
                .all(|c| matches!(c, 'ァ'..='ヺ' | '・' | 'ー'))
            && matches!(feat, "名詞,一般,*,*,*,*,*" | "名詞,サ変接続,*,*,*,*,*")
        {
            e.cost = (e.cost as i32 + 900).clamp(0, i16::MAX as i32) as i16;
        }
    }
}

/// Builds compounds using the outer connection IDs of the best component path.
fn add_compounds(
    entries: &mut Vec<SourceEntry>,
    matrix: &[i16],
    dim: usize,
    rules: &str,
) -> Result<()> {
    // Equal-cost paths use the first matching entry in dictionary order.
    entries.sort_by(|a, b| a.reading.cmp(&b.reading));
    let mut compounds: Vec<SourceEntry> = Vec::new();
    for (i, line) in rules.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let source = || format!("compounds.tsv:{}", i + 1);
        let fields: Vec<_> = line.split('\t').collect();
        let Some((cost, pairs)) = fields
            .split_last()
            .filter(|(_, pairs)| pairs.len() >= 4 && pairs.len().is_multiple_of(2))
        else {
            bail!(
                "{}: expected reading and surface pairs followed by a cost",
                source()
            );
        };
        let mut paths: Vec<(&SourceEntry, u16, i32)> = Vec::new();
        for pair in pairs.as_chunks::<2>().0 {
            let (reading, surface) = (pair[0], pair[1]);
            let start = entries.partition_point(|e| e.reading.as_str() < reading);
            let next: Vec<_> = entries[start..]
                .iter()
                .take_while(|e| e.reading == reading)
                .chain(compounds.iter().filter(|e| e.reading == reading))
                .filter(|e| e.surface == surface)
                .map(|entry| {
                    let (lid, cost) = paths
                        .iter()
                        .map(|&(previous, lid, cost)| {
                            let at = usize::from(previous.rid) * dim + usize::from(entry.lid);
                            (lid, cost + i32::from(matrix[at]))
                        })
                        .min_by_key(|&(_, cost)| cost)
                        .unwrap_or((entry.lid, 0));
                    (entry, lid, cost + i32::from(entry.cost))
                })
                .collect();
            if next.is_empty() {
                bail!("{}: missing component {reading} {surface}", source());
            }
            paths = next;
        }
        let (last, lid, _) = paths.into_iter().min_by_key(|&(_, _, cost)| cost).unwrap();
        compounds.push(SourceEntry {
            reading: pairs
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| pair[0])
                .collect(),
            surface: pairs
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| pair[1])
                .collect(),
            lid,
            rid: last.rid,
            cost: cost.parse().with_context(source)?,
        });
    }
    entries.extend(compounds);
    Ok(())
}

/// Applies `cost_adjustments.tsv` to the entries.
fn adjust_costs(entries: &mut [SourceEntry]) -> Result<()> {
    for (i, line) in include_str!("cost_adjustments.tsv").lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let [reading, surface, offset] = line.split('\t').collect::<Vec<_>>()[..] else {
            bail!(
                "cost_adjustments.tsv:{}: expected reading, surface and offset",
                i + 1
            );
        };
        let offset: i32 = offset
            .parse()
            .with_context(|| format!("cost_adjustments.tsv:{}: invalid offset", i + 1))?;
        let mut found = false;
        for e in entries
            .iter_mut()
            .filter(|e| e.reading == reading && e.surface == surface)
        {
            e.cost = (e.cost as i32 + offset).clamp(0, i16::MAX as i32) as i16;
            found = true;
        }
        if !found {
            bail!(
                "cost_adjustments.tsv:{}: no entry for {reading} {surface}",
                i + 1
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_compounds_keep_the_first_equally_cheap_component() {
        let mut entries = [
            ("い", "乙", 0, 1),
            ("あ", "甲", 2, 1),
            ("う", "丙", 1, 2),
            ("あ", "甲", 1, 2),
        ]
        .map(|(reading, surface, lid, rid)| SourceEntry {
            reading: reading.into(),
            surface: surface.into(),
            lid,
            rid,
            cost: 0,
        })
        .to_vec();
        let rules = "あ\t甲\tい\t乙\t8\nあい\t甲乙\tう\t丙\t10";
        add_compounds(&mut entries, &[0; 9], 3, rules).unwrap();
        let nested = entries.last().unwrap();
        assert_eq!(
            (nested.reading.as_str(), nested.surface.as_str()),
            ("あいう", "甲乙丙")
        );
        assert_eq!((nested.lid, nested.rid, nested.cost), (2, 2, 10));
    }

    #[test]
    fn normalizes_rendaku_daka_and_dotted_common_katakana() {
        let features = [
            "形容詞,自立,*,*,形容詞・アウオ段,ガル接続,*".to_string(),
            "形容詞,接尾,*,*,形容詞・アウオ段,ガル接続,高い".to_string(),
            "名詞,サ変接続,*,*,*,*,*".to_string(),
            "名詞,固有名詞,人名,一般,*,*,*".to_string(),
        ];
        let mut entries = vec![
            SourceEntry {
                reading: "だか".into(),
                lid: 0,
                rid: 0,
                cost: 1594,
                surface: "高".into(),
            },
            SourceEntry {
                reading: "だか".into(),
                lid: 1,
                rid: 1,
                cost: 21,
                surface: "高".into(),
            },
            SourceEntry {
                reading: "おんらいんしょっぴんぐ".into(),
                lid: 2,
                rid: 2,
                cost: 7882,
                surface: "オンライン・ショッピング".into(),
            },
            SourceEntry {
                reading: "おんらいん・しょっぴんぐ".into(),
                lid: 2,
                rid: 2,
                cost: 7882,
                surface: "オンライン・ショッピング".into(),
            },
            SourceEntry {
                reading: "はりーぽったー".into(),
                lid: 3,
                rid: 3,
                cost: 5000,
                surface: "ハリー・ポッター".into(),
            },
        ];
        normalize_mozc_entries(&mut entries, &features);
        assert_eq!(entries[0].cost, 5594);
        assert_eq!(entries[1].cost, 21);
        assert_eq!(entries[2].cost, 8782);
        assert_eq!(entries[3].cost, 7882);
        assert_eq!(entries[4].cost, 5000);
    }
}
