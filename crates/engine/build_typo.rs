//! Compile the optional correction index into shared read-only data.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

#[derive(Default)]
struct Node {
    edges: BTreeMap<u8, usize>,
    word: Option<usize>,
    lengths: u32,
}

pub fn build(words: &str, extra: &str) -> String {
    let mut keys: BTreeSet<String> = words
        .lines()
        .filter(|s| !s.starts_with('#'))
        .flat_map(str::split_whitespace)
        .map(str::to_owned)
        .collect();
    // Invert only the stateless part of the built-in keyboard table.
    let mut rules = crate::romaji::default_rules();
    rules.retain(|r| {
        !r.output.is_empty()
            && r.next.is_empty()
            && r.input.bytes().all(|b| b.is_ascii_lowercase() || b == b'-')
    });
    rules.sort_by_key(|r| (std::cmp::Reverse(r.output.len()), r.input.len()));
    for line in extra.lines().filter(|line| !line.starts_with('#')) {
        let Some((word, _)) = line.split_once('\t') else {
            continue;
        };
        let kana: String = word
            .chars()
            .map(|c| {
                if ('ァ'..='ヶ').contains(&c) {
                    char::from_u32(c as u32 - 96).unwrap()
                } else {
                    c
                }
            })
            .collect();
        let mut tail = kana.as_str();
        let mut raw = String::new();
        while let Some(r) = rules.iter().find(|r| tail.starts_with(&r.output)) {
            raw.push_str(&r.input);
            tail = &tail[r.output.len()..];
        }
        if tail.is_empty() && crate::romaji::to_hiragana(&raw) == kana {
            keys.insert(raw);
        }
    }
    let mut nodes = vec![Node::default()];
    let mut counts = [[1u32; 27]; 27];
    let mut deletes = BTreeSet::new();
    let mut out = String::from("static WORDS: &[(&str,&str)] = &[");
    let mut id = 0usize;
    for raw in keys {
        if !raw.bytes().all(|b| b.is_ascii_lowercase()) {
            continue;
        }
        let kana = crate::romaji::to_hiragana(&raw);
        if !kana.chars().all(|c| ('ぁ'..='ゖ').contains(&c)) {
            continue;
        }
        let mut last = 26;
        for k in raw.bytes().map(|b| usize::from(b - b'a')).chain([26]) {
            counts[last][k] += 1;
            last = k;
        }
        if !(5..=22).contains(&raw.len()) || kana.len() < 9 {
            continue;
        }
        write!(out, "({raw:?},{kana:?}),").unwrap();
        let mut n = 0;
        for (i, k) in raw.bytes().enumerate() {
            nodes[n].lengths |= 1 << (raw.len() - i);
            let next = nodes.len();
            let child = *nodes[n].edges.entry(k).or_insert(next);
            if child == next {
                nodes.push(Node::default());
            }
            n = child;
        }
        nodes[n].word = Some(id);
        nodes[n].lengths |= 1;
        crate::signatures::each(&kana, |hash| {
            deletes.insert((u64::from(hash) << 16) | id as u64);
        });
        id += 1;
    }
    assert!(id > 0 && nodes.len() < 65535);
    out.push_str("];\nstatic DELETES:&[u64]=&[");
    for value in deletes {
        write!(out, "{value},").unwrap();
    }
    out.push_str("];\nstatic NODES:&[(u16,u16,u8)]=&[");
    let mut edges = Vec::new();
    for n in &nodes {
        write!(
            out,
            "({},{},{}),",
            n.word.unwrap_or(65535),
            edges.len(),
            n.edges.len()
        )
        .unwrap();
        edges.extend(n.edges.iter().map(|(&k, &v)| (k, v)));
    }
    write!(out, "];\nstatic EDGES:&[(u8,u16)]=&{edges:?};\n").unwrap();
    let lengths: Vec<_> = nodes.iter().map(|n| n.lengths).collect();
    writeln!(out, "static LENGTHS:&[u32]=&{lengths:?};").unwrap();
    // Add-one smoothed log likelihood relative to a uniform keyboard,
    // quantized to sixteenths of a bit.
    let weights = counts.map(|row| {
        let total = row.iter().sum::<u32>() as f64;
        row.map(|n| ((f64::from(n) * 27. / total).log2() * 16.).round() as i8)
    });
    writeln!(out, "static WEIGHTS:[[i8;27];27]={weights:?};").unwrap();
    out
}
