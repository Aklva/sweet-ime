# Optional Japanese context statistics

The converter can use one local, read-only table of character counts and kanji associations.
It stores no example sentences. The table is external to the system dictionary and is
not included in the installers. Select it in the CLI with `SWEET_CONTEXT_STATS` or call
`Converter::with_context_stats` before starting a session. Leave the mapped file intact
while it is in use.

The table is derived from CC BY-SA 4.0 text, so like the neural model it is not
bundled. Users download it from **Dictionary → 文脈統計表** in the settings app. The app
fetches `system.ctx` from a data release (tag `context-stats-*`, marked as a pre-release
so the update check ignores it), checks the SHA-256 pinned in
`crates/settings/src/context_stats.rs`, and saves the table in the per-user data
directory (on Windows, `%LOCALAPPDATA%\SweetIME`) with a `system.ctx.sha256` record.
The release also carries [NOTICE.txt](NOTICE.txt). To publish a new table, upload
both files to a new data release, then update `TAG`, `SHA256` and `BYTES` together.

The IME loads the table when its converter starts, so a new or removed table takes
effect after the user signs in again (or the application hosting the IME and the core
server restart). The AppContainer core receives read access to the file only if it
exists when the core starts. A missing or invalid table leaves ordinary dictionary
conversion available. The CLI still requires `SWEET_CONTEXT_STATS` for explicit,
reproducible comparisons.

The engine checks readings from eight characters onward, or from two if
the last 16 characters of the current line include kanji. Joint search
starts at 16 characters for standalone readings or eight with preceding
text. Shorter eligible readings use local comparisons only. Explicit segmentation
boundaries and readings over 1024 bytes bypass both passes.

The first dictionary path supplies the boundaries of a series of local comparisons.
At each boundary, the converter traces incoming alternatives back to the nearest
shared reading offset. It compares the replacement and the original with the same
surrounding characters. A four-character model estimates local spelling probabilities.
A second table estimates how often kanji occur together at a distance of 2 to 16
characters relative to independent occurrences. The converter collects these votes
before changing any costs, so the order of the comparisons cannot feed one correction
into the next. The next pass can select several compatible corrections together.
The scores are approximate. Hash collisions, frequency pruning and the use of the
initial context for all comparisons can affect the result.

## Reproduce the experimental table

Use Python 3.11 or newer and stable Rust. The commands below run in PowerShell
from the project root. Set `$ajimee` and `$bench` to local checkouts. The input
download is about 3.2 GB. The builder uses six filtering processes and requires
several GB of free RAM. Keep generated files outside Git.

```powershell
$ajimee = '../sweet-ime-bench/AJIMEE-Bench/JWTD_v2/v2/evaluation_items.json'
$bench = '../ja-ime-bench/sets'
python -m pip install zstandard==0.26.0 pyahocorasick==2.3.1
gh release download v2026.1123.29 -R KazumaProject/JapaneseCorpus -D target/corpus -p 'wikipedia-*.jsonl.zst' -p 'aozora-*.jsonl.zst' -p manifest.json -p LICENSE-DATA.md -p NOTICE.md
rustc --edition 2024 -O contrib/context-stats/build.rs -o target/count-context.exe
python contrib/context-stats/train.py target/corpus/manifest.json target/corpus target/count-context.exe data/system.ctx $ajimee "$bench/bench500.jsonl" "$bench/standard.jsonl" "$bench/holdout-2026-12.jsonl" eval/everyday.tsv eval/newwords.tsv third_party/mozc-data/src/data/dictionary_oss/evaluation.tsv
$env:SWEET_CONTEXT_STATS = 'data/system.ctx'
cargo run --locked --release -p sweet-cli -- data/system.dict eval-ajimee $ajimee
```

Set `SWEET_ZENZ` to a model file for neural reranking. Oracle@5 and Oracle@10
count exact matches among the first five or ten results actually returned by
`convert_best`. Without a neural reranker that API returns one result. These
metrics do not measure all paths in the lattice. Timing excludes model loading
and the comparison against references.

## Provenance and evaluation limits

The example uses [JapaneseCorpus v2026.1123.29](https://github.com/KazumaProject/JapaneseCorpus/releases/tag/v2026.1123.29),
derived from Japanese Wikipedia by Wikimedia contributors and public-domain works
from Aozora Bunko, distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Retain the release manifest, article URLs, bibliographic metadata, attribution
and the release's NOTICE.md and LICENSE-DATA.md when working with that data.
This repository contains the builder, not the source corpus or resulting tables.

The builder verifies each shard against the manifest. After NFKC normalization
it drops a document if it contains a 12-character substring of a reference or
a full reference of 5–11 characters. AJIMEE original sentences are also used
for exclusion. TSV regular expressions are treated as literal strings. Shorter
references, paraphrases and other text from the same sources may still overlap.
The evaluation sets are used for exclusion only in the builder. We used AJIMEE
during development and compared several configurations, so results on it are
development measurements. The filter cannot establish what was in a pretrained
neural model's training data.
