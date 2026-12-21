"""Development-only key replay. Use ImeBench on Windows for official results."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path, help="trusted ime-benchmark-system checkout")
    parser.add_argument("replay", type=Path, help="release build of replay_keys")
    parser.add_argument("dictionary", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--groups", nargs="+", choices=["ja", "mix", "mixrun", "en"],
                        default=["ja", "mix", "mixrun", "en"])
    args = parser.parse_args()
    sys.path.insert(0, str(args.kit.resolve() / "tools"))
    import bench

    sets = bench.load_sets("dev")
    labels = bench.load_labels("dev")
    cmd = [args.replay.resolve(), args.dictionary]
    if args.live:
        cmd.append("--live")
    groups = {
        "ja": "jaA jaB jaC jaslip jactx postsja postsjaslip ajimee mozc",
        "mix": "mixA mixB mixC mixslip postsmix postsmixslip",
        "en": "en enslip postsen postsenslip",
    }
    groups["mixrun"] = " ".join(s + "run" for s in groups["mix"].split())
    report = {"mode": "live" if args.live else "normal", "official": False, "groups": {}}
    for group in args.groups:
        totals = dict(n=0, exact=0, fair=0, pending=0)
        details = {}
        for suffix in groups[group].split():
            name = suffix if suffix in ("ajimee", "mozc") else "c3_" + suffix
            data = sets[name]
            rows = data["rows"]
            # Only committed context and keystrokes cross the process boundary.
            payload = "".join(f"{r.get('context', '')}\t{r['keys']}\n" for r in rows)
            output = subprocess.run(cmd, input=payload, stdout=subprocess.PIPE,
                                    encoding="utf-8", check=True).stdout.splitlines()
            texts = {(r["source"], r["id"]): s for r, s in zip(rows, output, strict=True)}
            if data["kind"] in bench.ENGLISH_KINDS:
                score, _ = bench.score_english(rows, texts)
                score.update(fair=score["exact"], pending=0)
            else:
                score, _ = bench.score_sentences(rows, texts, labels)
            if score["n"] != len(rows):
                raise ValueError(f"incomplete results for {name}")
            for key in totals:
                totals[key] += score[key]
            if name == "ajimee":
                score.update(bench.score_ajimee(rows, texts))
            if data["kind"] in bench.POST_KINDS:
                score["posts"] = bench.score_posts(rows, texts, labels)[0]
            details[name] = score
        n = totals["n"]
        low = totals["fair"]
        report["groups"][group] = dict(
            totals, exact_pct=100 * totals["exact"] / n,
            fair_bounds_pct=[100 * low / n, 100 * (low + totals["pending"]) / n],
            sets=details,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
