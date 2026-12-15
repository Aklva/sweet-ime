//! Converts a Hugging Face zenz model directory (config.json,
//! model.safetensors, vocab.json, merges.txt), a `.gguf` file, or (with
//! `--q8`) an existing `.swz` file into the single mmap-able `.swz` file the
//! IME loads.
//!
//!   sweet-zenz-pack <hf model dir | model.gguf> <out.swz>
//!   sweet-zenz-pack --q8 <hf model dir | model.gguf | model.swz> <out.swz>

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let (quantize_q8, src, out) = match args.as_slice() {
        [_, src, out] => (false, src.as_str(), out.as_str()),
        [_, flag, src, out] if flag == "--q8" => (true, src.as_str(), out.as_str()),
        _ => {
            eprintln!(
                "usage: sweet-zenz-pack <hf model dir | model.gguf> <out.swz>\n       sweet-zenz-pack --q8 <hf model dir | model.gguf | model.swz> <out.swz>"
            );
            return ExitCode::from(2);
        }
    };
    let t = std::time::Instant::now();
    let res = if quantize_q8 {
        sweet_zenz::Zenz::pack_q8(src.as_ref(), out.as_ref())
    } else {
        sweet_zenz::Zenz::pack(src.as_ref(), out.as_ref())
    };
    if let Err(e) = res {
        eprintln!("pack failed: {e}");
        return ExitCode::FAILURE;
    }
    // Sanity check: reload and convert a sentence.
    match sweet_zenz::Zenz::load(out) {
        Ok(z) => {
            let p = sweet_zenz::Zenz::prompt("きょうはいいてんきですね", "");
            println!(
                "packed {out} in {:.2?}; test: {}",
                t.elapsed(),
                z.generate(&p, 30)
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("reload failed: {e}");
            ExitCode::FAILURE
        }
    }
}
