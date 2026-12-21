//! Offline key replay for development. Stdin is context<TAB>keys, one row per session.
use std::io::{self, BufRead, Write};
use sweet_engine::{Converter, Dictionary, Key, Options, Session};

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut conv = Converter::new(Dictionary::open(args.next().expect("dictionary path"))?);
    if let Some(path) = std::env::var_os("SWEET_CONTEXT_STATS") {
        conv = conv.with_context_stats(path)?;
    }
    let live = args.next().as_deref() == Some("--live");
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let (context, keys) = line
            .split_once('\t')
            .ok_or_else(|| io::Error::other("expected context and keys"))?;
        let mut session = Session::new();
        session.options = Options {
            learning: false,
            neural: false,
            suggestions: false,
            live_conversion: live,
            live_debounce_ms: 0,
            ..Options::default()
        };
        session.set_left_context(context);
        let mut result = String::new();
        for ch in keys.chars() {
            let key = match ch {
                ' ' => Key::Space,
                'A'..='Z' => Key::ShiftedLetter(ch),
                _ => Key::Char(ch),
            };
            let handled = session.handle(&conv, key);
            result.push_str(&session.take_commit());
            if !handled {
                result.push(ch);
            }
        }
        if !live {
            session.handle(&conv, Key::Space);
            result.push_str(&session.take_commit());
        }
        session.handle(&conv, Key::Enter);
        result.push_str(&session.take_commit());
        writeln!(out, "{}", result.replace(['\n', '\r'], " "))?;
    }
    out.flush()
}
