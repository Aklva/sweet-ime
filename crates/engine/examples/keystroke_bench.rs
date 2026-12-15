//! Per-keystroke cost of live conversion and suggestions.
use std::time::Instant;
use sweet_engine::{Converter, Dictionary, Key, Options, Session};

fn main() {
    let dict = std::env::args().nth(1).unwrap_or("data/system.dict".into());
    let mut c = Converter::new(Dictionary::open(&dict).unwrap());
    // With SWEET_USER_DATA set, read this user's learning history and user
    // dictionary as the input method does.
    if std::env::var_os("SWEET_USER_DATA").is_some() {
        // The stored history and dictionary are encrypted with the user's key.
        sweet_engine::user_file::enable_key_store();
        if let Some(h) = sweet_engine::paths::user_history() {
            c = c.with_history(h);
        }
        if let Some(path) = sweet_engine::paths::user_dict_file() {
            c = c.with_user_dict(sweet_engine::UserDictionary::with_file(path));
        }
    }
    for (live, sugg) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut s = Session::new();
        s.options = Options {
            live_conversion: live,
            suggestions: sugg,
            ..Options::default()
        };
        for text in [
            "kyouhaiitenkidesunearigatougozaimasu",
            "kyouhadiscorddegithubnoissuewohanasu",
        ] {
            s.handle(&c, Key::Escape);
            s.handle(&c, Key::Escape);
            let t = Instant::now();
            let mut worst = 0f64;
            for ch in text.chars() {
                let k = Instant::now();
                s.handle(&c, Key::Char(ch));
                worst = worst.max(k.elapsed().as_secs_f64() * 1e3);
            }
            let n = text.len() as f64;
            println!(
                "live={live:5} sugg={sugg:5} {}: mean {:.3}ms worst {:.3}ms",
                &text[..8],
                t.elapsed().as_secs_f64() * 1e3 / n,
                worst
            );
        }
    }
    for p in [
        "あ",
        "あり",
        "ありが",
        "きょうは",
        "どうもありが",
        "わたしはでんしゃで",
        "きのうのかいぎのしりょ",
    ] {
        let t = Instant::now();
        let r = c.predict_sentence(p, 5);
        println!(
            "predict {p}: {:.3}ms {:?}",
            t.elapsed().as_secs_f64() * 1e3,
            r
        );
    }
    bench_shift_words(&c);
}

fn bench_shift_words(c: &Converter) {
    let words = [
        "Googlehakensaku",
        "Chromedehiraku",
        "Hellowosagasu",
        "GitHubdesu",
        "Qwen3.6wotsukau",
        "Zyph42wotsukau",
        "Projectmoonwotsukau",
        "Tomoko",
    ];
    let type_words = || {
        for word in words {
            let mut session = Session::new();
            for ch in word.chars() {
                let key = if ch.is_ascii_uppercase() {
                    Key::ShiftedLetter(ch)
                } else {
                    Key::Char(ch)
                };
                session.handle(c, key);
                session.take_commit();
            }
        }
    };
    type_words();
    let t = Instant::now();
    for _ in 0..20 {
        type_words();
    }
    let keys = 20 * words.iter().map(|w| w.len()).sum::<usize>();
    println!(
        "Shift words: {:.1} µs/key",
        t.elapsed().as_secs_f64() * 1e6 / keys as f64
    );
}
