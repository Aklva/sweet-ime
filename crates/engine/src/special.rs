//! Candidates computed from special readings: dates and times (きょう ->
//! 2026/11/22), symbols (やじるし -> →), emoji (えがお -> 😊),
//! kaomoji (かお) and arithmetic
//! (123・456= -> 0.2697…).

mod symbols;

pub(crate) use symbols::symbol_candidates;

/// Local date and time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DateTime {
    pub year: i32,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
}

impl DateTime {
    /// The current local time.
    pub fn now() -> Self {
        local_now()
    }

    /// The date `days` days later (earlier if negative), same time.
    fn add_days(self, days: i64) -> Self {
        let (year, month, day) =
            civil_from_days(days_from_civil(self.year, self.month, self.day) + days);
        Self {
            year,
            month,
            day,
            ..self
        }
    }

    fn weekday(self) -> &'static str {
        // 1970-01-01 was a Thursday.
        let i = (days_from_civil(self.year, self.month, self.day) + 4).rem_euclid(7);
        ["日", "月", "火", "水", "木", "金", "土"][i as usize]
    }
}

/// Days since 1970-01-01 (proleptic Gregorian).
fn days_from_civil(y: i32, m: u32, d: u32) -> i64 {
    let y = i64::from(y) - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (i64::from(m) + 9) % 12;
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    ((yoe + era * 400 + i64::from(m <= 2)) as i32, m, d)
}

#[cfg(windows)]
fn local_now() -> DateTime {
    #[repr(C)]
    #[derive(Default)]
    struct SystemTime {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        milliseconds: u16,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLocalTime(st: *mut SystemTime);
    }
    let mut st = SystemTime::default();
    unsafe { GetLocalTime(&mut st) };
    DateTime {
        year: i32::from(st.year),
        month: u32::from(st.month),
        day: u32::from(st.day),
        hour: u32::from(st.hour),
        minute: u32::from(st.minute),
    }
}

#[cfg(unix)]
fn local_now() -> DateTime {
    // SAFETY: `time` returns the current epoch timestamp (or `-1` on failure)
    // and `localtime_r` populates a zero-initialized `libc::tm`.
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        if t == -1 as libc::time_t {
            return DateTime {
                year: 1970,
                month: 1,
                day: 1,
                hour: 0,
                minute: 0,
            };
        }
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&t, &mut tm).is_null() {
            return DateTime {
                year: 1970,
                month: 1,
                day: 1,
                hour: 0,
                minute: 0,
            };
        }
        DateTime {
            year: tm.tm_year + 1900,
            month: (tm.tm_mon + 1).max(1) as u32,
            day: tm.tm_mday.max(1) as u32,
            hour: tm.tm_hour.max(0) as u32,
            minute: tm.tm_min.max(0) as u32,
        }
    }
}

#[cfg(not(any(windows, unix)))]
fn local_now() -> DateTime {
    DateTime {
        year: 1970,
        month: 1,
        day: 1,
        hour: 0,
        minute: 0,
    }
}

/// 令和 year for dates from 2019-05-01.
fn reiwa(t: DateTime) -> Option<i32> {
    (t.year > 2019 || (t.year == 2019 && t.month >= 5)).then(|| t.year - 2018)
}

fn date_forms(t: DateTime) -> Vec<String> {
    let mut v = vec![
        format!("{}/{:02}/{:02}", t.year, t.month, t.day),
        format!("{}年{}月{}日", t.year, t.month, t.day),
        format!("{}月{}日({})", t.month, t.day, t.weekday()),
        format!("{}-{:02}-{:02}", t.year, t.month, t.day),
    ];
    if let Some(r) = reiwa(t) {
        v.push(format!(
            "令和{}年{}月{}日",
            if r == 1 {
                "元".to_string()
            } else {
                r.to_string()
            },
            t.month,
            t.day
        ));
    }
    v.push(format!("{}曜日", t.weekday()));
    v
}

fn time_forms(t: DateTime) -> Vec<String> {
    let (ampm, h12) = if t.hour < 12 {
        ("午前", t.hour)
    } else {
        ("午後", t.hour - 12)
    };
    vec![
        format!("{}:{:02}", t.hour, t.minute),
        format!("{}時{}分", t.hour, t.minute),
        format!("{ampm}{h12}時{}分", t.minute),
    ]
}

fn is_date_reading(reading: &str) -> bool {
    matches!(
        reading,
        "きょう"
            | "ほんじつ"
            | "ひづけ"
            | "あした"
            | "あす"
            | "みょうにち"
            | "あさって"
            | "きのう"
            | "さくじつ"
            | "おととい"
            | "いま"
            | "じこく"
            | "げんざい"
            | "ことし"
            | "こんねん"
            | "こんげつ"
            | "ようび"
    )
}

fn is_ascii_digits(s: &str, min: usize, max: usize) -> bool {
    (min..=max).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_date_form(s: &str) -> bool {
    // YYYY/MM/DD or YYYY-MM-DD
    for sep in ['/', '-'] {
        let mut parts = s.split(sep);
        if let (Some(y), Some(m), Some(d), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
            && is_ascii_digits(y, 4, 4)
            && is_ascii_digits(m, 2, 2)
            && is_ascii_digits(d, 2, 2)
        {
            return true;
        }
    }
    // YYYY年M月D日 or 令和(元|N)年M月D日
    if let Some((year, rest)) = s.split_once('年')
        && let Some((month, rest)) = rest.split_once('月')
        && let Some((day, "")) = rest.split_once('日')
        && is_ascii_digits(month, 1, 2)
        && is_ascii_digits(day, 1, 2)
    {
        if is_ascii_digits(year, 4, 4) {
            return true;
        }
        if let Some(era) = year.strip_prefix("令和")
            && (era == "元" || is_ascii_digits(era, 1, 3))
        {
            return true;
        }
    }
    // M月D日(曜)
    if let Some((month, rest)) = s.split_once('月')
        && let Some((day, rest)) = rest.split_once("日(")
        && let Some(wd) = rest.strip_suffix(')')
        && is_ascii_digits(month, 1, 2)
        && is_ascii_digits(day, 1, 2)
        && matches!(wd, "日" | "月" | "火" | "水" | "木" | "金" | "土")
    {
        return true;
    }
    // X曜日
    matches!(
        s,
        "日曜日" | "月曜日" | "火曜日" | "水曜日" | "木曜日" | "金曜日" | "土曜日"
    )
}

fn is_time_form(s: &str) -> bool {
    // H:MM or HH:MM
    if let Some((h, m)) = s.split_once(':')
        && is_ascii_digits(h, 1, 2)
        && is_ascii_digits(m, 2, 2)
    {
        return true;
    }
    // H時M分 or (午前|午後)H時M分
    let rest = s
        .strip_prefix("午前")
        .or_else(|| s.strip_prefix("午後"))
        .unwrap_or(s);
    if let Some((h, rest)) = rest.split_once('時')
        && let Some((m, "")) = rest.split_once('分')
        && is_ascii_digits(h, 1, 2)
        && is_ascii_digits(m, 1, 2)
    {
        return true;
    }
    false
}

fn is_year_or_month_form(s: &str) -> bool {
    // YYYY年 or 令和(元|N)年
    if let Some(year) = s.strip_suffix('年') {
        if is_ascii_digits(year, 4, 4) {
            return true;
        }
        if let Some(era) = year.strip_prefix("令和")
            && (era == "元" || is_ascii_digits(era, 1, 3))
        {
            return true;
        }
    }
    // M月 or YYYY年M月
    if let Some(rest) = s.strip_suffix('月') {
        if is_ascii_digits(rest, 1, 2) {
            return true;
        }
        if let Some((y, m)) = rest.split_once('年')
            && is_ascii_digits(y, 4, 4)
            && is_ascii_digits(m, 1, 2)
        {
            return true;
        }
    }
    false
}

/// True if `(reading, surface)` is a time- or calculation-dependent candidate
/// that should not be saved to user learning history.
pub fn is_ephemeral_candidate(reading: &str, surface: &str) -> bool {
    if is_date_reading(reading) {
        if is_date_form(surface) || is_time_form(surface) || is_year_or_month_form(surface) {
            return true;
        }
        // "YYYY/MM/DD HH:MM"
        if let Some((d, t)) = surface.split_once(' ')
            && is_date_form(d)
            && is_time_form(t)
        {
            return true;
        }
        return false;
    }
    calculator_candidates(reading).iter().any(|c| c == surface)
}

/// Date and time candidates for `reading` at time `now`, after the word they
/// stand for (昨日), which other homophones (機能) may outrank.
pub fn date_candidates(reading: &str, now: DateTime) -> Vec<String> {
    let day = |n| date_forms(now.add_days(n));
    let time = || {
        let mut v = time_forms(now);
        v.push(format!("{} {}", date_forms(now)[0], v[0]));
        v
    };
    let (word, forms) = match reading {
        "きょう" => ("今日", day(0)),
        "ほんじつ" => ("本日", day(0)),
        "ひづけ" => ("日付", day(0)),
        "あした" | "あす" | "みょうにち" => ("明日", day(1)),
        "あさって" => ("明後日", day(2)),
        "きのう" | "さくじつ" => ("昨日", day(-1)),
        "おととい" => ("一昨日", day(-2)),
        "いま" => ("今", time()),
        "じこく" => ("時刻", time()),
        "げんざい" => ("現在", time()),
        "ことし" | "こんねん" => {
            let mut v = vec![format!("{}年", now.year)];
            if let Some(r) = reiwa(now) {
                v.push(format!("令和{r}年"));
            }
            ("今年", v)
        }
        "こんげつ" => (
            "今月",
            vec![
                format!("{}月", now.month),
                format!("{}年{}月", now.year, now.month),
            ],
        ),
        "ようび" => ("曜日", vec![format!("{}曜日", now.weekday())]),
        _ => return Vec::new(),
    };
    let mut v = vec![word.to_string()];
    v.extend(forms);
    v
}

const EMOJI: &str = include_str!("emoji.tsv");

/// Emoji and kaomoji for `reading` (えがお, はーと, かお, かおもじ).
pub fn emoji_candidates(reading: &str) -> Vec<String> {
    EMOJI
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.split_once('\t'))
        .filter(|(r, _)| r.split(',').any(|r| r == reading))
        .flat_map(|(_, list)| {
            list.split(' ')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .collect()
}

const EMOJI_SHORTCODES: &str = include_str!("emoji_shortcodes.tsv");

/// Binary-searches `EMOJI_SHORTCODES` (sorted by shortcode name) directly in
/// `.rodata`, avoiding a ~200 KB per-process `HashMap` heap allocation.
fn lookup_shortcode(name: &str) -> Option<&'static str> {
    let bytes = EMOJI_SHORTCODES.as_bytes();
    let len = bytes.len();
    let mut lo = 0usize;
    let mut hi = len;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        // Move to the start of the line containing `mid`.
        let mut line_start = mid;
        while line_start > lo && bytes[line_start - 1] != b'\n' {
            line_start -= 1;
        }
        // Skip comment or empty lines (comments only appear at the top of the file).
        let mut line_end = line_start;
        while line_end < len && bytes[line_end] != b'\n' {
            line_end += 1;
        }
        let next_line = (line_end + 1).min(len);
        let line = EMOJI_SHORTCODES[line_start..line_end].trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            lo = next_line;
            continue;
        }
        let Some((key, val)) = line.split_once('\t') else {
            lo = next_line;
            continue;
        };
        match key.cmp(name) {
            std::cmp::Ordering::Equal => return Some(val),
            std::cmp::Ordering::Less => lo = next_line,
            std::cmp::Ordering::Greater => {
                if line_start == lo {
                    return None;
                }
                hi = line_start;
            }
        }
    }
    None
}

/// Whether `c` can be part of an emoji shortcode name (`hugging_face`, `+1`).
pub fn is_shortcode_char(c: char) -> bool {
    matches!(c, 'a'..='z' | '0'..='9' | '_' | '+' | '-')
}

/// The emoji for a whole shortcode reading (`:hugging_face:` -> 🤗).
pub fn emoji_shortcode(reading: &str) -> Option<&'static str> {
    let name = reading.strip_prefix(':')?.strip_suffix(':')?;
    lookup_shortcode(name)
}

/// Finds the shortcodes in `text`: the closed `:name:` spans (start, end)
/// and the start of an unfinished one at the end. A `:` starts a shortcode
/// at the beginning, after Japanese text or a space, or right after another
/// shortcode, so a time (10:30) or a URL (https:) never does.
fn scan_shortcodes(text: &str) -> (Vec<(usize, usize)>, Option<usize>) {
    let mut closed = Vec::new();
    let mut open: Option<usize> = None;
    let mut prev: Option<char> = None;
    let mut after_close = false;
    for (i, c) in text.char_indices() {
        if c == ':' && open.is_some_and(|start| i > start + 1) {
            closed.push((open.take().unwrap_or(i), i + 1));
            after_close = true;
            prev = Some(c);
            continue;
        }
        let opens = c == ':'
            && (open.is_some()
                || after_close
                || prev.is_none_or(|p| !p.is_ascii() || p.is_ascii_whitespace()));
        if opens {
            open = Some(i);
        } else if !is_shortcode_char(c) {
            open = None;
        }
        after_close = false;
        prev = Some(c);
    }
    (closed, open)
}

/// The known emoji shortcodes in `text`, as (start, end, emoji).
pub fn emoji_shortcode_spans(text: &str) -> Vec<(usize, usize, &'static str)> {
    scan_shortcodes(text)
        .0
        .into_iter()
        .filter_map(|(start, end)| {
            emoji_shortcode(&text[start..end]).map(|emoji| (start, end, emoji))
        })
        .collect()
}

/// Where the `:` of an unfinished shortcode at the end of `text` is
/// (`ほげ:hugging_f`).
pub fn open_shortcode(text: &str) -> Option<usize> {
    scan_shortcodes(text).1
}

/// The value of an arithmetic expression typed as kana input ending in
/// `=` ("123・456=" from 123/456=), as candidates: the value, then the
/// expression with it.
pub fn calculator_candidates(reading: &str) -> Vec<String> {
    let Some(expr) = reading
        .strip_suffix('=')
        .or_else(|| reading.strip_suffix('＝'))
    else {
        return Vec::new();
    };
    // Kana input turns some operators into Japanese punctuation.
    let ascii: String = expr
        .chars()
        .map(|c| match c {
            '・' | '／' | '÷' => '/',
            'ー' | '－' | '−' => '-',
            '。' | '．' => '.',
            '＋' => '+',
            '＊' | '×' => '*',
            '（' => '(',
            '）' => ')',
            '＾' => '^',
            '％' => '%',
            '０'..='９' => char::from_u32(c as u32 - '０' as u32 + '0' as u32).unwrap_or(c),
            c => c,
        })
        .filter(|c| !c.is_whitespace())
        .collect();
    // An expression, not just a number: at least one operator after a digit.
    if ascii.is_empty()
        || ascii.len() > 256
        || !ascii
            .chars()
            .all(|c| c.is_ascii_digit() || "+-*/().^%".contains(c))
        || !ascii.chars().skip(1).any(|c| "+-*/^%".contains(c))
    {
        return Vec::new();
    }
    let Some(v) = (Parser {
        s: ascii.as_bytes(),
        i: 0,
        depth: 0,
    })
    .parse() else {
        return Vec::new();
    };
    if !v.is_finite() {
        return Vec::new();
    }
    let value = format_number(v);
    vec![value.clone(), format!("{ascii}={value}")]
}

fn format_number(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        return format!("{}", v as i64);
    }
    let s = format!("{v:.10}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    s.to_string()
}

const MAX_CALC_DEPTH: usize = 64;

/// Recursive descent over + - * / % ^ and parentheses.
struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

impl Parser<'_> {
    fn parse(mut self) -> Option<f64> {
        let v = self.sum()?;
        (self.i == self.s.len()).then_some(v)
    }
    fn enter(&mut self) -> Option<()> {
        if self.depth >= MAX_CALC_DEPTH {
            return None;
        }
        self.depth += 1;
        Some(())
    }
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn sum(&mut self) -> Option<f64> {
        let mut v = self.product()?;
        while let Some(op @ (b'+' | b'-')) = self.peek() {
            self.i += 1;
            let r = self.product()?;
            v = if op == b'+' { v + r } else { v - r };
        }
        Some(v)
    }
    fn product(&mut self) -> Option<f64> {
        let mut v = self.power()?;
        while let Some(op @ (b'*' | b'/' | b'%')) = self.peek() {
            self.i += 1;
            let r = self.power()?;
            v = match op {
                b'*' => v * r,
                b'/' => v / r,
                _ => v % r,
            };
        }
        Some(v)
    }
    fn power(&mut self) -> Option<f64> {
        let base = self.unary()?;
        if self.peek() == Some(b'^') {
            self.enter()?;
            self.i += 1;
            let exp = self.power();
            self.leave();
            return Some(base.powf(exp?));
        }
        Some(base)
    }
    fn unary(&mut self) -> Option<f64> {
        if self.peek() == Some(b'-') {
            self.enter()?;
            self.i += 1;
            let val = self.unary();
            self.leave();
            return Some(-val?);
        }
        self.atom()
    }
    fn atom(&mut self) -> Option<f64> {
        if self.peek() == Some(b'(') {
            self.enter()?;
            self.i += 1;
            let v = self.sum();
            self.leave();
            let v = v?;
            if self.peek() != Some(b')') {
                return None;
            }
            self.i += 1;
            return Some(v);
        }
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit() || c == b'.') {
            self.i += 1;
        }
        std::str::from_utf8(&self.s[start..self.i])
            .ok()?
            .parse()
            .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: DateTime = DateTime {
        year: 2026,
        month: 11,
        day: 22,
        hour: 14,
        minute: 5,
    };

    #[test]
    fn dates_relative_to_today() {
        assert_eq!(
            date_candidates("きょう", T)[..4],
            ["今日", "2026/11/22", "2026年11月22日", "11月22日(日)"]
        );
        assert!(date_candidates("きょう", T).contains(&"令和8年11月22日".to_string()));
        assert_eq!(date_candidates("あした", T)[..2], ["明日", "2026/11/23"]);
        assert_eq!(
            date_candidates(
                "きのう",
                DateTime {
                    day: 1,
                    month: 3,
                    ..T
                }
            )[..2],
            ["昨日", "2026/02/28"]
        );
        assert_eq!(
            date_candidates("いま", T)[..4],
            ["今", "14:05", "14時5分", "午後2時5分"]
        );
        assert!(date_candidates("ねこ", T).is_empty());
    }

    #[test]
    fn calculator_reads_kana_operators() {
        assert_eq!(
            calculator_candidates("123・456="),
            ["0.2697368421", "123/456=0.2697368421"]
        );
        assert_eq!(calculator_candidates("1+2*3="), ["7", "1+2*3=7"]);
        assert_eq!(calculator_candidates("(1+2)*3="), ["9", "(1+2)*3=9"]);
        assert_eq!(calculator_candidates("10ー4="), ["6", "10-4=6"]);
        assert_eq!(calculator_candidates("2^10="), ["1024", "2^10=1024"]);
        assert!(calculator_candidates("123=").is_empty());
        assert!(calculator_candidates("1・0=").is_empty());
        assert!(calculator_candidates("あ=").is_empty());

        let deep = format!("{}1+1{}=", "(".repeat(80), ")".repeat(80));
        assert!(calculator_candidates(&deep).is_empty());
        let long = format!("1{}+1=", "+1".repeat(140));
        assert!(calculator_candidates(&long).is_empty());
    }

    #[test]
    fn emoji_by_reading() {
        assert!(emoji_candidates("えがお").contains(&"😊".to_string()));
        assert!(!emoji_candidates("かお").is_empty());
        assert!(emoji_candidates("ねこぜ").is_empty());
    }

    #[test]
    fn emoji_shortcodes_are_found_in_text() {
        assert_eq!(emoji_shortcode(":hugging_face:"), Some("🤗"));
        assert_eq!(emoji_shortcode(":+1:"), Some("👍"));
        assert_eq!(emoji_shortcode(":not_an_emoji:"), None);
        assert_eq!(emoji_shortcode("hugs"), None);

        let text = "ほげ:hugs:ふが:smile::tada:";
        let spans: Vec<_> = emoji_shortcode_spans(text)
            .into_iter()
            .map(|(s, e, emoji)| (&text[s..e], emoji))
            .collect();
        assert_eq!(
            spans,
            [(":hugs:", "🤗"), (":smile:", "😄"), (":tada:", "🎉")]
        );
        // A time, a URL or a word before the colon is not a shortcode.
        assert!(emoji_shortcode_spans("10:30:smile:").is_empty());
        assert!(emoji_shortcode_spans("https:smile:").is_empty());

        assert_eq!(open_shortcode(":hug"), Some(0));
        assert_eq!(open_shortcode("ほげ:hugging_f"), Some("ほげ".len()));
        assert_eq!(open_shortcode("ほげ:hugs:"), None);
        assert_eq!(open_shortcode(":hugs::ta"), Some(6));
        assert_eq!(open_shortcode("ほげ:"), Some("ほげ".len()));
        assert_eq!(open_shortcode("10:3"), None);
        assert_eq!(open_shortcode(":hug。"), None);
    }

    #[test]
    fn ephemeral_candidates_are_detected() {
        for r in [
            "きょう",
            "ほんじつ",
            "ひづけ",
            "あした",
            "あす",
            "みょうにち",
            "あさって",
            "きのう",
            "さくじつ",
            "おととい",
            "いま",
            "じこく",
            "げんざい",
            "ことし",
            "こんねん",
            "こんげつ",
            "ようび",
        ] {
            let list = date_candidates(r, T);
            assert!(!is_ephemeral_candidate(r, &list[0]), "{r} -> {}", list[0]);
            for c in &list[1..] {
                assert!(is_ephemeral_candidate(r, c), "{r} -> {c}");
            }
        }
        let morning = DateTime {
            hour: 9,
            minute: 5,
            ..T
        };
        for c in &date_candidates("いま", morning)[1..] {
            assert!(is_ephemeral_candidate("いま", c), "いま (9:05) -> {c}");
        }
        assert!(is_ephemeral_candidate("ことし", "令和元年"));
        assert!(!is_ephemeral_candidate("いま", "今"));
        assert!(!is_ephemeral_candidate("いま", "今が1番"));
        assert!(!is_ephemeral_candidate("ことし", "令和の時代"));
        assert!(!is_ephemeral_candidate("きょう", "今日"));
        assert!(!is_ephemeral_candidate("ようび", "曜日"));
        assert!(is_ephemeral_candidate("1+2=", "3"));
        assert!(is_ephemeral_candidate("1+2=", "1+2=3"));
        assert!(!is_ephemeral_candidate("えがお", "😊"));
    }
}
