//! Score a noun using its particle and the following predicate stem.
//! Resolve the cue once per start position, before collapsing homophones.
#[derive(Clone, Copy)]
pub(in crate::converter) struct Cue {
    reading: &'static str,
    surface: &'static str,
}

impl Cue {
    pub(in crate::converter) fn bonus(self, len: usize, surface: &[u8]) -> i32 {
        if len != self.reading.len() || surface != self.surface.as_bytes() {
            return 0;
        }
        match self.surface {
            "梳かす" | "架ける" => 3600,
            _ => 2400,
        }
    }
}

// All triggers fit inside the incremental lattice's lookahead window.
pub(super) const WINDOW: usize = 27;

pub(in crate::converter) fn cue(before: &str, rest: &str) -> Option<Cue> {
    if !crate::engine_v2::enabled() {
        return None;
    }
    lookup(rest).or_else(|| predicate(before, rest))
}

// The left context can be kana from this composition or already committed
// text. The right side never looks beyond the node being scored.
fn predicate(before: &str, rest: &str) -> Option<Cue> {
    let (reading, surface) = match before.chars().next_back()? {
        'を' => match rest.chars().next()? {
            'た' if [
                "いえを",
                "家を",
                "びるを",
                "ビルを",
                "じゅうたくを",
                "住宅を",
                "がっこうを",
                "学校を",
            ]
            .iter()
            .any(|s| before.ends_with(s)) =>
            {
                ("たてる", "建てる")
            }
            'ひ' if [
                "いしを",
                "石を",
                "ごみを",
                "ゴミを",
                "さいふを",
                "財布を",
                "かぎを",
                "鍵を",
            ]
            .iter()
            .any(|s| before.ends_with(s)) =>
            {
                ("ひろう", "拾う")
            }
            'と' if before.ends_with("かみを") || before.ends_with("髪を") => {
                ("とかす", "梳かす")
            }
            'お' if before.ends_with("かみを") || before.ends_with("紙を") => {
                ("おる", "折る")
            }
            'か' if before.ends_with("はしを") || before.ends_with("橋を") => {
                ("かける", "架ける")
            }
            _ => return None,
        },
        'が' if before.ends_with("かぜが") || before.ends_with("風が") => ("ふく", "吹く"),
        _ => return None,
    };
    rest.starts_with(reading)
        .then_some(Cue { reading, surface })
}

fn lookup(rest: &str) -> Option<Cue> {
    let (reading, surface) = match rest.chars().next()? {
        'い' if rest.starts_with("いしを") => {
            let tail = &rest["いしを".len()..];
            if tail.starts_with("つたえ")
                || tail.starts_with("しめす")
                || tail.starts_with("ひょうじ")
            {
                ("いし", "意思")
            } else if tail.starts_with("ひろ")
                || tail.starts_with("なげ")
                || tail.starts_with("つむ")
            {
                ("いし", "石")
            } else {
                return None;
            }
        }
        'い' if rest.starts_with("いえをで") || rest.starts_with("いえをたて") => {
            ("いえ", "家")
        }
        'か' if rest.starts_with("かみを") => {
            let tail = &rest["かみを".len()..];
            if tail.starts_with("やぶ")
                || tail.starts_with("おる")
                || tail.starts_with("おっ")
                || tail.starts_with("まるめ")
            {
                ("かみ", "紙")
            } else if tail.starts_with("とか")
                || tail.starts_with("むす")
                || tail.starts_with("かわか")
            {
                ("かみ", "髪")
            } else {
                return None;
            }
        }
        'び' if rest.starts_with("びんをあけ") || rest.starts_with("びんをわ") => {
            ("びん", "瓶")
        }
        'び' if rest.starts_with("びんにの") || rest.starts_with("びんをよやく") => {
            ("びん", "便")
        }
        'き' if rest.starts_with("きしゃにの") || rest.starts_with("きしゃをおり") => {
            ("きしゃ", "汽車")
        }
        'き' if rest.starts_with("きかいをうごか")
            || rest.starts_with("きかいをそうさ")
            || rest.starts_with("きかいをなお") =>
        {
            ("きかい", "機械")
        }
        'き' if rest.starts_with("きかいをのが") || rest.starts_with("きかいをうしな") => {
            ("きかい", "機会")
        }
        'あ' if rest.starts_with("あめをなめ") || rest.starts_with("あめをしゃぶ") => {
            ("あめ", "飴")
        }
        'こ' if rest.starts_with("こうぎをうけ") || rest.starts_with("こうぎをきく") => {
            ("こうぎ", "講義")
        }
        'こ' if rest.starts_with("こうぎをもうしこ")
            || rest.starts_with("こうぎのこえ")
            || rest.starts_with("こうぎかつどう") =>
        {
            ("こうぎ", "抗議")
        }
        _ => return None,
    };
    Some(Cue { reading, surface })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn collocations_are_specific_to_the_noun() {
        for (text, noun) in [
            ("いしをひろう", "石"),
            ("いしをつたえた", "意思"),
            ("きかいをのがす", "機会"),
            ("きかいをなおした", "機械"),
            ("こうぎをもうしこむ", "抗議"),
            ("こうぎのこえ", "抗議"),
        ] {
            let cue = lookup(text).unwrap();
            assert!(cue.bonus(cue.reading.len(), noun.as_bytes()) > 0);
            assert_eq!(cue.bonus(text.len(), noun.as_bytes()), 0);
        }
        for text in [
            "いしを",
            "かみを",
            "あめがふる",
            "びんにいれる",
            "きしゃにしつもん",
        ] {
            assert!(lookup(text).is_none());
        }
    }
}
