use super::{Analyzer, Pos, Token};

/// The adnominal ending and its predicate share an eojeol, including any tense markers.
fn modifier_stem(tokens: &[Token]) -> Option<&str> {
    let (end, left) = tokens.split_last()?;
    if end.pos != Pos::ETM { return None; }
    let mut parts = left.iter().rev()
        .take_while(|t| t.start == end.start)
        .skip_while(|t| t.pos == Pos::EP);
    let stem = parts.next()?;
    match stem.pos {
        Pos::VV | Pos::VA => Some(&stem.text),
        Pos::XSV | Pos::XSA if stem.text == "하" => {
            parts.next().filter(|t| matches!(t.pos, Pos::NNG | Pos::XR)).map(|t| t.text.as_str())
        }
        _ => None,
    }
}

fn describes_tool(noun: &str, stem: &str) -> bool {
    matches!((noun, stem),
        ("칼", "깎" | "다지" | "썰" | "자르" | "베" | "저미" | "발라내" | "도려내"
             | "오리" | "새기" | "절단" | "재단" | "만들" | "무디" | "날카롭") |
        ("천", "닦" | "닦아내" | "덮" | "가리" | "싸" | "감싸" | "거르" | "세척"
             | "짜" | "부드럽" | "희" | "붉") |
        ("화로", "녹이" | "굽" | "피우" | "데우" | "달구" | "태우" | "덥히" | "가열"))
}

fn starts_tool_phrase(following: &[Token]) -> bool {
    let len = following.iter().take_while(|t| t.start == following[0].start).count();
    let (object, predicate) = following.split_at(len);
    if modifier_stem(object).is_some() { return true; }
    if !matches!(object, [_] | [_, Token { pos: Pos::JKO, .. }]) { return false; }
    let Some(first) = predicate.first() else { return false; };
    let len = predicate.iter().take_while(|t| t.start == first.start).count();
    let Some(stem) = modifier_stem(&predicate[..len]) else { return false; };
    predicate.get(len).is_some_and(|head| {
        matches!(head.text.as_str(), "기구" | "도구" | "기계" | "장치")
            || describes_tool(if head.text == "화" { "화로" } else { &head.text }, stem)
    })
}

// A surname, title or counter may follow (칼 세이건, 천 차관, 천 원).
// In a catalogue the next noun can instead begin 고기다지는 칼 or 고기를 다지는 칼.
fn head_pos(noun: &str, following: &[Token]) -> Option<Pos> {
    let Some((next, rest)) = following.split_first() else { return Some(Pos::NNG); };
    match next.pos {
        Pos::NNB if next.text == "씨" => Some(Pos::NNP),
        Pos::SN if noun == "천" && rest.first().is_some_and(|t|
            t.text == "장" && matches!(t.pos, Pos::NNB | Pos::NNG)) => Some(Pos::NNG),
        Pos::NNP | Pos::NR | Pos::SN | Pos::SL | Pos::MM => None,
        Pos::NNB if next.text != "등" => None,
        Pos::NNG if !matches!(next.text.as_str(), "손잡이" | "자루" | "날" | "끝" | "조각" | "재질" | "종류")
            && !starts_tool_phrase(following) => None,
        _ => Some(Pos::NNG),
    }
}

impl Analyzer {
    pub(super) fn restore_tool_nouns(&self, text: &str, tokens: &mut Vec<Token>) {
        let breaks: Vec<_> = text.chars().enumerate()
            .filter_map(|(i, c)| matches!(c, '\n' | '\r').then_some(i)).collect();
        for i in (2..tokens.len()).rev() {
            let (end, head) = (&tokens[i - 1], &tokens[i]);
            if end.pos != Pos::ETM || end.end >= head.start { continue; }
            let suffix = tokens.get(i + 1).filter(|t| t.start == head.start && t.end == head.end);
            let (noun, count) = match (head.text.as_str(), head.pos) {
                ("칼", Pos::NNP) => ("칼", 1),
                ("천", Pos::NNP | Pos::NR) => ("천", 1),
                ("처", Pos::NNG) if suffix.is_some_and(|t| t.text == "ㄴ" && matches!(t.pos, Pos::JX | Pos::ETM))
                    && text.chars().nth(head.start) == Some('천') => ("천", 2),
                ("화", Pos::NNB | Pos::NNG | Pos::XSN) if suffix.is_some_and(|t|
                    t.text == "로" && t.pos == Pos::JKB) => ("화로", 2),
                _ => continue,
            };
            let mut following = &tokens[i + count..];
            if let Some(&line_end) = breaks.get(breaks.partition_point(|&b| b < end.end)) {
                if line_end < head.start { continue; }
                following = &following[..following.partition_point(|t| t.start < line_end)];
            }
            let counted = noun == "칼" && matches!(following, [number, unit, ..]
                if matches!(number.pos, Pos::MM | Pos::NR | Pos::SN) && unit.text == "자루");
            if !counted && !modifier_stem(&tokens[..i]).is_some_and(|stem| describes_tool(noun, stem)) { continue; }
            if noun == "화로" && (matches!(following, [v, ..] if matches!(v.text.as_str(), "인하" | "말미암"))
                || matches!(following, [n, v, ..] if n.text == "인" && v.text == "하" && n.start == v.start)) {
                continue;
            }
            let pos = if noun != "화로" && !counted {
                let Some(pos) = head_pos(noun, following) else { continue; };
                pos
            } else { Pos::NNG };
            if self.codebook.user_word_count() != 0 {
                let surface: String = text.chars().skip(head.start).take(head.end - head.start).collect();
                if self.codebook.user_word_pos(&surface).is_some() || self.codebook.user_word_pos(noun).is_some()
                    || tokens[i..i + count].iter().any(|t| self.codebook.user_word_pos(&t.text).is_some())
                { continue; }
            }
            tokens[i].pos = pos;
            if count == 2 {
                tokens[i].text = noun.to_owned();
                tokens.remove(i + 1);
            }
        }
    }
}
