use crate::codebook::CodebookAnalyzer;
mod witnesses;
use crate::types::{Pos, Token};

// Both readings surface as 가는. Require the material and its grinding tool
// together, since a tool alone may also be the destination of 가다.
pub(crate) fn grinding_tool(object: &str, head: &str) -> bool {
    match head {
        "맷돌" | "분쇄기" | "제분기" => matches!(object,
            "곡물" | "곡식" | "깨" | "쌀" | "원두" | "커피" | "콩" | "후추"),
        "숫돌" | "연마기" | "연삭기" => matches!(object, "가위" | "날" | "낫" | "칼" | "칼날"),
        "그라인더" => matches!(object, "원두" | "커피" | "날" | "칼" | "칼날"),
        _ => false,
    }
}

/// Require evidence on both sides before displacing a plausible noun + particle.
pub(crate) fn witnessed_stem(noun: &str, predicate: &str, head: &str) -> Option<&'static str> {
    let verbs: &[&'static str] = match predicate {
        "가는" if grinding_tool(noun, head) => return Some("갈"),
        "가는" => &["가"],
        "오는" => &["오"],
        "치는" => &["치"],
        "파는" if matches!(noun, "음식" | "한식" | "중식" | "일식" | "분식" | "양식"
            | "가축" | "강아지" | "고양이" | "금붕어" | "병아리" | "송아지")
            && matches!(head, "곳" | "식당" | "가게" | "매장" | "상점" | "상인"
                | "판매원" | "아저씨" | "아주머니" | "사람") => return Some("팔"),
        "파는" => &["파", "팔"],
        _ => return None,
    };
    verbs.iter().copied().find(|v| witnesses::WITNESSES.iter().any(|(stem, arguments, heads)|
        stem == v && arguments.binary_search(&noun).is_ok()
            && (heads.binary_search(&head).is_ok() || witnesses::COMMON_HEADS.binary_search(&head).is_ok())))
}

fn can_change(text: &str, tokens: &[Token], dict: &CodebookAnalyzer) -> bool {
    let first = &tokens[0];
    let last = &tokens[tokens.len() - 1];
    if text.contains(['\n', '\r']) && text.chars().skip(first.start).take(last.end - first.start)
        .any(|c| matches!(c, '\n' | '\r')) {
        return false;
    }
    if dict.user_word_count() == 0 {
        return true;
    }
    !tokens.iter().any(|t| {
        let surface: String = text.chars().skip(t.start).take(t.end - t.start).collect();
        dict.user_word_pos(&t.text).is_some() || dict.user_word_pos(&surface).is_some()
    })
}

pub(crate) fn resolve(text: &str, tokens: &mut [Token], dict: &CodebookAnalyzer) {
    for i in 1..tokens.len().saturating_sub(1) {
        let (stem, ending) = (&tokens[i], &tokens[i + 1]);
        if stem.pos != Pos::VV || ending.pos != Pos::ETM || ending.text != "는"
            || stem.start != ending.start || stem.end != ending.end {
            continue;
        }
        let prev = &tokens[i - 1];
        if stem.text == "조이" && prev.pos == Pos::NNG && matches!(prev.text.as_str(), "가수" | "배우")
            && prev.end < stem.start
            && text.chars().skip(stem.start).take(stem.end - stem.start).eq("조이는".chars())
            && can_change(text, &tokens[i - 1..=i + 1], dict) {
            tokens[i].pos = Pos::NNP;
            tokens[i + 1].pos = Pos::JX;
            continue;
        }
        let predicate = match stem.text.as_str() { "가" => "가는", "파" => "파는", _ => continue };
        let Some(head) = tokens.get(i + 2) else { continue; };
        let object_index = if prev.pos == Pos::JKO {
            let Some(j) = i.checked_sub(2) else { continue; };
            j
        } else {
            i - 1
        };
        let object = &tokens[object_index];
        if object.pos != Pos::NNG || !matches!(head.pos, Pos::NNG | Pos::NNP) || ending.end >= head.start { continue; }
        let Some(lemma) = witnessed_stem(&object.text, predicate, &head.text) else { continue; };
        if lemma != stem.text && dict.user_word_pos(lemma).is_none() && dict.user_word_pos(predicate).is_none()
            && can_change(text, &tokens[object_index..=i + 2], dict) { tokens[i].text = lemma.to_owned(); }
    }
}
