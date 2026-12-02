use super::{Analyzer, HangulInput, OutputPath, Pos, Token};
use crate::codebook::adnominal_coda;

enum ObjectBoundary { Spaced, Joined }

impl Analyzer {
    /// A bare object can leave a one-syllable predicate looking like a noun with
    /// a particle (옷 입을 인형). Require agreement with both an explicitly
    /// case-marked object and the noun–verb construction in the same head context.
    pub(super) fn check_bare_objects(&self, text: &str, tokens: &mut [Token]) {
        for i in 0..tokens.len().saturating_sub(3) {
            let [object, pred, marker, head] = &tokens[i..i + 4] else { continue; };
            if !matches!(object.pos, Pos::NNG | Pos::NR | Pos::NNP) || object.end >= pred.start
                || pred.start != marker.start || !matches!(head.pos, Pos::NNG)
                || pred.text.chars().count() != 1 || !matches!(marker.text.as_str(), "는" | "은" | "을")
                || !(matches!(pred.pos, Pos::NNG | Pos::NP) && matches!(marker.pos, Pos::JX | Pos::JKO)
                    || object.pos != Pos::NNG && pred.pos == Pos::VV && marker.pos == Pos::ETM)
                || i > 0 && tokens[i - 1].start == object.start
                || !self.codebook.listed_noun(&object.text) { continue; }
            let predicate = format!("{}{}", pred.text, marker.text);
            let mut phrase = format!("{}{} {}", object.text, predicate, head.text);
            if self.codebook.has_user_part(&phrase)
                || text.contains(['\n', '\r']) && text.chars().skip(object.end).take(head.end - object.end)
                    .any(|c| matches!(c, '\n' | '\r')) { continue; }
            let mut compact = self.analyze_inner(&phrase).tokens;
            let [n, v, e, h] = compact.as_mut_slice() else { continue; };
            if n.pos != Pos::NNG || n.text != object.text || v.pos != Pos::VV || e.pos != Pos::ETM
                || e.text != marker.text || h.pos != Pos::NNG || h.text != head.text
                || self.codebook.user_word_pos(&v.text).is_some() { continue; }
            let Some((_, _, coda)) = object.text.chars().next_back().and_then(crate::codebook::decompose_hangul)
                else { continue; };
            phrase.insert_str(object.text.len(), if coda == 0 { "를 " } else { "을 " });
            let marked = self.analyze_inner(&phrase).tokens;
            if !matches!(marked.as_slice(), [o, j, verb, end, noun] if o.text == n.text && o.pos == n.pos
                && j.pos == Pos::JKO && verb.text == v.text && verb.pos == v.pos && end.text == e.text
                && end.pos == e.pos && noun.text == h.text && noun.pos == h.pos) { continue; }
            tokens[i].pos = Pos::NNG;
            tokens[i + 1].text = std::mem::take(&mut v.text);
            tokens[i + 1].pos = Pos::VV;
            tokens[i + 2].pos = Pos::ETM;
        }
    }

    fn check_head_split(&self, leading: &str, modifier: &str, head: &str, context: &str,
                        boundary: ObjectBoundary) -> Option<Vec<Token>> {
        let joined = matches!(boundary, ObjectBoundary::Joined);
        let left = if joined { leading.trim_end() } else { leading };
        let phrase = format!("{left}{modifier} {head}{context}");
        let mut trial = self.analyze_inner(&phrase);
        self.finish_tokens(&HangulInput::new(&phrase), &mut trial.tokens, OutputPath::Candidate);
        let target = if joined { 0 } else { left.chars().count() };
        let head_start = left.chars().count() + modifier.chars().count() + 1;
        let head_end = head_start + head.chars().count();
        trial.tokens.retain(|t| t.start >= target && t.end <= head_end);
        let cut = trial.tokens.partition_point(|t| t.start < head_start);
        let (parts, right) = trial.tokens.split_at(cut);
        let (noun, particles) = right.split_first()?;
        if noun.start != head_start || !matches!(noun.pos, Pos::NNG | Pos::NNP | Pos::NR)
            || (noun.text != "화로" && !self.codebook.listed_noun(&noun.text))
            || !particles.iter().all(|p| matches!(p.pos, Pos::JKS | Pos::JKO | Pos::JKG | Pos::JKB
                | Pos::JX | Pos::JKC | Pos::JC))
            || right.iter().map(|p| p.text.as_str()).collect::<String>() != head { return None; }
        let object_count = match parts {
            [n, j, ..] if n.pos == Pos::NNG && j.pos == Pos::JKO => 2,
            [n, ..] if n.pos == Pos::NNG => 1,
            _ if !leading.is_empty() => 0,
            _ => return None,
        };
        let [stem, tense @ .., ending] = &parts[object_count..] else { return None; };
        if stem.pos != Pos::VV || ending.pos != Pos::ETM || tense.iter().any(|t| t.pos != Pos::EP) { return None; }
        let last = modifier.chars().next_back()?;
        let object_width = if joined { 0 } else {
            parts[..object_count].iter().map(|t| t.text.chars().count()).sum()
        };
        let predicate_width = modifier.chars().count().saturating_sub(object_width);
        if !matches!(last, '는' | '은' | '을' | '던') && predicate_width == 1
            && (noun.text.chars().nth(1).is_none() || particles.len() > 1 || stem.text == last.to_string()) {
            return None;
        }
        if joined {
            if parts[..object_count].iter().map(|t| t.text.as_str()).collect::<String>() != left { return None; }
            trial.tokens.drain(..object_count);
        }
        Some(trial.tokens)
    }

    /// An unknown noun may contain both an attributive ending and its head
    /// (귀뚫는기구). Validate the missing space with the ordinary phrase decoder.
    pub(super) fn recover_closed_heads(&self, text: &str, tokens: &mut Vec<Token>) -> bool {
        let mut changed = false;
        let mut offsets = None;
        for i in (0..tokens.len()).rev() {
            let token = &tokens[i];
            if i > 0 && tokens[i - 1].start == token.start { continue; }
            let count = tokens[i..].partition_point(|t| t.start == token.start && t.end == token.end);
            let group = &tokens[i..i + count];
            // A fused one-syllable modifier can look exactly like a second noun
            // (나무/벨/사람). Only consider the existing boundary before its head.
            let (fused_head, existing_modifier) = match group {
                [t] if t.pos == Pos::NNG && t.text.chars().rev().skip(1).any(adnominal_coda) => (None, false),
                [left, middle, head] if left.pos == Pos::NNG && middle.pos == Pos::NNG && head.pos == Pos::NNG
                    && middle.text.chars().count() == 1 && middle.text.chars().all(adnominal_coda)
                    => (Some(head.text.as_str()), false),
                [.., j, head] if matches!(j.pos, Pos::JX | Pos::JKO) && matches!(j.text.as_str(), "는" | "은" | "을")
                    && head.pos == Pos::NNG => (Some(head.text.as_str()), false),
                [.., v, e, head] if v.pos == Pos::VV && e.pos == Pos::ETM && (matches!(v.text.as_str(), "가" | "파")
                    || matches!(head.text.as_str(), "칼" | "천") && i + count < tokens.len())
                    && matches!(head.pos, Pos::NNG | Pos::NNP | Pos::NR) => (Some(head.text.as_str()), true),
                [.., e, h, j] if e.pos == Pos::ETM && h.text == "화" && j.text == "로" && j.pos == Pos::JKB
                    => (Some("화로"), true),
                _ => continue,
            };
            let bytes = offsets.get_or_insert_with(|| text.char_indices().map(|(b, _)| b)
                .chain(std::iter::once(text.len())).collect::<Vec<_>>());
            let word = &text[bytes[token.start]..bytes[token.end]];
            if !word.chars().all(|c| ('가'..='힣').contains(&c)) || self.codebook.listed_surface(word)
                || self.codebook.has_user_part(word) || !existing_modifier && !group.iter()
                    .try_fold(word, |rest, t| rest.strip_prefix(t.text.as_str())).is_some_and(str::is_empty) {
                continue;
            }
            let previous_noun = i.checked_sub(1).is_some_and(|j| {
                let prev = &tokens[j];
                matches!(prev.pos, Pos::NNG | Pos::JKO) && prev.end < token.start
                    && text[bytes[prev.end]..bytes[token.start]].chars()
                        .all(|c| c.is_whitespace() && !matches!(c, '\n' | '\r'))
            });
            let leading = if previous_noun { &text[bytes[tokens[i - 1].start]..bytes[token.start]] } else { "" };
            // Include the following eojeols: 칼 세이건 is still a name when the
            // first name was attached to the modifier, and 천 원 is a quantity.
            let mut context_end = token.end;
            let mut right_words = 0;
            for next in &tokens[i + count..] {
                if next.end <= context_end { continue; }
                context_end = next.end;
                right_words += 1;
                if right_words == 3 { break; }
            }
            let context = text[bytes[token.end]..bytes[context_end]].split(['\n', '\r']).next().unwrap_or("");
            let mut replacement = None;
            for (offset, ending) in word.char_indices() {
                if (offset == 0 && !previous_noun) || !adnominal_coda(ending) { continue; }
                let (modifier, head) = word.split_at(offset + ending.len_utf8());
                if head.is_empty() || fused_head.is_some_and(|s| s != head)
                    || head != "화로" && !self.codebook.possible_noun_head(head) { continue; }
                let recovered = self.check_head_split(leading, modifier, head, context, ObjectBoundary::Spaced)
                    .or_else(|| if previous_noun {
                        self.check_head_split(leading, modifier, head, context, ObjectBoundary::Joined)
                    } else { None });
                let Some(mut recovered) = recovered else { continue; };
                if replacement.is_some() {
                    replacement = None;
                    break;
                }
                for t in &mut recovered {
                    t.start = token.start;
                    t.end = token.end;
                }
                replacement = Some(recovered);
            }
            if let Some(parts) = replacement {
                tokens.splice(i..i + count, parts);
                changed = true;
            }
        }
        changed
    }
}
