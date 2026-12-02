use super::{adnominal_coda, decompose_hangul, CodebookAnalyzer, LatticeArc, Pos, Token};

type Morph = (String, Pos);

fn verb_modifier(morphs: &[Morph]) -> bool {
    matches!(morphs, [(_, Pos::VV), tense @ .., (ending, Pos::ETM)]
        if matches!(ending.as_str(), "는" | "은" | "을" | "던" | "ㄴ" | "ㄹ" | "ᆫ" | "ᆯ")
            && tense.iter().all(|(_, pos)| *pos == Pos::EP))
}

fn noun_prefix(morphs: &[Morph], surface: &str) -> bool {
    match morphs {
        [(noun, Pos::NNG)] => noun == surface,
        [(noun, Pos::NNG), (particle, Pos::JKO | Pos::JKS | Pos::JKB | Pos::JX)] =>
            particle != "의" && surface.strip_prefix(noun) == Some(particle.as_str()),
        _ => false,
    }
}

fn nominal(morphs: &[Morph]) -> bool {
    matches!(morphs, [(_, Pos::NNG | Pos::NNP | Pos::NNB | Pos::NP | Pos::NR), rest @ ..]
        if rest.iter().all(|(_, p)| matches!(p, Pos::XSN | Pos::JKS | Pos::JKO | Pos::JKB | Pos::JKG
            | Pos::JKC | Pos::JC | Pos::JX | Pos::VCP | Pos::EF | Pos::EC)))
}

struct Modifier<'a> {
    prefix: &'a str,
    predicate: &'a str,
    noun: &'a [Morph],
    verb: &'a [Morph],
}

impl Modifier<'_> {
    fn matches_local(&self, word: &str, parsed: &[Token]) -> bool {
        if matches!(parsed, [t] if t.pos == Pos::NNG && t.text == word) { return true; }
        let stem = &self.verb[0].0;
        if parsed.iter().any(|t| t.pos == Pos::VV && t.text == *stem)
            && parsed.last().is_some_and(|t| t.pos == Pos::ETM) { return true; }
        let Some((first, rest)) = parsed.split_first() else { return false; };
        first.pos == Pos::NNG && first.text == self.noun[0].0 && match rest {
            [t] => t.pos == Pos::NNG && t.text == self.predicate,
            [v, j] => v.pos == Pos::NNG && v.text == *stem && j.pos == Pos::JX
                && self.verb.last().is_some_and(|(ending, _)| j.text == *ending),
            _ => false,
        }
    }
}

impl CodebookAnalyzer {
    pub(crate) fn listed_surface(&self, word: &str) -> bool {
        self.eojeol_cache.contains_key(word) || self.suffix_map.contains_key(word)
            || !self.content_dict.lookup(word).is_empty()
    }

    pub(crate) fn listed_noun(&self, word: &str) -> bool {
        self.content_dict.lookup(word).iter().any(|e| e.morphemes.first().is_some_and(|m| m.pos == Pos::NNG))
            || self.object_noun(word)
    }

    pub(crate) fn has_user_part(&self, word: &str) -> bool {
        !self.user_dict.is_empty() && word.char_indices().any(|(start, _)| {
            let rest = &word[start..];
            rest.char_indices().take(self.user_dict_max_chars).any(|(end, ch)|
                self.user_dict.contains_key(&rest[..end + ch.len_utf8()]))
        })
    }

    pub(crate) fn possible_noun_head(&self, word: &str) -> bool {
        self.content_dict.common_prefix_search(word).iter().any(|(_, entries)| entries.iter().any(|e|
            e.morphemes.first().is_some_and(|m| m.pos == Pos::NNG))) || self.object_noun(word)
    }

    /// The FST has only two POS slots. Recover a less frequent noun such as 천
    /// (cloth) from an exact, attested object-marked form (천을).
    fn object_noun(&self, form: &str) -> bool {
        let Some((_, _, coda)) = form.chars().next_back().and_then(decompose_hangul) else { return false; };
        let particle = if coda == 0 { "를" } else { "을" };
        self.suffix_map.get(&format!("{form}{particle}")).is_some_and(|&i|
            self.suffix_entries[i].analyses.iter().any(|a| matches!(a.morphemes.as_slice(),
                [n, j] if n.form == form && n.pos == Pos::NNG && j.pos == Pos::JKO && j.form == particle)))
    }

    fn component<'a>(&'a self, surface: &str, arcs: &'a [LatticeArc], end: usize,
                     accepts: impl Fn(&[Morph]) -> bool) -> Option<(&'a [Morph], f32)> {
        if let Some(morphs) = self.eojeol_cache.get(surface).filter(|m| accepts(m)) {
            return Some((morphs, self.oov_penalty));
        }
        arcs.iter().filter(|a| a.end == end && accepts(&a.morphemes))
            .min_by(|a, b| a.cost.total_cmp(&b.cost)).map(|a| (a.morphemes.as_slice(), a.cost))
    }

    /// Keep an established noun + particle reading of the same syllables, and
    /// keep counters and surnames when a single syllable could also be ㄴ/ㄹ + a verb.
    fn keeps_nominal_reading(&self, word: &str, split: &Modifier<'_>, tails: &[LatticeArc],
                             end: usize, parsed: &[Token]) -> bool {
        let one_syllable = split.predicate.chars().nth(1).is_none();
        let mut rival = false;
        for arc in tails.iter().filter(|a| a.end == end && nominal(&a.morphemes)
            && split.predicate.starts_with(&a.morphemes[0].0)) {
            rival = true;
            if !one_syllable && split.noun.len() == 1 && split.verb[0].0.chars().nth(1).is_none()
                && matches!(arc.morphemes.last(), Some((_, Pos::JX | Pos::JKO))) { return true; }
        }
        if one_syllable && rival && (!self.object_noun(split.prefix) || self.object_noun(split.predicate)
            || tails.iter().any(|a| a.end == end && matches!(a.morphemes.as_slice(),
                [(_, Pos::NNP | Pos::NNB | Pos::NR | Pos::MM)]))) { return true; }
        (one_syllable || rival) && !split.matches_local(word, parsed)
    }

    /// Recover a missing space between a noun and a verb modifying a following noun.
    /// Build from indexed, attested component analyses before sentence-level decoding.
    pub(super) fn add_adnominal_arcs(&self, text: &str, chars: &[char], bytes: &[usize],
                                     starts: &[usize], arcs: &mut Vec<LatticeArc>) {
        let hangul = |c: char| ('가'..='힣').contains(&c);
        let surface = |a, b| &text[bytes[a]..bytes[b]];
        let at = |i: usize| starts[i]..starts[i + 1];
        for end in 1..chars.len() {
            if !chars[end].is_whitespace() || !adnominal_coda(chars[end - 1]) {
                continue;
            }
            let head = end + chars[end..].iter().take_while(|c| c.is_whitespace() && !matches!(c, '\n' | '\r')).count();
            let head_end = head + chars[head..].iter().take_while(|&&c| hangul(c)).count();
            if head == head_end || !arcs[at(head)].iter().any(|a| a.end == head_end && nominal(&a.morphemes)) {
                continue;
            }
            let start = end - chars[..end].iter().rev().take_while(|&&c| hangul(c)).count();
            let word = surface(start, end);
            if end - start < 2 || self.has_user_part(word) { continue; }
            let mut witness = None;
            if end - start >= 3 && chars[end - 1] == '는' && !self.has_user_part(surface(head, head_end)) {
                let object = surface(start, end - 2);
                let predicate = surface(end - 2, end);
                witness = arcs[at(head)].iter().filter(|a| a.end == head_end && nominal(&a.morphemes))
                    .find_map(|a| crate::adnominal_context::witnessed_stem(object, predicate, &a.morphemes[0].0)
                        .or_else(|| object.strip_suffix(['을', '를']).and_then(|n|
                            crate::adnominal_context::witnessed_stem(n, predicate, &a.morphemes[0].0))))
                    .filter(|v| self.user_word_pos(v).is_none());
            }
            if witness.is_none() && (self.eojeol_cache.contains_key(word) || self.suffix_map.contains_key(word)
                || arcs[at(start)].iter().any(|a| a.end == end && (nominal(&a.morphemes)
                    // 피/VV + 묻/VV 은/ETM also admits 피/NNG, independently
                    // attested in 피를. Keep the whole-verb guard without that evidence.
                    || matches!(a.morphemes.as_slice(), [(first, Pos::VV | Pos::VA | Pos::VX), tail @ ..]
                        if tail.last().is_some_and(|(_, pos)| *pos == Pos::ETM)
                            && !(verb_modifier(tail) && self.object_noun(first)))
                    || a.morphemes.iter().any(|(_, p)| matches!(p, Pos::XSV | Pos::XSA)))))
            {
                continue;
            }
            let mut local = None;
            for split in start + 1..end {
                let prefix = surface(start, split);
                let predicate = surface(split, end);
                let tails = &arcs[at(split)];
                let attested = witness.filter(|_| end - split == 2);
                if matches!(predicate, "는" | "은" | "을" | "던")
                    || attested.is_none() && tails.iter().any(|a| a.end == end && matches!(a.morphemes.first(),
                        Some((_, Pos::XSN | Pos::XSV | Pos::XSA | Pos::VCP | Pos::EC | Pos::JKG
                            | Pos::JKO | Pos::JKB | Pos::JX | Pos::JKS | Pos::JC))))
                {
                    continue;
                }
                // A productive noun + 하다/되다 may have a prefix (재검토하는)
                // or several nouns. Preserve that derivation across a proposed cut.
                if ["하", "되", "시키"].iter().any(|stem| predicate.strip_suffix("는")
                    .is_some_and(|base| base.len() > stem.len() && base.ends_with(stem))) {
                    continue;
                }
                let Some((verb, verb_cost)) = self.component(predicate, tails, end, verb_modifier)
                    else { continue; };
                let fallback;
                let noun = self.component(prefix, &arcs[at(start)], split, |m| noun_prefix(m, prefix));
                let (noun, noun_cost) = if let Some(noun) = noun { noun }
                    else if self.object_noun(prefix) {
                        fallback = [(prefix.to_owned(), Pos::NNG)];
                        (fallback.as_slice(), self.oov_penalty)
                    } else { continue; };
                if attested.is_none() {
                    if noun.len() == 1 && self.suffix_map.get(&verb[0].0).is_some_and(|&i|
                        self.suffix_entries[i].analyses.iter().any(|a| matches!(a.morphemes.as_slice(),
                            [m] if matches!(m.pos, Pos::XSV | Pos::XSA)))) {
                        continue;
                    }
                    if arcs[at(start)].iter().any(|a| a.end > split && a.end < end
                        && matches!(a.morphemes.as_slice(), [(w, pos)] if w == surface(start, a.end)
                            && (matches!(pos, Pos::VV | Pos::VA)
                                || (*pos == Pos::NNG && end == a.end + 1 && self.object_noun(surface(a.end, end)))))) {
                        continue;
                    }
                    let whole_stem = format!("{}{}", prefix, verb[0].0);
                    if !self.content_dict.lookup(&whole_stem).is_empty() { continue; }
                    let parsed = &local.get_or_insert_with(|| self.analyze(word)).tokens;
                    if parsed.iter().any(|t| matches!(t.pos, Pos::XSV | Pos::XSA | Pos::VCP)) {
                        continue;
                    }
                    // 되다 takes a complement (JKC). Allow the ordinary search
                    // to resolve its case, and the honorific in e.g. 돌아가셨을.
                    if matches!(noun, [_, (case, _)] if matches!(case.as_str(), "이" | "가"))
                        && matches!(verb[0].0.as_str(), "되" | "돼")
                        || verb[0].0.ends_with('시') && parsed.iter().any(|t| t.pos == Pos::EP && t.text == "시") {
                        continue;
                    }
                    let candidate = Modifier { prefix, predicate, noun, verb };
                    if self.keeps_nominal_reading(word, &candidate, tails, end, parsed) { continue; }
                }

                // The lexical cost of two independent dictionary lookups otherwise
                // makes productive modifiers lose to one unknown-noun span.
                let mut cost = noun_cost.max(verb_cost) - self.single_char_content_penalty;
                let mut morphemes = [noun, verb].concat();
                if let Some(lemma) = attested {
                    morphemes[noun.len()].0 = lemma.to_owned();
                    cost = 0.0;
                }
                arcs.push(LatticeArc { start, end, morphemes, cost });
            }
        }
    }
}
