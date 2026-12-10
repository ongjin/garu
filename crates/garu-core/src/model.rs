//! Analyzer — codebook Viterbi + post-processing rules.
//!
//! Generates top-N Viterbi candidates, selects the best one by combined
//! Viterbi cost + contextual rerank bonus, then applies deterministic
//! POS corrections distilled from CNN's behavior on the gold testset.

use crate::codebook::{CodebookAnalyzer, compat_to_combining_jongseong, normalize_surface_leading_jamo};
use crate::hangul_input::HangulInput;
use crate::types::{AnalyzeResult, Pos, Token};

mod tool_nouns;
mod closed_heads;

/// 런타임 동작 옵션. 기본값은 production-safe.
#[derive(Debug, Clone)]
pub struct AnalyzerOptions {
    /// 분석 결과의 자모 surface(EC/EF/ETM 등의 단일 자모 형태소)를
    /// U+3130-318F 호환 자모에서 U+11A8-11FF 결합 자모로 변환.
    /// 기본값 false (gold v15k 다수가 호환 자모를 사용). canonical 출력이 필요하면 true.
    pub normalize_jamo: bool,
}

impl Default for AnalyzerOptions {
    fn default() -> Self {
        Self { normalize_jamo: false }
    }
}

enum OutputPath { Selected, Candidate }

/// 모음으로 끝난 체언 뒤에만 붙는 조사 이형태. 받침 뒤에는 이나·이랑·이야·을·은·이·과가 온다.
const VOWEL_PARTICLES: &[(&str, Pos)] = &[
    ("나", Pos::JC), ("나", Pos::JX), ("랑", Pos::JC), ("랑", Pos::JKB), ("야", Pos::JX),
    ("를", Pos::JKO), ("는", Pos::JX), ("가", Pos::JKS), ("가", Pos::JKC), ("와", Pos::JC), ("와", Pos::JKB),
];

fn has_coda(ch: char) -> bool {
    let offset = (ch as u32).wrapping_sub(0xAC00);
    offset < 11172 && offset % 28 != 0
}

pub struct Analyzer {
    codebook: CodebookAnalyzer,
    options: AnalyzerOptions,
}

/// Number of Viterbi candidates to generate.
const NBEST_K: usize = 5;
/// 재순위 perceptron 사용 시 후보 폭 (training/rerank 학습 조건 k=10과 동일)
const RERANK_NBEST_K: usize = 10;
/// Wider pool used only for short SNS-style lexical ambiguity.
const CONTEXT_NBEST_K: usize = 10;

impl Analyzer {
    pub fn from_bytes(model_data: &[u8]) -> Result<Self, String> {
        let codebook = CodebookAnalyzer::from_bytes(model_data)?;
        Ok(Self { codebook, options: AnalyzerOptions::default() })
    }

    pub fn from_bytes_with_options(model_data: &[u8], options: AnalyzerOptions) -> Result<Self, String> {
        let codebook = CodebookAnalyzer::from_bytes(model_data)?;
        Ok(Self { codebook, options })
    }

    /// Use the 0.13.1 search and output for polite promise endings.
    pub fn use_legacy_promise_endings(&mut self) {
        self.codebook.standard_promise_endings = false;
    }

    /// 사용자 단어 등록 — 모델 리빌드 없이 도메인 어휘를 인식시킨다.
    /// `freq`는 사전 빈도와 같은 척도(생략 시 `DEFAULT_USER_WORD_FREQ`).
    pub fn add_user_word(&mut self, surface: &str, pos: Pos, freq: Option<u32>) {
        self.codebook.add_user_word(&HangulInput::new(surface).text, pos, freq);
    }

    /// 등록된 사용자 단어를 모두 제거.
    pub fn clear_user_words(&mut self) {
        self.codebook.clear_user_words();
    }

    /// 등록된 사용자 단어 수.
    pub fn user_word_count(&self) -> usize {
        self.codebook.user_word_count()
    }

    pub fn analyze(&self, text: &str) -> AnalyzeResult {
        let input = HangulInput::new(text);
        let mut result = self.analyze_inner(&input.text);
        self.recover_closed_heads(&input.text, &mut result.tokens);
        self.finish_tokens(&input, &mut result.tokens, OutputPath::Selected);
        result
    }

    fn finish_tokens(&self, input: &HangulInput<'_>, tokens: &mut Vec<Token>, path: OutputPath) {
        self.codebook.apply_context_cache(&input.text, tokens);
        self.codebook.apply_context_rules(&input.text, tokens);
        self.check_bare_objects(&input.text, tokens);
        if input.text.contains("가는") || input.text.contains("파는") || input.text.contains("조이는") {
            crate::adnominal_context::resolve(&input.text, tokens, &self.codebook);
        }
        if input.text.contains(['칼', '천', '화']) {
            self.restore_tool_nouns(&input.text, tokens);
        }
        if self.codebook.standard_promise_endings && input.text.contains("게요") {
            self.split_promise_endings(tokens);
        }
        if matches!(path, OutputPath::Selected) && self.codebook.standard_promise_endings {
            if let Some(model) = &self.codebook.homograph {
                model.apply(self, &input.text, tokens);
            }
        }
        self.codebook.apply_output_rules(&input.text, tokens);
        if self.options.normalize_jamo {
            Self::apply_jamo_normalization(tokens);
        }
        input.restore_offsets(tokens);
    }

    // The reranker was trained on joined promise forms. Public analyses expose
    // the final ending and the polite particle, both with the original eojeol span.
    fn split_promise_endings(&self, tokens: &mut Vec<Token>) {
        let is_joined = |t: &Token| t.pos == Pos::EF && matches!(t.text.as_str(), "ㄹ게요" | "을게요");
        let count = tokens.iter().filter(|t| is_joined(t)).count();
        if count == 0 { return; }
        let mut output: Vec<Token> = Vec::with_capacity(tokens.len() + count);
        for mut token in tokens.drain(..) {
            let joined = is_joined(&token);
            // An explicitly registered, standalone EF is a literal dictionary
            // word. The same ending attached to a verb still has the particle.
            let literal = joined && self.codebook.user_word_pos(&token.text) == Some(Pos::EF)
                && !output.last().is_some_and(|prev| prev.start == token.start
                    && matches!(prev.pos, Pos::VV | Pos::VX | Pos::XSV | Pos::EP));
            if joined && !literal {
                token.text.pop();
                let yo = Token { text: "요".to_owned(), pos: Pos::JX, ..token };
                output.push(token);
                output.push(yo);
            } else {
                output.push(token);
            }
        }
        *tokens = output;
    }

    fn analyze_inner(&self, text: &str) -> AnalyzeResult {
        // 재순위 perceptron이 있으면 후보 폭 k=10 (학습 조건과 동일), 없으면 기존 k=5
        let base_k = if self.codebook.reranker().is_some() { RERANK_NBEST_K } else { NBEST_K };
        let mut candidates = self.codebook.analyze_topn(text, base_k);
        if Self::should_expand_contextual_nbest(text) && base_k < CONTEXT_NBEST_K {
            candidates = self.codebook.analyze_topn(text, CONTEXT_NBEST_K);
        }

        if candidates.len() <= 1 {
            if let Some(cand) = candidates.first_mut() {
                CodebookAnalyzer::apply_adj_root_xsa(&mut cand.tokens);
                Self::apply_protected_auxiliary_rules(&mut cand.tokens);
                Self::apply_rule_pos_corrections(&mut cand.tokens);
            }
            return candidates.into_iter().next().unwrap_or(AnalyzeResult {
                tokens: vec![], score: 0.0, elapsed_ms: 0.0,
            });
        }

        if let Some(idx) = candidates
            .iter()
            .position(|cand| Self::has_dependent_noun_adjective_nominal_de_pattern(&cand.tokens))
        {
            let mut result = candidates.swap_remove(idx);
            Self::apply_protected_auxiliary_rules(&mut result.tokens);
            Self::apply_rule_pos_corrections(&mut result.tokens);
            return result;
        }

        if candidates
            .iter()
            .any(|cand| Self::has_dependent_noun_adjective_ec_de_pattern(&cand.tokens))
        {
            let mut expanded = self.codebook.analyze_topn(text, 12);
            if let Some(idx) = expanded
                .iter()
                .position(|cand| Self::has_dependent_noun_adjective_nominal_de_pattern(&cand.tokens))
            {
                let mut result = expanded.swap_remove(idx);
                Self::apply_protected_auxiliary_rules(&mut result.tokens);
                Self::apply_rule_pos_corrections(&mut result.tokens);
                return result;
            }
        }

        if Self::has_dependent_noun_adjective_pattern(&candidates[0].tokens) {
            let mut result = candidates.swap_remove(0);
            Self::apply_protected_auxiliary_rules(&mut result.tokens);
            Self::apply_rule_pos_corrections(&mut result.tokens);
            return result;
        }

        // Score each candidate by combined Viterbi cost + contextual bonus.
        let mut best_idx = 0;
        let mut best_combined = f32::INFINITY;
        for (i, cand) in candidates.iter().enumerate() {
            let context_bonus = Self::score_contextual_rerank_bonus(text, &cand.tokens);
            let combined = cand.score - context_bonus;
            if combined < best_combined {
                best_combined = combined;
                best_idx = i;
            }
        }

        // Perceptron 재순위: 확신 마진을 넘을 때만 기존 선택을 교체.
        // feature 입력은 학습 덤프(analyze_topn_for_rerank)와 동일하게
        // model 레벨 보정을 적용한 사본이어야 한다.
        if let Some(rr) = self.codebook.reranker() {
            let base_score = candidates[0].score;
            let mut rr_best = 0usize;
            let mut rr_best_s = f32::NEG_INFINITY;
            let mut current_s = f32::NEG_INFINITY;
            for (i, cand) in candidates.iter().enumerate() {
                let mut toks = cand.tokens.clone();
                Self::apply_rerank_rules(&mut toks);
                let s = rr.score(&toks, cand.score - base_score, i + 1);
                if s > rr_best_s {
                    rr_best_s = s;
                    rr_best = i;
                }
                if i == best_idx {
                    current_s = s;
                }
            }
            // Section 14 ver 1·2 feature는 공백을 보지 못해 `활성 화학제`의 화/XSN을
            // `활성화`처럼 채점했다. 어절 첫 파생 접미사가 늘어나는 교체는 하지 않는다(#9).
            // 받침 뒤 모음형 조사(생각 + 나/JC)가 늘어나는 교체도 하지 않는다(#16).
            let (chosen, current) = (&candidates[rr_best].tokens, &candidates[best_idx].tokens);
            if rr_best != best_idx && rr_best_s - current_s > rr.margin()
                && Self::initial_suffix_count(chosen) <= Self::initial_suffix_count(current)
                && Self::allomorph_mismatches(chosen) <= Self::allomorph_mismatches(current)
            {
                best_idx = rr_best;
            }
        }

        let mut result = candidates.swap_remove(best_idx);
        CodebookAnalyzer::apply_adj_root_xsa(&mut result.tokens);
        Self::apply_protected_auxiliary_rules(&mut result.tokens);
        Self::apply_rule_pos_corrections(&mut result.tokens);
        result
    }

    /// Normalize leading compat jamo (U+3130-318F) in ETM/EC/EF/EP/JKO/JX token
    /// surfaces to combining jongseong jamo (U+11A8-11FF).
    fn apply_jamo_normalization(tokens: &mut [Token]) {
        for tok in tokens.iter_mut() {
            let needs = tok.text.chars().next()
                .and_then(compat_to_combining_jongseong)
                .is_some();
            if needs && matches!(tok.pos, Pos::ETM | Pos::EC | Pos::EF | Pos::EP | Pos::JKO | Pos::JX) {
                tok.text = normalize_surface_leading_jamo(&tok.text);
            }
        }
    }

    /// Context-based POS corrections distilled from CNN's behavior on the gold
    /// testset. Cheap, deterministic alternative to neural POS prediction.
    fn apply_rule_pos_corrections(tokens: &mut [Token]) {
        for i in 0..tokens.len() {
            let form = tokens[i].text.as_str();
            let cur = tokens[i].pos;
            let next = tokens.get(i + 1).map(|t| t.pos);
            let next2 = tokens.get(i + 2).map(|t| t.pos);
            let prev = if i > 0 { Some(tokens[i - 1].pos) } else { None };

            // R1: 시간명사 오늘/어제/지금 — 조사 앞이면 NNG(명사 "오늘이/오늘은"),
            //     그 외(용언·부사·명사 수식·문장끝)는 MAG(부사). 골드 다수·표준국어대사전 「부사」.
            if matches!(form, "오늘" | "어제" | "지금") && matches!(cur, Pos::NNG | Pos::MAG) {
                let is_josa = matches!(next, Some(Pos::JKS) | Some(Pos::JKC) | Some(Pos::JKG)
                    | Some(Pos::JKO) | Some(Pos::JKB) | Some(Pos::JKV) | Some(Pos::JKQ)
                    | Some(Pos::JX) | Some(Pos::JC));
                tokens[i].pos = if is_josa { Pos::NNG } else { Pos::MAG };
            }

            // R2: 내일 MAG → NNG — 내일은 단독에서도 명사 우세(골드·Kiwi)
            if form == "내일" && cur == Pos::MAG {
                tokens[i].pos = Pos::NNG;
            }

            // R3: 뭐 IC → NP before VV — interrogative pronoun pattern ("뭐 먹지")
            if form == "뭐" && cur == Pos::IC && next == Some(Pos::VV) {
                tokens[i].pos = Pos::NP;
            }

            // R4: 저기 IC → NP before content — demonstrative pronoun ("저기 무지개")
            if form == "저기" && cur == Pos::IC
                && matches!(next, Some(Pos::NNG) | Some(Pos::NNP) | Some(Pos::VV) | Some(Pos::VA))
            {
                tokens[i].pos = Pos::NP;
            }

            // R5: 있 VV → VA in conditional ("JKS 있 EC (VA|NNG)") — "꿈이 있으면 좋다"
            if form == "있" && cur == Pos::VV
                && prev == Some(Pos::JKS)
                && next == Some(Pos::EC)
                && matches!(next2, Some(Pos::VA) | Some(Pos::NNG))
            {
                tokens[i].pos = Pos::VA;
            }

            // R6: NNP → NNG for forms human-annotated as NNG ≥ 95% of the time
            // in NIKL MP gold (lookup list mined offline, sorted; binary search).
            if cur == Pos::NNP
                && crate::nng_hints::NNG_HINT_FORMS.binary_search(&form).is_ok()
            {
                tokens[i].pos = Pos::NNG;
            }
        }
    }

    pub fn analyze_topn(&self, text: &str, n: usize) -> Vec<AnalyzeResult> {
        let input = HangulInput::new(text);
        let mut results = self.rerank_candidates(&input.text, n);
        let mut can_merge = input.text.contains(['칼', '천', '화']) || input.text.contains("가는")
            || input.text.contains("파는") || input.text.contains("조이는");
        for result in &mut results {
            can_merge |= self.recover_closed_heads(&input.text, &mut result.tokens);
            self.finish_tokens(&input, &mut result.tokens, OutputPath::Candidate);
        }
        if can_merge {
            // Different search paths may now have the same public form and POS.
            for i in (1..results.len()).rev() {
                let tokens = &results[i].tokens;
                if results[..i].iter().any(|r| r.tokens.len() == tokens.len()
                    && r.tokens.iter().zip(tokens).all(|(a, b)| a.text == b.text && a.pos == b.pos
                        && a.start == b.start && a.end == b.end)) {
                    results.remove(i);
                }
            }
        }
        results
    }

    /// Candidates consumed by the reranker, before context POS correction and
    /// display-only jamo normalization, regardless of AnalyzerOptions.
    /// 연구용: 내부 codebook 분석기.
    #[doc(hidden)]
    pub fn codebook(&self) -> &CodebookAnalyzer {
        &self.codebook
    }

    /// 연구용: 재순위 입력과 같은 model 레벨 보정을 적용한다.
    #[doc(hidden)]
    pub fn lab_rerank_rules(tokens: &mut [Token]) {
        Self::apply_rerank_rules(tokens);
    }

    pub fn analyze_topn_for_rerank(&self, text: &str, n: usize) -> Vec<AnalyzeResult> {
        let input = HangulInput::new(text);
        let mut results = self.rerank_candidates(&input.text, n);
        for result in &mut results {
            input.restore_offsets(&mut result.tokens);
        }
        results
    }

    fn rerank_candidates(&self, text: &str, n: usize) -> Vec<AnalyzeResult> {
        let mut results = self.codebook.analyze_topn(text, n);
        for result in &mut results {
            Self::apply_rerank_rules(&mut result.tokens);
        }
        results
    }

    fn apply_rerank_rules(tokens: &mut [Token]) {
        CodebookAnalyzer::apply_adj_root_xsa(tokens);
        Self::apply_protected_auxiliary_rules(tokens);
        Self::apply_rule_pos_corrections(tokens);
    }

    /// 어절 첫 토큰이 파생 접미사(XSN/XSV/XSA)인 수. 토큰 span은 어절 단위다.
    fn initial_suffix_count(tokens: &[Token]) -> usize {
        let mut count = 0;
        let mut prev_start = None;
        for t in tokens {
            if prev_start != Some(t.start) && matches!(t.pos, Pos::XSN | Pos::XSV | Pos::XSA) {
                count += 1;
            }
            prev_start = Some(t.start);
        }
        count
    }

    /// 받침 있는 체언 바로 뒤에 모음형 조사가 붙은 수(생각 + 나/JC). NIKL 2021에서
    /// 이 결합은 205,041건 중 원문 오기 28건뿐이다(말씀를, 미국와).
    fn allomorph_mismatches(tokens: &[Token]) -> usize {
        tokens.windows(2).filter(|w| {
            let (noun, particle) = (&w[0], &w[1]);
            noun.start == particle.start
                && matches!(noun.pos, Pos::NNG | Pos::NNP | Pos::NNB | Pos::NP | Pos::NR)
                && noun.text.chars().last().is_some_and(has_coda)
                && VOWEL_PARTICLES.iter().any(|&(form, pos)| particle.text == form && particle.pos == pos)
        }).count()
    }

    fn should_expand_contextual_nbest(text: &str) -> bool {
        text.contains("대박")
    }

    pub fn tokenize(&self, text: &str) -> Vec<String> {
        self.analyze(text).tokens.into_iter().map(|t| t.text).collect()
    }

    fn score_contextual_rerank_bonus(text: &str, tokens: &[Token]) -> f32 {
        let mut bonus = 0.0;
        let question_like = text.contains('?') || text.ends_with('까') || text.ends_with("냐");

        for (i, token) in tokens.iter().enumerate() {
            if question_like && token.text == "뭐" && token.pos == Pos::NP {
                bonus += 4.0;
            }

            if token.text == "오늘" {
                let next = tokens.get(i + 1);
                if token.pos == Pos::NNG && next.map_or(false, |t| matches!(t.pos, Pos::NNG | Pos::NNP | Pos::NP)) {
                    bonus += 2.0;
                }
                if token.pos == Pos::MAG && next.map_or(false, |t| matches!(t.pos, Pos::MAG | Pos::VA | Pos::VV)) {
                    bonus += 2.0;
                }
                if token.pos == Pos::MAG && next.map_or(false, |t| t.text == "너무" && t.pos == Pos::MAG) {
                    bonus += 3.0;
                }
            }

            if token.text == "있"
                && token.pos == Pos::VA
                && i > 0
                && matches!(tokens[i - 1].pos, Pos::NNG | Pos::NNP | Pos::NP)
                && tokens.get(i + 1).map_or(false, |t| t.pos == Pos::EF)
            {
                bonus += 5.0;
            }

            if token.text == "냐" && token.pos == Pos::EF {
                bonus += 4.0;
            }

            if token.text == "대박" && matches!(token.pos, Pos::NNG | Pos::IC) {
                bonus += 4.0;
            }
        }

        for window in tokens.windows(2) {
            if window[0].pos == Pos::NNG && window[1].text == "냐" && window[1].pos == Pos::EF {
                let surface = format!("{}냐", window[0].text);
                if text.contains(&surface) {
                    bonus += 3.0;
                }
            }

            if window[0].text == "피곤" && window[0].pos == Pos::NNG
                && window[1].text == "하" && window[1].pos == Pos::XSA
            {
                bonus += 5.0;
            }

            // Verb stem + 을게/ㄹ게 EF — prefer verb decomposition over NNG single-token
            // (e.g. "씻을게" → "씻/VV + 을게/EF", not "씻을게/NNG"). Previously CNN
            // resolved this; now a small bonus tips the scale on tight margins.
            if matches!(window[0].pos, Pos::VV | Pos::VA | Pos::XSV | Pos::XSA)
                && matches!(window[1].text.as_str(), "을게" | "ㄹ게" | "을까" | "ㄹ까")
                && window[1].pos == Pos::EF
            {
                bonus += 3.0;
            }
        }

        bonus
    }

    fn apply_protected_auxiliary_rules(tokens: &mut [Token]) {
        for i in 2..tokens.len() {
            if tokens[i].text == "있"
                && matches!(tokens[i].pos, Pos::VV | Pos::VA)
                && tokens[i - 1].pos == Pos::NNB
                && tokens[i - 1].text == "수"
                && tokens[i - 2].pos == Pos::ETM
                && tokens[i].start == tokens[i - 1].start
                && tokens[i - 1].start == tokens[i - 2].start
            {
                tokens[i].pos = Pos::VX;
            }
        }
    }

    fn has_dependent_noun_adjective_pattern(tokens: &[Token]) -> bool {
        tokens.windows(3).any(|window| {
            window[0].pos == Pos::ETM
                && window[1].text == "만"
                && window[1].pos == Pos::NNB
                && window[2].text == "하"
                && window[2].pos == Pos::XSA
        })
    }

    fn has_dependent_noun_adjective_nominal_de_pattern(tokens: &[Token]) -> bool {
        tokens.windows(5).any(|window| {
            window[0].pos == Pos::ETM
                && window[1].text == "만"
                && window[1].pos == Pos::NNB
                && window[2].text == "하"
                && window[2].pos == Pos::XSA
                && window[3].text == "ㄴ"
                && window[3].pos == Pos::ETM
                && window[4].text == "데"
                && window[4].pos == Pos::NNB
        })
    }

    fn has_dependent_noun_adjective_ec_de_pattern(tokens: &[Token]) -> bool {
        tokens.windows(4).any(|window| {
            window[0].pos == Pos::ETM
                && window[1].text == "만"
                && window[1].pos == Pos::NNB
                && window[2].text == "하"
                && window[2].pos == Pos::XSA
                && window[3].text == "ㄴ데"
                && window[3].pos == Pos::EC
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(text: &str, pos: Pos, start: usize) -> Token {
        Token { text: text.to_string(), pos, start, end: start + 2, score: None }
    }

    #[test]
    fn allomorph_mismatch_needs_coda_and_same_eojeol() {
        let coda = [tok("생각", Pos::NNG, 0), tok("나", Pos::JC, 0)];
        assert_eq!(Analyzer::allomorph_mismatches(&coda), 1);

        let vowel = [tok("사과", Pos::NNG, 0), tok("나", Pos::JC, 0)];
        assert_eq!(Analyzer::allomorph_mismatches(&vowel), 0);

        let spaced = [tok("생각", Pos::NNG, 0), tok("나", Pos::JC, 3)];
        assert_eq!(Analyzer::allomorph_mismatches(&spaced), 0);
    }
}
