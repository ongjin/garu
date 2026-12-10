//! Codebook-based morphological analyzer (lattice + Viterbi).

mod adnominal;

use std::collections::HashMap as StdHashMap;

/// Module-local map alias using a fast non-cryptographic hasher (FxHash-style).
/// The default SipHash dominates hot-path lookups (word bigrams, DP states);
/// this keeps the same API and results while removing that cost.
type HashMap<K, V> = StdHashMap<K, V, core::hash::BuildHasherDefault<FxHasher>>;

#[derive(Default)]
struct FxHasher {
    hash: u64,
}

impl core::hash::Hasher for FxHasher {
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x51_7c_c1_b7_27_22_0a_95;
        let mut h = self.hash;
        while bytes.len() >= 8 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[..8]);
            h = (h.rotate_left(5) ^ u64::from_le_bytes(b)).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        for &b in bytes {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
        }
        self.hash = h;
    }
    fn finish(&self) -> u64 {
        self.hash
    }
}
use crate::trie::Dict;
use crate::types::{AnalyzeResult, Pos, Token};

/// Decompress brotli-compressed bytes (used for GMDL model files).
fn decompress_brotli(data: &[u8]) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut decoder = brotli_decompressor::Decompressor::new(data, 4096);
    let mut out = Vec::new();
    decoder.read_to_end(&mut out).map_err(|e| e.to_string())?;
    Ok(out)
}

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(inline_js = "export function performance_now() { return performance.now(); }")]
extern "C" {
    fn performance_now() -> f64;
}

const NUM_POS: usize = 42;
const BOS: u8 = 255;

// ---------------------------------------------------------------------------
// Content / Functional POS classification
// ---------------------------------------------------------------------------

fn is_content_pos(pos: Pos) -> bool {
    matches!(
        pos,
        Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP
            | Pos::VV | Pos::VA | Pos::VX | Pos::VCP | Pos::VCN
            | Pos::MAG | Pos::MAJ | Pos::MM | Pos::IC | Pos::XR
    )
}

fn is_functional_pos(pos: Pos) -> bool {
    matches!(
        pos,
        Pos::JKS | Pos::JKC | Pos::JKG | Pos::JKO | Pos::JKB
            | Pos::JKV | Pos::JKQ | Pos::JX | Pos::JC
            | Pos::EP | Pos::EF | Pos::EC | Pos::ETN | Pos::ETM
            | Pos::XPN | Pos::XSN | Pos::XSV | Pos::XSA
    )
}

fn classify_oov_char(ch: char) -> Pos {
    match ch {
        '.' | '!' | '?' => Pos::SF,
        ',' | ';' | ':' | '/' | '\u{00B7}' => Pos::SP, // · / = SP
        '\u{2026}' => Pos::SE, // … (ellipsis) = SE
        '~' | '-' | '\u{2013}' | '\u{2212}' => Pos::SO, // ~, -, –, − = SO
        // SS: brackets, quotes, parentheses (Sejong tagset standard)
        '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' |
        '\u{2018}' | '\u{2019}' | '\u{201C}' | '\u{201D}' |
        '<' | '>' | '\u{2015}' | '\u{2014}' |
        '\u{300C}' | '\u{300D}' | '\u{300E}' | '\u{300F}' |
        '\u{3008}' | '\u{3009}' | '\u{300A}' | '\u{300B}' => Pos::SS,
        c if c.is_ascii_alphabetic() => Pos::SL,
        c if c.is_ascii_digit() => Pos::SN,
        c if ('\u{AC00}'..='\u{D7A3}').contains(&c) => Pos::NNG,
        // CJK Ideographs → SH (Hanja). Gold tags hanja SH (89 SH tokens vs 1 NNG-hanja);
        // contiguous hanja runs merge into one SH span (see merge_sl_sn_tokens).
        c if ('\u{4E00}'..='\u{9FFF}').contains(&c) ||
             ('\u{3400}'..='\u{4DBF}').contains(&c) ||
             ('\u{F900}'..='\u{FAFF}').contains(&c) => Pos::SH,
        _ => Pos::SW,
    }
}

// ---------------------------------------------------------------------------
// Jamo normalization: compat (U+3130-318F) → combining jongseong (U+11A8-11FF)
// ---------------------------------------------------------------------------

/// U+3130-318F 호환 자모 → U+11A8-11FF 결합 자모 종성.
/// 매핑되지 않은 문자는 None.
pub(crate) fn compat_to_combining_jongseong(c: char) -> Option<char> {
    let mapped = match c as u32 {
        0x3131 => 0x11A8, // ㄱ → ᆨ
        0x3132 => 0x11A9, // ㄲ → ᆩ
        0x3133 => 0x11AA, // ㄳ → ᆪ
        0x3134 => 0x11AB, // ㄴ → ᆫ
        0x3135 => 0x11AC, // ㄵ → ᆬ
        0x3136 => 0x11AD, // ㄶ → ᆭ
        0x3137 => 0x11AE, // ㄷ → ᆮ
        0x3139 => 0x11AF, // ㄹ → ᆯ
        0x313A => 0x11B0, // ㄺ → ᆰ
        0x313B => 0x11B1, // ㄻ → ᆱ
        0x313C => 0x11B2, // ㄼ → ᆲ
        0x313D => 0x11B3, // ㄽ → ᆳ
        0x313E => 0x11B4, // ㄾ → ᆴ
        0x313F => 0x11B5, // ㄿ → ᆵ
        0x3140 => 0x11B6, // ㅀ → ᆶ
        0x3141 => 0x11B7, // ㅁ → ᆷ
        0x3142 => 0x11B8, // ㅂ → ᆸ
        0x3144 => 0x11B9, // ㅄ → ᆹ
        0x3145 => 0x11BA, // ㅅ → ᆺ
        0x3146 => 0x11BB, // ㅆ → ᆻ
        0x3147 => 0x11BC, // ㅇ → ᆼ
        0x3148 => 0x11BD, // ㅈ → ᆽ
        0x314A => 0x11BE, // ㅊ → ᆾ
        0x314B => 0x11BF, // ㅋ → ᆿ
        0x314C => 0x11C0, // ㅌ → ᇀ
        0x314D => 0x11C1, // ㅍ → ᇁ
        0x314E => 0x11C2, // ㅎ → ᇂ
        _ => return None,
    };
    char::from_u32(mapped)
}

/// 표면형 문자열의 leading 호환 자모 한 글자를 결합 자모로 치환.
pub(crate) fn normalize_surface_leading_jamo(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => {
            if let Some(replaced) = compat_to_combining_jongseong(first) {
                let mut out = String::with_capacity(s.len() + 3);
                out.push(replaced);
                out.extend(chars);
                out
            } else {
                s.to_string()
            }
        }
        None => s.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Hangul syllable decomposition (for jongseong splitting)
// ---------------------------------------------------------------------------

/// Split a Hangul syllable's jongseong: returns (syllable_without_jong, jamo_char).
/// e.g. '친' → Some(('치', 'ㄴ')), '다' → None (no jongseong).
fn split_jongseong(ch: char) -> Option<(char, char)> {
    let code = ch as u32;
    if code < 0xAC00 || code > 0xD7A3 {
        return None;
    }
    let offset = code - 0xAC00;
    let jong = offset % 28;
    if jong == 0 {
        return None; // no jongseong
    }
    // Only handle single jongseong (skip double jongseong like ㄳ, ㄵ, etc.)
    let jamo = match jong {
        1 => 'ㄱ',
        2 => 'ㄲ',
        4 => 'ㄴ',
        7 => 'ㄷ',
        8 => 'ㄹ',
        16 => 'ㅁ',
        17 => 'ㅂ',
        19 => 'ㅅ',
        20 => 'ㅆ',
        21 => 'ㅇ',
        22 => 'ㅈ',
        23 => 'ㅊ',
        24 => 'ㅋ',
        25 => 'ㅌ',
        26 => 'ㅍ',
        27 => 'ㅎ',
        _ => return None, // double jongseong — skip
    };
    let base = 0xAC00 + (offset / 28) * 28; // remove jongseong
    Some((char::from_u32(base).unwrap(), jamo))
}

/// Present, retrospective, past and prospective adnominals end in ㄴ or ㄹ.
pub(crate) fn adnominal_coda(ch: char) -> bool {
    matches!(split_jongseong(ch), Some((_, 'ㄴ' | 'ㄹ')))
}

/// Decompose a Hangul syllable into (chosung, jungsung, jongseong) indices.
pub(crate) fn decompose_hangul(ch: char) -> Option<(u32, u32, u32)> {
    let code = ch as u32;
    if code < 0xAC00 || code > 0xD7A3 { return None; }
    let offset = code - 0xAC00;
    Some((offset / (21 * 28), (offset % (21 * 28)) / 28, offset % 28))
}

/// The connective 아/어 that a stem's final vowel absorbs without changing the
/// surface (가+아 → 가, 켜+어 → 켜, 보내+어 → 보내). None when the stem keeps a
/// coda, changes shape (보+아 → 봐), or is 하다 (하+여 → 해).
fn absorbed_connective(stem: &str) -> Option<&'static str> {
    const A: u32 = 0;
    const AE: u32 = 1;
    const EO: u32 = 4;
    const E: u32 = 5;
    const YEO: u32 = 6;
    let last = stem.chars().last()?;
    if matches!(last, '하' | '해') {
        return None;
    }
    match decompose_hangul(last)? {
        (_, A, 0) => Some("아"),
        (_, AE | EO | E | YEO, 0) => Some("어"),
        _ => None,
    }
}

fn is_symbol(pos: Pos) -> bool {
    matches!(pos, Pos::SF | Pos::SP | Pos::SS | Pos::SE | Pos::SO | Pos::SW)
}

/// Counters that NIKL 2021 writes as number + counter/NNB + 이/VCP.
const COUNTERS: &[&str] = &[
    "명", "위", "년", "원", "개", "세", "일", "살", "점", "분", "대", "월", "건", "호",
    "달러", "주년", "개월", "시", "가지", "시간", "개국", "번", "패", "회", "도", "개사",
    "등", "석", "범", "돌", "권", "편", "야드", "주기", "채", "차전", "조", "부작", "승",
    "선", "엔", "초", "장", "쪽", "기", "마리", "톤", "발", "군데", "층", "병", "잔", "곡",
    "배", "벌", "켤레", "주",
];

fn vowel_final(word: &str) -> bool {
    word.chars().last().and_then(decompose_hangul).is_some_and(|(_, _, jong)| jong == 0)
}

/// Index of the last non-symbol token before `end`.
fn last_word(tokens: &[Token], end: usize) -> Option<usize> {
    tokens[..end].iter().rposition(|t| !is_symbol(t.pos))
}

/// How the Section 18 router reads the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Register {
    Spoken,
    Written,
}

/// One eojeol of a selected analysis: its token range and the indices of its
/// non-symbol tokens. Tokens of one eojeol share `start`.
struct Eojeol {
    range: std::ops::Range<usize>,
    core: Vec<usize>,
}

fn eojeols(tokens: &[Token]) -> Vec<Eojeol> {
    let mut out = Vec::new();
    let mut begin = 0;
    while begin < tokens.len() {
        let start = tokens[begin].start;
        let end = tokens[begin..].iter().position(|t| t.start != start).map_or(tokens.len(), |n| begin + n);
        let core = (begin..end).filter(|&i| !is_symbol(tokens[i].pos)).collect();
        out.push(Eojeol { range: begin..end, core });
        begin = end;
    }
    out
}

/// Sentence-final punctuation follows the eojeol's words, or no word follows it.
fn ends_sentence(tokens: &[Token], eojeol: &Eojeol) -> bool {
    let after_core = eojeol.core.last().map_or(eojeol.range.start, |&i| i + 1);
    tokens[after_core..eojeol.range.end].iter().any(|t| t.pos == Pos::SF)
        || tokens[eojeol.range.end..].iter().all(|t| is_symbol(t.pos))
}

/// The last word of the previous eojeol, if any.
fn prev_word<'a>(tokens: &'a [Token], eojeols: &[Eojeol], k: usize) -> Option<&'a Token> {
    let prev = eojeols.get(k.checked_sub(1)?)?;
    prev.core.last().map(|&i| &tokens[i])
}

/// Replace `tokens[range]` by `parts`, all with the span of the first replaced token.
fn replace_tokens(tokens: &mut Vec<Token>, range: std::ops::Range<usize>, parts: &[(&str, Pos)]) {
    let (start, end) = (tokens[range.start].start, tokens[range.start].end);
    tokens.drain(range.clone());
    for (n, &(text, pos)) in parts.iter().enumerate() {
        tokens.insert(range.start + n, Token { text: text.to_string(), pos, start, end, score: None });
    }
}

/// Nouns that NIKL 2021 attests as objects of 끄다 (불 50, 전원 4, 시동 3, TV·엔진·컴퓨터
/// 2, the rest once; 티비 is the TV spelling). None of them precedes the bound
/// noun 꺼·거·것 there.
const OFF_OBJECTS: &[&str] = &[
    "불", "불씨", "전원", "시동", "엔진", "알람", "화면", "마이크", "담배", "신경",
    "컴퓨터", "PC", "TV", "티비", "테레비", "텔레비전", "핸드폰", "전화기", "에어컨",
    "냉방", "자판기",
];

/// Compose a Hangul syllable from (chosung, jungsung, jongseong) indices.
fn compose_hangul(cho: u32, jung: u32, jong: u32) -> Option<char> {
    if cho >= 19 || jung >= 21 || jong >= 28 { return None; }
    char::from_u32((cho * 21 + jung) * 28 + jong + 0xAC00)
}

/// True if the `stem` token is a ㅂ-irregular predicate whose 어/었 ending must
/// NOT be harmonized to 아/았. ㅂ-irregular conjugation realizes the final ㅂ as
/// 우, so the ending follows 우 (음성모음 → 어/었 = 워/웠), regardless of the
/// stem's written last vowel (e.g. 아름답→아름다워, 새롭→새로워). The only
/// exceptions are the monosyllabic stems 곱/돕, which surface as 와/왔 (아/았).
///
/// Regular ㅂ predicates (잡다→잡아, 좁다→좁아) keep the ㅂ, so the eojeol
/// surface still contains the stem verbatim; irregular ones do not. This surface
/// test is what distinguishes the two (both are stored canonically as `어`).
fn is_pieup_irregular_keeps_eo(stem: &Token, chars: &[char]) -> bool {
    if !matches!(stem.pos, Pos::VV | Pos::VA | Pos::VX) {
        return false;
    }
    if stem.text == "곱" || stem.text == "돕" {
        return false;
    }
    let ends_pieup = stem.text.chars().last().map_or(false, |c| {
        let code = c as u32;
        (0xAC00..=0xD7A3).contains(&code) && (code - 0xAC00) % 28 == 17
    });
    if !ends_pieup {
        return false;
    }
    let s = stem.start.min(chars.len());
    let e = stem.end.min(chars.len());
    if s >= e {
        return false;
    }
    let surface: String = chars[s..e].iter().collect();
    !surface.starts_with(&stem.text)
}

// Common Korean typo rules: (index_a, index_b) pairs for bidirectional substitution.
// Chosung: plain ↔ tense consonant
const TYPO_CHO: &[(u32, u32)] = &[
    (0, 1),   // ㄱ ↔ ㄲ
    (3, 4),   // ㄷ ↔ ㄸ
    (7, 8),   // ㅂ ↔ ㅃ
    (9, 10),  // ㅅ ↔ ㅆ
    (12, 13), // ㅈ ↔ ㅉ
];
// Jungsung: commonly confused vowels
const TYPO_JUNG: &[(u32, u32)] = &[
    (1, 5),   // ㅐ ↔ ㅔ
    (3, 7),   // ㅒ ↔ ㅖ
    (10, 15), // ㅙ ↔ ㅞ
    (10, 11), // ㅙ ↔ ㅚ
];
// Jongseong: plain ↔ tense (most impactful: 했→햇)
const TYPO_JONG: &[(u32, u32)] = &[
    (1, 2),   // ㄱ ↔ ㄲ
    (19, 20), // ㅅ ↔ ㅆ
];
/// Additional cost for typo-corrected arcs (must beat OOV but lose to exact match).
const TYPO_PENALTY: f32 = 3.0;

/// Adjective root NNG list (sorted) for XSV→XSA post-processing override.
/// Derived from suffix codebook: NNG roots whose `(NNG)한/(NNG)게` analyses are
/// dominantly XSA. When 하/XSV follows one of these in analyzer output, it gets
/// re-tagged to XSA — matches 표준국어대사전 convention for adjectives like
/// 정직하다, 깨끗하다, 조용하다 etc.
const ADJ_ROOTS: &[&str] = &[
    "가난", "가능", "가혹", "각별", "간단", "간편", "강건", "강경", "강력", "거대",
    "건강", "건전", "건조", "걸출", "겸손", "고독", "고요", "고유", "곤란", "공정",
    "공평", "과도", "광대", "광범위", "괴상", "궁금", "규칙", "균일", "급속", "깔끔",
    "깨끗", "난폭", "냉정", "다양", "다정", "단순", "단일", "당연", "대담", "대등",
    "독특", "동등", "동일", "랜덤", "막강", "만족", "무궁무진", "무능", "무리", "무식",
    "무질서", "무한", "미세", "미안", "미흡", "밀접", "바람직", "복잡", "부당", "부실",
    "부유", "부정", "부족", "부지런", "부진", "분명", "분별", "분주", "불리", "불안",
    "불우", "불편", "불필요", "불행", "비옥", "비참", "빈약", "사악", "상당", "선량",
    "선명", "성실", "솔직", "순수", "스무드", "시급", "시원", "신기", "신비", "신선",
    "신성", "신속", "신중", "심각", "심심", "쌀쌀", "악랄", "안녕", "안전", "안정",
    "암울", "양호", "억울", "영원", "온난", "완벽", "완전", "왕성", "우세", "우수",
    "우연", "우울", "우월", "원활", "위험", "유능", "유력", "유리", "유망", "유명",
    "유사", "유용", "유의미", "유익", "유일", "유한", "유해", "유효", "음란", "이상",
    "일정", "자비", "잔인", "잔혹", "저명", "저조", "적막", "적법", "적정", "적합",
    "전무", "정밀", "정직", "정확", "조용", "주요", "중대", "중요", "진실", "창피",
    "천박", "철저", "청렴", "충만", "충실", "취약", "치열", "친밀", "친숙", "친절",
    "침착", "태연", "투명", "특별", "특수", "특이", "특정", "편리", "편안", "평등",
    "평온", "평탄", "포멀", "풍성", "피곤", "필요", "핍진", "행복", "허무", "현란",
    "현명",
];

// ---------------------------------------------------------------------------
// Jamo normalization
// ---------------------------------------------------------------------------

/// Normalize Hangul jongseong (U+11A8-U+11C2) to compatibility jamo (U+3131-U+314E).
/// Used internally for consistent representation during codebook loading.
fn normalize_jamo(s: &str) -> String {
    s.chars().map(|c| match c {
        '\u{11A8}' => '\u{3131}', // ᄀ → ㄱ
        '\u{11A9}' => '\u{3132}', // ᄁ → ㄲ
        '\u{11AB}' => '\u{3134}', // ᆫ → ㄴ
        '\u{11AE}' => '\u{3137}', // ᆮ → ㄷ
        '\u{11AF}' => '\u{3139}', // ᆯ → ㄹ
        '\u{11B7}' => '\u{3141}', // ᆷ → ㅁ
        '\u{11B8}' => '\u{3142}', // ᆸ → ㅂ
        '\u{11BA}' => '\u{3145}', // ᆺ → ㅅ
        '\u{11BB}' => '\u{3146}', // ᆻ → ㅆ
        '\u{11BC}' => '\u{3147}', // ᆼ → ㅇ
        '\u{11BD}' => '\u{3148}', // ᆽ → ㅈ
        '\u{11BE}' => '\u{314A}', // ᆾ → ㅊ
        '\u{11BF}' => '\u{314B}', // ᆿ → ㅋ
        '\u{11C0}' => '\u{314C}', // ᇀ → ㅌ
        '\u{11C1}' => '\u{314D}', // ᇁ → ㅍ
        '\u{11C2}' => '\u{314E}', // ᇂ → ㅎ
        other => other,
    }).collect()
}


// ---------------------------------------------------------------------------
// Suffix codebook types
// ---------------------------------------------------------------------------

/// A single morpheme in a suffix analysis.
#[derive(Debug, Clone)]
pub struct SuffixMorpheme {
    pub form: String,
    pub pos: Pos,
}

/// One possible analysis of a suffix pattern.
#[derive(Debug, Clone)]
pub struct SuffixAnalysis {
    pub morphemes: Vec<SuffixMorpheme>,
    pub freq: u32,
}

/// A suffix codebook entry.
#[derive(Debug, Clone)]
pub struct SuffixEntry {
    pub surface: String,
    pub analyses: Vec<SuffixAnalysis>,
}

// ---------------------------------------------------------------------------
// Lattice arc
// ---------------------------------------------------------------------------

struct LatticeArc {
    start: usize,      // char position
    end: usize,        // char position
    morphemes: Vec<(String, Pos)>,
    cost: f32,
}

/// 연구용 래티스: Section 18 학습이 아크 비용을 바꿔 가며 다시 탐색할 때 쓴다.
#[doc(hidden)]
pub struct LabLattice {
    arcs: Vec<LatticeArc>,
    base: Vec<f32>,
    features: Vec<Vec<u32>>,
}

impl LabLattice {
    pub fn features(&self, arc: usize) -> &[u32] {
        &self.features[arc]
    }
}

// ---------------------------------------------------------------------------
// Viterbi backpointer
// ---------------------------------------------------------------------------

/// `Backpointer::arc_idx` sentinel — space pass-through consumes no arc.
const NO_ARC: u32 = u32::MAX;

/// 필드 폭은 의도적으로 좁다: N-best DP arena가 정렬 삽입마다 엔트리를 memmove하므로
/// `(f32, Backpointer)` 크기가 그대로 복사 트래픽이 된다 (48B → 16B).
#[derive(Clone, Copy)]
struct Backpointer {
    prev_pos: u32,          // position in text
    arc_idx: u32,           // index into arcs list, NO_ARC for space pass-through
    prev_state: (u8, u8),   // (prev_pos_tag, prev_prev_pos_tag)
    prev_rank: u16,         // rank at prev state (for N-best Viterbi)
}

// ---------------------------------------------------------------------------
// CodebookAnalyzer
// ---------------------------------------------------------------------------

fn now_ms() -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::time::Instant;
        static ORIGIN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        let origin = ORIGIN.get_or_init(Instant::now);
        origin.elapsed().as_secs_f64() * 1000.0
    }
    #[cfg(target_arch = "wasm32")]
    {
        performance_now()
    }
}

struct ContextAlt {
    morphemes: Vec<(String, Pos)>,
    guards: Vec<(u8, String)>,
}

struct ContextCache {
    entries: HashMap<String, ContextAlt>,
}

impl ContextCache {
    fn from_bytes(mut data: &[u8]) -> Result<Self, String> {
        fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
            if data.len() < n { return Err("Truncated context cache".into()); }
            let (head, tail) = data.split_at(n);
            *data = tail;
            Ok(head)
        }
        fn string(data: &mut &[u8]) -> Result<String, String> {
            let len = u16::from_le_bytes(take(data, 2)?.try_into().unwrap()) as usize;
            std::str::from_utf8(take(data, len)?)
                .map(str::to_string).map_err(|_| "Invalid context cache UTF-8".into())
        }
        if take(&mut data, 5)? != b"GCAC\x01" {
            return Err("Unsupported context cache".into());
        }
        let cost = f32::from_le_bytes(take(&mut data, 4)?.try_into().unwrap());
        if !cost.is_finite() { return Err("Invalid context cache cost".into()); }
        let count = u32::from_le_bytes(take(&mut data, 4)?.try_into().unwrap());
        let mut entries = HashMap::default();
        for _ in 0..count {
            let surface = string(&mut data)?;
            let num_morphs = take(&mut data, 1)?[0];
            let mut morphemes = Vec::new();
            for _ in 0..num_morphs {
                let form = normalize_jamo(&string(&mut data)?);
                let pos = take(&mut data, 1)?[0];
                if pos > 41 { return Err("Invalid context cache POS".into()); }
                morphemes.push((form, unsafe { std::mem::transmute(pos) }));
            }
            let count = u16::from_le_bytes(take(&mut data, 2)?.try_into().unwrap());
            let mut guards = Vec::new();
            for _ in 0..count {
                let kind = take(&mut data, 1)?[0];
                if kind > 13 { return Err("Invalid context cache guard".into()); }
                guards.push((kind, string(&mut data)?));
            }
            if surface.is_empty() || morphemes.is_empty() || guards.is_empty() {
                return Err("Empty context cache entry".into());
            }
            if entries.insert(surface, ContextAlt { morphemes, guards }).is_some() {
                return Err("Duplicate context cache surface".into());
            }
        }
        if !data.is_empty() { return Err("Trailing context cache bytes".into()); }
        Ok(Self { entries })
    }

    fn matches(guards: &[(u8, String)], previous: Option<&str>, next: Option<&str>) -> bool {
        guards.iter().any(|(kind, value)| {
            let prefix = |word: Option<&str>, n| word.map_or(false,
                |w| w.chars().take(n).eq(value.chars()));
            let suffix = |word: Option<&str>, n| word.map_or(false,
                |w| w.chars().rev().take(n).eq(value.chars().rev()));
            match *kind {
                0 => previous.is_none(),
                1..=3 => suffix(previous, *kind as usize),
                4..=6 => prefix(next, (*kind - 3) as usize),
                7..=9 => suffix(next, (*kind - 6) as usize),
                10..=12 => prefix(previous, (*kind - 9) as usize),
                13 => next.is_none(),
                _ => false,
            }
        })
    }
}

struct ContextRule {
    source: Vec<(String, Pos)>,
    index: usize,
    pos: Pos,
    guards: Vec<(u8, String)>,
}

/// Section 17: 어절 전체 최종 출력열이 학습 원래 열과 같을 때 POS 하나를 바꾸는 규칙.
struct ContextRules {
    entries: HashMap<String, Vec<ContextRule>>,
}

impl ContextRules {
    const EDGE_BEFORE: u8 = 0;
    const EDGE_AFTER: u8 = 13;
    const EXACT_PREV: u8 = 14;
    const EXACT_NEXT: u8 = 15;

    fn from_bytes(mut data: &[u8]) -> Result<Self, String> {
        fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
            if data.len() < n { return Err("Truncated context rules".into()); }
            let (head, tail) = data.split_at(n);
            *data = tail;
            Ok(head)
        }
        fn string(data: &mut &[u8]) -> Result<String, String> {
            let len = u16::from_le_bytes(take(data, 2)?.try_into().unwrap()) as usize;
            std::str::from_utf8(take(data, len)?)
                .map(str::to_string).map_err(|_| "Invalid context rules UTF-8".into())
        }
        fn pos(data: &mut &[u8]) -> Result<Pos, String> {
            let value = take(data, 1)?[0];
            if value > 41 { return Err("Invalid context rules POS".into()); }
            Ok(unsafe { std::mem::transmute(value) })
        }
        if take(&mut data, 5)? != b"GCPR\x01" {
            return Err("Unsupported context rules".into());
        }
        let count = u32::from_le_bytes(take(&mut data, 4)?.try_into().unwrap());
        let mut entries: HashMap<String, Vec<ContextRule>> = HashMap::default();
        for _ in 0..count {
            let surface = string(&mut data)?;
            let num_morphs = take(&mut data, 1)?[0] as usize;
            let mut source = Vec::with_capacity(num_morphs);
            for _ in 0..num_morphs {
                let form = normalize_jamo(&string(&mut data)?);
                source.push((form, pos(&mut data)?));
            }
            let index = take(&mut data, 1)?[0] as usize;
            let new_pos = pos(&mut data)?;
            let num_guards = u16::from_le_bytes(take(&mut data, 2)?.try_into().unwrap());
            let mut guards = Vec::with_capacity(num_guards as usize);
            for _ in 0..num_guards {
                let kind = take(&mut data, 1)?[0];
                if kind > Self::EXACT_NEXT { return Err("Invalid context rules guard".into()); }
                guards.push((kind, string(&mut data)?));
            }
            if surface.is_empty() || index >= source.len() || guards.is_empty()
                || source[index].1 == new_pos {
                return Err("Invalid context rules entry".into());
            }
            let rules = entries.entry(surface).or_default();
            if rules.iter().any(|r| r.source == source) {
                return Err("Duplicate context rules source".into());
            }
            rules.push(ContextRule { source, index, pos: new_pos, guards });
        }
        if !data.is_empty() { return Err("Trailing context rules bytes".into()); }
        Ok(Self { entries })
    }

    /// n-gram 조건은 이웃 어절이 n자 이상이고 앞/뒤 n자가 값과 같을 때만 맞는다.
    fn matches(guards: &[(u8, String)], previous: Option<&str>, next: Option<&str>) -> bool {
        guards.iter().any(|(kind, value)| {
            let n = value.chars().count();
            let prefix = |word: Option<&str>, want: usize| n == want && word.map_or(false,
                |w| w.chars().count() >= want && w.chars().take(want).eq(value.chars()));
            let suffix = |word: Option<&str>, want: usize| n == want && word.map_or(false,
                |w| w.chars().count() >= want && w.chars().rev().take(want).eq(value.chars().rev()));
            match *kind {
                Self::EDGE_BEFORE => previous.is_none(),
                1..=3 => suffix(previous, *kind as usize),
                4..=6 => prefix(next, (*kind - 3) as usize),
                7..=9 => suffix(next, (*kind - 6) as usize),
                10..=12 => prefix(previous, (*kind - 9) as usize),
                Self::EDGE_AFTER => next.is_none(),
                Self::EXACT_PREV => previous == Some(value.as_str()),
                Self::EXACT_NEXT => next == Some(value.as_str()),
                _ => false,
            }
        })
    }
}

/// Codebook-based analyzer using lattice + Viterbi decoding.
pub struct CodebookAnalyzer {
    suffix_entries: Vec<SuffixEntry>,
    suffix_map: HashMap<String, usize>, // surface -> index in suffix_entries
    content_dict: Dict,
    trigram_costs: Vec<f32>,    // flat [42*42*42]
    bigram_costs: Vec<f32>,     // flat [42*42]
    default_cost: f32,
    max_freq: f32,
    max_suffix_freq: f32,
    morpheme_penalty: f32,
    oov_penalty: f32,
    length_bonus: f32,
    single_char_content_penalty: f32,
    #[allow(dead_code)]
    max_word_len: usize,        // max char length of content words in dict
    max_suffix_len: usize,      // max char length of suffix patterns
    /// Word ambiguity table: word → Vec<(Pos, score)>
    ambiguity: HashMap<String, Vec<(Pos, f32)>>,
    /// Word-bigram cost bonuses: (word, prev_pos) → (target_pos, bonus)
    word_bigrams: HashMap<String, Vec<(u8, u8, f32)>>,
    /// Smart eojeol cache: pre-analyzed eojeol → morpheme sequence
    eojeol_cache: HashMap<String, Vec<(String, Pos)>>,
    /// Optional, train-derived alternative cache (Section 16).
    context_cache: Option<ContextCache>,
    /// Optional, train-derived one-POS rules over final eojeol outputs (Section 17).
    context_rules: Option<ContextRules>,
    /// Optional learned arc-cost correction before Viterbi (Section 18).
    search_cost: Option<crate::search::SearchCost>,
    /// N-best 재순위 perceptron (Section 14, optional)
    reranker: Option<crate::rerank::Reranker>,
    /// 런타임 사용자 사전: 표면 → (POS, freq). 모델 리빌드 없이 도메인 어휘를 넣는다.
    /// 비어 있으면 래티스 주입 자체를 건너뛰므로 기존 동작과 완전히 동일하다.
    user_dict: HashMap<String, (Pos, u32)>,
    /// user_dict 표면의 최대 음절 수 — 주입 스캔 길이 상한.
    user_dict_max_chars: usize,
    pub(crate) standard_promise_endings: bool,
    pub(crate) homograph: Option<crate::homograph::Homograph>,
}

/// 사용자 단어의 기본 빈도. 사전 빈도와 같은 척도이며, 이 값이면 일반적인
/// 2분해(명사+조사·명사+명사)보다 비용이 낮아 통짜로 선택된다.
pub const DEFAULT_USER_WORD_FREQ: u32 = 5000;

impl CodebookAnalyzer {
    /// Parse a GMDL v3 file from raw bytes. Accepts raw or brotli-compressed input.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() >= 4 && &data[0..4] == b"GMDL" {
            return Self::from_bytes_inner(data);
        }
        let decompressed = decompress_brotli(data)
            .map_err(|e| format!("Brotli decompression failed: {}", e))?;
        Self::from_bytes_inner(&decompressed)
    }

    fn from_bytes_inner(data: &[u8]) -> Result<Self, String> {
        if data.len() < 8 {
            return Err("Data too short for GMDL header".into());
        }
        if &data[0..4] != b"GMDL" {
            return Err("Invalid magic bytes (expected GMDL)".into());
        }
        let version = u32::from_le_bytes(
            data[4..8].try_into().map_err(|_| "Bad version bytes")?,
        );
        if version != 3 {
            return Err(format!("Expected GMDL v3, got v{}", version));
        }

        let mut pos = 8;
        let mut section6: Option<&[u8]> = None;
        let mut section7: Option<&[u8]> = None;
        let mut section8: Option<&[u8]> = None;
        let mut section9: Option<&[u8]> = None;
        let mut section10: Option<&[u8]> = None;
        let mut section11: Option<&[u8]> = None;
        let mut section12: Option<&[u8]> = None;
        let mut section13: Option<&[u8]> = None;
        let mut section14: Option<&[u8]> = None;
        let mut section16: Option<&[u8]> = None;
        let mut section17: Option<&[u8]> = None;
        let mut section18: Option<&[u8]> = None;
        let mut section19: Option<&[u8]> = None;

        while pos < data.len() {
            if pos + 5 > data.len() {
                return Err("Truncated section header".into());
            }
            let section_type = data[pos];
            let section_len = u32::from_le_bytes(
                data[pos + 1..pos + 5].try_into().map_err(|_| "Bad section len")?,
            ) as usize;
            pos += 5;

            if pos + section_len > data.len() {
                return Err(format!(
                    "Section {} claims {} bytes but only {} remain",
                    section_type, section_len, data.len() - pos
                ));
            }

            let section_data = &data[pos..pos + section_len];
            match section_type {
                6 => section6 = Some(section_data),
                7 => section7 = Some(section_data),
                8 => section8 = Some(section_data),
                9 => section9 = Some(section_data),
                10 => section10 = Some(section_data),
                11 => section11 = Some(section_data),
                12 => section12 = Some(section_data),
                13 => section13 = Some(section_data),
                14 => section14 = Some(section_data),
                16 => section16 = Some(section_data),
                17 => section17 = Some(section_data),
                18 => section18 = Some(section_data),
                19 => section19 = Some(section_data),
                _ => {} // skip unknown sections
            }
            pos += section_len;
        }

        let mut analyzer = Self::from_sections(
            section6.ok_or("Missing content dict section (6)")?,
            section7.ok_or("Missing suffix codebook section (7)")?,
            section8.ok_or("Missing trigram costs section (8)")?,
            section9.ok_or("Missing frequencies section (9)")?,
            section10.ok_or("Missing parameters section (10)")?,
            section11,
            section12,
            section13,
            section14,
            section16,
            section17,
            section18,
        )?;
        analyzer.homograph = section19.map(crate::homograph::Homograph::from_bytes).transpose()?;
        Ok(analyzer)
    }

    /// Build from parsed section data.
    fn from_sections(
        dict_data: &[u8],
        suffix_data: &[u8],
        trigram_data: &[u8],
        freq_data: &[u8],
        param_data: &[u8],
        ambig_data: Option<&[u8]>,
        wbigram_data: Option<&[u8]>,
        ecache_data: Option<&[u8]>,
        rerank_data: Option<&[u8]>,
        context_data: Option<&[u8]>,
        rules_data: Option<&[u8]>,
        search_data: Option<&[u8]>,
    ) -> Result<Self, String> {
        // Section 6: Content dict
        let content_dict = Dict::from_bytes(dict_data)?;

        // Compute max_word_len from dict (we'll approximate by scanning suffix too)
        // We can't easily iterate all dict entries, so set a reasonable max
        let max_word_len = 15; // Korean words rarely exceed this

        // Section 7: Suffix codebook
        let (suffix_entries, suffix_map, max_suffix_len) = Self::parse_suffix_codebook(suffix_data)?;

        // Section 8: Trigram costs
        let (trigram_costs, bigram_costs, default_cost) = Self::parse_trigram_costs(trigram_data)?;

        // Section 9: Frequencies
        if freq_data.len() < 8 {
            return Err("Frequency section too short".into());
        }
        let max_freq = u32::from_le_bytes(
            freq_data[0..4].try_into().map_err(|_| "Bad max_freq")?,
        ) as f32;
        let max_suffix_freq = u32::from_le_bytes(
            freq_data[4..8].try_into().map_err(|_| "Bad max_suffix_freq")?,
        ) as f32;

        // Section 10: Parameters
        if param_data.len() < 16 {
            return Err("Parameters section too short".into());
        }
        let morpheme_penalty = f32::from_le_bytes(
            param_data[0..4].try_into().map_err(|_| "Bad morpheme_penalty")?,
        );
        let oov_penalty = f32::from_le_bytes(
            param_data[4..8].try_into().map_err(|_| "Bad oov_penalty")?,
        );
        let length_bonus = f32::from_le_bytes(
            param_data[8..12].try_into().map_err(|_| "Bad length_bonus")?,
        );
        let single_char_content_penalty = f32::from_le_bytes(
            param_data[12..16].try_into().map_err(|_| "Bad single_char_content_penalty")?,
        );

        // Parse ambiguity table (Section 11, optional)
        let ambiguity = Self::parse_ambiguity_table(ambig_data, max_freq)?;

        // Parse word-bigram table (Section 12, optional)
        let word_bigrams = Self::parse_word_bigrams(wbigram_data)?;

        // Parse eojeol cache (Section 13, optional)
        let mut eojeol_cache = Self::parse_eojeol_cache(ecache_data)?;

        // Inject directional adverb + motion verb patterns
        let directional_patterns: &[(&str, &[(&str, Pos)])] = &[
            ("이리와", &[("이리", Pos::MAG), ("오", Pos::VV), ("아", Pos::EC)]),
            ("저리와", &[("저리", Pos::MAG), ("오", Pos::VV), ("아", Pos::EC)]),
            ("이리가", &[("이리", Pos::MAG), ("가", Pos::VV)]),
            ("저리가", &[("저리", Pos::MAG), ("가", Pos::VV)]),
            ("빨리와", &[("빨리", Pos::MAG), ("오", Pos::VV), ("아", Pos::EC)]),
            ("빨리가", &[("빨리", Pos::MAG), ("가", Pos::VV)]),
            ("같이와", &[("같이", Pos::MAG), ("오", Pos::VV), ("아", Pos::EC)]),
            ("같이가", &[("같이", Pos::MAG), ("가", Pos::VV)]),
            ("나가라", &[("나가", Pos::VV), ("아라", Pos::EF)]),
        ];
        for &(eojeol, morphs) in directional_patterns {
            eojeol_cache.entry(eojeol.to_string()).or_insert_with(|| {
                morphs.iter().map(|&(f, p)| (f.to_string(), p)).collect()
            });
        }

        Ok(CodebookAnalyzer {
            suffix_entries,
            suffix_map,
            content_dict,
            trigram_costs,
            bigram_costs,
            default_cost,
            max_freq,
            max_suffix_freq,
            morpheme_penalty,
            oov_penalty,
            length_bonus,
            single_char_content_penalty,
            max_word_len,
            max_suffix_len,
            ambiguity,
            word_bigrams,
            eojeol_cache,
            context_cache: context_data.map(ContextCache::from_bytes).transpose()?,
            context_rules: rules_data.map(ContextRules::from_bytes).transpose()?,
            search_cost: search_data.map(crate::search::SearchCost::from_bytes).transpose()?,
            reranker: match rerank_data {
                Some(d) => Some(crate::rerank::Reranker::from_bytes(d)?),
                None => None,
            },
            user_dict: HashMap::default(),
            user_dict_max_chars: 0,
            standard_promise_endings: true,
            homograph: None,
        })
    }

    pub fn reranker(&self) -> Option<&crate::rerank::Reranker> {
        self.reranker.as_ref()
    }

    /// 사용자 단어 등록 — 모델 리빌드 없이 래티스에 통짜 아크로 주입된다.
    /// `freq`는 사전 빈도와 같은 척도(생략 시 [`DEFAULT_USER_WORD_FREQ`])로,
    /// 클수록 비용이 낮아 분해 후보를 이긴다. 같은 표면을 다시 등록하면 덮어쓴다.
    /// 공백을 포함한 표면은 어절을 넘을 수 없어 등록해도 매칭되지 않는다.
    pub fn add_user_word(&mut self, surface: &str, pos: Pos, freq: Option<u32>) {
        if surface.is_empty() {
            return;
        }
        let n_chars = surface.chars().count();
        self.user_dict.insert(
            surface.to_string(),
            (pos, freq.unwrap_or(DEFAULT_USER_WORD_FREQ).max(1)),
        );
        self.user_dict_max_chars = self.user_dict_max_chars.max(n_chars);
    }

    /// 등록된 사용자 단어를 모두 제거 — 이후 동작은 등록 전과 완전히 동일하다.
    pub fn clear_user_words(&mut self) {
        self.user_dict.clear();
        self.user_dict_max_chars = 0;
    }

    /// 등록된 사용자 단어 수.
    pub fn user_word_count(&self) -> usize {
        self.user_dict.len()
    }

    pub(crate) fn user_word_pos(&self, surface: &str) -> Option<Pos> {
        self.user_dict.get(surface).map(|&(pos, _)| pos)
    }

    /// True if a suffix-codebook analysis is well-formed for the key it is stored
    /// under: its stem prefix (every morpheme before the first inflectional ending
    /// — content + 하/되 XSV·XSA + 계사 이) must not have a longer surface than the
    /// key. A stem syllable only ever contracts *into* a following ending, never
    /// expands, so a longer stem means a truncated key (배→[배우,었], 표→[표,하,었],
    /// 시장→[시,장악,하,었]) whose reconstruction ≠ key. Such entries make any lattice
    /// strategy emit a surface that doesn't reconstruct the input (surface
    /// hallucination), so they are dropped at load — fixing every strategy at once.
    fn suffix_analysis_stem_fits(key_char_len: usize, analysis: &SuffixAnalysis) -> bool {
        let stem_len: usize = analysis.morphemes.iter()
            .take_while(|m| !matches!(m.pos,
                Pos::EP | Pos::EF | Pos::EC | Pos::ETM | Pos::ETN
                | Pos::JKS | Pos::JKC | Pos::JKG | Pos::JKO | Pos::JKB
                | Pos::JKV | Pos::JKQ | Pos::JX | Pos::JC))
            .map(|m| m.form.chars().count())
            .sum();
        stem_len <= key_char_len
    }

    fn parse_suffix_codebook(data: &[u8]) -> Result<(Vec<SuffixEntry>, HashMap<String, usize>, usize), String> {
        if data.len() < 4 {
            return Err("Suffix codebook too short".into());
        }
        let marker = u32::from_le_bytes(data[0..4].try_into().map_err(|_| "Bad header")?);
        if marker == 0xFFFFFFFF {
            return Self::parse_suffix_codebook_v1(data);
        }
        Self::parse_suffix_codebook_legacy(data)
    }

    fn parse_suffix_codebook_legacy(data: &[u8]) -> Result<(Vec<SuffixEntry>, HashMap<String, usize>, usize), String> {
        let num_entries = u32::from_le_bytes(
            data[0..4].try_into().map_err(|_| "Bad num_entries")?,
        ) as usize;

        let mut entries = Vec::with_capacity(num_entries);
        let mut map = HashMap::default();
        let mut max_suffix_len: usize = 0;
        let mut pos = 4;

        for i in 0..num_entries {
            if pos + 2 > data.len() {
                return Err(format!("Suffix entry {} truncated at surface_len", i));
            }
            let surface_len = u16::from_le_bytes(
                data[pos..pos + 2].try_into().map_err(|_| "Bad surface_len")?,
            ) as usize;
            pos += 2;

            if pos + surface_len > data.len() {
                return Err(format!("Suffix entry {} surface truncated", i));
            }
            let surface = std::str::from_utf8(&data[pos..pos + surface_len])
                .map_err(|e| format!("Invalid UTF-8 in suffix surface: {}", e))?
                .to_string();
            pos += surface_len;

            let char_len = surface.chars().count();
            if char_len > max_suffix_len {
                max_suffix_len = char_len;
            }

            if pos + 2 > data.len() {
                return Err(format!("Suffix entry {} truncated at num_analyses", i));
            }
            let num_analyses = u16::from_le_bytes(
                data[pos..pos + 2].try_into().map_err(|_| "Bad num_analyses")?,
            ) as usize;
            pos += 2;

            let mut analyses = Vec::with_capacity(num_analyses);
            for _ in 0..num_analyses {
                if pos + 5 > data.len() {
                    return Err("Suffix analysis truncated".into());
                }
                let freq = u32::from_le_bytes(
                    data[pos..pos + 4].try_into().map_err(|_| "Bad freq")?,
                );
                pos += 4;

                let num_morphemes = data[pos] as usize;
                pos += 1;

                let mut morphemes = Vec::with_capacity(num_morphemes);
                for _ in 0..num_morphemes {
                    if pos + 2 > data.len() {
                        return Err("Suffix morpheme truncated at form_len".into());
                    }
                    let form_len = u16::from_le_bytes(
                        data[pos..pos + 2].try_into().map_err(|_| "Bad form_len")?,
                    ) as usize;
                    pos += 2;

                    if pos + form_len > data.len() {
                        return Err("Suffix morpheme form truncated".into());
                    }
                    let form = normalize_jamo(
                        std::str::from_utf8(&data[pos..pos + form_len])
                            .map_err(|e| format!("Invalid UTF-8 in suffix morpheme: {}", e))?
                    );
                    pos += form_len;

                    if pos >= data.len() {
                        return Err("Suffix morpheme truncated at pos_byte".into());
                    }
                    let pos_byte = data[pos];
                    pos += 1;

                    if pos_byte > 41 {
                        return Err(format!("Invalid POS byte in suffix: {}", pos_byte));
                    }
                    let pos_tag: Pos = unsafe { std::mem::transmute(pos_byte) };
                    morphemes.push(SuffixMorpheme { form, pos: pos_tag });
                }

                analyses.push(SuffixAnalysis { morphemes, freq });
            }

            analyses.retain(|a| Self::suffix_analysis_stem_fits(surface.chars().count(), a));
            map.insert(surface.clone(), i);
            entries.push(SuffixEntry { surface, analyses });
        }

        Ok((entries, map, max_suffix_len))
    }

    fn parse_suffix_codebook_v1(data: &[u8]) -> Result<(Vec<SuffixEntry>, HashMap<String, usize>, usize), String> {
        let sub_version = data[4];
        let mut pos = 5; // skip 0xFFFFFFFF marker + sub-version byte

        // String table
        let st_len = u32::from_le_bytes(
            data[pos..pos + 4].try_into().map_err(|_| "Bad st_len")?,
        ) as usize;
        pos += 4;
        let string_table = &data[pos..pos + st_len];
        pos += st_len;

        let num_strings = u16::from_le_bytes(
            data[pos..pos + 2].try_into().map_err(|_| "Bad num_strings")?,
        ) as usize;
        pos += 2;

        // sub-version 2: string table > 64KB이면 오프셋이 u32 (빌더가 필요할 때만 승격)
        let mut string_offsets = Vec::with_capacity(num_strings + 1);
        if sub_version >= 2 {
            for _ in 0..=num_strings {
                let off = u32::from_le_bytes(
                    data[pos..pos + 4].try_into().map_err(|_| "Bad string offset")?,
                ) as usize;
                string_offsets.push(off);
                pos += 4;
            }
        } else {
            for _ in 0..=num_strings {
                let off = u16::from_le_bytes(
                    data[pos..pos + 2].try_into().map_err(|_| "Bad string offset")?,
                ) as usize;
                string_offsets.push(off);
                pos += 2;
            }
        }

        // Precompute form strings
        let mut forms: Vec<String> = Vec::with_capacity(num_strings);
        for i in 0..num_strings {
            let s = std::str::from_utf8(&string_table[string_offsets[i]..string_offsets[i + 1]])
                .map_err(|e| format!("Invalid UTF-8 in string table: {}", e))?;
            forms.push(normalize_jamo(s));
        }

        // Max freq for dequantization
        let max_freq_raw = u32::from_le_bytes(
            data[pos..pos + 4].try_into().map_err(|_| "Bad max_freq")?,
        );
        pos += 4;
        let ln_max_freq = (max_freq_raw.max(2) as f64).ln();

        // Entries
        let num_entries = u32::from_le_bytes(
            data[pos..pos + 4].try_into().map_err(|_| "Bad num_entries")?,
        ) as usize;
        pos += 4;

        let mut entries = Vec::with_capacity(num_entries);
        let mut map = HashMap::default();
        let mut max_suffix_len: usize = 0;

        for i in 0..num_entries {
            let surface_len = data[pos] as usize;
            pos += 1;
            let surface = std::str::from_utf8(&data[pos..pos + surface_len])
                .map_err(|e| format!("Invalid UTF-8 in surface {}: {}", i, e))?
                .to_string();
            pos += surface_len;

            let char_len = surface.chars().count();
            if char_len > max_suffix_len {
                max_suffix_len = char_len;
            }

            let num_analyses = data[pos] as usize;
            pos += 1;

            let mut analyses = Vec::with_capacity(num_analyses);
            for _ in 0..num_analyses {
                let freq_q = data[pos];
                pos += 1;
                let freq = if freq_q == 0 {
                    1u32
                } else {
                    ((freq_q as f64 / 255.0 * ln_max_freq).exp()).round() as u32
                };

                let num_morphemes = data[pos] as usize;
                pos += 1;

                let mut morphemes = Vec::with_capacity(num_morphemes);
                for _ in 0..num_morphemes {
                    let string_idx = u16::from_le_bytes(
                        data[pos..pos + 2].try_into().map_err(|_| "Bad string_idx")?,
                    ) as usize;
                    pos += 2;
                    if string_idx >= forms.len() {
                        return Err(format!("String index {} out of range", string_idx));
                    }
                    let form = forms[string_idx].clone();

                    let pos_byte = data[pos];
                    pos += 1;
                    if pos_byte > 41 {
                        return Err(format!("Invalid POS byte: {}", pos_byte));
                    }
                    let pos_tag: Pos = unsafe { std::mem::transmute(pos_byte) };
                    morphemes.push(SuffixMorpheme { form, pos: pos_tag });
                }

                analyses.push(SuffixAnalysis { morphemes, freq });
            }

            analyses.retain(|a| Self::suffix_analysis_stem_fits(surface.chars().count(), a));
            map.insert(surface.clone(), i);
            entries.push(SuffixEntry { surface, analyses });
        }

        Ok((entries, map, max_suffix_len))
    }

    fn parse_trigram_costs(data: &[u8]) -> Result<(Vec<f32>, Vec<f32>, f32), String> {
        if data.len() < 8 {
            return Err("Trigram costs section too short".into());
        }
        let num_pos = u32::from_le_bytes(
            data[0..4].try_into().map_err(|_| "Bad num_pos")?,
        ) as usize;
        if num_pos != NUM_POS {
            return Err(format!("Expected {} POS tags, got {}", NUM_POS, num_pos));
        }
        let default_cost = f32::from_le_bytes(
            data[4..8].try_into().map_err(|_| "Bad default_cost")?,
        );

        let trigram_count = NUM_POS * NUM_POS * NUM_POS;
        let bigram_count = NUM_POS * NUM_POS;

        // Detect format: sparse (v2) has 24-byte header, dense (v1) has 8-byte header
        let expected_dense = 8 + (trigram_count + bigram_count) * 4;
        if data.len() == expected_dense {
            // Dense format (v1)
            let mut trigram_costs = Vec::with_capacity(trigram_count);
            let mut pos = 8;
            for _ in 0..trigram_count {
                trigram_costs.push(f32::from_le_bytes(
                    data[pos..pos + 4].try_into().map_err(|_| "Bad trigram f32")?,
                ));
                pos += 4;
            }
            let mut bigram_costs = Vec::with_capacity(bigram_count);
            for _ in 0..bigram_count {
                bigram_costs.push(f32::from_le_bytes(
                    data[pos..pos + 4].try_into().map_err(|_| "Bad bigram f32")?,
                ));
                pos += 4;
            }
            return Ok((trigram_costs, bigram_costs, default_cost));
        }

        // Sparse bitmap + u8 quantized format (v2)
        if data.len() < 24 {
            return Err("Sparse trigram section too short for header".into());
        }
        let tg_min = f32::from_le_bytes(data[8..12].try_into().map_err(|_| "Bad tg_min")?);
        let tg_max = f32::from_le_bytes(data[12..16].try_into().map_err(|_| "Bad tg_max")?);
        let bg_min = f32::from_le_bytes(data[16..20].try_into().map_err(|_| "Bad bg_min")?);
        let bg_max = f32::from_le_bytes(data[20..24].try_into().map_err(|_| "Bad bg_max")?);

        let tg_bitmap_len = (trigram_count + 7) / 8;
        let bg_bitmap_len = (bigram_count + 7) / 8;

        let mut pos = 24;
        // Read trigram bitmap
        let tg_bitmap = &data[pos..pos + tg_bitmap_len];
        pos += tg_bitmap_len;
        // Count set bits for trigram values
        let tg_nz: usize = tg_bitmap.iter().map(|b| b.count_ones() as usize).sum();
        let tg_values = &data[pos..pos + tg_nz];
        pos += tg_nz;
        // Read bigram bitmap
        let bg_bitmap = &data[pos..pos + bg_bitmap_len];
        pos += bg_bitmap_len;
        let bg_nz: usize = bg_bitmap.iter().map(|b| b.count_ones() as usize).sum();
        let bg_values = &data[pos..pos + bg_nz];

        // Expand trigrams
        let tg_range = tg_max - tg_min;
        let mut trigram_costs = vec![0.0f32; trigram_count];
        let mut vi = 0;
        for idx in 0..trigram_count {
            if tg_bitmap[idx / 8] & (1 << (idx % 8)) != 0 {
                trigram_costs[idx] = tg_min + (tg_values[vi] as f32 / 255.0) * tg_range;
                vi += 1;
            }
        }

        // Expand bigrams
        let bg_range = bg_max - bg_min;
        let mut bigram_costs = vec![0.0f32; bigram_count];
        vi = 0;
        for idx in 0..bigram_count {
            if bg_bitmap[idx / 8] & (1 << (idx % 8)) != 0 {
                bigram_costs[idx] = bg_min + (bg_values[vi] as f32 / 255.0) * bg_range;
                vi += 1;
            }
        }

        Ok((trigram_costs, bigram_costs, default_cost))
    }

    // -----------------------------------------------------------------------
    // Cost functions
    // -----------------------------------------------------------------------

    fn parse_ambiguity_table(data: Option<&[u8]>, max_freq: f32) -> Result<HashMap<String, Vec<(Pos, f32)>>, String> {
        let mut map = HashMap::default();
        let data = match data {
            Some(d) => d,
            None => return Ok(map),
        };
        if data.len() < 4 { return Ok(map); }
        let num_entries = u32::from_le_bytes(data[0..4].try_into().map_err(|_| "Bad ambig count")?) as usize;
        let mut pos = 4;
        for _ in 0..num_entries {
            if pos + 2 > data.len() { break; }
            let wlen = u16::from_le_bytes(data[pos..pos+2].try_into().map_err(|_| "Bad wlen")?) as usize;
            pos += 2;
            if pos + wlen > data.len() { break; }
            let word = std::str::from_utf8(&data[pos..pos+wlen])
                .map_err(|_| "Bad UTF-8 in ambig word")?.to_string();
            pos += wlen;
            if pos >= data.len() { break; }
            let num_alts = data[pos] as usize;
            pos += 1;
            let mut alts = Vec::new();
            for _ in 0..num_alts {
                if pos + 3 > data.len() { break; }
                let pos_byte = data[pos];
                let qfreq = u16::from_le_bytes(data[pos+1..pos+3].try_into().map_err(|_| "Bad qfreq")?);
                pos += 3;
                if pos_byte < NUM_POS as u8 {
                    let p: Pos = unsafe { std::mem::transmute(pos_byte) };
                    // Dequantize: score = -ln(freq/max_freq), freq = max_freq * (qfreq/65535)
                    let freq = max_freq * (qfreq as f32 / 65535.0);
                    let score = (max_freq / freq.max(1.0)).ln();
                    alts.push((p, score));
                }
            }
            if !alts.is_empty() {
                map.insert(word, alts);
            }
        }
        Ok(map)
    }

    fn parse_word_bigrams(data: Option<&[u8]>) -> Result<HashMap<String, Vec<(u8, u8, f32)>>, String> {
        let mut map: HashMap<String, Vec<(u8, u8, f32)>> = HashMap::default();
        let data = match data {
            Some(d) if d.len() >= 4 => d,
            _ => return Ok(map),
        };
        let num = u32::from_le_bytes(data[0..4].try_into().map_err(|_| "Bad wbigram count")?) as usize;
        let mut pos = 4;
        for _ in 0..num {
            if pos + 2 > data.len() { break; }
            let wlen = u16::from_le_bytes(data[pos..pos+2].try_into().map_err(|_| "Bad wlen")?) as usize;
            pos += 2;
            if pos + wlen + 3 > data.len() { break; }
            let word = std::str::from_utf8(&data[pos..pos+wlen])
                .map_err(|_| "Bad UTF-8 in wbigram")?.to_string();
            pos += wlen;
            let prev_pos = data[pos];
            let target_pos = data[pos + 1];
            let bonus_q = data[pos + 2] as i8;
            pos += 3;
            let bonus = bonus_q as f32 / 25.0;  // dequantize (scale=25)
            map.entry(word).or_default().push((prev_pos, target_pos, bonus));
        }
        Ok(map)
    }

    fn parse_eojeol_cache(data: Option<&[u8]>) -> Result<HashMap<String, Vec<(String, Pos)>>, String> {
        let data = match data {
            Some(d) if d.len() >= 4 => d,
            _ => return Ok(HashMap::default()),
        };
        let marker = u32::from_le_bytes(data[0..4].try_into().map_err(|_| "Bad header")?);
        if marker == 0xFFFFFFFF {
            return Self::parse_eojeol_cache_v1(data);
        }
        Self::parse_eojeol_cache_legacy(data)
    }

    fn parse_eojeol_cache_legacy(data: &[u8]) -> Result<HashMap<String, Vec<(String, Pos)>>, String> {
        let mut map = HashMap::default();
        let num = u32::from_le_bytes(data[0..4].try_into().map_err(|_| "Bad ecache count")?) as usize;
        let mut pos = 4;
        for _ in 0..num {
            if pos + 2 > data.len() { break; }
            let elen = u16::from_le_bytes(data[pos..pos+2].try_into().map_err(|_| "Bad elen")?) as usize;
            pos += 2;
            if pos + elen > data.len() { break; }
            let eojeol = std::str::from_utf8(&data[pos..pos+elen])
                .map_err(|_| "Bad UTF-8 in ecache")?.to_string();
            pos += elen;
            if pos >= data.len() { break; }
            let nm = data[pos] as usize;
            pos += 1;
            let mut morphs = Vec::with_capacity(nm);
            for _ in 0..nm {
                if pos + 2 > data.len() { break; }
                let flen = u16::from_le_bytes(data[pos..pos+2].try_into().map_err(|_| "Bad flen")?) as usize;
                pos += 2;
                if pos + flen + 1 > data.len() { break; }
                let form = normalize_jamo(
                    std::str::from_utf8(&data[pos..pos+flen]).map_err(|_| "Bad UTF-8 in ecache form")?
                );
                pos += flen;
                let pos_byte = data[pos];
                pos += 1;
                if pos_byte <= 41 {
                    let p: Pos = unsafe { std::mem::transmute(pos_byte) };
                    morphs.push((form, p));
                }
            }
            if !morphs.is_empty() {
                map.insert(eojeol, morphs);
            }
        }
        Ok(map)
    }

    fn parse_eojeol_cache_v1(data: &[u8]) -> Result<HashMap<String, Vec<(String, Pos)>>, String> {
        let sub_version = data[4];
        let mut pos = 5; // skip marker + sub-version

        // String table
        let st_len = u32::from_le_bytes(
            data[pos..pos + 4].try_into().map_err(|_| "Bad st_len")?,
        ) as usize;
        pos += 4;
        let string_table = &data[pos..pos + st_len];
        pos += st_len;

        let num_strings = u16::from_le_bytes(
            data[pos..pos + 2].try_into().map_err(|_| "Bad num_strings")?,
        ) as usize;
        pos += 2;

        let mut string_offsets = Vec::with_capacity(num_strings + 1);
        if sub_version >= 2 {
            for _ in 0..=num_strings {
                let off = u32::from_le_bytes(
                    data[pos..pos + 4].try_into().map_err(|_| "Bad string offset")?,
                ) as usize;
                string_offsets.push(off);
                pos += 4;
            }
        } else {
            for _ in 0..=num_strings {
                let off = u16::from_le_bytes(
                    data[pos..pos + 2].try_into().map_err(|_| "Bad string offset")?,
                ) as usize;
                string_offsets.push(off);
                pos += 2;
            }
        }

        let mut forms: Vec<String> = Vec::with_capacity(num_strings);
        for i in 0..num_strings {
            let s = std::str::from_utf8(&string_table[string_offsets[i]..string_offsets[i + 1]])
                .map_err(|e| format!("Invalid UTF-8 in ecache string table: {}", e))?;
            forms.push(normalize_jamo(s));
        }

        // Entries
        let num = u32::from_le_bytes(
            data[pos..pos + 4].try_into().map_err(|_| "Bad ecache count")?,
        ) as usize;
        pos += 4;

        let mut map = HashMap::default();
        for _ in 0..num {
            if pos >= data.len() { break; }
            let elen = data[pos] as usize;
            pos += 1;
            if pos + elen > data.len() { break; }
            let eojeol = std::str::from_utf8(&data[pos..pos + elen])
                .map_err(|_| "Bad UTF-8 in ecache")?.to_string();
            pos += elen;
            if pos >= data.len() { break; }
            let nm = data[pos] as usize;
            pos += 1;
            let mut morphs = Vec::with_capacity(nm);
            for _ in 0..nm {
                if pos + 3 > data.len() { break; }
                let string_idx = u16::from_le_bytes(
                    data[pos..pos + 2].try_into().map_err(|_| "Bad string_idx")?,
                ) as usize;
                pos += 2;
                let pos_byte = data[pos];
                pos += 1;
                if string_idx < forms.len() && pos_byte <= 41 {
                    let p: Pos = unsafe { std::mem::transmute(pos_byte) };
                    morphs.push((forms[string_idx].clone(), p));
                }
            }
            if !morphs.is_empty() {
                map.insert(eojeol, morphs);
            }
        }
        Ok(map)
    }

    fn get_trigram_cost(&self, p1: u8, p2: u8, p3: u8) -> f32 {
        // Any tag outside POS range (including BOS=255) → default cost or bigram backoff
        if p1 as usize >= NUM_POS || p2 as usize >= NUM_POS || p3 as usize >= NUM_POS {
            // Try bigram if p2 and p3 are valid
            if (p2 as usize) < NUM_POS && (p3 as usize) < NUM_POS {
                let bg_idx = (p2 as usize) * NUM_POS + (p3 as usize);
                let bg = self.bigram_costs[bg_idx];
                return if bg != 0.0 { bg + 2.0 } else { self.default_cost + 2.0 };
            }
            return self.default_cost;
        }
        let idx = (p1 as usize) * NUM_POS * NUM_POS + (p2 as usize) * NUM_POS + (p3 as usize);
        let cost = self.trigram_costs[idx];
        if cost != 0.0 {
            return cost;
        }
        // Backoff to bigram
        let bg_idx = (p2 as usize) * NUM_POS + (p3 as usize);
        let bg = self.bigram_costs[bg_idx];
        if bg != 0.0 { bg + 2.0 } else { self.default_cost + 2.0 }
    }

    fn get_word_cost(&self, surface: &str, pos: Pos, freq: u32) -> f32 {
        if freq > 0 {
            let cost = (self.max_freq / freq as f32).ln();
            let char_len = surface.chars().count();
            if char_len > 1 {
                cost - self.length_bonus * (char_len - 1) as f32
            } else if is_content_pos(pos) {
                cost + self.single_char_content_penalty
            } else {
                cost
            }
        } else {
            self.oov_penalty
        }
    }

    fn get_suffix_cost(&self, surface: &str, analysis: &SuffixAnalysis) -> f32 {
        let cost = (self.max_suffix_freq / analysis.freq.max(1) as f32).ln();
        let cost = cost + self.morpheme_penalty * analysis.morphemes.len() as f32;
        let char_len = surface.chars().count();
        if char_len > 1 {
            cost - self.length_bonus * (char_len - 1) as f32
        } else {
            cost
        }
    }

    /// Get frequency from a dict entry score. score = -ln(freq/max_freq), so freq = max_freq * exp(-score).
    fn freq_from_score(&self, score: f32) -> u32 {
        (self.max_freq * (-score).exp()) as u32
    }

    // -----------------------------------------------------------------------
    // ASCII run detection
    // -----------------------------------------------------------------------

    /// Start (in bytes) of a model number cut short by the longest dictionary prefix.
    fn partial_model_start(text: &str, prefix_len: usize) -> Option<usize> {
        let (prefix, rest) = text.split_at(prefix_len);
        if !prefix.as_bytes().last()?.is_ascii_digit()
            || !rest.as_bytes().first()?.is_ascii_alphanumeric()
            || prefix.is_ascii()
        {
            return None;
        }
        let bytes = prefix.as_bytes();
        let start = bytes.iter().rposition(|b| !b.is_ascii_alphanumeric())? + 1;
        bytes[start].is_ascii_alphabetic().then_some(start)
    }

    /// Find ASCII runs in text. Returns (char_start, char_end, pos) tuples.
    fn find_ascii_runs(chars: &[char]) -> Vec<(usize, usize, Pos)> {
        let mut runs = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            if chars[i].is_ascii_alphabetic() {
                // SL run: starts with alpha, may include digits/hyphens (b2b, BM25, GPT-4o)
                let start = i;
                i += 1;
                while i < chars.len()
                    && (chars[i].is_ascii_alphanumeric() || chars[i] == '-' || chars[i] == '.')
                {
                    i += 1;
                }
                // Trim trailing dots/hyphens
                while i > start + 1 && (chars[i - 1] == '.' || chars[i - 1] == '-') {
                    i -= 1;
                }
                // These suffixes belong to the language name; ordinary operators stay separate.
                if i == start + 1 {
                    let suffix_len = match (chars[start].to_ascii_lowercase(), &chars[i..]) {
                        ('c', ['+', '+', ..]) => 2,
                        ('c' | 'f', ['#', ..]) => 1,
                        _ => 0,
                    };
                    if !chars.get(i + suffix_len).is_some_and(char::is_ascii_alphabetic) {
                        i += suffix_len;
                    }
                }
                runs.push((start, i, Pos::SL));
            } else if chars[i].is_ascii_digit() {
                // SN run: digits, including decimal points and thousand separators
                // e.g. "3.14", "1,900", "12,345,678"
                // Check if a date pattern starts here, e.g., YYYY.MM.DD or YY.MM.DD
                let match_date_pattern = |start: usize| -> Option<usize> {
                    let mut idx = start;
                    // 1. First part: digits (must be 2 or 4)
                    let mut len1 = 0;
                    while idx < chars.len() && chars[idx].is_ascii_digit() {
                        idx += 1;
                        len1 += 1;
                    }
                    if len1 != 2 && len1 != 4 {
                        return None;
                    }
                    // Must have a '.'
                    if idx >= chars.len() || chars[idx] != '.' {
                        return None;
                    }
                    idx += 1; // consume '.'

                    // 2. Second part: digits (must be 1 or 2)
                    let mut len2 = 0;
                    while idx < chars.len() && chars[idx].is_ascii_digit() {
                        idx += 1;
                        len2 += 1;
                    }
                    if len2 != 1 && len2 != 2 {
                        return None;
                    }
                    // Must have a '.'
                    if idx >= chars.len() || chars[idx] != '.' {
                        return None;
                    }
                    idx += 1; // consume '.'

                    // 3. Third part: digits (must be >= 1)
                    let mut len3 = 0;
                    let third_start = idx;
                    while idx < chars.len() && chars[idx].is_ascii_digit() {
                        idx += 1;
                        len3 += 1;
                    }
                    if len3 < 1 {
                        return None;
                    }

                    // Determine how many digits belong to the day
                    let day_len = if len3 == 1 {
                        1
                    } else {
                        // len3 >= 2
                        let d1 = chars[third_start];
                        let d2 = chars[third_start + 1];
                        if d1 == '0' {
                            2
                        } else {
                            let val = (d1 as u32 - '0' as u32) * 10 + (d2 as u32 - '0' as u32);
                            if val >= 10 && val <= 31 {
                                2
                            } else {
                                1
                            }
                        }
                    };
                    Some(third_start + day_len)
                };

                if let Some(date_end) = match_date_pattern(i) {
                    runs.push((i, date_end, Pos::SN));
                    i = date_end;
                } else {
                    let start = i;
                    i += 1;
                    while i < chars.len() {
                        if chars[i].is_ascii_digit() {
                            i += 1;
                        } else if (chars[i] == '.' || chars[i] == ',')
                            && i + 1 < chars.len()
                            && chars[i + 1].is_ascii_digit()
                        {
                            // Include separator only if followed by digit
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    runs.push((start, i, Pos::SN));
                }
            } else {
                i += 1;
            }
        }
        runs
    }

    // -----------------------------------------------------------------------
    // Check if all morphemes are functional
    // -----------------------------------------------------------------------

    fn is_pure_functional(morphemes: &[SuffixMorpheme]) -> bool {
        morphemes.iter().all(|m| is_functional_pos(m.pos))
    }

    // -----------------------------------------------------------------------
    // Lattice construction
    // -----------------------------------------------------------------------

    /// The verb in a promise has the same inflection as its prospective
    /// attributive form: 먹을/도울/지을 → -을게요, 맡길/만들 → -ㄹ게요.
    /// Reuse that arc's stem(s) and relative cost, retaining competing readings.
    fn add_promise_arcs(&self, word: &str, start: usize, first_arc: usize, arcs: &mut Vec<LatticeArc>) {
        let Some(prefix) = word.strip_suffix("게요") else { return; };
        let Some(last) = prefix.chars().next_back() else { return; };
        if !matches!(split_jongseong(last), Some((_, 'ㄹ'))) || self.user_dict.contains_key(word) {
            return;
        }
        let prefix_end = start + prefix.chars().count();
        let end = prefix_end + 2;
        // NIKL 2021 training split: of 375 word-final ㄹ-coda + 게요 forms,
        // 369 are annotated as promises. Keep the six competing readings in the lattice.
        const PROMISE_LOG_ODDS: f32 = 4.119; // ln(369/6)
        let credit = self.length_bonus * (end - prefix_end) as f32 + PROMISE_LOG_ODDS;
        for index in first_arc..arcs.len() {
            let arc = &arcs[index];
            if arc.end != prefix_end { continue; }
            let (stem, pos, ending, stem_morphs) = match &arc.morphemes[..] {
                // ㄹ-final verbs keep their own coda: 만들 + ㄹ게요 → 만들게요.
                [(stem, pos)] if stem == prefix => (stem, pos, "ㄹ", &arc.morphemes[..]),
                [stems @ .., (ending, Pos::ETM)] if !stems.is_empty() => {
                    let (stem, pos) = &stems[stems.len() - 1];
                    (stem, pos, ending.as_str(), stems)
                }
                _ => continue,
            };
            if !matches!(pos, Pos::VV | Pos::VX | Pos::XSV)
                || self.user_word_pos(stem).is_some_and(|registered| registered != *pos)
            {
                continue;
            }
            let Some((_, _, coda)) = stem.chars().next_back().and_then(decompose_hangul) else { continue; };
            let promise = match (ending, coda) {
                ("ㄹ", 0 | 8) => "ㄹ게요",
                ("을", 1..=27) if coda != 8 => "을게요",
                _ => continue,
            };
            let mut morphemes = stem_morphs.to_vec();
            morphemes.push((promise.to_owned(), Pos::EF));
            arcs.push(LatticeArc { start, end, morphemes, cost: arc.cost - credit });
        }

        // Some ㅂ-irregular attributives fall below the codebook cutoff. An
        // attested -워 form supplies the same verb without guessing that every
        // word ending in 울 is a ㅂ-irregular (누워 → 눕, 주워 → 줍).
        let Some(base) = prefix.strip_suffix('울') else { return; };
        let eo_form = format!("{base}워");
        let Some(&idx) = self.suffix_map.get(&eo_form) else { return; };
        for analysis in &self.suffix_entries[idx].analyses {
            let [stem, eo] = &analysis.morphemes[..] else { continue; };
            if stem.pos == Pos::VV && eo.form == "어" && matches!(eo.pos, Pos::EC | Pos::EF)
                && matches!(stem.form.chars().next_back().and_then(split_jongseong), Some((_, 'ㅂ')))
                && !self.user_word_pos(&stem.form).is_some_and(|pos| pos != stem.pos)
            {
                arcs.push(LatticeArc {
                    start, end, morphemes: vec![(stem.form.clone(), Pos::VV), ("을게요".to_owned(), Pos::EF)],
                    cost: self.get_suffix_cost(&eo_form, analysis) - credit,
                });
            }
        }
    }

    fn build_lattice(&self, text: &str) -> Vec<LatticeArc> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        if n == 0 {
            return Vec::new();
        }

        let mut arcs: Vec<LatticeArc> = Vec::new();
        let mut covered = vec![false; n];

        // Pre-process ASCII runs — always create SL/SN arc, optionally NNP from dict
        let ascii_runs = Self::find_ascii_runs(&chars);
        for &(start, end, default_pos) in &ascii_runs {
            let surface: String = chars[start..end].iter().collect();

            // Always create default SL/SN arc
            arcs.push(LatticeArc {
                start,
                end,
                morphemes: vec![(surface.clone(), default_pos)],
                cost: self.get_word_cost(&surface, default_pos, 1000),
            });

            // Also check dict for NNP — create competing arc if found
            let entries = self.content_dict.lookup(&surface);
            if let Some(entry) = entries.first() {
                let p = entry.morphemes.first().map(|m| m.pos).unwrap_or(default_pos);
                if p != default_pos {
                    let f = self.freq_from_score(entry.score).max(100);
                    arcs.push(LatticeArc {
                        start,
                        end,
                        morphemes: vec![(surface.clone(), p)],
                        cost: self.get_word_cost(&surface, p, f),
                    });
                }
            }
            for j in start..end {
                covered[j] = true;
            }
        }

        // Build byte-to-char and char-to-byte maps
        let mut char_to_byte = Vec::with_capacity(n + 1);
        let mut byte_offset = 0;
        for ch in &chars {
            char_to_byte.push(byte_offset);
            byte_offset += ch.len_utf8();
        }
        char_to_byte.push(byte_offset); // sentinel for end

        let has_geyo = self.standard_promise_endings && text.contains("게요");
        let mut arc_starts = Vec::with_capacity(n + 1);
        // For each starting position, try strategies A, B, C
        for i in 0..n {
            arc_starts.push(arcs.len());
            if chars[i].is_whitespace() {
                continue; // spaces handled in Viterbi
            }

            // Strategy A: Content word + optional suffix
            // Use common_prefix_search on the remaining text from position i
            let first_arc = arcs.len();
            let byte_start = char_to_byte[i];
            let remaining = &text[byte_start..];
            let prefix_matches = self.content_dict.common_prefix_search(remaining);
            let model_start = prefix_matches.last()
                .and_then(|(len, _)| Self::partial_model_start(remaining, *len));

            for (byte_len, entries) in &prefix_matches {
                // If 갤럭시S2 cuts S24 short, discard both 갤럭시S2 and 갤럭시S.
                // 채널A before 2주년 is a complete name with no numbered dictionary prefix.
                if model_start.is_some_and(|start| *byte_len > start) {
                    continue;
                }
                let match_str = &remaining[..*byte_len];
                let match_char_len = match_str.chars().count();
                let content_end = i + match_char_len;

                for entry in entries {
                    if entry.morphemes.is_empty() {
                        continue;
                    }
                    let first_pos = entry.morphemes[0].pos;

                    // Only use as content word if first morpheme is content POS
                    if !is_content_pos(first_pos) {
                        continue;
                    }

                    let freq = self.freq_from_score(entry.score);

                    // A1: Content word alone (primary POS from FST)
                    let morphemes: Vec<(String, Pos)> = entry.morphemes.iter()
                        .map(|m| (m.text.clone(), m.pos))
                        .collect();
                    let word_cost = self.get_word_cost(match_str, first_pos, freq);

                    arcs.push(LatticeArc {
                        start: i,
                        end: content_end,
                        morphemes: morphemes.clone(),
                        cost: word_cost,
                    });

                    // A1b: Alternative POS from ambiguity table
                    if let Some(alts) = self.ambiguity.get(match_str) {
                        for &(alt_pos, alt_score) in alts {
                            if alt_pos == first_pos { continue; }
                            let alt_freq = self.freq_from_score(alt_score);
                            let alt_cost = self.get_word_cost(match_str, alt_pos, alt_freq);
                            arcs.push(LatticeArc {
                                start: i,
                                end: content_end,
                                morphemes: vec![(match_str.to_string(), alt_pos)],
                                cost: alt_cost,
                            });
                        }
                    }

                    // A2: Content word + suffix
                    if content_end < n {
                        let max_suf = self.max_suffix_len.min(n - content_end);
                        // Determine vowel contraction prefix for A2b
                        // When stem ends in open syllable (no jongseong), the suffix's
                        // initial vowel may have contracted: 건너+어라→건너라, 가+아라→가라
                        let vowel_prefix: Option<char> = {
                            let last_ch = chars[content_end - 1];
                            let code = last_ch as u32;
                            if code >= 0xAC00 && code <= 0xD7A3 {
                                let offset = code - 0xAC00;
                                let jong = offset % 28;
                                if jong == 0 { // open syllable (no jongseong)
                                    let vowel = (offset % (21 * 28)) / 28;
                                    match vowel {
                                        0 | 8 => Some('아'), // ㅏ, ㅗ → 양성모음
                                        _ => Some('어'),     // others → 음성모음
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        };

                        for suf_len in 1..=max_suf {
                            let suf_surface: String = chars[content_end..content_end + suf_len].iter().collect();
                            if let Some(&suf_idx) = self.suffix_map.get(&suf_surface) {
                                let suf_entry = &self.suffix_entries[suf_idx];
                                for analysis in &suf_entry.analyses {
                                    let suf_cost = self.get_suffix_cost(&suf_surface, analysis);
                                    let mut combined = morphemes.clone();
                                    for m in &analysis.morphemes {
                                        combined.push((m.form.clone(), m.pos));
                                    }
                                    arcs.push(LatticeArc {
                                        start: i,
                                        end: content_end + suf_len,
                                        morphemes: combined,
                                        cost: word_cost + suf_cost,
                                    });
                                }
                            }

                            // A2b: Vowel contraction recovery
                            // e.g. "건너라" → "건너" + "라" → try "어라" in codebook
                            if let Some(v) = vowel_prefix {
                                let mut expanded = String::new();
                                expanded.push(v);
                                expanded.push_str(&suf_surface);
                                if let Some(&suf_idx) = self.suffix_map.get(&expanded) {
                                    let suf_entry = &self.suffix_entries[suf_idx];
                                    for analysis in &suf_entry.analyses {
                                        let suf_cost = self.get_suffix_cost(&expanded, analysis);
                                        let mut combined = morphemes.clone();
                                        for m in &analysis.morphemes {
                                            combined.push((m.form.clone(), m.pos));
                                        }
                                        arcs.push(LatticeArc {
                                            start: i,
                                            end: content_end + suf_len,
                                            morphemes: combined,
                                            cost: word_cost + suf_cost,
                                        });
                                    }
                                }
                            }
                        }

                        // A2c: jongseong-split first suffix syllable
                        // e.g. "깨신" → content="깨", first suffix syllable="신"
                        //   → split as "시ㄴ" and look up in suffix codebook
                        //     ("시ㄴ" → [시/EP, ㄴ/ETM])
                        // Handles honorific 시 + ETM ㄴ merged into one syllable
                        // when stem ends in open syllable (깨/뜨/가/오/사/주/보…).
                        let first_suf_ch = chars[content_end];
                        if let Some((base_char, jamo)) = split_jongseong(first_suf_ch) {
                            let max_remain = self
                                .max_suffix_len
                                .saturating_sub(2)
                                .min(n.saturating_sub(content_end + 1));
                            for tail_len in 0..=max_remain {
                                let mut split_key = String::new();
                                split_key.push(base_char);
                                split_key.push(jamo);
                                for k in 0..tail_len {
                                    split_key.push(chars[content_end + 1 + k]);
                                }
                                if let Some(&suf_idx) = self.suffix_map.get(&split_key) {
                                    let suf_entry = &self.suffix_entries[suf_idx];
                                    for analysis in &suf_entry.analyses {
                                        let suf_cost = self.get_suffix_cost(&split_key, analysis);
                                        let mut combined = morphemes.clone();
                                        for m in &analysis.morphemes {
                                            combined.push((m.form.clone(), m.pos));
                                        }
                                        arcs.push(LatticeArc {
                                            start: i,
                                            end: content_end + 1 + tail_len,
                                            morphemes: combined,
                                            cost: word_cost + suf_cost,
                                        });
                                    }
                                }
                            }
                        }
                    // Strategy E: Vowel contraction decomposition
                    // Handles contracted verb forms after content words:
                    //   이리+와 → 이리/MAG + 오/VV + 아/EC (ㅘ = ㅗ+ㅏ)
                    //   빨리+줘 → 빨리/MAG + 주/VX + 어/EC (ㅝ = ㅜ+ㅓ)
                    //   어서+돼 → 어서/MAG + 되/VV + 어/EC (ㅙ = ㅚ+ㅓ)
                    {
                        let ce_ch = chars[content_end];
                        let ce_code = ce_ch as u32;
                        if (0xAC00..=0xD7A3).contains(&ce_code) {
                            let ce_off = ce_code - 0xAC00;
                            let ce_cho = ce_off / (21 * 28);
                            let ce_jung = (ce_off % (21 * 28)) / 28;
                            let ce_jong = ce_off % 28;

                            let decomp: Option<(u32, char)> = match ce_jung {
                                9  => Some((8, '아')),   // ㅘ → ㅗ+ㅏ
                                14 => Some((13, '어')),  // ㅝ → ㅜ+ㅓ
                                10 => Some((11, '어')),  // ㅙ → ㅚ+ㅓ
                                _ => None,
                            };

                            if let Some((stem_jung, ending_v)) = decomp {
                                if ce_jong == 0 || ce_jong == 20 {
                                    let stem_code = 0xAC00 + ce_cho * 21 * 28 + stem_jung * 28;
                                    if let Some(stem_ch) = char::from_u32(stem_code) {
                                        let stem_str = stem_ch.to_string();
                                        let stem_matches = self.content_dict.lookup(&stem_str);

                                        for stem_entry in &stem_matches {
                                            if stem_entry.morphemes.is_empty() { continue; }
                                            let stem_pos = stem_entry.morphemes[0].pos;
                                            if !matches!(stem_pos, Pos::VV | Pos::VA | Pos::VX) {
                                                continue;
                                            }

                                            let stem_freq = self.freq_from_score(stem_entry.score);
                                            let stem_morphs: Vec<(String, Pos)> = stem_entry
                                                .morphemes.iter()
                                                .map(|m| (m.text.clone(), m.pos))
                                                .collect();
                                            let raw_stem_cost = if stem_freq > 0 {
                                                (self.max_freq / stem_freq as f32).ln()
                                            } else {
                                                self.oov_penalty
                                            };

                                            let ending_base = if ce_jong == 20 {
                                                if ending_v == '아' { "았".to_string() }
                                                else { "었".to_string() }
                                            } else {
                                                ending_v.to_string()
                                            };

                                            let eb_chars = ending_base.chars().count();
                                            let max_tail = self.max_suffix_len
                                                .saturating_sub(eb_chars)
                                                .min(n.saturating_sub(content_end + 1));

                                            for tail_len in 0..=max_tail {
                                                let mut suf_key = ending_base.clone();
                                                for k in 0..tail_len {
                                                    suf_key.push(chars[content_end + 1 + k]);
                                                }
                                                if let Some(&suf_idx) = self.suffix_map.get(&suf_key) {
                                                    let suf_entry = &self.suffix_entries[suf_idx];
                                                    for analysis in &suf_entry.analyses {
                                                        let suf_cost = self.get_suffix_cost(
                                                            &suf_key, analysis,
                                                        );
                                                        let mut combined = morphemes.clone();
                                                        combined.extend(stem_morphs.iter().cloned());
                                                        for m in &analysis.morphemes {
                                                            combined.push((m.form.clone(), m.pos));
                                                        }
                                                        arcs.push(LatticeArc {
                                                            start: i,
                                                            end: content_end + 1 + tail_len,
                                                            morphemes: combined,
                                                            cost: word_cost + raw_stem_cost + suf_cost,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    }
                }
            }

            // Strategy A3: Jongseong split — content word with merged jongseong
            // e.g. "고친다" → split last char of prefix: "고친" → "고치" + ㄴ
            //       then lookup "고치" in dict (VV), "ㄴ다" in suffix codebook (EF)
            // This handles conjugated forms where the verb stem's final syllable
            // merges with a consonant-initial suffix (ㄴ, ㄹ, ㅂ, etc.)
            // A number + unit word does not absorb a particle or ending:
            // 2분 is 2 + 분, not 2부(part 2) + ㄴ.
            if !chars[i].is_ascii_digit() {
                // Try each possible prefix length ending at position j (j > i).
                // Include one-syllable stems such as 올→오+ㄹ and 볼→보+ㄹ.
                let max_prefix = (n - i).min(8); // content words rarely exceed 8 chars
                for prefix_len in 1..=max_prefix {
                    let j = i + prefix_len; // one past the last char of prefix
                    if j > n { break; }
                    let last_char = chars[j - 1];
                    if let Some((base_char, jamo)) = split_jongseong(last_char) {
                        // Build the dictionary lookup key with jongseong removed
                        let mut lookup: String = chars[i..j - 1].iter().collect();
                        lookup.push(base_char);

                        // Check if this exists as a content word in the FST
                        let lookup_matches = self.content_dict.lookup(&lookup);
                        for entry in &lookup_matches {
                            if entry.morphemes.is_empty() { continue; }
                            let first_pos = entry.morphemes[0].pos;
                            if !is_content_pos(first_pos) { continue; }

                            let freq = self.freq_from_score(entry.score);
                            let word_cost = self.get_word_cost(&lookup, first_pos, freq);
                            let morphemes: Vec<(String, Pos)> = entry.morphemes.iter()
                                .map(|m| (m.text.clone(), m.pos))
                                .collect();

                            // Build suffix starting with the split jamo + remaining chars
                            let remaining_after = n - j;
                            let max_suf_tail = self.max_suffix_len.saturating_sub(1).min(remaining_after);
                            // Fallback prefix syllable for ㅆ jongseong:
                            // suffix_codebook stores no `ㅆ`-prefixed entries, but
                            // it has `었X`/`았X` rich combinations (었거든/었으며…).
                            // Treat 갔/했/봤 etc. as `<base> + 었/았 + …` so EP+ending
                            // compounds beyond the per-eojeol cache are reachable.
                            let ss_fallback: Option<char> = if jamo == 'ㅆ' {
                                let code = base_char as u32;
                                if (0xAC00..=0xD7A3).contains(&code) {
                                    let vowel_idx = ((code - 0xAC00) % (21 * 28)) / 28;
                                    Some(if vowel_idx == 0 || vowel_idx == 8 { '았' } else { '었' })
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            for tail_len in 0..=max_suf_tail {
                                let mut variants: Vec<String> = Vec::with_capacity(2);
                                {
                                    let mut s = String::new();
                                    s.push(jamo);
                                    for k in 0..tail_len {
                                        s.push(chars[j + k]);
                                    }
                                    variants.push(s);
                                }
                                if let Some(syl) = ss_fallback {
                                    let mut s = syl.to_string();
                                    for k in 0..tail_len {
                                        s.push(chars[j + k]);
                                    }
                                    variants.push(s);
                                }
                                for suf_key in &variants {
                                    if let Some(&suf_idx) = self.suffix_map.get(suf_key) {
                                        let suf_entry = &self.suffix_entries[suf_idx];
                                        for analysis in &suf_entry.analyses {
                                            let suf_cost = self.get_suffix_cost(suf_key, analysis);
                                            let mut arc_cost = word_cost + suf_cost;
                                            if prefix_len == 1
                                                && jamo == 'ㄹ'
                                                && j < n
                                                && chars[j] == '만'
                                            {
                                                arc_cost -= 5.0;
                                            }
                                            let mut combined = morphemes.clone();
                                            for m in &analysis.morphemes {
                                                combined.push((m.form.clone(), m.pos));
                                            }
                                            arcs.push(LatticeArc {
                                                start: i,
                                                end: j + tail_len,
                                                morphemes: combined,
                                                cost: arc_cost,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Strategy A3v: Vowel-contraction uncontraction for multi-syllable
            // predicate stems. A3 (jongseong split) leaves the contracted vowel
            // intact (했→해, 렸→려), so the true stem (하, 리) is never looked up
            // and the eojeol collapses to an NNG span. Restore the stem vowel and
            // look up the merged stem:
            //   했 → 하 + 았   (X하다 past: 권했다 → 권하/VV + 았 + 다)
            //   ㅕ+ㅆ → ㅣ + 었 (렸→리, 쳤→치, 졌→지, 였→이: 비쳤다 → 비치/VV + 었 + 다)
            //   해 → 하 + 아 / ㅕ → ㅣ + 어 (present·연결형: 권해서→권하+아서, 비쳐서→비치+어서)
            // Dict-gated to VV/VA/VX so only real predicate lemmas fire. Present
            // forms (jongseong 0) are restricted to multi-syllable stems
            // (prefix_len>=2) to avoid single-char noise (해→하/VV, 펴→피/VV).
            {
                let max_prefix = (n - i).min(8);
                for prefix_len in 1..=max_prefix {
                    let j = i + prefix_len;
                    if j > n { break; }
                    let c = chars[j - 1] as u32;
                    if !(0xAC00..=0xD7A3).contains(&c) { continue; }
                    let off = c - 0xAC00;
                    let cho = off / (21 * 28);
                    let jung = (off % (21 * 28)) / 28;
                    let jong = off % 28;
                    // (restored stem syllable, ending base). 하 = ㅎ(18)+ㅏ(0); ㅕ(6)→ㅣ(20).
                    let restore: Option<(char, &str)> = if jong == 20 && jung == 1 && cho == 18 {
                        char::from_u32(0xAC00 + 18 * 21 * 28).map(|h| (h, "았")) // 했 → 하 + 았
                    } else if jong == 20 && jung == 6 {
                        char::from_u32(0xAC00 + cho * 21 * 28 + 20 * 28).map(|s| (s, "었")) // ㅕㅆ → ㅣ + 었
                    } else if jong == 0 && jung == 1 && cho == 18 && prefix_len >= 2 {
                        char::from_u32(0xAC00 + 18 * 21 * 28).map(|h| (h, "아")) // 해 → 하 + 아
                    } else if jong == 0 && jung == 6 && prefix_len >= 2 {
                        char::from_u32(0xAC00 + cho * 21 * 28 + 20 * 28).map(|s| (s, "어")) // ㅕ → ㅣ + 어
                    } else {
                        None
                    };
                    let Some((stem_syl, ending_base)) = restore else { continue };
                    let mut lookup: String = chars[i..j - 1].iter().collect();
                    lookup.push(stem_syl);
                    let lookup_matches = self.content_dict.lookup(&lookup);
                    for entry in &lookup_matches {
                        if entry.morphemes.is_empty() { continue; }
                        let first_pos = entry.morphemes[0].pos;
                        if !matches!(first_pos, Pos::VV | Pos::VA | Pos::VX) { continue; }
                        let freq = self.freq_from_score(entry.score);
                        let word_cost = self.get_word_cost(&lookup, first_pos, freq);
                        let morphemes: Vec<(String, Pos)> = entry.morphemes.iter()
                            .map(|m| (m.text.clone(), m.pos)).collect();
                        let remaining_after = n - j;
                        let max_suf_tail = self.max_suffix_len.saturating_sub(1).min(remaining_after);
                        for tail_len in 0..=max_suf_tail {
                            let mut suf_key = ending_base.to_string();
                            for k in 0..tail_len { suf_key.push(chars[j + k]); }
                            if let Some(&suf_idx) = self.suffix_map.get(&suf_key) {
                                let suf_entry = &self.suffix_entries[suf_idx];
                                for analysis in &suf_entry.analyses {
                                    let suf_cost = self.get_suffix_cost(&suf_key, analysis);
                                    let mut combined = morphemes.clone();
                                    for m in &analysis.morphemes {
                                        combined.push((m.form.clone(), m.pos));
                                    }
                                    arcs.push(LatticeArc {
                                        start: i,
                                        end: j + tail_len,
                                        morphemes: combined,
                                        cost: word_cost + suf_cost,
                                    });
                                }
                            }
                        }
                    }
                }
            }

            // Strategy A4: ㄹ-irregular drop reconstruction.
            // e.g. "무니" → 물/VV + 니/EC, "사세요" → 살/VV + 세요/EF
            // When stem ends with ㄹ jongseong followed by suffix starting
            // with ㄴ/ㅅ, the ㄹ is dropped in the surface form.
            // Reconstruct by adding ㄹ jongseong to the prefix's last open syllable.
            {
                let max_prefix = (n - i).min(8);
                for prefix_len in 1..=max_prefix {
                    let j = i + prefix_len;
                    if j >= n { break; }
                    let last_ch = chars[j - 1];
                    let code = last_ch as u32;
                    if !(0xAC00..=0xD7A3).contains(&code) { continue; }
                    let offset = code - 0xAC00;
                    if offset % 28 != 0 { continue; } // last syl already has jongseong
                    let with_rieul = char::from_u32(0xAC00 + offset + 8).unwrap();
                    let mut stem: String = chars[i..j - 1].iter().collect();
                    stem.push(with_rieul);
                    let entries = self.content_dict.lookup(&stem);
                    if entries.is_empty() { continue; }
                    let next_ch = chars[j];
                    let next_code = next_ch as u32;
                    if !(0xAC00..=0xD7A3).contains(&next_code) { continue; }
                    let next_cho = (next_code - 0xAC00) / (21 * 28);
                    // ㄹ-drop triggers: ㄴ (cho 2), ㅅ (cho 9)
                    if next_cho != 2 && next_cho != 9 { continue; }
                    // Skip if the prefix already has a verb/adj reading in dict —
                    // the regular path is preferred over ㄹ-restoration.
                    // e.g. "가니까" → 가/VV + 니까/EC, NOT 갈/VV + 니까/EC
                    let prefix_str: String = chars[i..j].iter().collect();
                    let prefix_has_verb = self
                        .content_dict
                        .lookup(&prefix_str)
                        .iter()
                        .any(|e| e.morphemes.first().map_or(false, |m|
                            matches!(m.pos, Pos::VV | Pos::VA | Pos::VX)));
                    if prefix_has_verb { continue; }
                    for entry in &entries {
                        if entry.morphemes.is_empty() { continue; }
                        let first_pos = entry.morphemes[0].pos;
                        if !matches!(first_pos, Pos::VV | Pos::VA | Pos::VX) { continue; }
                        let freq = self.freq_from_score(entry.score);
                        // Cost: same shape as multi-char content word over the full arc
                        // span (don't apply single_char_content_penalty for the dropped-ㄹ
                        // stem — its surface is 1 syl but the conjugated arc is multi-syl).
                        let raw_word_cost = if freq > 0 {
                            (self.max_freq / freq as f32).ln()
                        } else {
                            self.oov_penalty
                        };
                        let morphemes: Vec<(String, Pos)> = entry.morphemes.iter()
                            .map(|m| (m.text.clone(), m.pos))
                            .collect();
                        let max_suf = self.max_suffix_len.min(n - j);
                        const RIEUL_PENALTY: f32 = 0.0;
                        for suf_len in 1..=max_suf {
                            let suf_surface: String = chars[j..j + suf_len].iter().collect();
                            if let Some(&suf_idx) = self.suffix_map.get(&suf_surface) {
                                let suf_entry = &self.suffix_entries[suf_idx];
                                for analysis in &suf_entry.analyses {
                                    let suf_cost = self.get_suffix_cost(&suf_surface, analysis);
                                    let mut combined = morphemes.clone();
                                    for m in &analysis.morphemes {
                                        combined.push((m.form.clone(), m.pos));
                                    }
                                    let arc_char_len = (j + suf_len) - i;
                                    let length_credit = self.length_bonus
                                        * (arc_char_len.saturating_sub(1)) as f32;
                                    arcs.push(LatticeArc {
                                        start: i,
                                        end: j + suf_len,
                                        morphemes: combined,
                                        cost: raw_word_cost + suf_cost + RIEUL_PENALTY
                                            - length_credit,
                                    });
                                }
                            }
                        }
                    }
                }
            }

            // Strategy D: Typo correction via syllable substitution.
            // Only at positions where no content word arc starts (OOV recovery).
            // For each word span, substitute one syllable using typo rules,
            // then look up the corrected form in content dict and suffix codebook.
            // A digit starts the number token, not an unknown word: correcting the
            // unit after it invents a different word (3쌍 → 3상).
            {
                let has_content_arc = arcs.iter().any(|a| a.start == i
                    && a.morphemes.first().map_or(false, |(_, p)| is_content_pos(*p)));
                if !has_content_arc && !chars[i].is_ascii_digit() {
                    let max_typo = (n - i).min(6);
                    for word_len in 1..=max_typo {
                        let j = i + word_len;
                        if j > n { break; }
                        for syl_pos in 0..word_len {
                            let ch = chars[i + syl_pos];
                            let Some((cho, jung, jong)) = decompose_hangul(ch) else { continue };
                            // Collect typo variants for this syllable
                            let mut variants: Vec<char> = Vec::new();
                            for &(a, b) in TYPO_CHO {
                                if cho == a { if let Some(c) = compose_hangul(b, jung, jong) { variants.push(c); } }
                                else if cho == b { if let Some(c) = compose_hangul(a, jung, jong) { variants.push(c); } }
                            }
                            for &(a, b) in TYPO_JUNG {
                                if jung == a { if let Some(c) = compose_hangul(cho, b, jong) { variants.push(c); } }
                                else if jung == b { if let Some(c) = compose_hangul(cho, a, jong) { variants.push(c); } }
                            }
                            for &(a, b) in TYPO_JONG {
                                if jong == a { if let Some(c) = compose_hangul(cho, jung, b) { variants.push(c); } }
                                else if jong == b { if let Some(c) = compose_hangul(cho, jung, a) { variants.push(c); } }
                            }
                            for var_ch in variants {
                                let mut corrected = String::with_capacity(word_len * 3);
                                for k in 0..word_len {
                                    corrected.push(if k == syl_pos { var_ch } else { chars[i + k] });
                                }
                                // Try as content word via prefix search
                                let prefix_matches = self.content_dict.common_prefix_search(&corrected);
                                for (byte_len, entries) in &prefix_matches {
                                    let prefix_char_len = corrected[..*byte_len].chars().count();
                                    for entry in entries {
                                        if entry.morphemes.is_empty() { continue; }
                                        let first_pos = entry.morphemes[0].pos;
                                        if !is_content_pos(first_pos) { continue; }
                                        let freq = self.freq_from_score(entry.score);
                                        let prefix_str = &corrected[..*byte_len];
                                        let word_cost = self.get_word_cost(prefix_str, first_pos, freq);
                                        let morphemes: Vec<(String, Pos)> = entry.morphemes.iter()
                                            .map(|m| (m.text.clone(), m.pos)).collect();
                                        if prefix_char_len == word_len {
                                            // Full match: inject content word arc
                                            arcs.push(LatticeArc {
                                                start: i, end: j, morphemes, cost: word_cost + TYPO_PENALTY,
                                            });
                                        } else {
                                            // Partial match: try suffix for remainder
                                            let suf_key = &corrected[*byte_len..];
                                            if let Some(&si) = self.suffix_map.get(suf_key) {
                                                for analysis in &self.suffix_entries[si].analyses {
                                                    let sc = self.get_suffix_cost(suf_key, analysis);
                                                    let mut combined = morphemes.clone();
                                                    for m in &analysis.morphemes {
                                                        combined.push((m.form.clone(), m.pos));
                                                    }
                                                    arcs.push(LatticeArc {
                                                        start: i, end: j, morphemes: combined,
                                                        cost: word_cost + sc + TYPO_PENALTY,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                                // Try as suffix (handles "햇다"→"했다" in suffix codebook)
                                if let Some(&si) = self.suffix_map.get(&corrected) {
                                    let suf_entry = &self.suffix_entries[si];
                                    for analysis in &suf_entry.analyses {
                                        let sc = self.get_suffix_cost(&corrected, analysis);
                                        let morphemes: Vec<(String, Pos)> = analysis.morphemes.iter()
                                            .map(|m| (m.form.clone(), m.pos)).collect();
                                        arcs.push(LatticeArc {
                                            start: i, end: j, morphemes, cost: sc + TYPO_PENALTY,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Strategy B: Pure functional suffix standalone
            let max_suf = self.max_suffix_len.min(n - i);
            for suf_len in 1..=max_suf {
                let suf_surface: String = chars[i..i + suf_len].iter().collect();
                if let Some(&suf_idx) = self.suffix_map.get(&suf_surface) {
                    let suf_entry = &self.suffix_entries[suf_idx];
                    for analysis in &suf_entry.analyses {
                        if Self::is_pure_functional(&analysis.morphemes) {
                            let suf_cost = self.get_suffix_cost(&suf_surface, analysis);
                            let morphemes: Vec<(String, Pos)> = analysis.morphemes.iter()
                                .map(|m| (m.form.clone(), m.pos))
                                .collect();
                            arcs.push(LatticeArc {
                                start: i,
                                end: i + suf_len,
                                morphemes,
                                cost: suf_cost,
                            });
                        }
                    }
                }
            }

            // Strategy C: Contracted forms — content+functional from codebook
            // (codebook entries that start with content morpheme followed by functional)
            for suf_len in 1..=max_suf {
                let suf_surface: String = chars[i..i + suf_len].iter().collect();
                if let Some(&suf_idx) = self.suffix_map.get(&suf_surface) {
                    let suf_entry = &self.suffix_entries[suf_idx];
                    for analysis in &suf_entry.analyses {
                        if analysis.morphemes.len() >= 2
                            && !Self::is_pure_functional(&analysis.morphemes)
                            && !analysis.morphemes.iter().all(|m| is_content_pos(m.pos))
                        {
                            // Mixed content+functional. (Truncated codebook keys that
                            // would hallucinate a longer surface are already dropped at
                            // load — see suffix_analysis_stem_fits.)
                            let suf_cost = self.get_suffix_cost(&suf_surface, analysis);
                            let morphemes: Vec<(String, Pos)> = analysis.morphemes.iter()
                                .map(|m| (m.form.clone(), m.pos))
                                .collect();
                            arcs.push(LatticeArc {
                                start: i,
                                end: i + suf_len,
                                morphemes,
                                cost: suf_cost,
                            });
                        }
                    }
                }
            }
            if has_geyo && (i == 0 || !chars[i - 1].is_alphanumeric()) {
                let word = remaining.split(|c: char| !c.is_alphanumeric()).next().unwrap_or("");
                self.add_promise_arcs(word, i, first_arc, &mut arcs);
            }
        }
        arc_starts.push(arcs.len());
        self.add_adnominal_arcs(text, &chars, &char_to_byte, &arc_starts, &mut arcs);

        // Inject VCP+EF arcs for "입니다/입니까" patterns.
        // These high-frequency endings often lose to dictionary entries like 진입/NNG.
        let text_chars: &[char] = &chars;
        for i in 0..n {
            if i + 3 <= n {
                let three: String = text_chars[i..i + 3].iter().collect();
                if three == "입니다" || three == "입니까" {
                    let ef = if three == "입니다" { "ㅂ니다" } else { "ㅂ니까" };
                    arcs.push(LatticeArc {
                        start: i,
                        end: i + 3,
                        morphemes: vec![
                            ("이".to_string(), Pos::VCP),
                            (ef.to_string(), Pos::EF),
                        ],
                        cost: -1.0, // negative cost to strongly favor VCP+EF
                    });
                }
            }
        }

        // SF-aware EF injection: for arcs ending just before a SF character,
        // if the last morpheme is EC, add a sibling arc with EF instead.
        // This lets Viterbi choose EF when trigram context supports it,
        // compensating for EC's structural frequency advantage in the codebook.
        // Also treat the position right after the last non-whitespace character
        // as a sentence-end so colloquial inputs without final punctuation
        // (배고파 / 졸려 / 다 끝났어) still get an EF candidate.
        {
            // Include SF punctuation and compatibility jamo (ㄱ-ㅣ, U+3131-U+3163)
            // Trailing jamo like ㅋ/ㅠ/ㅜ signal sentence-end in informal text.
            let mut sf_positions: Vec<usize> = chars.iter().enumerate()
                .filter(|(_, &c)| matches!(c, '.' | '!' | '?' | '…')
                    || (c >= '\u{3131}' && c <= '\u{3163}'))
                .map(|(i, _)| i)
                .collect();
            if let Some(last_non_ws) = chars.iter().rposition(|&c| !c.is_whitespace()) {
                let eos_pos = last_non_ws + 1;
                if !sf_positions.contains(&eos_pos) {
                    sf_positions.push(eos_pos);
                }
            }

            if !sf_positions.is_empty() {
                let last_non_ws = chars.iter().rposition(|&c| !c.is_whitespace());
                let mut ef_arcs: Vec<LatticeArc> = Vec::new();
                for arc in arcs.iter() {
                    if let Some(last) = arc.morphemes.last() {
                        if last.1 == Pos::EC && sf_positions.contains(&arc.end) {
                            // The implicit EOS sentinel (last_non_ws + 1) is added
                            // for inputs without final punctuation. Restrict that
                            // promotion to single-vowel endings (어/아) to avoid
                            // turning connective endings like 는데/지만/면 into EF.
                            let is_implicit_eos = last_non_ws.map_or(false, |p| arc.end == p + 1)
                                && !chars.get(arc.end).map_or(false, |&c|
                                    matches!(c, '.' | '!' | '?' | '…')
                                        || (c >= '\u{3131}' && c <= '\u{3163}'));
                            if is_implicit_eos && !matches!(last.0.as_str(), "어" | "아") {
                                continue;
                            }
                            let mut new_morphemes = arc.morphemes.clone();
                            new_morphemes.last_mut().unwrap().1 = Pos::EF;
                            ef_arcs.push(LatticeArc {
                                start: arc.start,
                                end: arc.end,
                                morphemes: new_morphemes,
                                cost: arc.cost - 0.5,
                            });
                        }
                    }
                }
                arcs.extend(ef_arcs);
            }
        }

        // Eojeol-level NNG span arcs for OOV recovery.
        // For each whitespace-delimited eojeol of 3–7 pure-Hangul syllables,
        // inject a single NNG arc spanning the whole eojeol.
        // Cost formula: oov_penalty * 1.2 * sqrt(n)
        // This ensures well-analyzed eojeols (됐다=8.11, 봤다=7.42) retain their
        // decomposition while truly OOV eojeols (탕후루~35) use the span arc.
        //
        // Guard: skip span arc when the eojeol contains ETM+의존명사 substrings
        // (만한/만하/는데/한데/을만/뿐이/수있/것같/것이). These patterns signal a
        // well-defined decomposition (e.g. 갈만한데 = 가+ㄹ+만+하+ㄴ+데) that would
        // otherwise lose to the single-NNG span due to 종성분리 cost accumulation.
        // 어줘 covers VV+어/EC+주/VX+어/EF (틀어줘/보여줘/맡겨줘 …).
        {
            const SPAN_FACTOR: f32 = 2.8;
            const SPAN_MIN_LEN: usize = 3;
            const SPAN_MAX_LEN: usize = 7;
            const GUARD_SUBS: [&str; 29] = [
                "만한", "만하", "만해", "는데", "한데", "을만", "뿐이", "수있", "것같", "것이",
                "어줘", "오너",
                // VV/VA + 어미 패턴: 통째 NNG 차단 (예: 뒤척이다가/뒤척였다 → VV+다가/었다)
                "이다가", "이며", "이라고", "이라는", "이지만", "였다",
                // 축약형 패턴: 건데(=것이ㄴ데), 거야(=것이야), 텐데(=터이ㄴ데)
                "건데", "거야", "텐데", "거예",
                // VV+VX+EF: 봐/줘+요/라 통째 NNG 차단
                "봐라", "줘라", "봐봐", "줘줘", "봐요", "줘요",
                // VV+ㄹ래/EF: 래요 (갈래요, 올래요 etc.)
                "래요",
            ];
            let mut ej_start = 0;
            while ej_start < n {
                if chars[ej_start].is_whitespace() {
                    ej_start += 1;
                    continue;
                }
                let mut ej_end = ej_start;
                while ej_end < n && !chars[ej_end].is_whitespace() {
                    ej_end += 1;
                }
                let ej_len = ej_end - ej_start;
                if ej_len >= SPAN_MIN_LEN && ej_len <= SPAN_MAX_LEN {
                    let all_hangul = chars[ej_start..ej_end]
                        .iter()
                        .all(|&c| ('\u{AC00}'..='\u{D7A3}').contains(&c));
                    if all_hangul {
                        let surface: String = chars[ej_start..ej_end].iter().collect();
                        if GUARD_SUBS.iter().any(|g| surface.contains(g)) {
                            ej_start = ej_end;
                            continue;
                        }
                        let span_cost = self.oov_penalty * SPAN_FACTOR * (ej_len as f32).sqrt();
                        arcs.push(LatticeArc {
                            start: ej_start,
                            end: ej_end,
                            morphemes: vec![(surface, Pos::NNG)],
                            cost: span_cost,
                        });
                    }
                }
                ej_start = ej_end;
            }
        }

        // 사용자 사전 주입 — 사전/코드북 아크와 같은 비용 척도로 경쟁시킨다.
        // OOV fallback보다 앞에 둬서 사용자 단어 시작 위치가 has_arc로 잡히게 한다.
        if !self.user_dict.is_empty() {
            let mut buf = String::new();
            for start in 0..n {
                if chars[start].is_whitespace() {
                    continue;
                }
                let max_len = self.user_dict_max_chars.min(n - start);
                buf.clear();
                for l in 0..max_len {
                    let c = chars[start + l];
                    if c.is_whitespace() {
                        break; // 사용자 단어는 어절 경계를 넘지 않는다
                    }
                    buf.push(c);
                    if let Some(&(pos, freq)) = self.user_dict.get(&buf) {
                        arcs.push(LatticeArc {
                            start,
                            end: start + l + 1,
                            morphemes: vec![(buf.clone(), pos)],
                            cost: self.get_word_cost(&buf, pos, freq),
                        });
                    }
                }
            }
        }

        // OOV fallback: single-character arcs for uncovered positions
        // Check which positions have at least one arc starting there
        let mut has_arc = vec![false; n];
        for arc in &arcs {
            has_arc[arc.start] = true;
        }
        for i in 0..n {
            if !has_arc[i] && !chars[i].is_whitespace() {
                let pos = classify_oov_char(chars[i]);
                let surface = chars[i].to_string();
                arcs.push(LatticeArc {
                    start: i,
                    end: i + 1,
                    morphemes: vec![(surface, pos)],
                    cost: self.oov_penalty,
                });
            }
        }

        Self::dedup_arcs(&mut arcs);
        arcs
    }

    /// 같은 span에 같은 형태소열을 만드는 아크가 사전·코드북·재구성 전략에서
    /// 각각 생성돼 실측 9%가 완전 중복이었다. 비용이 높은 쪽은 토큰이 동일해
    /// 최종 dedup에서 어차피 탈락하면서 N-best 슬롯만 소비하므로, 최소 비용
    /// 하나만 남긴다(등장 순서는 보존 — DP 순회 순서가 tie-break에 영향).
    fn dedup_arcs(arcs: &mut Vec<LatticeArc>) {
        if arcs.len() < 2 {
            return;
        }
        // 형태소 표면 전체를 해싱하지 않는다 — POS열·길이만으로 버킷을 나눈 뒤
        // 실제 동일성은 아래에서 `==`로 확인하므로 충돌해도 정확하다.
        fn morph_hash(morphemes: &[(String, Pos)]) -> u64 {
            let mut h: u64 = 0xCBF2_9CE4_8422_2325;
            for (form, pos) in morphemes {
                h = (h ^ *pos as u64).wrapping_mul(0x0000_0100_0000_01B3);
                h = (h ^ form.len() as u64).wrapping_mul(0x0000_0100_0000_01B3);
            }
            h
        }
        let mut best: HashMap<(u32, u32, u64), usize> = HashMap::default();
        let mut keep = vec![true; arcs.len()];
        for i in 0..arcs.len() {
            let key = (
                arcs[i].start as u32,
                arcs[i].end as u32,
                morph_hash(&arcs[i].morphemes),
            );
            if let Some(&j) = best.get(&key) {
                // 해시 충돌 방어: 형태소열이 실제로 같을 때만 병합.
                if arcs[j].morphemes == arcs[i].morphemes {
                    // 비용·위치를 손대지 않고 열등한 쪽만 버린다 — 살아남는 아크는
                    // 원래 인덱스·비용 그대로라 DP 순회 순서 교란이 없다.
                    let loser = if arcs[i].cost < arcs[j].cost { j } else { i };
                    keep[loser] = false;
                    if loser == j {
                        best.insert(key, i);
                    }
                    continue;
                }
            }
            best.insert(key, i);
        }
        let mut idx = 0;
        arcs.retain(|_| {
            let k = keep[idx];
            idx += 1;
            k
        });
    }

    // -----------------------------------------------------------------------
    // Viterbi decoding
    // -----------------------------------------------------------------------

    fn viterbi(&self, text: &str, arcs: &[LatticeArc]) -> (Vec<Token>, f32) {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        if n == 0 {
            return (Vec::new(), 0.0);
        }

        // Group arcs by their end position for efficient lookup
        let mut arcs_ending_at: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (idx, arc) in arcs.iter().enumerate() {
            arcs_ending_at[arc.end].push(idx);
        }

        // DP states: dp[position] maps (prev_pos, prev_prev_pos) -> (cost, backpointer)
        let mut dp: Vec<HashMap<(u8, u8), (f32, Option<Backpointer>)>> = Vec::with_capacity(n + 1);
        for _ in 0..=n {
            dp.push(HashMap::default());
        }

        // Initial state at position 0
        dp[0].insert((BOS, BOS), (0.0, None));

        // Forward pass
        for pos in 0..=n {
            // Process all arcs ending at this position FIRST
            // (arcs may end at a space position, e.g., "나는" ends where space is)
            for &arc_idx in &arcs_ending_at[pos] {
                let arc = &arcs[arc_idx];
                // Last morpheme POS of this arc determines new state
                let last_pos = arc.morphemes.last().map(|(_, p)| *p as u8).unwrap_or(BOS);

                // Word-bigram lookup depends only on the arc's first morpheme,
                // so hoist the (hashed) map lookup out of the per-state loop.
                let first_pos = arc.morphemes.first().map(|(_, p)| *p as u8).unwrap_or(BOS);
                let wb_entries = self.word_bigrams.get(arc.morphemes[0].0.as_str());

                // Look at all states at arc.start
                let start_states: Vec<((u8, u8), f32)> = dp[arc.start].iter()
                    .map(|(&state, &(cost, _))| (state, cost))
                    .collect();

                for ((prev_pos, prev_prev_pos), prev_cost) in start_states {
                    // Transition cost: trigram(prev_prev_pos, prev_pos, first_morpheme_pos)
                    let transition_cost = self.get_trigram_cost(prev_prev_pos, prev_pos, first_pos);

                    // Word-bigram bonus: context-dependent cost adjustment
                    let wb_bonus = wb_entries.map_or(0.0, |entries| {
                        entries.iter()
                            .find(|&&(pp, tp, _)| pp == prev_pos && tp == first_pos)
                            .map_or(0.0, |&(_, _, b)| b)
                    });

                    // Internal morpheme transitions (if arc has multiple morphemes)
                    let mut internal_cost = 0.0;
                    if arc.morphemes.len() > 1 {
                        let mut pp = prev_prev_pos;
                        let mut p = prev_pos;
                        for (mi, (_, mpos)) in arc.morphemes.iter().enumerate() {
                            if mi == 0 {
                                pp = prev_pos;
                                p = *mpos as u8;
                            } else {
                                internal_cost += self.get_trigram_cost(pp, p, *mpos as u8);
                                pp = p;
                                p = *mpos as u8;
                            }
                        }
                    }

                    let total_cost = prev_cost + arc.cost + transition_cost + internal_cost + wb_bonus;

                    // New state: (last_pos, second_to_last_pos)
                    let new_prev_prev = if arc.morphemes.len() >= 2 {
                        arc.morphemes[arc.morphemes.len() - 2].1 as u8
                    } else {
                        prev_pos
                    };
                    let new_state = (last_pos, new_prev_prev);

                    let entry = dp[pos].entry(new_state).or_insert((f32::INFINITY, None));
                    if total_cost < entry.0 {
                        *entry = (total_cost, Some(Backpointer {
                            prev_pos: arc.start as u32,
                            prev_state: (prev_pos, prev_prev_pos),
                            arc_idx: arc_idx as u32,
                            prev_rank: 0,
                        }));
                    }
                }
            }

            // Space pass-through: propagate states across whitespace
            if pos < n && chars[pos].is_whitespace() {
                let states: Vec<((u8, u8), f32)> = dp[pos].iter()
                    .map(|(&state, &(cost, _))| (state, cost))
                    .collect();
                for (state, cost) in states {
                    let entry = dp[pos + 1].entry(state).or_insert((f32::INFINITY, None));
                    if cost < entry.0 {
                        *entry = (cost, Some(Backpointer {
                            prev_pos: pos as u32,
                            prev_state: state,
                            arc_idx: NO_ARC,
                            prev_rank: 0,
                        }));
                    }
                }
            }
        }

        // Find best final state
        let final_states = &dp[n];
        if final_states.is_empty() {
            // Fallback: try to find best state at any position
            return self.fallback_tokenize(text);
        }

        let mut best_cost = f32::INFINITY;
        let mut best_state: (u8, u8) = (BOS, BOS);
        for (&state, &(cost, _)) in final_states {
            // Add EOS transition cost
            let eos_cost = self.get_trigram_cost(state.1, state.0, BOS);
            let total = cost + eos_cost;
            if total < best_cost {
                best_cost = total;
                best_state = state;
            }
        }

        // Backtrack
        let mut path_arcs: Vec<usize> = Vec::new();
        let mut cur_pos = n;
        let mut cur_state = best_state;

        loop {
            let bp = match dp[cur_pos].get(&cur_state) {
                Some((_, Some(bp))) => bp.clone(),
                _ => break,
            };
            if bp.arc_idx != NO_ARC {
                path_arcs.push(bp.arc_idx as usize);
            }
            cur_pos = bp.prev_pos as usize;
            cur_state = bp.prev_state;
            if cur_pos == 0 && cur_state == (BOS, BOS) {
                break;
            }
        }

        path_arcs.reverse();

        // Build tokens from path
        let mut tokens = Vec::new();
        // Build char-to-byte offset map
        let mut char_to_byte = Vec::with_capacity(n + 1);
        let mut byte_off = 0;
        for ch in &chars {
            char_to_byte.push(byte_off);
            byte_off += ch.len_utf8();
        }
        char_to_byte.push(byte_off);

        for &arc_idx in &path_arcs {
            let arc = &arcs[arc_idx];
            for (form, pos) in &arc.morphemes {
                tokens.push(Token {
                    text: normalize_jamo(form),
                    pos: *pos,
                    start: arc.start,
                    end: arc.end,
                    score: None,
                });
            }
        }

        // Post-process: merge consecutive single-char SL/SN tokens
        let mut tokens = Self::merge_sl_sn_tokens(tokens);

        // Post-process: convert 었→았 based on preceding vowel (ㅏ=0, ㅗ=8)
        for i in 1..tokens.len() {
            if tokens[i].pos == Pos::EP && (tokens[i].text == "었" || tokens[i].text == "었었") {
                let prev_text = &tokens[i - 1].text;
                if let Some(last_char) = prev_text.chars().last() {
                    let code = last_char as u32;
                    if code >= 0xAC00 && code <= 0xD7A3 {
                        let vowel = ((code - 0xAC00) % (21 * 28)) / 28;
                        if vowel == 0 || vowel == 8 {
                            if tokens[i].text == "었" {
                                tokens[i].text = "았".to_string();
                            } else {
                                tokens[i].text = "았었".to_string();
                            }
                        }
                    }
                }
            }

            // Convert 어→아 for EC/EF endings based on preceding vowel harmony
            // BUT skip if preceding token is EP (after 았/었, EC/EF is always 어)
            if (tokens[i].pos == Pos::EC || tokens[i].pos == Pos::EF)
                && tokens[i].text.starts_with("어")
            {
                if tokens[i - 1].pos == Pos::EP {
                    continue;
                }
                if is_pieup_irregular_keeps_eo(&tokens[i - 1], &chars) {
                    continue;
                }
                let prev_text = &tokens[i - 1].text;
                if let Some(last_char) = prev_text.chars().last() {
                    let code = last_char as u32;
                    if code >= 0xAC00 && code <= 0xD7A3 {
                        let vowel = ((code - 0xAC00) % (21 * 28)) / 28;
                        if vowel == 0 || vowel == 8 {
                            tokens[i].text = tokens[i].text.replacen("어", "아", 1);
                        }
                    }
                }
            }

            // After EP, normalize 아→어 for EC/EF (았어, 었어 — always 어)
            if (tokens[i].pos == Pos::EC || tokens[i].pos == Pos::EF)
                && tokens[i - 1].pos == Pos::EP
                && tokens[i].text.starts_with("아")
            {
                tokens[i].text = tokens[i].text.replacen("아", "어", 1);
            }
        }

        // Post-process: minimal — NIKL trigram handles most disambiguation
        Self::fix_xsv_xsa(&mut tokens);
        Self::merge_ec_ef_vowel(&mut tokens);

        (tokens, best_cost)
    }

    /// N-best Viterbi decoding. Returns top `top_k` distinct paths sorted by cost.
    fn viterbi_nbest(&self, text: &str, arcs: &[LatticeArc], top_k: usize) -> Vec<(Vec<Token>, f32)> {
        self.viterbi_nbest_paths(text, arcs, top_k).into_iter()
            .map(|(tokens, cost, _)| (tokens, cost)).collect()
    }

    /// `viterbi_nbest`와 같고, 각 결과를 만든 아크 인덱스 열도 돌려준다(fallback은 빈 열).
    fn viterbi_nbest_paths(&self, text: &str, arcs: &[LatticeArc], top_k: usize)
        -> Vec<(Vec<Token>, f32, Vec<usize>)> {
        // Backpointer::prev_rank가 u16이라 비현실적으로 큰 k에서 wrap하지 않도록 상한.
        let top_k = top_k.min(u16::MAX as usize);
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        if n == 0 {
            return vec![(Vec::new(), 0.0, Vec::new())];
        }

        let mut arcs_ending_at: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (idx, arc) in arcs.iter().enumerate() {
            arcs_ending_at[arc.end].push(idx);
        }

        // DP: 상태 → arena 슬롯 인덱스. 각 슬롯은 stride=top_k+1 고정 구간에
        // (cost, backpointer)를 비용 오름차순으로 최대 top_k개 유지.
        // 상태별 소형 Vec 할당을 없애고 문장당 큰 버퍼 2개로 대체.
        // byte-identical 보존: HashMap 키 삽입 순서·용량 성장이 기존과 동일해
        // 순회 순서가 유지되고, 삽입/truncate 시맨틱도 Vec::insert+pop과 동일.
        let stride = top_k + 1;
        let dummy = (f32::INFINITY, Backpointer {
            prev_pos: 0, prev_state: (BOS, BOS), arc_idx: NO_ARC, prev_rank: 0,
        });
        let mut dp: Vec<HashMap<(u8, u8), u32>> = Vec::with_capacity(n + 1);
        for _ in 0..=n {
            dp.push(HashMap::default());
        }
        let mut arena: Vec<(f32, Backpointer)> = Vec::new();
        let mut lens: Vec<u32> = Vec::new();

        arena.resize(stride, dummy);
        lens.push(1);
        arena[0] = (0.0, Backpointer {
            prev_pos: 0, prev_state: (BOS, BOS), arc_idx: NO_ARC, prev_rank: 0,
        });
        dp[0].insert((BOS, BOS), 0u32);

        for pos in 0..=n {
            // dp[arc.start](읽기)와 dp[pos](쓰기)를 무할당으로 동시 접근.
            // arc.start < pos 불변이므로 split이 항상 성립.
            {
                let (head, tail) = dp.split_at_mut(pos);
                let dst = &mut tail[0];
                for &arc_idx in &arcs_ending_at[pos] {
                    let arc = &arcs[arc_idx];
                    let last_pos = arc.morphemes.last().map(|(_, p)| *p as u8).unwrap_or(BOS);

                    // Word-bigram lookup depends only on the arc's first morpheme,
                    // so hoist the (hashed) map lookup out of the per-state loop.
                    let first_pos = arc.morphemes.first().map(|(_, p)| *p as u8).unwrap_or(BOS);
                    let wb_entries = self.word_bigrams.get(arc.morphemes[0].0.as_str());

                    for (&(prev_pos_tag, prev_prev_pos), &src_slot) in head[arc.start].iter() {
                        // transition/wb/internal은 rank와 무관 — state당 1회만 계산
                        let transition_cost = self.get_trigram_cost(prev_prev_pos, prev_pos_tag, first_pos);
                        let wb_bonus = wb_entries.map_or(0.0, |entries| {
                            entries.iter()
                                .find(|&&(pp, tp, _)| pp == prev_pos_tag && tp == first_pos)
                                .map_or(0.0, |&(_, _, b)| b)
                        });

                        let mut internal_cost = 0.0;
                        if arc.morphemes.len() > 1 {
                            let mut pp = prev_prev_pos;
                            let mut p = prev_pos_tag;
                            for (mi, (_, mpos)) in arc.morphemes.iter().enumerate() {
                                if mi == 0 {
                                    pp = prev_pos_tag;
                                    p = *mpos as u8;
                                } else {
                                    internal_cost += self.get_trigram_cost(pp, p, *mpos as u8);
                                    pp = p;
                                    p = *mpos as u8;
                                }
                            }
                        }

                        let new_prev_prev = if arc.morphemes.len() >= 2 {
                            arc.morphemes[arc.morphemes.len() - 2].1 as u8
                        } else {
                            prev_pos_tag
                        };
                        let new_state = (last_pos, new_prev_prev);
                        let dst_slot = *dst.entry(new_state).or_insert_with(|| {
                            let slot = lens.len() as u32;
                            lens.push(0);
                            arena.resize(arena.len() + stride, dummy);
                            slot
                        }) as usize;
                        let src_off = src_slot as usize * stride;
                        let src_len = lens[src_slot as usize] as usize;
                        let dst_off = dst_slot * stride;

                        for rank in 0..src_len {
                            let prev_cost = arena[src_off + rank].0;
                            // f32 합산 순서는 기존 코드와 동일하게 유지 (byte-identical)
                            let total_cost = prev_cost + arc.cost + transition_cost + internal_cost + wb_bonus;
                            let len = lens[dst_slot] as usize;
                            if len >= top_k && total_cost >= arena[dst_off + len - 1].0 {
                                // src rank는 비용 오름차순이므로 이후 rank도 전부 실패
                                break;
                            }
                            let ins = arena[dst_off..dst_off + len].partition_point(|&(c, _)| c < total_cost);
                            // total_cost는 rank에 대해 오름차순이라 맨 뒤 삽입이 흔하다.
                            // 그때 copy_within은 빈 범위인데도 memmove를 호출하므로 건너뛴다.
                            if ins < len {
                                arena.copy_within(dst_off + ins..dst_off + len, dst_off + ins + 1);
                            }
                            arena[dst_off + ins] = (total_cost, Backpointer {
                                prev_pos: arc.start as u32,
                                prev_state: (prev_pos_tag, prev_prev_pos),
                                arc_idx: arc_idx as u32,
                                prev_rank: rank as u16,
                            });
                            lens[dst_slot] = core::cmp::min(len + 1, top_k) as u32;
                        }
                    }
                }
            }

            // Space pass-through
            if pos < n && chars[pos].is_whitespace() {
                let (head, tail) = dp.split_at_mut(pos + 1);
                let src = &head[pos];
                let dst = &mut tail[0];
                for (&state, &src_slot) in src.iter() {
                    let dst_slot = *dst.entry(state).or_insert_with(|| {
                        let slot = lens.len() as u32;
                        lens.push(0);
                        arena.resize(arena.len() + stride, dummy);
                        slot
                    }) as usize;
                    let src_off = src_slot as usize * stride;
                    let src_len = lens[src_slot as usize] as usize;
                    let dst_off = dst_slot * stride;

                    for rank in 0..src_len {
                        let cost = arena[src_off + rank].0;
                        let len = lens[dst_slot] as usize;
                        if len >= top_k && cost >= arena[dst_off + len - 1].0 {
                            break;
                        }
                        let ins = arena[dst_off..dst_off + len].partition_point(|&(c, _)| c < cost);
                        if ins < len {
                            arena.copy_within(dst_off + ins..dst_off + len, dst_off + ins + 1);
                        }
                        arena[dst_off + ins] = (cost, Backpointer {
                            prev_pos: pos as u32, prev_state: state, arc_idx: NO_ARC,
                            prev_rank: rank as u16,
                        });
                        lens[dst_slot] = core::cmp::min(len + 1, top_k) as u32;
                    }
                }
            }
        }

        // Collect global top-N from final states
        let final_states = &dp[n];
        if final_states.is_empty() {
            let (tokens, cost) = self.fallback_tokenize(text);
            return vec![(tokens, cost, Vec::new())];
        }

        let mut candidates: Vec<(f32, (u8, u8), usize)> = Vec::new();
        for (&state, &slot) in final_states {
            let eos_cost = self.get_trigram_cost(state.1, state.0, BOS);
            let off = slot as usize * stride;
            for rank in 0..lens[slot as usize] as usize {
                candidates.push((arena[off + rank].0 + eos_cost, state, rank));
            }
        }
        candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        candidates.truncate(top_k * 2); // collect extra for dedup

        // Build char-to-byte map
        let mut char_to_byte = Vec::with_capacity(n + 1);
        let mut byte_off = 0usize;
        for ch in &chars {
            char_to_byte.push(byte_off);
            byte_off += ch.len_utf8();
        }
        char_to_byte.push(byte_off);

        let mut results = Vec::new();
        for &(total_cost, start_state, start_rank) in &candidates {
            if results.len() >= top_k { break; }

            let mut path_arcs: Vec<usize> = Vec::new();
            let mut cur_pos = n;
            let mut cur_state = start_state;
            let mut cur_rank = start_rank;

            loop {
                if cur_pos == 0 && cur_state == (BOS, BOS) { break; }
                let bp = match dp[cur_pos].get(&cur_state) {
                    Some(&slot) if cur_rank < lens[slot as usize] as usize => {
                        arena[slot as usize * stride + cur_rank].1
                    }
                    _ => break,
                };
                if bp.arc_idx != NO_ARC {
                    path_arcs.push(bp.arc_idx as usize);
                }
                cur_pos = bp.prev_pos as usize;
                cur_state = bp.prev_state;
                cur_rank = bp.prev_rank as usize;
            }
            path_arcs.reverse();

            let tokens = Self::path_tokens(arcs, &path_arcs, &chars);

            // Dedup: skip if identical to a previous result
            let dominated = results.iter().any(|(prev_tokens, _, _): &(Vec<Token>, f32, Vec<usize>)| {
                prev_tokens.len() == tokens.len()
                    && prev_tokens.iter().zip(tokens.iter()).all(|(a, b)| a.text == b.text && a.pos == b.pos)
            });
            if !dominated {
                results.push((tokens, total_cost, path_arcs));
            }
        }

        if results.is_empty() {
            let (tokens, cost) = self.fallback_tokenize(text);
            results.push((tokens, cost, Vec::new()));
        }
        results
    }

    /// 아크 경로 → 원시 토큰 (N-best 역추적과 같은 인라인 정규화 포함).
    fn path_tokens(arcs: &[LatticeArc], path_arcs: &[usize], chars: &[char]) -> Vec<Token> {
        // Build tokens
        let mut tokens = Vec::new();
        for &ai in path_arcs {
            let arc = &arcs[ai];
            for (form, pos) in &arc.morphemes {
                tokens.push(Token {
                    text: normalize_jamo(form), pos: *pos,
                    start: arc.start, end: arc.end, score: None,
                });
            }
        }

        // Inline post-processing (same as viterbi)
        let mut tokens = Self::merge_sl_sn_tokens(tokens);
        for i in 1..tokens.len() {
            if tokens[i].pos == Pos::EP && (tokens[i].text == "었" || tokens[i].text == "었었") {
                if let Some(last_char) = tokens[i - 1].text.chars().last() {
                    let code = last_char as u32;
                    if code >= 0xAC00 && code <= 0xD7A3 {
                        let vowel = ((code - 0xAC00) % (21 * 28)) / 28;
                        if vowel == 0 || vowel == 8 {
                            tokens[i].text = if tokens[i].text == "었" { "았".to_string() } else { "았었".to_string() };
                        }
                    }
                }
            }
            if (tokens[i].pos == Pos::EC || tokens[i].pos == Pos::EF) && tokens[i].text.starts_with("어") {
                if tokens[i - 1].pos == Pos::EP {
                    continue;
                }
                if is_pieup_irregular_keeps_eo(&tokens[i - 1], &chars) {
                    continue;
                }
                if let Some(last_char) = tokens[i - 1].text.chars().last() {
                    let code = last_char as u32;
                    if code >= 0xAC00 && code <= 0xD7A3 {
                        let vowel = ((code - 0xAC00) % (21 * 28)) / 28;
                        if vowel == 0 || vowel == 8 {
                            tokens[i].text = tokens[i].text.replacen("어", "아", 1);
                        }
                    }
                }
            }
            if (tokens[i].pos == Pos::EC || tokens[i].pos == Pos::EF)
                && tokens[i - 1].pos == Pos::EP
                && tokens[i].text.starts_with("아")
            {
                tokens[i].text = tokens[i].text.replacen("아", "어", 1);
            }
        }
        Self::fix_xsv_xsa(&mut tokens);
        Self::merge_ec_ef_vowel(&mut tokens);
        tokens
    }

    /// Merge vowel EC + EF into a single EF when the EC is 어/아 and the
    /// following morpheme is EF. e.g. 어/EC + 라/EF → 어라/EF.
    /// This corrects Viterbi paths that split contracted vowel endings.
    fn merge_ec_ef_vowel(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i + 1 < tokens.len() {
            if tokens[i].pos == Pos::EC
                && (tokens[i].text == "어" || tokens[i].text == "아")
                && tokens[i].start == tokens[i + 1].start
                && tokens[i + 1].pos == Pos::EF
            {
                // Merge: 어/EC + 라/EF → 어라/EF
                let merged_text = format!("{}{}", tokens[i].text, tokens[i + 1].text);
                tokens[i + 1].text = merged_text;
                tokens.remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Fix JKB → JC for 과/와/이랑/랑/하고 connecting nouns.
    /// Be conservative: only convert when clearly listing nouns, not with verbs nearby.
    fn fix_jc_jkb(tokens: &mut [Token]) {
        if tokens.len() < 3 {
            return;
        }
        for i in 1..tokens.len() - 1 {
            if tokens[i].pos != Pos::JKB {
                continue;
            }
            let form = tokens[i].text.as_str();
            if form != "과" && form != "와" && form != "이랑" && form != "랑" && form != "하고" {
                continue;
            }
            let prev_pos = tokens[i - 1].pos;
            let preceded_by_noun = matches!(
                prev_pos,
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP | Pos::SN | Pos::SL
            );
            if !preceded_by_noun {
                continue;
            }
            // Must be directly followed by a noun (not verb stem, not MM)
            let next_pos = tokens[i + 1].pos;
            let followed_by_noun = matches!(
                next_pos,
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP | Pos::SN | Pos::SL
            );
            if followed_by_noun {
                // Extra check: if the noun after is followed by a verb (VV/VA/VX),
                // it might be JKB ("A과 B를 하다" → A과 is still JC).
                // Only skip if next noun has JKB/JKO after it (comitative pattern).
                tokens[i].pos = Pos::JC;
            }
        }
    }

    /// Fix XSV/XSA: 하/되 after NNG → XSV or XSA based on context.
    /// Uses following morpheme patterns to disambiguate:
    ///   + 는/ETM → XSV (VA can't take 는 for present adnominal)
    ///   + ㄴ/ETM → XSA (VA present adnominal: 피곤한)
    ///   + 게/EC  → XSA (VA adverbial: 피곤하게)
    ///   + default → XSV
    fn fix_xsv_xsa(tokens: &mut [Token]) {
        if tokens.len() < 2 {
            return;
        }
        for i in 1..tokens.len() {
            let prev_pos = tokens[i - 1].pos;
            let form = tokens[i].text.as_str();
            if prev_pos == Pos::NNG {
                if tokens[i].pos == Pos::VV && (form == "하" || form == "되" || form == "시키") {
                    tokens[i].pos = Pos::XSV;
                } else if tokens[i].pos == Pos::VA && form == "하" {
                    tokens[i].pos = Pos::XSA;
                }
            } else if prev_pos == Pos::XR {
                // XR roots (조용/깨끗/공평 …) + 하 always derive adjectives → XSA
                if (tokens[i].pos == Pos::VV || tokens[i].pos == Pos::VA) && form == "하" {
                    tokens[i].pos = Pos::XSA;
                }
            }
        }
        Self::apply_adj_root_xsa(tokens);
    }

    /// Fix VV/VA → VX for auxiliary verbs after EC (connective endings).
    fn fix_vx(tokens: &mut [Token]) {
        Self::fix_gajigo_after_ef(tokens);
        for i in 1..tokens.len() {
            let cur_pos = tokens[i].pos;
            if tokens[i - 1].pos != Pos::EC {
                continue;
            }
            let form = tokens[i].text.as_str();
            let prev_form = tokens[i - 1].text.as_str();

            if form == "있"
                && (cur_pos == Pos::VV || cur_pos == Pos::VA)
                && matches!(tokens[i - 1].pos, Pos::NNB | Pos::NNG | Pos::VV)
                && prev_form == "수"
                && i >= 2
                && tokens[i - 2].pos == Pos::ETM
                && tokens[i].start == tokens[i - 1].start
                && tokens[i - 1].start == tokens[i - 2].start
            {
                tokens[i].pos = Pos::VX;
                continue;
            }

            // VV or VA → VX patterns
            if cur_pos == Pos::VV || cur_pos == Pos::VA {
                match form {
                    "있" | "없" => {
                        // 고 있다, 어 있다 → VX
                        if prev_form == "고" || prev_form == "어" || prev_form == "아" {
                            tokens[i].pos = Pos::VX;
                        }
                    }
                    _ => {}
                }
            }

            if cur_pos == Pos::VV {
                match form {
                    "하" => {
                        // 지/고 하다, 그리고 의무 보조용언 어야/아야 + 하다 (…해야 한다)
                        if prev_form == "지" || prev_form == "고"
                            || prev_form == "어야" || prev_form == "아야" {
                            tokens[i].pos = Pos::VX;
                        }
                    }
                    "보" | "주" | "지" | "오" | "가" | "내" | "나" | "버리" | "놓" | "두"
                    | "가지" | "달" | "말" | "드리" | "치" | "대" | "못하" => {
                        if prev_form == "어" || prev_form == "아" {
                            tokens[i].pos = Pos::VX;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// 아/어 ending one eojeol before 가지고 is the connective of the auxiliary:
    /// 피곤해 가지고 = 피곤 + 하 + 아/EC + 가지/VX + 고/EC. Before 가지고 NIKL 2021
    /// has 아/어 EC 1,692 times (가지 VX 1,683) and 아/어 EF once.
    fn fix_gajigo_after_ef(tokens: &mut [Token]) {
        for i in 1..tokens.len().saturating_sub(1) {
            let (prev, cur, next) = (&tokens[i - 1], &tokens[i], &tokens[i + 1]);
            let connective = prev.pos == Pos::EF && matches!(prev.text.as_str(), "아" | "어")
                && prev.start != cur.start;
            let gajigo = cur.text == "가지" && cur.pos == Pos::VV
                && next.text == "고" && next.start == cur.start && matches!(next.pos, Pos::EC | Pos::EF);
            if !connective || !gajigo {
                continue;
            }
            tokens[i - 1].pos = Pos::EC;
            tokens[i].pos = Pos::VX;
            tokens[i + 1].pos = Pos::EC;
        }
    }

    /// An eojeol-initial auxiliary verb after a noun, a case particle or an adverb
    /// is the main verb: 사과 2개 주세요 = … + 주/VV + 세요. The auxiliary needs a
    /// connective before it (도와 주세요), but the codebook stores surfaces such as
    /// 주세요·줘 with their usual VX. In this environment NIKL 2021 has VX in 0.23%
    /// (주 2,278:17, 보 7,399:16, 하 29,332:72). A particle such as 만 decides by
    /// what it follows: a noun keeps the main verb (1개만 주세요; 주 136:4, 보 480:0,
    /// 하 2,382:11), a connective or 기 the auxiliary (도와만 주세요, 같긴 하다).
    /// Final endings keep the auxiliary (-나 보다). So does a suffix: the selection
    /// splits 남자여 가지고 as 남자 + 여/XSN before the auxiliary 가지.
    fn fix_vx_main(tokens: &mut [Token]) {
        const STEMS: &[&str] = &[
            "주", "보", "하", "가", "오", "내", "가지", "갖", "나", "나가", "두", "놓",
            "드리", "버리", "달", "치", "대",
        ];
        for i in 1..tokens.len() {
            if tokens[i].pos != Pos::VX || tokens[i].start == tokens[i - 1].start {
                continue;
            }
            if !STEMS.contains(&tokens[i].text.as_str()) {
                continue;
            }
            let Some(p) = last_word(tokens, i) else { continue; };
            let prev = &tokens[p];
            let main = match prev.pos {
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP | Pos::JKS | Pos::JKO
                | Pos::JKB | Pos::MAG | Pos::SN | Pos::IC | Pos::MM | Pos::SL | Pos::SH => true,
                // -게 takes the auxiliary 하다 only (크게 오는 = 오/VV). After 게/EC
                // NIKL 2021 has the other stems VV 1,046 times and VX 14 times.
                Pos::EC => prev.text == "게" && tokens[i].text != "하",
                Pos::JX => last_word(tokens, p).is_some_and(|h| tokens[h].start == prev.start
                    && matches!(tokens[h].pos, Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP
                        | Pos::SN | Pos::SL | Pos::SH | Pos::XSN | Pos::JKB | Pos::MAG)),
                _ => false,
            };
            if main {
                tokens[i].pos = Pos::VV;
            }
        }
    }

    /// Fix NNG → NNB for common dependency nouns after ETM.
    fn fix_nnb(tokens: &mut [Token]) {
        // Conservative list: only clearly NNB items after ETM
        // Removed: 때(often NNG), 일(often NNG), 가지(often VX), 곳(often NNG)
        const NNB_AFTER_ETM: &[&str] = &[
            "수", "것", "데", "바", "번", "개", "군", "줄",
            "뿐", "채", "척", "듯", "리", "셈", "나름", "탓", "만큼",
            "법", "대로", "따름",
        ];
        for i in 1..tokens.len() {
            if tokens[i].pos != Pos::NNG && tokens[i].pos != Pos::VV {
                continue;
            }
            if tokens[i - 1].pos == Pos::ETM {
                let form = tokens[i].text.as_str();
                if NNB_AFTER_ETM.iter().any(|&w| w == form) {
                    tokens[i].pos = Pos::NNB;
                }
            }
        }

        // Numeral classifiers → NNB after a numeral (SN 숫자 / NR 수사 / 수관형사).
        // Gold: these forms are ≥90% NNB after a numeral (년 117/117, 원 49/49,
        // 시 18/18, 권 4/4; 도 in NIKL 2021 189 : NNG 10 after digits, 8 of the
        // NNG 서해 5도, and 102 : 1 after numeral words, the NNG 여러 도·도·부·현).
        // Ambiguous forms (대·점·세·조·시간) are excluded.
        // Numeral 수관형사 must be an actual numeral word, not a generic MM (새/그/각).
        const NNB_AFTER_NUM: &[&str] = &[
            "년", "일", "명", "원", "월", "개", "위", "시", "번", "분",
            "개월", "달러", "차", "회", "퍼센트", "석", "주년", "권", "건",
            "호선", "프로", "박", "년대", "도",
        ];
        const NUM_MM: &[&str] = &[
            "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉",
            "열", "스물", "몇", "여러",
        ];
        for i in 1..tokens.len() {
            if !matches!(tokens[i].pos, Pos::NNG | Pos::XSN | Pos::NNP) {
                continue;
            }
            let prev = &tokens[i - 1];
            let prev_is_num = matches!(prev.pos, Pos::SN | Pos::NR)
                || (prev.pos == Pos::MM && NUM_MM.iter().any(|&w| w == prev.text));
            if prev_is_num && NNB_AFTER_NUM.iter().any(|&w| w == tokens[i].text) {
                tokens[i].pos = Pos::NNB;
            }
        }
    }

    /// Fix NNG → XSN/XPN for common suffix/prefix morphemes.
    fn fix_xsn_xpn(tokens: &mut [Token]) {
        // Conservative: only clear suffixes. Removed: 상/장(NNG)
        const XSN_FORMS: &[&str] = &[
            "성", "형", "적", "식", "계", "권", "화", "률", "율", "급",
        ];
        const XPN_FORMS: &[&str] = &[
            "비", "재", "초", "무", "탈", "반", "불",
        ];
        for i in 0..tokens.len() {
            if tokens[i].pos != Pos::NNG {
                continue;
            }
            let form = tokens[i].text.as_str();
            if form.chars().count() != 1 {
                continue;
            }
            // XSN: single-char after NNG
            if i > 0 && tokens[i - 1].pos == Pos::NNG {
                if XSN_FORMS.iter().any(|&w| w == form) {
                    tokens[i].pos = Pos::XSN;
                }
            }
            // XPN: single-char before NNG
            if i + 1 < tokens.len() && tokens[i + 1].pos == Pos::NNG {
                if XPN_FORMS.iter().any(|&w| w == form) {
                    tokens[i].pos = Pos::XPN;
                }
            }
        }
    }

    /// Fix NP/JKS → MM for demonstratives before nouns.
    fn fix_mm(tokens: &mut [Token]) {
        for i in 0..tokens.len() {
            let form = tokens[i].text.as_str();
            let cur_pos = tokens[i].pos;

            // Must be followed by a noun
            let followed_by_noun = i + 1 < tokens.len() && matches!(
                tokens[i + 1].pos,
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::XR
            );
            if !followed_by_noun {
                continue;
            }

            // 이/저: only convert if at sentence start or after punctuation
            // "이" is extremely ambiguous (MM/NP/JKS/VCP) — be very conservative
            if (form == "이" || form == "저") && (cur_pos == Pos::NP || cur_pos == Pos::JKS) {
                let safe_to_convert = if i == 0 {
                    true  // Sentence start: "이 사건은..."
                } else {
                    let prev_pos = tokens[i - 1].pos;
                    // Only convert after punctuation or sentence markers
                    matches!(prev_pos, Pos::SF | Pos::SP | Pos::SS | Pos::SE)
                };
                if safe_to_convert {
                    tokens[i].pos = Pos::MM;
                }
                continue;
            }

            // 새/각/온: convert from NNG to MM before nouns
            // Removed: 현/전 — too ambiguous with NNG
            if cur_pos == Pos::NNG && (form == "새" || form == "각" || form == "온") {
                tokens[i].pos = Pos::MM;
            }
        }
    }

    /// Normalize colloquial 1인칭 겸칭 '제' → '저' (NP).
    /// Other 거/그거/이거/요거 variants are kept as-is because both forms
    /// appear naturally in the gold (e.g., 그거/NP appears 2x more than 그것/NP).
    fn fix_colloquial_pronouns(tokens: &mut [Token]) {
        for i in 0..tokens.len() {
            if tokens[i].pos != Pos::NP || (tokens[i].text != "제" && tokens[i].text != "저") {
                continue;
            }
            let eojeol_first = i == 0 || tokens[i - 1].start != tokens[i].start;
            let before_ga = i + 1 < tokens.len()
                && tokens[i + 1].start == tokens[i].start
                && tokens[i + 1].text == "가"
                && matches!(tokens[i + 1].pos, Pos::JKS | Pos::JKC);
            tokens[i].text = if eojeol_first && before_ga { "제" } else { "저" }.to_string();
        }
    }

    /// Fix JKS → JKC for 가/이 before 되다/아니다.
    fn fix_jkc(tokens: &mut [Token]) {
        for i in 0..tokens.len() {
            if tokens[i].pos != Pos::JKS {
                continue;
            }
            let form = tokens[i].text.as_str();
            if form != "가" && form != "이" {
                continue;
            }
            // Check if followed by 되/아니 (possibly with intervening morphemes)
            if i + 1 < tokens.len() {
                let next_form = tokens[i + 1].text.as_str();
                let next_pos = tokens[i + 1].pos;
                if next_form == "되" || next_form == "아니" {
                    tokens[i].pos = Pos::JKC;
                }
                // Also: 가/이 + NNG + 되 pattern (e.g., "문제가 해결이 되다")
                if next_pos == Pos::VCN {
                    tokens[i].pos = Pos::JKC;
                }
            }
        }
    }

    /// Fix JX → JC for 나/이나 connecting nouns.
    fn fix_jx_jc(tokens: &mut [Token]) {
        if tokens.len() < 3 {
            return;
        }
        for i in 1..tokens.len() - 1 {
            if tokens[i].pos != Pos::JX {
                continue;
            }
            let form = tokens[i].text.as_str();
            if form != "나" && form != "이나" {
                continue;
            }
            let prev_pos = tokens[i - 1].pos;
            let preceded_by_noun = matches!(
                prev_pos,
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP | Pos::SN | Pos::SL
            );
            let next_pos = tokens[i + 1].pos;
            let followed_by_noun = matches!(
                next_pos,
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP | Pos::SN | Pos::SL
            );
            if preceded_by_noun && followed_by_noun {
                tokens[i].pos = Pos::JC;
            }
        }
    }

    /// Fix NNB → NNG when not preceded by ETM.
    /// Dependency nouns (NNB) require a preceding adnominal ending (ETM).
    /// Without ETM, single-char NNB like 이(tooth), 수(number) should be NNG.
    fn fix_nnb_no_etm(tokens: &mut [Token]) {
        for i in 0..tokens.len() {
            if tokens[i].pos != Pos::NNB {
                continue;
            }
            // Check if preceded by ETM
            let has_etm = i > 0 && tokens[i - 1].pos == Pos::ETM;
            if has_etm {
                continue; // correct NNB usage
            }
            let form = tokens[i].text.as_str();
            // Only convert specific NNB that are commonly NNG without ETM
            // Skip: 것/수/바/데/줄 — these are legitimate NNB even without ETM in colloquial speech
            // Target: 이(tooth), 말(speech/horse) — almost always NNG when standalone
            if form == "이" || form == "말" {
                tokens[i].pos = Pos::NNG;
            }
        }
    }

    /// Fix XPN in standalone eojeol → NNG or MM.
    /// Prefixes cannot be independent eojeols. If XPN's start differs from next token's start,
    /// it's a separate eojeol and should not be XPN.
    fn fix_xpn_standalone(tokens: &mut [Token]) {
        for i in 0..tokens.len() {
            if tokens[i].pos != Pos::XPN {
                continue;
            }
            // Check if next token is in the same eojeol (same start position)
            let same_eojeol = i + 1 < tokens.len() && tokens[i].start == tokens[i + 1].start;
            if same_eojeol {
                continue; // attached to next word, XPN is correct
            }
            // Standalone eojeol — convert to appropriate POS
            let form = tokens[i].text.as_str();
            if form == "저" {
                // Check if followed by a noun → MM (관형사)
                let followed_by_noun = i + 1 < tokens.len() && matches!(
                    tokens[i + 1].pos,
                    Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::XR
                );
                tokens[i].pos = if followed_by_noun { Pos::MM } else { Pos::NP };
            } else if form == "제"
                && i > 0
                && tokens[i - 1].end == tokens[i].end
                && matches!(
                    tokens[i - 1].pos,
                    Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP | Pos::XSN
                )
            {
                // '제' at eojeol-final position after noun-like POS within the
                // same eojeol → XSN (NIKL: 99.8% in this context, e.g.
                // 최고가격제, 상한제, 내각제). Standalone-eojeol '제'
                // (often NP/JKG) is handled by other paths.
                tokens[i].pos = Pos::XSN;
            } else {
                tokens[i].pos = Pos::NNG;
            }
        }
    }

    /// Fix EC → EF at end-of-sentence for endings that can be terminal.
    fn fix_ec_eos(tokens: &mut Vec<Token>) {
        if tokens.is_empty() {
            return;
        }
        // Find the last non-SF token
        let last_idx = if tokens.last().map_or(false, |t| t.pos == Pos::SF) && tokens.len() >= 2 {
            tokens.len() - 2
        } else {
            tokens.len() - 1
        };
        let last = &tokens[last_idx];
        if last.pos != Pos::EC {
            return;
        }
        // Only convert specific endings that can be EF
        let form = last.text.as_str();
        if matches!(form, "다" | "니" | "자" | "으니" | "지") {
            tokens[last_idx].pos = Pos::EF;
        } else if matches!(form, "어" | "아") && last_idx >= 1 {
            // 어/아 EC at EOS is almost always a sentence-final ending in colloquial
            // speech (배고파, 졸려, 다 끝났어, 전화해). Only trigger after a verb-like token.
            let prev_pos = tokens[last_idx - 1].pos;
            if matches!(prev_pos, Pos::VV | Pos::VA | Pos::VX | Pos::EP | Pos::XSV | Pos::XSA) {
                tokens[last_idx].pos = Pos::EF;
            }
        } else if form == "라" && last_idx >= 1 {
            // "라/EC" at EOS after VV/VA: restore vowel-contracted imperative ending
            // 건너+어라→건너라 → should be 어라/EF (not 라/EF)
            let prev = &tokens[last_idx - 1];
            if matches!(prev.pos, Pos::VV | Pos::VA | Pos::VX) {
                // Determine vowel harmony from verb stem's last vowel
                let vowel_char = if let Some(last_ch) = prev.text.chars().last() {
                    let code = last_ch as u32;
                    if code >= 0xAC00 && code <= 0xD7A3 {
                        let vowel = ((code - 0xAC00) % (21 * 28)) / 28;
                        if vowel == 0 || vowel == 8 { '아' } else { '어' }
                    } else {
                        '어'
                    }
                } else {
                    '어'
                };
                tokens[last_idx].text = format!("{}라", vowel_char);
                tokens[last_idx].pos = Pos::EF;
            } else {
                tokens[last_idx].pos = Pos::EF;
            }
        }
    }

    /// Fix "라/EF" after VV/VA/VX: restore vowel-contracted imperative ending.
    /// e.g. 건너+라/EF → 건너+어라/EF, 가+라/EF → 가+아라/EF.
    /// "하+라/EF" is standard (하라체) and should not be changed.
    /// Decompose the honorific surface 드시 into 들/VV + 시/EP.
    ///
    /// Per 표준국어대사전, 드시다 is NOT a headword (unlike the suppletive
    /// honorifics 주무시다/계시다/잡수시다, whose base forms *주무다/*계다 do not
    /// exist). It is 들다(먹다의 높임 특수어휘) + 주체높임 선어말어미 -시-, so the
    /// standard morphological analysis splits it: 드신다 → 들/VV + 시/EP + ㄴ다/EF.
    /// 드시 has no homonym, so the rewrite is unconditional and context-free.
    fn fix_deusi_honorific(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i < tokens.len() {
            if tokens[i].text == "드시" && matches!(tokens[i].pos, Pos::VV | Pos::VX) {
                let (s, e) = (tokens[i].start, tokens[i].end);
                tokens[i] = Token {
                    text: "들".to_string(), pos: Pos::VV,
                    start: s, end: e, score: None,
                };
                tokens.insert(i + 1, Token {
                    text: "시".to_string(), pos: Pos::EP,
                    start: s, end: e, score: None,
                });
                i += 2;
            } else {
                i += 1;
            }
        }
    }

    fn fix_imperative_ra(tokens: &mut [Token]) {
        for i in 1..tokens.len() {
            if tokens[i].pos != Pos::EF || tokens[i].text != "라" {
                continue;
            }
            let prev = &tokens[i - 1];
            if !matches!(prev.pos, Pos::VV | Pos::VA | Pos::VX) {
                continue;
            }
            // "하" + "라" is the 하라체 imperative — keep as-is
            if prev.text == "하" {
                continue;
            }
            // Determine vowel harmony from verb stem's last vowel
            if let Some(last_ch) = prev.text.chars().last() {
                let code = last_ch as u32;
                if code >= 0xAC00 && code <= 0xD7A3 {
                    let vowel = ((code - 0xAC00) % (21 * 28)) / 28;
                    let prefix = if vowel == 0 || vowel == 8 { "아" } else { "어" };
                    tokens[i].text = format!("{}라", prefix);
                }
            }
        }
    }

    /// Fix VCP copula: split EF/EC/ETM tokens starting with "이" into VCP + remainder.
    /// e.g. "학생이다" → 학생/NNG + 이다/EF → 학생/NNG + 이/VCP + 다/EF
    fn fix_vcp(tokens: &mut Vec<Token>) {
        // VCP endings: 이+EF/EC/ETM suffix patterns
        const VCP_SUFFIXES: &[(&str, &str)] = &[
            // (이+suffix, remaining_suffix) — EF patterns
            ("이다", "다"), ("이야", "야"), ("이에요", "에요"), ("이요", "요"),
            ("이거든", "거든"), ("이거든요", "거든요"),
            ("이랍니다", "랍니다"), ("이래요", "래요"),
            // EC patterns
            ("이고", "고"), ("이며", "며"), ("이라", "라"), ("이면", "면"),
            ("이지만", "지만"), ("이니", "니"), ("이니까", "니까"),
            ("이라서", "라서"), ("이라고", "라고"), ("이란", "란"),
            ("이든", "든"), ("이든지", "든지"), ("이나", "나"),
            // ETM patterns
            ("이던", "던"), ("인", "ㄴ"), ("일", "ㄹ"),
        ];
        let mut i = 0;
        while i < tokens.len() {
            let pos = tokens[i].pos;
            if !matches!(pos, Pos::EF | Pos::EC | Pos::ETM | Pos::ETN) {
                i += 1;
                continue;
            }
            // Must follow a noun
            if i == 0 || !matches!(tokens[i - 1].pos,
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP | Pos::SN | Pos::SL | Pos::XSN)
            {
                i += 1;
                continue;
            }
            let form = &tokens[i].text;
            let mut matched = false;
            for &(pattern, remainder) in VCP_SUFFIXES {
                if form == pattern {
                    let orig = tokens[i].clone();
                    tokens[i] = Token {
                        text: "이".to_string(), pos: Pos::VCP,
                        start: orig.start, end: orig.end, score: None,
                    };
                    tokens.insert(i + 1, Token {
                        text: remainder.to_string(), pos: orig.pos,
                        start: orig.start, end: orig.end, score: None,
                    });
                    matched = true;
                    break;
                }
            }
            i += if matched { 2 } else { 1 };
        }
    }

    /// The counter 가지 follows a number (세 가지, 3가지, 몇 가지). An eojeol-initial
    /// 가지/NNB after anything else is the noun: 올리브 가지를 = 가지/NNG. NIKL 2021
    /// has 가지/NNB 1,654 times: after a determiner (1,351), a number (154), a
    /// numeral (139), 여/XSN (200여 가지, 8) or a masked word (2). An output rule,
    /// so `fix_han_standalone_mm` has already turned 하/VV + ㄴ/ETM into 한/MM.
    fn fix_counter_gaji(tokens: &mut [Token]) {
        for i in 0..tokens.len() {
            if tokens[i].text != "가지" || tokens[i].pos != Pos::NNB {
                continue;
            }
            if i > 0 && tokens[i - 1].start == tokens[i].start {
                continue;
            }
            let counted = last_word(tokens, i)
                .is_some_and(|p| matches!(tokens[p].pos, Pos::SN | Pos::NR | Pos::MM | Pos::XSN));
            if !counted {
                tokens[i].pos = Pos::NNG;
            }
        }
    }

    /// Promote a stand-alone `한` eojeol that was decomposed as `하/(VV|VX|XSV)`
    /// + `ㄴ/ETM` to the determiner `한/MM` when followed by a noun. Reaches
    /// cases like `노래 한 곡`, `한 명`, `한 대` without disturbing legitimate
    /// VV+ETM decompositions inside multi-syllable eojeols (공부한 사람, …).
    fn fix_han_standalone_mm(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i + 1 < tokens.len() {
            let ha_ok = tokens[i].text == "하"
                && matches!(tokens[i].pos, Pos::VV | Pos::VX | Pos::XSV);
            let nn_ok = tokens[i + 1].text == "ㄴ" && tokens[i + 1].pos == Pos::ETM;
            let same_eojeol = tokens[i].start == tokens[i + 1].start;
            let eojeol_start = i == 0 || tokens[i - 1].start != tokens[i].start;
            let eojeol_end = i + 2 == tokens.len()
                || tokens[i + 2].start != tokens[i + 1].start;
            let eojeol_len = tokens[i + 1].end - tokens[i].start;
            let followed_by_noun = i + 2 < tokens.len()
                && matches!(tokens[i + 2].pos,
                    Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR);
            if ha_ok && nn_ok && same_eojeol && eojeol_start && eojeol_end
                && eojeol_len == 1 && followed_by_noun
            {
                let span_start = tokens[i].start;
                let span_end = tokens[i + 1].end;
                tokens[i] = Token {
                    text: "한".to_string(), pos: Pos::MM,
                    start: span_start, end: span_end, score: None,
                };
                tokens.remove(i + 1);
                i += 1;
                continue;
            }
            i += 1;
        }
    }

    /// Promote `몇 + 시야/NNG` (sentence-final) → `몇 + 시/NNB + 이/VCP + 야/EF`.
    /// 시야 is a dictionary noun (sight), so the rewrite is gated on the prior
    /// eojeol being `몇` (時 questions). Preserves `내 시야가 좁다`, `두 시야` etc.
    fn fix_myeoch_si_ya(tokens: &mut Vec<Token>) {
        let mut i = 1;
        while i < tokens.len() {
            if tokens[i].text != "시야" || tokens[i].pos != Pos::NNG {
                i += 1;
                continue;
            }
            let next_in_same_eojeol = i + 1 < tokens.len()
                && tokens[i + 1].start == tokens[i].start;
            let eojeol_only = (!next_in_same_eojeol || tokens[i + 1].pos == Pos::SF)
                && tokens[i - 1].start != tokens[i].start;
            let sentence_end = i + 1 == tokens.len() || tokens[i + 1].pos == Pos::SF;
            let prev_is_myeoch = tokens[i - 1].text == "몇"
                && matches!(tokens[i - 1].pos, Pos::MM | Pos::NR);
            if eojeol_only && sentence_end && prev_is_myeoch {
                let span_start = tokens[i].start;
                let span_end = tokens[i].end;
                let new_tokens = vec![
                    Token { text: "시".to_string(), pos: Pos::NNB,
                        start: span_start, end: span_end, score: None },
                    Token { text: "이".to_string(), pos: Pos::VCP,
                        start: span_start, end: span_end, score: None },
                    Token { text: "야".to_string(), pos: Pos::EF,
                        start: span_start, end: span_end, score: None },
                ];
                tokens.splice(i..=i, new_tokens);
                i += 3;
                continue;
            }
            i += 1;
        }
    }

    /// Force the unit-counter analysis after a SN number when the eojeol uses
    /// 도/예/야 endings.
    ///
    /// Patterns rewritten (SN immediately precedes the targeted run):
    /// - `SN + 도예/NNG + 요/JX` → `SN + 도/NNB + 이/VCP + 예요/EF`
    /// - `SN + 도예/NNG + 어요/EF` → same (handles 24.7도예요 → … 예요/EF)
    /// - `SN + 도야/NNG` → `SN + 도/NNB + 이/VCP + 야/EF`
    /// - `SN + 도/JX + 이/VCP + …` → upgrade `도/JX` to `도/NNB` (counter)
    /// - `SN + 도지/VV` (eojeol-final) → `SN + 도/NNB + 이/VCP + 지/EF`
    ///
    /// The 도예 sense (pottery) is much rarer right after a number than the
    /// counter+copula reading, so the rewrite is safe for the SN context.
    /// The question numeral 몇 counts as SN (몇 도지, 몇 도야). A bare 도지/VV
    /// lacks the ending 도지다 needs, so it is always the counter + copula.
    fn fix_sn_counter_copula(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i < tokens.len() {
            let numeral = tokens[i].pos == Pos::SN
                || (tokens[i].text == "몇" && matches!(tokens[i].pos, Pos::MM | Pos::NR));
            if !numeral {
                i += 1;
                continue;
            }
            // 도지/VV (eojeol-final, e.g. 몇 도지?)
            let bare_doji = i + 1 < tokens.len()
                && tokens[i + 1].pos == Pos::VV && tokens[i + 1].text == "도지"
                && tokens.get(i + 2).map_or(true, |t| t.start != tokens[i + 1].start || t.pos == Pos::SF);
            if bare_doji {
                let (start, end) = (tokens[i + 1].start, tokens[i + 1].end);
                let analysis = [("도", Pos::NNB), ("이", Pos::VCP), ("지", Pos::EF)];
                tokens.splice((i + 1)..=(i + 1),
                    analysis.map(|(text, pos)| Token { text: text.to_string(), pos, start, end, score: None }));
                i += 4;
                continue;
            }
            // 도예/NNG + 요/JX | 어요/EF
            if i + 2 < tokens.len()
                && tokens[i + 1].pos == Pos::NNG && tokens[i + 1].text == "도예"
                && (
                    (tokens[i + 2].pos == Pos::JX && tokens[i + 2].text == "요")
                        || (tokens[i + 2].pos == Pos::EF
                            && (tokens[i + 2].text == "어요" || tokens[i + 2].text == "아요"))
                )
            {
                let span_start = tokens[i + 1].start;
                let span_end = tokens[i + 2].end;
                let new_tokens = vec![
                    Token { text: "도".to_string(), pos: Pos::NNB,
                        start: span_start, end: span_end, score: None },
                    Token { text: "이".to_string(), pos: Pos::VCP,
                        start: span_start, end: span_end, score: None },
                    Token { text: "예요".to_string(), pos: Pos::EF,
                        start: span_start, end: span_end, score: None },
                ];
                tokens.splice((i + 1)..=(i + 2), new_tokens);
                i += 4;
                continue;
            }
            // 도야/NNG (eojeol-final, e.g. 25도야)
            if i + 1 < tokens.len()
                && tokens[i + 1].pos == Pos::NNG && tokens[i + 1].text == "도야"
            {
                let span_start = tokens[i + 1].start;
                let span_end = tokens[i + 1].end;
                let new_tokens = vec![
                    Token { text: "도".to_string(), pos: Pos::NNB,
                        start: span_start, end: span_end, score: None },
                    Token { text: "이".to_string(), pos: Pos::VCP,
                        start: span_start, end: span_end, score: None },
                    Token { text: "야".to_string(), pos: Pos::EF,
                        start: span_start, end: span_end, score: None },
                ];
                tokens.splice((i + 1)..=(i + 1), new_tokens);
                i += 4;
                continue;
            }
            // 도/JX + 이/VCP → upgrade 도/JX to 도/NNB
            if i + 2 < tokens.len()
                && tokens[i + 1].pos == Pos::JX && tokens[i + 1].text == "도"
                && tokens[i + 2].pos == Pos::VCP
            {
                tokens[i + 1].pos = Pos::NNB;
            }
            // So does a particle, 짜리 or 씩 after 도 in the number's eojeol
            // (5도만, 800도까지): the particle 도 ends its eojeol, and NIKL 2021
            // tags 도 there NNB 94 times and NNG 4 (서해 5도를), JX never.
            let counter_tail = i + 2 < tokens.len()
                && tokens[i + 1].pos == Pos::JX && tokens[i + 1].text == "도"
                && tokens[i].start == tokens[i + 1].start
                && tokens[i + 2].start == tokens[i + 1].start
                && (matches!(tokens[i + 2].pos, Pos::JKS | Pos::JKC | Pos::JKG | Pos::JKO
                        | Pos::JKB | Pos::JX | Pos::JC)
                    || (tokens[i + 2].pos == Pos::XSN
                        && matches!(tokens[i + 2].text.as_str(), "짜리" | "씩")));
            if counter_tail {
                tokens[i + 1].pos = Pos::NNB;
            }
            // An ending cannot follow a number: 5도다 = 5 + 도/NNB + 이/VCP + 다/EF.
            if i + 1 < tokens.len() && tokens[i + 1].pos == Pos::EF && tokens[i + 1].text == "도다"
                && tokens[i].start == tokens[i + 1].start
            {
                let (start, end) = (tokens[i + 1].start, tokens[i + 1].end);
                let analysis = [("도", Pos::NNB), ("이", Pos::VCP), ("다", Pos::EF)];
                tokens.splice((i + 1)..=(i + 1),
                    analysis.map(|(text, pos)| Token { text: text.to_string(), pos, start, end, score: None }));
                i += 4;
                continue;
            }
            // An eojeol-final 도로 after a number is the unit and 로: 20도로 오르겠다 =
            // 20 + 도/NNB + 로/JKB. NIKL 2021 has 18 such eojeols, all tagged so.
            // Road names go on (1100도로는, 5·16도로교차로).
            if i + 1 < tokens.len() && tokens[i + 1].pos == Pos::NNG && tokens[i + 1].text == "도로"
                && tokens[i].start == tokens[i + 1].start
                && tokens[i + 2..].iter().take_while(|t| t.start == tokens[i + 1].start)
                    .all(|t| is_symbol(t.pos))
            {
                let (start, end) = (tokens[i + 1].start, tokens[i + 1].end);
                tokens[i + 1] = Token { text: "도".to_string(), pos: Pos::NNB, start, end, score: None };
                tokens.insert(i + 2, Token { text: "로".to_string(), pos: Pos::JKB, start, end, score: None });
                i += 3;
                continue;
            }
            i += 1;
        }
    }

    /// A bare 도 ending a number's eojeol in written text is the unit (서울 -1도
    /// ▲인천 5도). Leaving out names (F-15도, 중3도) and 1도 안 (not even one),
    /// NIKL 2021 tags it NNB 72 times, JX 4 and NNG 4 (서해 5도), all in
    /// newspapers. Conversation uses the particle there (50 대 50도 좋은), and
    /// NIKL 2021 has no spoken NNB.
    fn fix_bare_degree(tokens: &mut [Token], register: impl FnOnce() -> Register) {
        let bare: Vec<usize> = (1..tokens.len())
            .filter(|&i| tokens[i].text == "도" && tokens[i].pos == Pos::JX
                && tokens[i - 1].pos == Pos::SN && tokens[i - 1].start == tokens[i].start
                && Self::bare_unit(tokens, i - 1))
            .collect();
        if bare.is_empty() || register() != Register::Written {
            return;
        }
        for i in bare {
            tokens[i].pos = Pos::NNB;
        }
    }

    /// `tokens[i]` is a number and `tokens[i + 1]` a 도 that ends their eojeol.
    /// False when the number is part of a name (F-15, 중3) or a negation follows
    /// (1도 안 = not even one).
    fn bare_unit(tokens: &[Token], i: usize) -> bool {
        let start = tokens[i].start;
        let after = &tokens[i + 2..];
        let eojeol_len = after.iter().take_while(|t| t.start == start).count();
        if !after[..eojeol_len].iter().all(|t| is_symbol(t.pos)) {
            return false;
        }
        let named = tokens[..i].iter().rev().take_while(|t| t.start == start)
            .any(|t| matches!(t.pos, Pos::SL | Pos::SH | Pos::NNG | Pos::NNP));
        let next_word = after[eojeol_len..].iter().find(|t| !is_symbol(t.pos));
        let negation = next_word.is_some_and(|t| matches!(t.text.as_str(), "안" | "못" | "없" | "모르"));
        !named && !negation
    }

    /// Promote `<noun> + 인가/NNG` (same eojeol, eojeol-final) →
    /// `<noun> + 이/VCP + ㄴ가/EF`. The 인가/NNG noun (認可, license/
    /// authorization) is rare when glued to a preceding noun in the same
    /// eojeol; the copula reading dominates in NIKL MP. Eojeol-end gating
    /// preserves `조선시대 인가가` (separate eojeols, real noun usage).
    fn fix_noun_inga_copula(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i + 1 < tokens.len() {
            let prev_is_noun = matches!(tokens[i].pos,
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP
                | Pos::SN | Pos::SL | Pos::XSN);
            let curr_is_inga = tokens[i + 1].pos == Pos::NNG
                && tokens[i + 1].text == "인가";
            let same_eojeol = tokens[i].start == tokens[i + 1].start;
            let eojeol_end = i + 2 == tokens.len()
                || tokens[i + 2].start != tokens[i + 1].start
                || tokens[i + 2].pos == Pos::SF;
            if prev_is_noun && curr_is_inga && same_eojeol && eojeol_end {
                let span_start = tokens[i + 1].start;
                let span_end = tokens[i + 1].end;
                tokens.splice((i + 1)..=(i + 1), vec![
                    Token {
                        text: "이".to_string(), pos: Pos::VCP,
                        start: span_start, end: span_end, score: None,
                    },
                    Token {
                        text: "ㄴ가".to_string(), pos: Pos::EF,
                        start: span_start, end: span_end, score: None,
                    },
                ]);
                i += 3;
                continue;
            }
            i += 1;
        }
    }

    /// Insert the zero-realised present copula for `<noun> + 다(JX)` at the end
    /// of an eojeol (최고다 = 최고/NNG + 다/JX → 최고/NNG + 이/VCP + 다/EF). After a
    /// vowel-final noun the copula 이 is dropped in the surface, and the lattice
    /// leaves 다 as a bare particle. Guarded to eojeol-final so it does not touch
    /// mid-eojeol 다, and to a directly-attached noun in the same eojeol.
    /// `야`는 계사(최고야)와 호격(철수야)이 명사+야/JX로 동형이라 제외.
    fn fix_present_copula(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i + 1 < tokens.len() {
            let prev_noun = matches!(tokens[i].pos,
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP
                | Pos::SN | Pos::SL | Pos::XSN);
            let cur_ok = tokens[i + 1].pos == Pos::JX
                && tokens[i + 1].text == "다";
            let same_eojeol = tokens[i].start == tokens[i + 1].start;
            let eojeol_end = i + 2 == tokens.len()
                || tokens[i + 2].start != tokens[i + 1].start;
            if prev_noun && cur_ok && same_eojeol && eojeol_end {
                let (s, e) = (tokens[i + 1].start, tokens[i + 1].end);
                let ending = tokens[i + 1].text.clone();
                tokens[i + 1] = Token {
                    text: "이".to_string(), pos: Pos::VCP,
                    start: s, end: e, score: None,
                };
                tokens.insert(i + 2, Token {
                    text: ending, pos: Pos::EF,
                    start: s, end: e, score: None,
                });
                i += 3;
                continue;
            }
            i += 1;
        }
    }

    /// 잇/VV → 이/VCP: a noun-attached, same-eojeol 잇/VV followed by 었/EP is the
    /// copula 이었다 (형이었다 = 형 + 이/VCP + 었 + 다) misread as 잇다(연결).
    /// The two share the surface 이었; the copula attaches directly to a preceding
    /// noun in the same eojeol, whereas 잇다(연결) starts its own eojeol
    /// (실을 이었다). Guard: 잇/VV + EP-next + noun-like prev in the same eojeol.
    /// Gold has 0 잇/VV+EP vs 89 이/VCP+EP, so this pattern is unambiguously copula.
    fn fix_it_copula(tokens: &mut [Token]) {
        for i in 1..tokens.len() {
            if tokens[i].text != "잇" || tokens[i].pos != Pos::VV {
                continue;
            }
            if i + 1 >= tokens.len() || tokens[i + 1].pos != Pos::EP {
                continue;
            }
            let prev = &tokens[i - 1];
            let same_eojeol = prev.start == tokens[i].start;
            let noun_like = matches!(prev.pos,
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP | Pos::XSN);
            if same_eojeol && noun_like {
                tokens[i].text = "이".to_string();
                tokens[i].pos = Pos::VCP;
            }
        }
    }

    /// Final corrections of the selected analysis: sequences the grammar rules
    /// out (요/EC after a final ending, a stem without its ending before ?)
    /// and lexical readings the lattice lacks (두시야, 언제였지). They run after
    /// Section 16·17 and never on reranker input: the Section 14 weights were
    /// trained without them, and changing candidates moved the reranker's
    /// choice elsewhere.
    pub(crate) fn apply_output_rules(&self, text: &str, tokens: &mut Vec<Token>) {
        Self::fix_joined_hour(text, tokens);
        Self::fix_name_suffix_i(tokens);
        Self::fix_bare_degree(tokens, || self.register(text));
        Self::fix_counter_gaji(tokens);
        Self::fix_initial_ramen(text, tokens);
        Self::fix_final_iya(tokens);
        Self::fix_noun_yeot(tokens);
        Self::fix_eonje_copula(tokens);
        Self::fix_mwo_exist(tokens);
        Self::fix_dae_bo(tokens);
        Self::fix_off_verb(tokens);
        Self::fix_owner_kkeo(tokens);
        Self::fix_go_rae(tokens);
        Self::fix_play_rae(tokens);
        Self::fix_go_causative(tokens);
        Self::fix_joined_gaya(tokens);
        Self::fix_give_verb(tokens);
        Self::fix_bare_stem(tokens, || self.register(text));
        // After the rules that reread a noun as a stem (주시/NNG + 겠 = 주 + 시)
        Self::fix_counter_copula(tokens);
        Self::fix_hidden_copula(tokens);
        Self::fix_initial_si(tokens);
        Self::fix_ec_before_ep(tokens);
        Self::fix_ji_malda(tokens);
        Self::fix_busi(tokens);
        Self::fix_polite_yo(tokens);
    }

    /// Polite 요 endings that the merge rules missed because the selected
    /// analysis mistagged a part: 네/EF + 요/EC, 그렇 + 군/NNG + 요/JX and
    /// 이 + ㄴ가/EC + 요/JX. None of these sequences is grammatical (요/EC after a
    /// final ending, a noun after a predicate stem, a connective before the final
    /// 요), so they are restored to the merged ending of the public analysis. A
    /// subject 이 cannot precede a final ending either: 학생이군요 has the copula.
    fn fix_polite_yo(tokens: &mut Vec<Token>) {
        let mut i = 1;
        while i + 1 < tokens.len() {
            let (prev, cur, yo) = (&tokens[i - 1], &tokens[i], &tokens[i + 1]);
            let same_eojeol = prev.start == cur.start && cur.start == yo.start;
            let is_yo = yo.text == "요" && matches!(yo.pos, Pos::EC | Pos::JX);
            let subject_i = prev.text == "이" && prev.pos == Pos::JKS;
            let predicate = subject_i || matches!(prev.pos,
                Pos::VV | Pos::VA | Pos::VX | Pos::EP | Pos::XSV | Pos::XSA | Pos::VCP);
            let ending = match (cur.text.as_str(), cur.pos, yo.pos) {
                ("네", Pos::EF, Pos::EC) => Some("네요"),
                ("군", Pos::NNG, Pos::JX) => Some("군요"),
                ("ㄴ가", Pos::EC, Pos::JX) => Some("ㄴ가요"),
                _ => None,
            };
            let Some(ending) = ending.filter(|_| same_eojeol && is_yo && predicate) else {
                i += 1;
                continue;
            };
            if subject_i {
                tokens[i - 1].pos = Pos::VCP;
            }
            tokens[i].text = ending.to_string();
            tokens[i].pos = Pos::EF;
            tokens.remove(i + 1);
            i += 1;
        }
    }

    /// 꺼 after the object of 끄다 is the verb, not the bound noun 꺼(것):
    /// 불 꺼 = 불 + 끄/VV + 어/EF. A bound noun needs a modifier. A noun with 을/를
    /// cannot be one, and a bare noun can (아빠 꺼), so bare nouns count only from
    /// `OFF_OBJECTS`. NIKL 2021 has the verb after 을/를 in all 4 cases.
    fn fix_off_verb(tokens: &mut Vec<Token>) {
        if !tokens.iter().any(|t| t.text == "꺼" && t.pos == Pos::NNB) {
            return;
        }
        let eojeols = eojeols(tokens);
        for k in (1..eojeols.len()).rev() {
            let [i] = eojeols[k].core[..] else { continue; };
            if tokens[i].text != "꺼" || tokens[i].pos != Pos::NNB {
                continue;
            }
            let prev = &eojeols[k - 1].core;
            let Some(&last) = prev.last() else { continue; };
            let bare_object = prev.len() == 1
                && matches!(tokens[last].pos, Pos::NNG | Pos::NNP | Pos::SL)
                && OFF_OBJECTS.contains(&tokens[last].text.as_str());
            if tokens[last].pos != Pos::JKO && !bare_object {
                continue;
            }
            let ending = if ends_sentence(tokens, &eojeols[k]) { Pos::EF } else { Pos::EC };
            replace_tokens(tokens, i..i + 1, &[("끄", Pos::VV), ("어", ending)]);
        }
    }

    /// The reverse: sentence-final 꺼야 after a bare noun that 끄다 does not take is
    /// the bound noun and the copula: 엄마 꺼야 = 엄마 + 꺼/NNB + 이/VCP + 야/EF
    /// (NIKL 2021: 중소기업 꺼야). The verb reading 꺼야 needs 하다/되다 after it.
    fn fix_owner_kkeo(tokens: &mut Vec<Token>) {
        if !tokens.iter().any(|t| t.text == "어야" && t.pos == Pos::EC) {
            return;
        }
        let eojeols = eojeols(tokens);
        for k in (1..eojeols.len()).rev() {
            let [i, j] = eojeols[k].core[..] else { continue; };
            let verb = tokens[i].text == "끄" && tokens[i].pos == Pos::VV
                && tokens[j].text == "어야" && tokens[j].pos == Pos::EC;
            if !verb || !ends_sentence(tokens, &eojeols[k]) {
                continue;
            }
            let [p] = eojeols[k - 1].core[..] else { continue; };
            let owner = matches!(tokens[p].pos, Pos::NNG | Pos::NNP | Pos::NP)
                && !OFF_OBJECTS.contains(&tokens[p].text.as_str());
            if !owner {
                continue;
            }
            replace_tokens(tokens, i..j + 1, &[("꺼", Pos::NNB), ("이", Pos::VCP), ("야", Pos::EF)]);
        }
    }

    /// Sentence-final 갈래 is 가다 + ㄹ래 unless a numeral or determiner counts the
    /// noun (세 갈래, 여러 갈래). NIKL 2021 tags 갈래 as 가/VV + ㄹ래/EF in 4 of 5
    /// eojeols and as the noun after 두. A quoted 갈래 is left alone: news quotes
    /// it as a title (타이틀곡 ‘갈래!’).
    fn fix_go_rae(tokens: &mut Vec<Token>) {
        if !tokens.iter().any(|t| t.text == "갈래" && t.pos == Pos::NNG) {
            return;
        }
        let eojeols = eojeols(tokens);
        for k in (0..eojeols.len()).rev() {
            let [i] = eojeols[k].core[..] else { continue; };
            if tokens[i].text != "갈래" || tokens[i].pos != Pos::NNG || !ends_sentence(tokens, &eojeols[k]) {
                continue;
            }
            if tokens[eojeols[k].range.start..i].iter().any(|t| t.pos == Pos::SS) {
                continue;
            }
            let counted = prev_word(tokens, &eojeols, k)
                .is_some_and(|t| matches!(t.pos, Pos::MM | Pos::NR | Pos::SN | Pos::ETM | Pos::JKG));
            if counted {
                continue;
            }
            replace_tokens(tokens, i..i + 1, &[("가", Pos::VV), ("ㄹ래", Pos::EF)]);
        }
    }

    /// 놀래 after a partner or a place of play is 놀다 + ㄹ래, written 놀/VV + 래/EF
    /// like NIKL's other ㄹ stems (말래 15, 달래 7, 살래 1). The selection keeps
    /// 놀래다 with no ending there (같이 놀래) or with 어요 (같이 놀래요). The
    /// startle reading follows degree adverbs and causes (깜짝 놀래, 소리에 놀래).
    fn fix_play_rae(tokens: &mut Vec<Token>) {
        const CUES: &[(&str, Pos)] = &[
            ("같이", Pos::MAG), ("함께", Pos::MAG), ("랑", Pos::JKB), ("이랑", Pos::JKB),
            ("하고", Pos::JKB), ("와", Pos::JKB), ("과", Pos::JKB), ("에서", Pos::JKB),
            ("고", Pos::EC),
        ];
        if !tokens.iter().any(|t| t.text == "놀래" && t.pos == Pos::VV) {
            return;
        }
        let eojeols = eojeols(tokens);
        for k in (1..eojeols.len()).rev() {
            let core = &eojeols[k].core;
            let Some(&i) = core.first() else { continue; };
            if tokens[i].text != "놀래" || tokens[i].pos != Pos::VV || !ends_sentence(tokens, &eojeols[k]) {
                continue;
            }
            let (ending, len) = match core[1..] {
                [] => ("래", 1),
                [j] if tokens[j].text == "어요" && tokens[j].pos == Pos::EF => ("래요", 2),
                _ => continue,
            };
            let cue = prev_word(tokens, &eojeols, k)
                .is_some_and(|t| CUES.iter().any(|&(text, pos)| t.text == text && t.pos == pos));
            if !cue {
                continue;
            }
            replace_tokens(tokens, i..i + len, &[("놀", Pos::VV), (ending, Pos::EF)]);
        }
    }

    /// 가게 before 하다 or 되다 is 가다 + 게: 빨리 가게 해줘, 거기 가게 되면. NIKL 2021
    /// has the verb in 57 of 58 such pairs (하다 9 of 10, 되다 48 of 48); the
    /// exception follows a connective (바쁘니까 가게 하니까). The store stays after its
    /// modifiers (작은 가게, 그 가게). Before 하다, running a store is also likely
    /// (옷 가게 해, 시장에서 가게 해, 아직 가게 해?), so the verb needs a cue of going
    /// or of letting someone go: a following 주다 (가게 해줘), a destination, a
    /// subject or object, a connective, or a manner or negation adverb.
    fn fix_go_causative(tokens: &mut Vec<Token>) {
        const GO_ADVERBS: &[&str] = &["빨리", "얼른", "어서", "일찍", "먼저", "멀리", "못", "안"];
        const DESTINATIONS: &[&str] = &["에", "로", "으로", "한테", "에게"];
        if !tokens.iter().any(|t| t.text == "가게" && t.pos == Pos::NNG) {
            return;
        }
        let eojeols = eojeols(tokens);
        for k in (0..eojeols.len().saturating_sub(1)).rev() {
            let [i] = eojeols[k].core[..] else { continue; };
            let Some(&j) = eojeols[k + 1].core.first() else { continue; };
            if tokens[i].text != "가게" || tokens[i].pos != Pos::NNG
                || !matches!(tokens[j].pos, Pos::VV | Pos::VX | Pos::XSV)
            {
                continue;
            }
            let prev = prev_word(tokens, &eojeols, k);
            let modified = prev.is_some_and(|t| matches!(t.pos, Pos::MM | Pos::ETM | Pos::JKG));
            let benefactive = tokens[j + 1..].iter().find(|t| !is_symbol(t.pos) && !matches!(t.pos, Pos::EC | Pos::EP))
                .is_some_and(|t| t.text == "주" && t.pos == Pos::VX);
            let go_cue = prev.is_some_and(|t| match t.pos {
                Pos::JKO | Pos::JKS | Pos::EC => true,
                Pos::JKB => DESTINATIONS.contains(&t.text.as_str()),
                Pos::MAG => GO_ADVERBS.contains(&t.text.as_str()),
                _ => false,
            });
            let aux = match tokens[j].text.as_str() {
                "하" if !modified && (benefactive || go_cue) => Pos::VX,
                "되" if !modified => Pos::VV,
                _ => continue,
            };
            tokens[j].pos = aux;
            replace_tokens(tokens, i..i + 1, &[("가", Pos::VV), ("게", Pos::EC)]);
        }
    }

    /// 가야 joined to the previous word before 되다/하다 is 가다 + 아야:
    /// 병원가야돼 = 병원 + 가/VV + 아야/EC + 되/VV + 어/EF. The selection reads the
    /// name 가야(伽倻) or 가/JKS + 야하다 there. NIKL 2021 has neither inside one
    /// eojeol with 되다/하다: 가야/NNP is never followed by them, and 야하다 always
    /// starts its eojeol.
    fn fix_joined_gaya(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i + 1 < tokens.len() {
            let (a, b) = (&tokens[i], &tokens[i + 1]);
            let same = a.start == b.start;
            let name = same && a.text == "가야" && a.pos == Pos::NNP
                && matches!(b.text.as_str(), "되" | "하") && matches!(b.pos, Pos::VV | Pos::VX | Pos::XSV);
            let lewd = same && i > 0 && tokens[i - 1].start == a.start
                && a.text == "가" && a.pos == Pos::JKS && b.text == "야하" && b.pos == Pos::VA;
            if name {
                tokens[i + 1].pos = if tokens[i + 1].text == "하" { Pos::VX } else { Pos::VV };
                replace_tokens(tokens, i..i + 1, &[("가", Pos::VV), ("아야", Pos::EC)]);
            } else if lewd {
                replace_tokens(tokens, i..i + 2, &[("가", Pos::VV), ("아야", Pos::EC), ("하", Pos::VX)]);
            }
            i += 1;
        }
    }

    /// Two misreadings of 주다 before its ending: 줄다(shrink) + 래 for 줄래(요) and
    /// the noun 주시(注視) before a pre-final ending (10개 주시겠어요). NIKL 2021
    /// has neither: its 줄래 is 주/VX + ㄹ래/EF, and 주시/NNG is always followed by
    /// 하다, while 주시겠- is 주 + 시/EP + 겠/EP. After a connective 아/어 the verb
    /// is auxiliary (끓여 줄래).
    fn fix_give_verb(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i + 1 < tokens.len() {
            let (stem, next) = (&tokens[i], &tokens[i + 1]);
            let same = stem.start == next.start;
            let shrink = same && stem.text == "줄" && stem.pos == Pos::VV
                && matches!(next.text.as_str(), "래" | "래요") && next.pos == Pos::EF;
            let gaze = same && stem.text == "주시" && stem.pos == Pos::NNG && next.pos == Pos::EP;
            if !shrink && !gaze {
                i += 1;
                continue;
            }
            let after_connective = tokens[..i].iter().rev().find(|t| !is_symbol(t.pos))
                .is_some_and(|t| t.pos == Pos::EC && matches!(t.text.as_str(), "어" | "아" | "여" | "다"));
            let verb = if after_connective { Pos::VX } else { Pos::VV };
            let parts: &[(&str, Pos)] = match (gaze, next.text.as_str()) {
                (true, _) => &[("주", verb), ("시", Pos::EP)],
                (false, "래요") => &[("주", verb), ("ㄹ래", Pos::EF), ("요", Pos::JX)],
                _ => &[("주", verb), ("ㄹ래", Pos::EF)],
            };
            let replaced = if gaze { 1 } else { 2 };
            replace_tokens(tokens, i..i + replaced, parts);
            i += parts.len();
        }
    }

    /// An eojeol cannot begin with an ending, so 라면 there is the noodle:
    /// 라면은 = 라면/NNG + 은/JX, not 라면/EC + 은/JX or a copula with no noun
    /// before it (이/VCP + 라면/EC). NIKL 2021 tags eojeol-initial 라면 NNG 86
    /// times and NA (unanalysable) once, never as an ending. The ending after a
    /// noun (학생이라면) keeps its analysis; a dictionary 라면/NNG would take that
    /// one too (축구선수라면).
    fn fix_initial_ramen(text: &str, tokens: &mut Vec<Token>) {
        let is_ending = |t: &Token| t.text == "라면" && matches!(t.pos, Pos::EC | Pos::EF);
        if !tokens.iter().any(is_ending) {
            return;
        }

        let chars: Vec<char> = text.chars().collect();
        for eojeol in eojeols(tokens).iter().rev() {
            let Some(&first) = eojeol.core.first() else { continue; };
            let surface = chars.get(tokens[first].start..tokens[first].end).unwrap_or_default();
            let word: String = surface.iter().skip_while(|c| !c.is_alphanumeric()).take(2).collect();
            if word != "라면" {
                continue;
            }
            if is_ending(&tokens[first]) {
                tokens[first].pos = Pos::NNG;
                continue;
            }
            let elided_copula = tokens[first].text == "이" && tokens[first].pos == Pos::VCP;
            let Some(&next) = eojeol.core.get(1) else { continue; };
            if elided_copula && is_ending(&tokens[next]) {
                tokens[next].pos = Pos::NNG;
                tokens.remove(first);
            }
        }
    }

    /// 언제 before the copula is the pronoun: 언제였지 = 언제/NP + 이/VCP + 었/EP + 지.
    /// NIKL 2021 tags 언제 NP before 이/VCP in all 38 cases; other adverbs do
    /// take the copula (왜야, 별로야), so the rule is lexical.
    fn fix_eonje_copula(tokens: &mut [Token]) {
        for i in 1..tokens.len() {
            let (prev, cur) = (&tokens[i - 1], &tokens[i]);
            let before_copula = prev.text == "언제" && prev.pos == Pos::MAG
                && cur.pos == Pos::VCP && prev.start == cur.start;
            if before_copula {
                tokens[i - 1].pos = Pos::NP;
            }
        }
    }

    /// Number + counter + copula that the lattice joined into one word or split
    /// without the copula: 6위인 = 위인/NNG, 9도면 = 도면/NNG, 3분일 = 분/NNB +
    /// 일/NNG, 1개였을 = 개이/VV, 4시면 = 시/NNB + 면/EC, 3명이란 = 이란/NNP,
    /// 13살이어서 = 이어서/MAG, 2653건이었다 = 거/NNB + ㄴ/JX + 이/VCP. NIKL 2021
    /// writes all of these as counter/NNB + 이/VCP + ending, and none of the
    /// joined nouns (위인, 살인, 도면, 명일) directly follows a number there.
    fn fix_counter_copula(tokens: &mut Vec<Token>) {
        let mut i = 1;
        while i < tokens.len() {
            let same = |a: &Token, b: &Token| a.start == b.start;
            let last_core = |k: usize| tokens[k + 1..].iter().take_while(|t| t.start == tokens[k].start)
                .all(|t| is_symbol(t.pos));
            let prev_sn = tokens[i - 1].pos == Pos::SN && same(&tokens[i - 1], &tokens[i]);
            if !prev_sn {
                i += 1;
                continue;
            }
            let t = tokens[i].clone();
            // 6위인 = 위인/NNG, 9도면 = 도면/NNG
            if matches!(t.pos, Pos::NNG | Pos::NNP) && last_core(i) {
                let split = ["인", "일", "면"].iter().find_map(|r| {
                    let c = t.text.strip_suffix(r)?;
                    let ok = COUNTERS.contains(&c) && (*r != "면" || vowel_final(c)) && !(*r == "일" && c == "주");
                    ok.then_some((c.to_string(), *r))
                });
                if let Some((c, r)) = split {
                    let ending = match r { "인" => ("ㄴ", Pos::ETM), "일" => ("ㄹ", Pos::ETM), _ => ("면", Pos::EC) };
                    replace_tokens(tokens, i..i + 1, &[(c.as_str(), Pos::NNB), ("이", Pos::VCP), ending]);
                    i += 3;
                    continue;
                }
            }
            // 1개였을 = 개이/VV
            if matches!(t.pos, Pos::VV | Pos::VA) {
                if let Some(c) = t.text.strip_suffix('이').filter(|c| COUNTERS.contains(c)) {
                    let c = c.to_string();
                    replace_tokens(tokens, i..i + 1, &[(c.as_str(), Pos::NNB), ("이", Pos::VCP)]);
                    i += 2;
                    continue;
                }
            }
            // 2653건이었다 = 거/NNB ㄴ/JX 이/VCP
            if t.text == "거" && t.pos == Pos::NNB && i + 2 < tokens.len()
                && tokens[i + 1].text == "ㄴ" && tokens[i + 1].pos == Pos::JX && same(&t, &tokens[i + 1])
                && tokens[i + 2].pos == Pos::VCP && same(&t, &tokens[i + 2])
            {
                replace_tokens(tokens, i..i + 2, &[("건", Pos::NNB)]);
                i += 1;
                continue;
            }
            if t.pos == Pos::NNB && i + 1 < tokens.len() && same(&t, &tokens[i + 1]) {
                let n = &tokens[i + 1];
                // 4시면 = 시/NNB 면/EC
                if matches!(n.pos, Pos::EC | Pos::EF | Pos::ETM | Pos::EP | Pos::ETN)
                    && COUNTERS.contains(&t.text.as_str()) && vowel_final(&t.text)
                {
                    let (start, end) = (n.start, n.end);
                    tokens.insert(i + 1, Token { text: "이".to_string(), pos: Pos::VCP, start, end, score: None });
                    i += 2;
                    continue;
                }
                // 3분일 = 분/NNB 일/NNG
                if n.text == "일" && matches!(n.pos, Pos::NNG | Pos::NNB) && t.text != "주" && last_core(i + 1) {
                    replace_tokens(tokens, i + 1..i + 2, &[("이", Pos::VCP), ("ㄹ", Pos::ETM)]);
                    i += 3;
                    continue;
                }
                // 3명이란 = 이란/NNP, 13살이어서 = 이어서/MAG
                let parts: Option<&[(&str, Pos)]> = match (n.text.as_str(), n.pos) {
                    ("이란", Pos::NNP | Pos::NNG) => Some(&[("이", Pos::VCP), ("란", Pos::ETM)]),
                    ("이어서", Pos::MAG) => Some(&[("이", Pos::VCP), ("어서", Pos::EC)]),
                    _ => None,
                };
                if let Some(parts) = parts {
                    replace_tokens(tokens, i + 1..i + 2, parts);
                    i += 1 + parts.len();
                    continue;
                }
            }
            i += 1;
        }
    }

    /// A vowel-final noun cannot take an ending directly, so the copula was
    /// contracted away: 노랜데 = 노래 + 이/VCP + ㄴ데, 교수셔서 = 교수 + 이/VCP +
    /// 시/EP + 어서. ENDINGS are those whose predicted noun + ending pairs have
    /// the copula in at least 84% of NIKL 2021 references (n >= 15, lowest
    /// 겠/EP 55/65); 었/EP (14/177), 고/EC (18/75), 면/EC (10/24) and ㄴ/ETM
    /// (18/46) mostly come from a misread stem instead. 시/EP after a noun of two
    /// or more syllables has the copula in 54 of 68; 13 of the other 14 are verb
    /// stems read as nouns (지지시고), which were wrong before the insert as well.
    fn fix_hidden_copula(tokens: &mut Vec<Token>) {
        const ENDINGS: &[(&str, Pos)] = &[
            ("ㅂ니다", Pos::EF), ("ㄴ데", Pos::EC), ("ㄴ데", Pos::EF), ("ㄴ가", Pos::EF),
            ("잖아요", Pos::EF), ("거든요", Pos::EF), ("거든", Pos::EF), ("다", Pos::EF),
            ("겠", Pos::EP), ("ㅂ니까", Pos::EF), ("지만", Pos::EC), ("래는", Pos::ETM),
            ("냐면", Pos::EC), ("구나", Pos::EF), ("ㄴ지", Pos::EF), ("ㄴ지", Pos::EC),
            ("더라고", Pos::EF),
        ];

        let mut i = 1;
        while i < tokens.len() {
            let noun = matches!(tokens[i - 1].pos, Pos::NNG | Pos::NNP | Pos::NNB | Pos::NP | Pos::NR | Pos::XSN);
            let honorific = tokens[i].text == "시" && tokens[i].pos == Pos::EP
                && tokens[i - 1].text.chars().count() >= 2;
            let ending = ENDINGS.contains(&(tokens[i].text.as_str(), tokens[i].pos)) || honorific;
            if noun && ending && tokens[i - 1].start == tokens[i].start && vowel_final(&tokens[i - 1].text) {
                let (start, end) = (tokens[i].start, tokens[i].end);
                tokens.insert(i, Token { text: "이".to_string(), pos: Pos::VCP, start, end, score: None });
                i += 2;
                continue;
            }
            i += 1;
        }
    }

    /// An eojeol cannot begin with 시/EP. Before an 어 ending it is 시다 (sour):
    /// 레몬이 셔서 = 시/VA + 어서, and a copula ending the previous eojeol
    /// without an ending of its own was the subject particle 이/JKS.
    fn fix_initial_si(tokens: &mut [Token]) {
        for i in 0..tokens.len().saturating_sub(1) {
            let initial = i == 0 || tokens[i - 1].start != tokens[i].start;
            let si = tokens[i].text == "시" && tokens[i].pos == Pos::EP;
            let ending = matches!(tokens[i + 1].pos, Pos::EC | Pos::EF | Pos::EP | Pos::ETM)
                && tokens[i + 1].start == tokens[i].start
                && tokens[i + 1].text.starts_with('어');
            if !(initial && si && ending) {
                continue;
            }
            tokens[i].pos = Pos::VA;
            if let Some(p) = i.checked_sub(1).filter(|&p| tokens[p].text == "이" && tokens[p].pos == Pos::VCP) {
                tokens[p].pos = Pos::JKS;
            }
        }
    }

    /// A stem that absorbs 아/어 (나, 가, 서) does not show it again before
    /// 시/EP: 짜증나셨죠 = 나/VV + 시/EP + 었/EP + 죠/EF, not 나 + 아/EC + 시/EP.
    fn fix_ec_before_ep(tokens: &mut Vec<Token>) {
        let mut i = 1;
        while i + 1 < tokens.len() {
            let stem = matches!(tokens[i - 1].pos, Pos::VV | Pos::VA | Pos::VX)
                && absorbed_connective(&tokens[i - 1].text).is_some();
            let ec = matches!(tokens[i].text.as_str(), "아" | "어") && tokens[i].pos == Pos::EC;
            let ep = tokens[i + 1].text == "시" && tokens[i + 1].pos == Pos::EP;
            let same = tokens[i - 1].start == tokens[i].start && tokens[i].start == tokens[i + 1].start;
            if stem && ec && ep && same {
                tokens.remove(i);
                continue;
            }
            i += 1;
        }
    }

    /// 불/VV + 시/EP spells every form of 부시다 (dazzle, smash): 부셔서, 부시고.
    /// NIKL 2021 has 부시/VV 11 and 부시/VA 2 against one honorific 불다
    /// (부세요), so the joined stem wins; 피리를 부셨다 becomes 부시/VV too.
    fn fix_busi(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i + 1 < tokens.len() {
            let hit = tokens[i].text == "불" && tokens[i].pos == Pos::VV
                && tokens[i + 1].text == "시" && tokens[i + 1].pos == Pos::EP
                && tokens[i].start == tokens[i + 1].start;
            if hit {
                replace_tokens(tokens, i..i + 2, &[("부시", Pos::VV)]);
            }
            i += 1;
        }
    }

    /// 마시/VV right after a predicate's -지/EC is 말다 + 시/EP: 먹지 마셔요 =
    /// 말/VX + 시/EP + 어요. In NIKL 2021, 187 of these 198 eojeols are 말다
    /// (말/VX 176, 말/VV 9, 마/VX 2); the other 11 are 마시/VV (망설이지 마시고).
    fn fix_ji_malda(tokens: &mut Vec<Token>) {
        let mut i = 1;
        while i < tokens.len() {
            let after_ji = tokens[i - 1].text == "지" && tokens[i - 1].pos == Pos::EC
                && tokens[i - 1].start != tokens[i].start
                && i >= 2 && matches!(tokens[i - 2].pos, Pos::VV | Pos::VA | Pos::VX | Pos::XSV | Pos::XSA | Pos::EP);
            if after_ji && tokens[i].text == "마시" && tokens[i].pos == Pos::VV {
                replace_tokens(tokens, i..i + 1, &[("말", Pos::VX), ("시", Pos::EP)]);
                i += 2;
                continue;
            }
            i += 1;
        }
    }

    /// 하나·둘·셋·넷 take no counter (한 대, 두 대), so 대 after them before 보다
    /// is the verb: 하나 대 봐 = 하나/NR + 대/VV + 어/EC + 보/VX + 아/EF. After these
    /// stand-alone numerals NIKL 2021 has the dependent nouns 중 (44), 간 (2), 내
    /// and 때문 (1 each), never 대.
    fn fix_dae_bo(tokens: &mut Vec<Token>) {
        let mut i = 1;
        while i + 1 < tokens.len() {
            let (prev, cur, next) = (&tokens[i - 1], &tokens[i], &tokens[i + 1]);
            let numeral = prev.pos == Pos::NR && matches!(prev.text.as_str(), "하나" | "둘" | "셋" | "넷")
                && prev.start != cur.start;
            let bare_dae = cur.text == "대" && cur.pos == Pos::NNB && next.start != cur.start;
            let see = next.text == "보" && matches!(next.pos, Pos::VV | Pos::VX)
                && tokens[i + 2..].iter().take_while(|t| t.start == next.start)
                    .all(|t| matches!(t.pos, Pos::EP | Pos::EF | Pos::EC | Pos::SF) || t.text == "요");
            if !numeral || !bare_dae || !see {
                i += 1;
                continue;
            }
            let (start, end) = (cur.start, cur.end);
            tokens[i].pos = Pos::VV;
            tokens[i + 1].pos = Pos::VX;
            tokens.insert(i + 1, Token { text: "어".to_string(), pos: Pos::EC, start, end, score: None });
            i += 3;
        }
    }

    /// 뭐 before a finite 있다 asks what there is: 공휴일 뭐 있어 = … 뭐/NP + 있/VA + 어.
    /// NIKL 2021 tags such a 뭐 NP 15 times and IC 6 times. Before a connective
    /// or adnominal 있다 the filler 뭐 is as common (그것은 뭐 있을 수 없다).
    fn fix_mwo_exist(tokens: &mut [Token]) {
        if !tokens.iter().any(|t| t.text == "뭐" && t.pos == Pos::IC) {
            return;
        }
        let eojeols = eojeols(tokens);
        for k in 0..eojeols.len().saturating_sub(1) {
            let [i] = eojeols[k].core[..] else { continue; };
            let next = &eojeols[k + 1].core;
            let Some(&j) = next.first() else { continue; };
            let exists = tokens[j].text == "있" && matches!(tokens[j].pos, Pos::VA | Pos::VV | Pos::VX);
            let finite = next.iter().any(|&n| tokens[n].pos == Pos::EF);
            if tokens[i].text == "뭐" && tokens[i].pos == Pos::IC && exists && finite {
                tokens[i].pos = Pos::NP;
            }
        }
    }

    /// A native numeral joined to 시야 is an hour and the copula:
    /// 두시야 = 두/MM + 시/NNB + 이/VCP + 야/EF. The lattice has no 시/NNB arc, so
    /// 두/VV + 시/EP, 열두/MM + 시야/NNG or 세시/NNG win instead. NIKL 2021 writes
    /// every joined native numeral + 시 as numeral + 시/NNB (네시 10, 다섯시 10,
    /// 열시 5, 두시 4, 세시 4); the numeral tags follow its spelling.
    fn fix_joined_hour(text: &str, tokens: &mut Vec<Token>) {
        const HOURS: &[(&str, Pos)] = &[
            ("한", Pos::MM), ("두", Pos::MM), ("세", Pos::MM), ("네", Pos::MM),
            ("다섯", Pos::NR), ("여섯", Pos::NR), ("일곱", Pos::NR), ("여덟", Pos::NR),
            ("아홉", Pos::NR), ("열", Pos::NR), ("열한", Pos::MM), ("열두", Pos::MM),
        ];
        if !text.contains("시야") {
            return;
        }

        let chars: Vec<char> = text.chars().collect();
        let mut output = Vec::with_capacity(tokens.len() + 2);
        let mut rest = std::mem::take(tokens).into_iter().peekable();
        while let Some(first) = rest.next() {
            let (start, end) = (first.start, first.end);
            let mut eojeol = vec![first];
            while let Some(token) = rest.next_if(|t| t.start == start) {
                eojeol.push(token);
            }

            let core_len = eojeol.iter().rposition(|t| t.pos != Pos::SF).map_or(0, |i| i + 1);
            let punct: String = eojeol[core_len..].iter().map(|t| t.text.as_str()).collect();
            let surface: String = chars.get(start..end).unwrap_or_default().iter().collect();
            let hour = surface.strip_suffix(punct.as_str())
                .and_then(|core| core.strip_suffix("시야"))
                .and_then(|num| HOURS.iter().find(|(form, _)| *form == num));
            let Some(&(num, num_pos)) = hour else {
                output.extend(eojeol);
                continue;
            };

            let analysis = [(num, num_pos), ("시", Pos::NNB), ("이", Pos::VCP), ("야", Pos::EF)];
            output.extend(analysis.map(|(text, pos)| Token { text: text.to_string(), pos, start, end, score: None }));
            output.extend(eojeol.drain(core_len..));
        }
        *tokens = output;
    }

    /// A predicate stem cannot end a sentence. When its final vowel absorbed the
    /// final ending (기억나? = 기억나 + 아 + ?), restore 아/어 as EF. Without
    /// sentence-final punctuation only when the router reads the input as
    /// conversation (그때 생각나): unpunctuated headline gold leaves such stems
    /// bare or ends them with EC (안끝나, 풀어내), and the router reads those
    /// headlines as written.
    fn fix_bare_stem(tokens: &mut Vec<Token>, register: impl FnOnce() -> Register) {
        let Some(i) = tokens.iter().rposition(|t| t.pos != Pos::SF) else { return; };
        let stem = &tokens[i];
        if !matches!(stem.pos, Pos::VV | Pos::VA | Pos::VX) {
            return;
        }
        let Some(connective) = absorbed_connective(&stem.text) else { return; };
        let ends_with_sf = i + 1 < tokens.len();
        if !ends_with_sf && register() != Register::Spoken {
            return;
        }
        let (start, end) = (stem.start, stem.end);
        tokens.insert(i + 1, Token { text: connective.to_string(), pos: Pos::EF, start, end, score: None });
    }

    /// 였/EP right after a noun hides the copula: 친구였어 = 친구 + 이/VCP + 었/EP + 어.
    /// NIKL 2021 writes the copula in every such eojeol (after NNG 2,036, NNB 283,
    /// NP 97 times); 였/EP follows only predicates (이/VCP, 아니/VCN, 하).
    fn fix_noun_yeot(tokens: &mut Vec<Token>) {
        let mut i = 1;
        while i < tokens.len() {
            let after_noun = matches!(tokens[i - 1].pos,
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP | Pos::XSN);
            let hidden_copula = tokens[i].text == "였" && tokens[i].pos == Pos::EP
                && after_noun && tokens[i - 1].start == tokens[i].start;
            if !hidden_copula {
                i += 1;
                continue;
            }
            let (start, end) = (tokens[i].start, tokens[i].end);
            tokens[i] = Token { text: "이".to_string(), pos: Pos::VCP, start, end, score: None };
            tokens.insert(i + 1, Token { text: "었".to_string(), pos: Pos::EP, start, end, score: None });
            i += 2;
        }
    }

    /// Sentence-final 이야/JX after a noun is the copula and a final ending:
    /// 날이야 = 날 + 이/VCP + 야/EF. In sentence-final eojeols NIKL 2021 has
    /// 이/VCP + 야/EF 424 times and 이야/JX 6 times. After a vowel the copula
    /// drops from the surface (언제야, 거야): NIKL 2021 still writes it there
    /// 1,831 times and has 야/JX after a noun 6 times.
    fn fix_final_iya(tokens: &mut Vec<Token>) {
        let Some(i) = tokens.iter().rposition(|t| t.pos != Pos::SF) else { return; };
        if i == 0 || !matches!(tokens[i].text.as_str(), "이야" | "야") || tokens[i].pos != Pos::JX {
            return;
        }
        let after_noun = matches!(tokens[i - 1].pos,
            Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP | Pos::XSN | Pos::SN);
        if !after_noun || tokens[i - 1].start != tokens[i].start {
            return;
        }
        let (start, end) = (tokens[i].start, tokens[i].end);
        tokens[i] = Token { text: "이".to_string(), pos: Pos::VCP, start, end, score: None };
        tokens.insert(i + 1, Token { text: "야".to_string(), pos: Pos::EF, start, end, score: None });
    }

    /// 이/JKS → 이/XSN before a case particle in the same eojeol. A subject
    /// particle cannot take another case particle, so the 이 after a name is the
    /// hypocoristic suffix: 민영이한테 = 민영 + 이/XSN + 한테/JKB. NIKL 2021 has no
    /// 이/JKS + 한테 in one eojeol. 이/JKS + 요/JX (제가요) is a different, attested
    /// pattern, so the particle must be a case particle.
    fn fix_name_suffix_i(tokens: &mut [Token]) {
        for i in 1..tokens.len().saturating_sub(1) {
            if tokens[i].text != "이" || tokens[i].pos != Pos::JKS {
                continue;
            }
            let (prev, next) = (&tokens[i - 1], &tokens[i + 1]);
            let same_eojeol = prev.start == tokens[i].start && next.start == tokens[i].start;
            let after_noun = matches!(prev.pos, Pos::NNP | Pos::NNG);
            let case_particle = matches!(next.pos,
                Pos::JKS | Pos::JKC | Pos::JKG | Pos::JKO | Pos::JKB | Pos::JKV | Pos::JKQ | Pos::JC);
            if same_eojeol && after_noun && case_particle {
                tokens[i].pos = Pos::XSN;
            }
        }
    }

    /// Recover NNG nouns wrongly decomposed at eojeol start. The codebook
    /// sometimes prefers a copula+ending split (`이/VCP + ㄴX/EC`) or a
    /// determiner+noun split (`이/MM + X/NNG`) for words that should be a
    /// single NNG. This pass merges those splits back when they appear in
    /// eojeol-initial position — `이/VCP` is structurally post-nominal, so an
    /// eojeol-initial 이/VCP is invalid by Korean grammar.
    ///
    /// Whitelist (verified against NIKL MP, expand carefully):
    /// - 어절-시작 `이/VCP + ㄴ지/{EC|EF}` → `인지/NNG` (認知)
    /// - 어절-시작 `이/VCP + 면/EC`         → `이면/NNG` (裏面)
    /// - 어절-시작 `이/MM  + 면/NNG`        → `이면/NNG` (裏面)
    fn fix_vcp_eojeol_start_recovery(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i + 1 < tokens.len() {
            let same_eojeol = tokens[i].start == tokens[i + 1].start;
            let eojeol_start = i == 0 || tokens[i - 1].start != tokens[i].start;
            if !(same_eojeol && eojeol_start) {
                i += 1;
                continue;
            }
            let recovered: Option<&str> = match (
                tokens[i].text.as_str(),
                tokens[i].pos,
                tokens[i + 1].text.as_str(),
                tokens[i + 1].pos,
            ) {
                ("이", Pos::VCP, "ㄴ지", Pos::EC) => Some("인지"),
                ("이", Pos::VCP, "ㄴ지", Pos::EF) => Some("인지"),
                ("이", Pos::VCP, "면", Pos::EC) => Some("이면"),
                ("이", Pos::MM, "면", Pos::NNG) => Some("이면"),
                _ => None,
            };
            if let Some(form) = recovered {
                let span_start = tokens[i].start;
                let span_end = tokens[i + 1].end;
                tokens[i] = Token {
                    text: form.to_string(),
                    pos: Pos::NNG,
                    start: span_start,
                    end: span_end,
                    score: None,
                };
                tokens.remove(i + 1);
                i += 1;
                continue;
            }
            i += 1;
        }
    }

    /// Recover and merge 해요체 endings.
    ///
    /// Two passes (eojeol-final, same eojeol):
    /// 1. **Recovery** — `NNG + 해/NNG + 요/JX` → `NNG + 하/XSV + 아요/EF`.
    ///    The codebook stores high-frequency `X해요` words (감사해요, 공부해요,
    ///    축하해요…) as a 3-morph fallback that the CNN reranker prefers because
    ///    of its segmentation match. Restore the verbal stem.
    /// 2. **Merge** — `(VV|VA|VX|EP|XSV|XSA) + 어/아/EC + 요/JX` →
    ///    `… + 어요/아요/EF`. Combines the orphan 요 보조사 with the preceding
    ///    어/아 EC into a single `어요/아요/EF` morpheme (어때요 → 어떻/VA + 어요/EF).
    fn fix_haeyo_endings(tokens: &mut Vec<Token>) {
        // Pass 1: NNG + 해/NNG + 요/JX recovery
        let mut i = 0;
        while i + 2 < tokens.len() {
            let a_pos = tokens[i].pos;
            let b_pos = tokens[i + 1].pos;
            let c_pos = tokens[i + 2].pos;
            let b_text = tokens[i + 1].text.clone();
            let c_text = tokens[i + 2].text.clone();
            let same_eojeol = tokens[i].start == tokens[i + 1].start
                && tokens[i + 1].start == tokens[i + 2].start;
            let eojeol_end = i + 3 == tokens.len()
                || tokens[i + 3].start != tokens[i + 2].start
                || tokens[i + 3].pos == Pos::SF;
            if same_eojeol && eojeol_end
                && a_pos == Pos::NNG
                && b_pos == Pos::NNG && b_text == "해"
                && c_pos == Pos::JX && c_text == "요"
            {
                let b_start = tokens[i + 1].start;
                let b_end = tokens[i + 1].end;
                let c_start = tokens[i + 2].start;
                let c_end = tokens[i + 2].end;
                tokens[i + 1] = Token {
                    text: "하".to_string(), pos: Pos::XSV,
                    start: b_start, end: b_end, score: None,
                };
                tokens[i + 2] = Token {
                    text: "아요".to_string(), pos: Pos::EF,
                    start: c_start, end: c_end, score: None,
                };
                i += 3;
                continue;
            }
            i += 1;
        }

        // Pass 2: stem + 어/아/EC + 요/JX → stem + 어요/아요/EF
        let mut i = 0;
        while i + 2 < tokens.len() {
            let stem_pos = tokens[i].pos;
            let ec_pos = tokens[i + 1].pos;
            let ec_text = tokens[i + 1].text.clone();
            let jo_pos = tokens[i + 2].pos;
            let jo_text = tokens[i + 2].text.clone();
            let same_eojeol = tokens[i].start == tokens[i + 1].start
                && tokens[i + 1].start == tokens[i + 2].start;
            let eojeol_end = i + 3 == tokens.len()
                || tokens[i + 3].start != tokens[i + 2].start
                || tokens[i + 3].pos == Pos::SF;
            let stem_ok = matches!(stem_pos,
                Pos::VV | Pos::VA | Pos::VX | Pos::EP | Pos::XSV | Pos::XSA);
            let ec_ok = ec_pos == Pos::EC && (ec_text == "어" || ec_text == "아");
            let jo_ok = jo_pos == Pos::JX && jo_text == "요";
            if same_eojeol && eojeol_end && stem_ok && ec_ok && jo_ok {
                let merged = format!("{}요", ec_text);
                let new_start = tokens[i + 1].start;
                let new_end = tokens[i + 2].end;
                tokens[i + 1] = Token {
                    text: merged, pos: Pos::EF,
                    start: new_start, end: new_end, score: None,
                };
                tokens.remove(i + 2);
                i += 2;
                continue;
            }
            i += 1;
        }
    }

    /// 구어 over-segment 회복: stem + (EC|EF "X") + JX("요") → stem + EF("X요").
    /// gold v15k 양방향 빈도 검증으로 통합형 비율 ≥98%인 surface만 화이트리스트.
    /// (구요·는데요는 양립 분포라 제외)
    fn fix_yo_jx_merge(tokens: &mut Vec<Token>) {
        // 구(양립 15:8)·는데(분리 우세 1:6)는 골드 양방향 공존이라 제외 유지.
        const WHITELIST: &[&str] = &[
            "거든", "나", "은데", "네", "께", "니깐",
            "잖아", "으니까", "군", "다면서", "을게", "랄까",
        ];

        let mut i = 0;
        while i + 2 < tokens.len() {
            let stem_pos = tokens[i].pos;
            let mid_pos = tokens[i + 1].pos;
            let mid_text = tokens[i + 1].text.clone();
            let yo_pos = tokens[i + 2].pos;
            let yo_text = tokens[i + 2].text.clone();
            let same_eojeol = tokens[i].start == tokens[i + 1].start
                && tokens[i + 1].start == tokens[i + 2].start;
            let eojeol_end = i + 3 == tokens.len()
                || tokens[i + 3].start != tokens[i + 2].start
                || tokens[i + 3].pos == Pos::SF;
            // Noun/copula/ending stems cover the colloquial copula-elided pattern
            // (그때거든요 = 그때/NNG + 거든/EF + 요, 이거든요 = 이/VCP + 거든/EF + 요)
            // that the original verb-only guard skipped.
            let stem_ok = matches!(stem_pos,
                Pos::VV | Pos::VA | Pos::VX | Pos::EP | Pos::XSV | Pos::XSA
                | Pos::VCP | Pos::NNG | Pos::NNP | Pos::NNB | Pos::EC | Pos::EF | Pos::XSN);
            let mid_ok = (mid_pos == Pos::EC || mid_pos == Pos::EF)
                && WHITELIST.contains(&mid_text.as_str());
            let yo_ok = yo_pos == Pos::JX && yo_text == "요";
            if same_eojeol && eojeol_end && stem_ok && mid_ok && yo_ok {
                let merged = format!("{}요", mid_text);
                let new_start = tokens[i + 1].start;
                let new_end = tokens[i + 2].end;
                tokens[i + 1] = Token {
                    text: merged, pos: Pos::EF,
                    start: new_start, end: new_end, score: None,
                };
                tokens.remove(i + 2);
                i += 2;
                continue;
            }
            i += 1;
        }
    }

    /// 추가 어미 통합. gold v9k 양방향 빈도 검증으로 ≥95% 통합형인 쌍만 화이트리스트.
    /// (어 EC + 도 JX → 어도 EC, 었 EP + 었 EP → 었었 EP 등)
    fn fix_extra_endings(tokens: &mut Vec<Token>) {
        // (s1, p1, s2, p2) → (combined_surface, combined_pos)
        const PAIRS: &[((&str, Pos), (&str, Pos), (&str, Pos))] = &[
            (("어",   Pos::EC), ("도",   Pos::JX), ("어도",   Pos::EC)),
            (("아",   Pos::EC), ("도",   Pos::JX), ("아도",   Pos::EC)),
            (("어야", Pos::EC), ("지",   Pos::EC), ("어야지", Pos::EF)),
            (("다",   Pos::EF), ("더라", Pos::EF), ("다더라", Pos::EF)),
            (("었",   Pos::EP), ("었",   Pos::EP), ("었었",   Pos::EP)),
            (("ㄴ가", Pos::EF), ("요",   Pos::JX), ("ㄴ가요", Pos::EF)),
            (("어",   Pos::EC), ("라",   Pos::EF), ("어라",   Pos::EF)),
            (("지만", Pos::EC), ("은",   Pos::JX), ("지만은", Pos::EC)),
            (("ㄹ게", Pos::EF), ("요",   Pos::JX), ("ㄹ게요", Pos::EF)),
            (("더군", Pos::EF), ("요",   Pos::JX), ("더군요", Pos::EF)),
            (("을래", Pos::EF), ("요",   Pos::JX), ("을래요", Pos::EF)),
            (("지만", Pos::EC), ("요",   Pos::JX), ("지만요", Pos::EF)),
            (("ㄴ다", Pos::EF), ("더라", Pos::EF), ("ㄴ다더라", Pos::EF)),
        ];

        let mut i = 0;
        while i + 1 < tokens.len() {
            let cur_text = tokens[i].text.as_str();
            let cur_pos = tokens[i].pos;
            let nxt_text = tokens[i + 1].text.as_str();
            let nxt_pos = tokens[i + 1].pos;
            let same_eojeol = tokens[i].start == tokens[i + 1].start;
            let mut matched = false;
            if same_eojeol {
                for ((s1, p1), (s2, p2), (sc, pc)) in PAIRS {
                    if cur_text == *s1 && cur_pos == *p1
                        && nxt_text == *s2 && nxt_pos == *p2
                    {
                        let new_start = tokens[i].start;
                        let new_end = tokens[i + 1].end;
                        tokens[i] = Token {
                            text: (*sc).to_string(), pos: *pc,
                            start: new_start, end: new_end, score: None,
                        };
                        tokens.remove(i + 1);
                        matched = true;
                        break;
                    }
                }
            }
            if !matched {
                i += 1;
            }
        }
    }

    /// Promote `<adverb>` + 야/JX (eojeol-final) → MAG + 이/VCP + 야/EF.
    /// Handles colloquial copula-elided endings (별로야, 진짜야, 정말야)
    /// that the lattice never proposes when no sentence-final punctuation
    /// anchors the EF candidate.
    ///
    /// Two trigger paths:
    /// 1. Tokens already shaped as MAG + 야/JX in the same eojeol.
    /// 2. The eojeol surface is `<known adverb>야` (e.g. 별/XSN + 로/JKB + 야/JX
    ///    or 별/NNG + 로/JKB + 야/JX), which the analyzer sometimes prefers
    ///    over the cleaner MAG analysis. Recognised adverbs only.
    fn fix_mag_copula_ya(tokens: &mut Vec<Token>) {
        const KNOWN_ADVERBS: &[&str] = &["별로", "정말", "진짜", "당연", "확실", "분명"];

        let mut i = 0;
        while i + 1 < tokens.len() {
            // Path 1: MAG + 야/JX (same eojeol, eojeol-final)
            let prev_is_mag = tokens[i].pos == Pos::MAG;
            let next = &tokens[i + 1];
            let next_is_ya_jx = next.pos == Pos::JX && next.text == "야";
            let same_eojeol = tokens[i].start == next.start;
            let last_in_eojeol = i + 2 >= tokens.len()
                || tokens[i + 2].start != next.start
                || tokens[i + 2].pos == Pos::SF;
            if prev_is_mag && next_is_ya_jx && same_eojeol && last_in_eojeol {
                let orig = tokens[i + 1].clone();
                tokens[i + 1] = Token {
                    text: "이".to_string(), pos: Pos::VCP,
                    start: orig.start, end: orig.end, score: None,
                };
                tokens.insert(i + 2, Token {
                    text: "야".to_string(), pos: Pos::EF,
                    start: orig.start, end: orig.end, score: None,
                });
                i += 3;
                continue;
            }
            i += 1;
        }

        // Path 2: scan eojeols ending with 야/JX whose surface (minus 야) is a
        // known adverb but was decomposed differently (별/XSN+로/JKB+야/JX,
        // 별/NNG+로/JKB+야/JX, …). Replace the whole run with MAG+VCP+EF.
        let mut start = 0;
        while start < tokens.len() {
            let eojeol_start = tokens[start].start;
            let mut end = start;
            while end + 1 < tokens.len() && tokens[end + 1].start == eojeol_start {
                end += 1;
            }
            // tokens[start..=end] form one eojeol.
            if end > start {
                let last = &tokens[end];
                let prev_to_last = &tokens[end - 1];
                let last_is_ya_jx = last.pos == Pos::JX && last.text == "야";
                let already_fixed = prev_to_last.pos == Pos::VCP;
                if last_is_ya_jx && !already_fixed {
                    let surface: String = tokens[start..end].iter()
                        .map(|t| t.text.as_str()).collect();
                    if KNOWN_ADVERBS.contains(&surface.as_str()) {
                        let orig_start = tokens[start].start;
                        let orig_end = tokens[end].end;
                        let new_tokens = vec![
                            Token { text: surface.clone(), pos: Pos::MAG,
                                start: orig_start, end: orig_end, score: None },
                            Token { text: "이".to_string(), pos: Pos::VCP,
                                start: orig_start, end: orig_end, score: None },
                            Token { text: "야".to_string(), pos: Pos::EF,
                                start: orig_start, end: orig_end, score: None },
                        ];
                        tokens.splice(start..=end, new_tokens);
                        start += 3;
                        continue;
                    }
                }
            }
            start = end + 1;
        }
    }

    /// Recover ~ㄹ게/~을게/EF promise endings on monosyllabic verb stems where
    /// the codebook arc loses to NNB-decomposition or EC fallback.
    ///
    /// Three patterns (each gated to eojeol-final):
    /// - P1: `[하/VV·VX·XSV (1 char)] + ㄹ/ETM + 거/NNB + 이/JKS|JX`
    ///       → `하 + ㄹ게/EF`            (할게 → 하/VV + ㄹ게/EF)
    /// - P2: `[X/VV·VX (1 char, ㄹ-final 종성)] + 게/EC`
    ///       → `X + ㄹ게/EF`             (살게/갈게/들게 → ㄹ게/EF)
    /// - P3: `[X/VV·VX (1 char, has 종성)] + 을/ETM + 거/NNB + 이/JKS|JX`
    ///       → `X + 을게/EF`             (먹을게 → 을게/EF)
    fn fix_lge_endings(tokens: &mut Vec<Token>) {
        // P1 + P3: VV-stem + (ㄹ|을)/ETM + 거/NNB + 이/JKS|JX (eojeol-final)
        let mut i = 0;
        while i + 3 < tokens.len() {
            let stem = &tokens[i];
            let etm = &tokens[i + 1];
            let nnb = &tokens[i + 2];
            let cop = &tokens[i + 3];
            let stem_ok = stem.text.chars().count() == 1
                && matches!(stem.pos, Pos::VV | Pos::VX | Pos::XSV);
            let etm_is_l = etm.pos == Pos::ETM && etm.text == "ㄹ";
            let etm_is_eul = etm.pos == Pos::ETM && etm.text == "을";
            let nnb_ok = nnb.pos == Pos::NNB && nnb.text == "거";
            let cop_ok = matches!(cop.pos, Pos::JKS | Pos::JX) && cop.text == "이";
            let same_eojeol = stem.start == etm.start
                && stem.start == nnb.start
                && stem.start == cop.start;
            let eojeol_start = i == 0 || tokens[i - 1].start != stem.start;
            let eojeol_end = i + 4 == tokens.len()
                || tokens[i + 4].start != stem.start
                || tokens[i + 4].pos == Pos::SF;
            if stem_ok && nnb_ok && cop_ok && same_eojeol && eojeol_start && eojeol_end {
                if etm_is_l {
                    // P1: 할게 → 하/VV + ㄹ게/EF
                    let span_start = stem.start;
                    let span_end = cop.end;
                    let stem_text = stem.text.clone();
                    let stem_pos = stem.pos;
                    let new_tokens = vec![
                        Token { text: stem_text, pos: stem_pos,
                            start: span_start, end: span_end, score: None },
                        Token { text: "ㄹ게".to_string(), pos: Pos::EF,
                            start: span_start, end: span_end, score: None },
                    ];
                    tokens.splice(i..=i + 3, new_tokens);
                    i += 2;
                    continue;
                }
                if etm_is_eul {
                    // P3: 먹을게 → 먹/VV + 을게/EF
                    let span_start = stem.start;
                    let span_end = cop.end;
                    let stem_text = stem.text.clone();
                    let stem_pos = stem.pos;
                    let new_tokens = vec![
                        Token { text: stem_text, pos: stem_pos,
                            start: span_start, end: span_end, score: None },
                        Token { text: "을게".to_string(), pos: Pos::EF,
                            start: span_start, end: span_end, score: None },
                    ];
                    tokens.splice(i..=i + 3, new_tokens);
                    i += 2;
                    continue;
                }
            }
            i += 1;
        }

        // P2: VV-stem (ㄹ-final 종성) + 게/EC (eojeol-final)
        let mut i = 0;
        while i + 1 < tokens.len() {
            let stem = &tokens[i];
            let ec = &tokens[i + 1];
            let stem_ch = stem.text.chars().next();
            let stem_ok = stem.text.chars().count() == 1
                && matches!(stem.pos, Pos::VV | Pos::VX);
            let ec_ok = ec.pos == Pos::EC && ec.text == "게";
            let same_eojeol = stem.start == ec.start;
            let eojeol_start = i == 0 || tokens[i - 1].start != stem.start;
            let eojeol_end = i + 2 == tokens.len()
                || tokens[i + 2].start != stem.start
                || tokens[i + 2].pos == Pos::SF;
            // 종성 코드 8 == ㄹ
            let l_jongseong = stem_ch.map(|c| {
                let code = c as u32;
                if (0xAC00..=0xD7A3).contains(&code) {
                    ((code - 0xAC00) % 28) == 8
                } else { false }
            }).unwrap_or(false);
            if stem_ok && ec_ok && same_eojeol && eojeol_start && eojeol_end && l_jongseong {
                let span_start = stem.start;
                let span_end = ec.end;
                let stem_text = stem.text.clone();
                let stem_pos = stem.pos;
                let new_tokens = vec![
                    Token { text: stem_text, pos: stem_pos,
                        start: span_start, end: span_end, score: None },
                    Token { text: "ㄹ게".to_string(), pos: Pos::EF,
                        start: span_start, end: span_end, score: None },
                ];
                tokens.splice(i..=i + 1, new_tokens);
                i += 2;
                continue;
            }
            i += 1;
        }

        // P4: VV-stem (1 char, has 종성, not ㄹ) + 을/ETM + 게/EC (eojeol-final)
        let mut i = 0;
        while i + 2 < tokens.len() {
            let stem = &tokens[i];
            let etm = &tokens[i + 1];
            let ec = &tokens[i + 2];
            let stem_ch = stem.text.chars().next();
            let stem_ok = stem.text.chars().count() == 1
                && matches!(stem.pos, Pos::VV | Pos::VX);
            let etm_ok = etm.pos == Pos::ETM && etm.text == "을";
            let ec_ok = ec.pos == Pos::EC && ec.text == "게";
            let same_eojeol = stem.start == etm.start && stem.start == ec.start;
            let eojeol_start = i == 0 || tokens[i - 1].start != stem.start;
            let eojeol_end = i + 3 == tokens.len()
                || tokens[i + 3].start != stem.start
                || tokens[i + 3].pos == Pos::SF;
            // 받침이 있고 ㄹ이 아닌 경우 (ㄹ받침은 P2가 처리)
            let valid_jongseong = stem_ch.map(|c| {
                let code = c as u32;
                if (0xAC00..=0xD7A3).contains(&code) {
                    let j = (code - 0xAC00) % 28;
                    j != 0 && j != 8
                } else { false }
            }).unwrap_or(false);
            if stem_ok && etm_ok && ec_ok && same_eojeol
                && eojeol_start && eojeol_end && valid_jongseong
            {
                let span_start = stem.start;
                let span_end = ec.end;
                let stem_text = stem.text.clone();
                let stem_pos = stem.pos;
                let new_tokens = vec![
                    Token { text: stem_text, pos: stem_pos,
                        start: span_start, end: span_end, score: None },
                    Token { text: "을게".to_string(), pos: Pos::EF,
                        start: span_start, end: span_end, score: None },
                ];
                tokens.splice(i..=i + 2, new_tokens);
                i += 2;
                continue;
            }
            i += 1;
        }
    }

    /// Recover `오너/NNG + 라/EF` (eojeol = 오너라) → `오/VV + 너라/EF`.
    /// 오너 (business owner) is a real dict noun (freq 243), so the rewrite
    /// is gated to the eojeol-final `라/EF` pattern that signals the
    /// imperative `오너라` reading. Compound contexts like `회사 오너가` keep
    /// the noun reading because they don't end in 라/EF.
    fn fix_oneora(tokens: &mut Vec<Token>) {
        // Rewrite `오너/NNG`-initial eojeols to `오/VV + 너라/EF` or `오/VV + 너래/EF`.
        // 오너 (business owner) is a real dict noun, but eojeol-final 라/래 signals
        // the imperative/quotative reading of 오다.
        let mut start = 0;
        while start < tokens.len() {
            let eojeol_start = tokens[start].start;
            let eojeol_end_pos = tokens[start].end;
            let mut end = start;
            while end + 1 < tokens.len() && tokens[end + 1].start == eojeol_start {
                end += 1;
            }
            let span_chars = eojeol_end_pos - eojeol_start;
            let head = &tokens[start];
            let head_ok = head.text == "오너" && head.pos == Pos::NNG;

            if head_ok && span_chars == 3 {
                let span_s = eojeol_start;
                let span_e = tokens[end].end;

                // 오너라 → 오/VV + 너라/EF (imperative)
                let last = &tokens[end];
                let is_ra = (last.text == "라" || last.text == "어라"
                    || last.text == "라고" || last.text == "어라고")
                    && matches!(last.pos, Pos::EF | Pos::EC);

                // 오너래 → 오/VV + 너래/EF (quotative: ~라고 해)
                // Catches: 오너/NNG + 래/NNG, 오너/NNG + 래/EF, etc.
                let surface: String = tokens[start..=end].iter()
                    .map(|t| &t.text[..]).collect();
                let is_rae = surface == "오너래";

                if is_ra || is_rae {
                    let ending = if is_rae { "너래" } else { "너라" };
                    let new_tokens = vec![
                        Token { text: "오".to_string(), pos: Pos::VV,
                            start: span_s, end: span_e, score: None },
                        Token { text: ending.to_string(), pos: Pos::EF,
                            start: span_s, end: span_e, score: None },
                    ];
                    tokens.splice(start..=end, new_tokens);
                    start += 2;
                    continue;
                }
            }
            start = end + 1;
        }
    }

    /// Demote `이리/NNP` to `이리/MAG` when it stands alone as an eojeol and
    /// is followed by a verb / adverb / sentence-end. Dictionary-only fix:
    /// `이리` is registered as NNP (proper noun, freq 338) but its dominant
    /// use in colloquial speech is the directional adverb (cf. `저리/MAG`).
    ///
    /// Compound proper nouns like `이리시`/`이리역` are separate dict entries
    /// so they keep their NNP status.
    fn fix_iri_mag(tokens: &mut [Token]) {
        for i in 0..tokens.len() {
            if tokens[i].text != "이리" || tokens[i].pos != Pos::NNP {
                continue;
            }
            let eojeol_start = i == 0 || tokens[i - 1].start != tokens[i].start;
            let eojeol_end = i + 1 == tokens.len()
                || tokens[i + 1].start != tokens[i].start;
            if !eojeol_start || !eojeol_end {
                continue;
            }
            // Allow promotion if next eojeol starts with a verb / adverb /
            // sentence-end punctuation, or there is no next token.
            let safe_next = i + 1 == tokens.len()
                || matches!(tokens[i + 1].pos,
                    Pos::VV | Pos::VA | Pos::VX | Pos::MAG | Pos::SF | Pos::SP);
            if safe_next {
                tokens[i].pos = Pos::MAG;
            }
        }
    }

    /// Lexicalize conjunctive adverbs the lattice over-decomposed in colloquial
    /// contexts: 그래서/그래도 (그렇/VA + 아서|어서/아도|어도/EC) → single MAJ.
    /// Gold is overwhelmingly single-token (그래서 94:5, 그래도 10:1 vs decomposed),
    /// yet garu splits these under noisy spoken-language trigram context.
    /// 그렇게/이렇게/그래 are deliberately NOT merged — gold prefers their decomposition.
    fn fix_geuraeseo_maj(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i + 1 < tokens.len() {
            if tokens[i].text == "그렇" && tokens[i].pos == Pos::VA
                && tokens[i + 1].pos == Pos::EC
                && tokens[i].start == tokens[i + 1].start
            {
                let merged = match tokens[i + 1].text.as_str() {
                    "아서" | "어서" => Some("그래서"),
                    "아도" | "어도" => Some("그래도"),
                    _ => None,
                };
                if let Some(text) = merged {
                    let s = tokens[i].start;
                    let e = tokens[i + 1].end;
                    tokens.splice(i..=i + 1, vec![
                        Token { text: text.to_string(), pos: Pos::MAJ, start: s, end: e, score: None },
                    ]);
                    i += 1;
                    continue;
                }
            }
            i += 1;
        }
    }

    /// 시/NNG → NNB: 의존명사 "~할 때" (추론 시, 학습 시, 종료 시). 명사/XSN 뒤에서만.
    /// 골드 시/NNB 87% (40:6). 숫자(SN) 뒤 시각의 시는 prev가 NNG/XSN이 아니라 미발동.
    fn fix_si_dependent_noun(tokens: &mut [Token]) {
        for i in 1..tokens.len() {
            if tokens[i].text == "시"
                && tokens[i].pos == Pos::NNG
                && matches!(tokens[i - 1].pos, Pos::NNG | Pos::XSN)
            {
                tokens[i].pos = Pos::NNB;
            }
        }
    }

    /// 닫는 따옴표(SS) 직후의 인용격조사 고/라고/이라고를 JKQ로 교정.
    /// 직접인용에서 저빈도 인용동사 문맥이면 트라이그램이 고/EC로 오분석하는데,
    /// 닫는 따옴표에 붙은(같은 어절) 고/라고/이라고는 인용격조사(JKQ)가 확실하다.
    /// 골드 반례 0 (SS+고/라고/이라고은 항상 JKQ). copula-split(이/VCP+라고/EC)도 병합.
    fn fix_quote_jkq(tokens: &mut Vec<Token>) {
        // (1) copula-split: SS + 이/VCP + 라고/EC → 이라고/JKQ (같은 어절)
        let mut i = 1;
        while i + 1 < tokens.len() {
            if tokens[i - 1].pos == Pos::SS
                && tokens[i].text == "이" && tokens[i].pos == Pos::VCP
                && tokens[i + 1].text == "라고" && tokens[i + 1].pos == Pos::EC
                && tokens[i - 1].start == tokens[i].start
                && tokens[i].start == tokens[i + 1].start
            {
                let s = tokens[i].start;
                let e = tokens[i + 1].end;
                tokens.splice(i..=i + 1, vec![
                    Token { text: "이라고".into(), pos: Pos::JKQ, start: s, end: e, score: None },
                ]);
            }
            i += 1;
        }
        // (2) form-match: SS 직후 고/라고/이라고 → JKQ (같은 어절)
        for i in 1..tokens.len() {
            if tokens[i - 1].pos == Pos::SS
                && tokens[i - 1].start == tokens[i].start
                && matches!(tokens[i].text.as_str(), "고" | "라고" | "이라고")
            {
                tokens[i].pos = Pos::JKQ;
            }
        }
    }

    /// Fix 가/JKS → 가/VV when it's the last morpheme of an eojeol
    /// preceded by MAG (directional adverb). "저리가" → 저리/MAG + 가/VV.
    fn fix_mag_ga_vv(tokens: &mut [Token]) {
        for i in 1..tokens.len() {
            if tokens[i].text != "가" || tokens[i].pos != Pos::JKS {
                continue;
            }
            if tokens[i - 1].pos != Pos::MAG {
                continue;
            }
            let same_eojeol = tokens[i - 1].start == tokens[i].start;
            let eojeol_end = i + 1 == tokens.len()
                || tokens[i + 1].start != tokens[i].start;
            if same_eojeol && eojeol_end {
                tokens[i].pos = Pos::VV;
            }
        }
    }

    /// Fix 와/JKB|JC → 오/VV + 아/EC when preceded by MAG in same eojeol.
    /// "빨리와" → 빨리/MAG + 오/VV + 아/EC.
    fn fix_mag_wa_vv(tokens: &mut Vec<Token>) {
        let mut i = 1;
        while i < tokens.len() {
            if tokens[i].text != "와" || !matches!(tokens[i].pos, Pos::JKB | Pos::JC) {
                i += 1;
                continue;
            }
            if tokens[i - 1].pos != Pos::MAG {
                i += 1;
                continue;
            }
            let same_eojeol = tokens[i - 1].start == tokens[i].start;
            let eojeol_end = i + 1 == tokens.len()
                || tokens[i + 1].start != tokens[i].start;
            if same_eojeol && eojeol_end {
                let s = tokens[i].start;
                let e = tokens[i].end;
                tokens.splice(i..=i, vec![
                    Token { text: "오".to_string(), pos: Pos::VV, start: s, end: e, score: None },
                    Token { text: "아".to_string(), pos: Pos::EC, start: s, end: e, score: None },
                ]);
                i += 2;
                continue;
            }
            i += 1;
        }
    }

    /// Merge ㄴ/ETM + 데/NNB → ㄴ데/EC after XSA/VA/VV.
    /// Handles 볼만한데, 갈만한데 etc. where Viterbi prefers the split.
    fn fix_nde_merge(tokens: &mut Vec<Token>) {
        let mut i = 1;
        while i + 1 < tokens.len() {
            if tokens[i].text == "ㄴ" && tokens[i].pos == Pos::ETM
                && tokens[i + 1].text == "데" && tokens[i + 1].pos == Pos::NNB
                && matches!(tokens[i - 1].pos, Pos::XSA | Pos::VA | Pos::VV | Pos::VX)
                && tokens[i].start == tokens[i + 1].start
            {
                let s = tokens[i].start;
                let e = tokens[i + 1].end;
                tokens.splice(i..=i + 1, [
                    Token { text: "ㄴ데".to_string(), pos: Pos::EC, start: s, end: e, score: None },
                ]);
                continue;
            }
            i += 1;
        }
    }

    /// Fix eojeol-initial "X/JKS|EC|NNG + 보/VV + 아…" → "X/VV + 아/EC + 보/VX + 아…".
    /// Handles 가봐, 가봐도, 가봐서 etc. The stem vowel absorbed the connective,
    /// which is restored. X must open the eojeol: after a stem it is already an
    /// ending (켜/VV 어/EC 보/VX, 오/VV 나/EF 보/VX). An ending cannot open an
    /// eojeol, so X/EC + 보/VX is fixed before any ending (자볼까, 자보자) when
    /// only endings follow: 아/EC 보/VX ㄴ/ETM 단자/NNG is a misread name.
    fn fix_bwa_auxiliary(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i + 2 < tokens.len() {
            let opens_eojeol = i == 0 || tokens[i - 1].start != tokens[i].start;
            let same_eojeol = tokens[i].start == tokens[i + 1].start
                && tokens[i + 1].start == tokens[i + 2].start;
            let fixable = matches!(tokens[i].pos, Pos::JKS | Pos::EC | Pos::NNG)
                && tokens[i].text.chars().count() == 1;
            let bo_ok = tokens[i + 1].text == "보"
                && matches!(tokens[i + 1].pos, Pos::VV | Pos::VX);
            let only_endings = || tokens[i + 2..].iter()
                .take_while(|t| t.start == tokens[i].start)
                .all(|t| matches!(t.pos, Pos::EP | Pos::EF | Pos::EC | Pos::ETM | Pos::ETN | Pos::SF));
            let ending_ok = matches!(tokens[i + 2].text.as_str(),
                "아" | "아도" | "아서" | "아야" | "아요")
                || (tokens[i].pos == Pos::EC && tokens[i + 1].pos == Pos::VX && only_endings());
            let connective = absorbed_connective(&tokens[i].text);
            let Some(connective) = connective.filter(|_| {
                opens_eojeol && same_eojeol && fixable && bo_ok && ending_ok
            }) else {
                i += 1;
                continue;
            };

            tokens[i].pos = Pos::VV;
            tokens[i + 1].pos = Pos::VX;
            let (start, end) = (tokens[i].start, tokens[i].end);
            tokens.insert(i + 1, Token {
                text: connective.to_string(), pos: Pos::EC, start, end, score: None,
            });
            i += 4;
        }
    }

    /// Fix NNG → MM for common determiners: 전, 한, 그런, 이런, 저런, 어떤, 새, 헌, 옛
    fn fix_mm_determiners(tokens: &mut [Token]) {
        const MM_WORDS: &[&str] = &["전", "그런", "이런", "저런", "어떤", "새", "헌", "옛", "온"];
        for i in 0..tokens.len().saturating_sub(1) {
            if tokens[i].pos != Pos::NNG { continue; }
            let form = tokens[i].text.as_str();
            let next_pos = tokens[i + 1].pos;
            let followed_by_noun = matches!(next_pos,
                Pos::NNG | Pos::NNP | Pos::NNB | Pos::NR | Pos::NP | Pos::XPN);
            if followed_by_noun && MM_WORDS.contains(&form) {
                tokens[i].pos = Pos::MM;
            }
        }
    }

    /// Merge a same-eojeol 그렇/이렇/저렇/어떻(VA)·그러/이러/저러/어떠(VV) + ㄴ/은(ETM)
    /// decomposition back into the determiner 그런/이런/저런/어떤/MM. The lattice
    /// splits these determiners into an adjective/verb + adnominal ending (그렇/VA
    /// + 은/ETM), but the gold labels them as single MM (그런 103·이런 98·어떤 39건).
    /// Guard: ETM must be ㄴ/ᆫ/은 only — `ㄹ`(그럴) and `는`(그러는) are genuine
    /// verb forms, not determiners. `한`(하/VV+ㄴ) and 색채형용사(하얀/빨간)는 골드가
    /// 양방향이라 제외.
    fn fix_geureon_mm(tokens: &mut Vec<Token>) {
        const DET: &[(&str, Pos, &str)] = &[
            ("그렇", Pos::VA, "그런"), ("그러", Pos::VV, "그런"),
            ("이렇", Pos::VA, "이런"), ("이러", Pos::VV, "이런"),
            ("저렇", Pos::VA, "저런"), ("저러", Pos::VV, "저런"),
            ("어떻", Pos::VA, "어떤"), ("어떠", Pos::VV, "어떤"),
        ];
        let mut i = 0;
        while i + 1 < tokens.len() {
            let etm_ok = tokens[i + 1].pos == Pos::ETM
                && matches!(tokens[i + 1].text.as_str(), "ㄴ" | "ᆫ" | "은");
            let same_eojeol = tokens[i].start == tokens[i + 1].start;
            let det = DET.iter().find(|(stem, pos, _)|
                tokens[i].text == *stem && tokens[i].pos == *pos);
            if let (Some((_, _, surface)), true, true) = (det, etm_ok, same_eojeol) {
                let (s, e) = (tokens[i].start, tokens[i + 1].end);
                tokens[i] = Token {
                    text: (*surface).to_string(), pos: Pos::MM,
                    start: s, end: e, score: None,
                };
                tokens.remove(i + 1);
                i += 1;
                continue;
            }
            i += 1;
        }
    }

    /// Merge a same-eojeol 시/으시(EP) + 아요/어요(EF) back into the fused polite
    /// ending 세요/으세요(EF). The lattice splits the contracted polite ending
    /// (주세요 = 주/VV + 시/EP + 어요/EF) but the gold keeps it as a single EF
    /// (세요/으세요 47건, 분리형 0건). Distinct from the -시- separation principle
    /// (드시=들+시), which applies to lexical honorifics, not this fused ending.
    fn fix_seyo_merge(tokens: &mut Vec<Token>) {
        let mut i = 0;
        while i + 1 < tokens.len() {
            let ep_ok = tokens[i].pos == Pos::EP
                && matches!(tokens[i].text.as_str(), "시" | "으시");
            let ef_ok = tokens[i + 1].pos == Pos::EF
                && matches!(tokens[i + 1].text.as_str(), "아요" | "어요");
            let same_eojeol = tokens[i].start == tokens[i + 1].start;
            if ep_ok && ef_ok && same_eojeol {
                let surface = if tokens[i].text == "시" { "세요" } else { "으세요" };
                let (s, e) = (tokens[i].start, tokens[i + 1].end);
                tokens[i] = Token {
                    text: surface.to_string(), pos: Pos::EF,
                    start: s, end: e, score: None,
                };
                tokens.remove(i + 1);
                i += 1;
                continue;
            }
            i += 1;
        }
    }

    /// Recover the pronoun+topic "저는" misanalysed as the verb 절/VV(절다) +
    /// 는/ETM. When the standalone eojeol is exactly 저는, the 저/NP + 는/JX
    /// reading dominates the gold entirely (절/VV+는/ETM 골드 0건). Guarded to a
    /// standalone 저는 eojeol so genuine 절다 forms in longer eojeols are untouched.
    fn fix_jeoneun_np(tokens: &mut [Token]) {
        for i in 0..tokens.len().saturating_sub(1) {
            let pat = tokens[i].text == "절" && tokens[i].pos == Pos::VV
                && tokens[i + 1].text == "는" && tokens[i + 1].pos == Pos::ETM;
            let same_eojeol = tokens[i].start == tokens[i + 1].start;
            let eojeol_start = i == 0 || tokens[i - 1].start != tokens[i].start;
            let eojeol_end = i + 2 >= tokens.len()
                || tokens[i + 2].start != tokens[i + 1].start;
            if pat && same_eojeol && eojeol_start && eojeol_end {
                tokens[i].text = "저".to_string();
                tokens[i].pos = Pos::NP;
                tokens[i + 1].pos = Pos::JX;
            }
        }
    }

    /// Merge consecutive single-char SL or SN tokens that are adjacent.
    fn merge_sl_sn_tokens(tokens: Vec<Token>) -> Vec<Token> {
        if tokens.is_empty() {
            return tokens;
        }
        let mut merged: Vec<Token> = Vec::new();
        for token in tokens {
            if let Some(last) = merged.last_mut() {
                if last.pos == token.pos
                    && (last.pos == Pos::SL || last.pos == Pos::SN || last.pos == Pos::SH)
                    && last.end == token.start
                    && (last.text.chars().count() == 1 || token.text.chars().count() == 1)
                {
                    last.text.push_str(&token.text);
                    last.end = token.end;
                    continue;
                }
            }
            merged.push(token);
        }
        merged
    }

    /// Inject eojeol cache entries as competing arcs in the lattice.
    ///
    /// Must run *after* `build_lattice` (which dedups dictionary/codebook arcs),
    /// so cache arcs are never deduped against them. `analyze` and `analyze_topn`
    /// share this so the two chains cannot drift apart.
    fn inject_cache_arcs(&self, text: &str, arcs: &mut Vec<LatticeArc>) {
        if self.eojeol_cache.is_empty() {
            return;
        }
        let mut char_offset = 0usize;
        for eojeol in text.split_whitespace() {
            let byte_start = text[char_offset..].find(eojeol)
                .map(|p| char_offset + p)
                .unwrap_or(char_offset);
            let eojeol_char_start = text[..byte_start].chars().count();
            let eojeol_char_end = eojeol_char_start + eojeol.chars().count();
            let cached = match self.eojeol_cache.get(eojeol) {
                Some(morphs) => Some((morphs, eojeol_char_start, eojeol_char_end)),
                None => self.cached_core(eojeol)
                    .map(|(morphs, lead, len)| (morphs, eojeol_char_start + lead, eojeol_char_start + lead + len)),
            };

            if let Some((cached_morphs, arc_start, arc_end)) = cached {
                let morphemes: Vec<(String, Pos)> = cached_morphs.iter()
                    .map(|(f, p)| (f.clone(), *p))
                    .collect();

                // -1.0: 캐시 우선순위. 스윕 실측(research-history #54)에서 -0.5~-1.5가
                // 평탄한 최적이고 -2.0 이하는 단조 하락한다(-3.0 −0.03pp, -6.0 −0.11pp).
                // For the last eojeol ending with EC, weaken the bonus so Viterbi
                // can choose EF if the SF-aware arc provides a better path.
                let is_last_eojeol = !text[byte_start + eojeol.len()..].chars()
                    .any(|c| !c.is_whitespace()
                        && !matches!(c, '.' | '!' | '?' | '…')
                        && !(c >= '\u{3131}' && c <= '\u{3163}'));
                let last_is_ec = cached_morphs.last()
                    .map_or(false, |(_, p)| *p == Pos::EC);
                let cache_cost = if is_last_eojeol && last_is_ec { -0.5 } else { -1.0 };

                arcs.push(LatticeArc {
                    start: arc_start,
                    end: arc_end,
                    morphemes,
                    cost: cache_cost,
                });
            }

            char_offset = byte_start + eojeol.len();
        }

    }

    /// Cached interjection of an eojeol whose punctuation is not part of the
    /// key (`어,` → `어/IC`), with the core's char offset and length in the
    /// eojeol. Other entries keep the exact key: bare `왔다` or `한다` is cached
    /// for mid-sentence contexts that differ from `왔다.` or `-게 한다.`.
    fn cached_core(&self, eojeol: &str) -> Option<(&Vec<(String, Pos)>, usize, usize)> {
        let is_punct = |c: char| matches!(classify_oov_char(c),
            Pos::SF | Pos::SP | Pos::SS | Pos::SE | Pos::SO);
        let after_lead = eojeol.trim_start_matches(is_punct);
        let core = after_lead.trim_end_matches(is_punct);
        if core.is_empty() || core.len() == eojeol.len() {
            return None;
        }
        let morphs = self.eojeol_cache.get(core)?;
        if !matches!(morphs.as_slice(), [(_, Pos::IC)]) {
            return None;
        }
        let lead = eojeol[..eojeol.len() - after_lead.len()].chars().count();
        Some((morphs, lead, core.chars().count()))
    }

    fn arc_feature_list(chars: &[char], arc: &LatticeArc, out: &mut Vec<u32>) {
        let at_start = arc.start == 0 || chars.get(arc.start - 1).map_or(true, |c| c.is_whitespace());
        let at_end = chars.get(arc.end).map_or(true, |c| c.is_whitespace());
        crate::search::arc_features(&arc.morphemes, arc.end.saturating_sub(arc.start),
                                    at_start, at_end, out);
    }

    /// Section 18 판별기로 본 입력의 말투. 판별기가 없으면 문어로 본다.
    pub(crate) fn register(&self, text: &str) -> Register {
        let spoken = self.search_cost.as_ref().is_some_and(|s| s.routes_spoken(text));
        if spoken { Register::Spoken } else { Register::Written }
    }

    /// Section 18: 아크 비용에 학습된 선형 보정을 더한다.
    fn apply_search_costs(&self, text: &str, arcs: &mut [LatticeArc]) {
        let Some(search) = &self.search_cost else { return; };
        if !search.applies(text) { return; }
        let chars: Vec<char> = text.chars().collect();
        let mut features = Vec::new();
        for arc in arcs.iter_mut() {
            features.clear();
            Self::arc_feature_list(&chars, arc, &mut features);
            arc.cost += search.delta(&features);
        }
    }

    /// 연구용: 탐색 비용 보정 없이 만든 래티스와 아크별 feature.
    #[doc(hidden)]
    pub fn lab_lattice(&self, text: &str) -> LabLattice {
        let mut arcs = self.build_lattice(text);
        self.inject_cache_arcs(text, &mut arcs);
        let chars: Vec<char> = text.chars().collect();
        let features = arcs.iter().map(|arc| {
            let mut out = Vec::new();
            Self::arc_feature_list(&chars, arc, &mut out);
            out
        }).collect();
        let base = arcs.iter().map(|a| a.cost).collect();
        LabLattice { arcs, base, features }
    }

    /// 연구용: `base + scale × w·φ` 비용으로 rank1 경로의 아크 인덱스 열.
    #[doc(hidden)]
    pub fn lab_best(&self, text: &str, lat: &mut LabLattice, weights: &[f32], scale: f32) -> Vec<usize> {
        for (i, arc) in lat.arcs.iter_mut().enumerate() {
            let sum: f32 = lat.features[i].iter().map(|&f| weights[f as usize]).sum();
            arc.cost = lat.base[i] + scale * sum;
        }
        self.viterbi_nbest_paths(text, &lat.arcs, 1).into_iter().next()
            .map(|(_, _, path)| path).unwrap_or_default()
    }

    /// 연구용: 아크 형태소를 이어 붙이면 정답 형태소열과 같아지는 최소 기본 비용 경로.
    /// 같음은 자모 정규화와 EP·어미의 아/어 교체만 허용한다. 후처리 결과는 따로 확인한다.
    #[doc(hidden)]
    pub fn lab_gold(&self, text: &str, lat: &LabLattice, gold: &[(String, Pos)]) -> Option<Vec<usize>> {
        fn canon(form: &str, pos: Pos) -> (String, Pos) {
            let f = normalize_jamo(form);
            let f = match pos {
                Pos::EP if f.starts_with('았') || f.starts_with('였') => format!("었{}", &f[3..]),
                Pos::EC | Pos::EF if f.starts_with('아') => format!("어{}", &f[3..]),
                _ => f,
            };
            (f, pos)
        }
        let chars: Vec<char> = text.chars().collect();
        let (n, m) = (chars.len(), gold.len());
        let goal: Vec<(String, Pos)> = gold.iter().map(|(f, p)| canon(f, *p)).collect();
        let keys: Vec<Vec<(String, Pos)>> = lat.arcs.iter()
            .map(|a| a.morphemes.iter().map(|(f, p)| canon(f, *p)).collect()).collect();
        let mut from: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (i, a) in lat.arcs.iter().enumerate() {
            if a.end > a.start && a.end <= n && !a.morphemes.is_empty() {
                from[a.start].push(i);
            }
        }
        let width = m + 1;
        let mut cost = vec![f32::INFINITY; (n + 1) * width];
        let mut back: Vec<(usize, usize)> = vec![(usize::MAX, usize::MAX); (n + 1) * width];
        cost[0] = 0.0;
        for p in 0..=n {
            for j in 0..=m {
                let here = cost[p * width + j];
                if !here.is_finite() { continue; }
                if p < n && chars[p].is_whitespace() {
                    let to = (p + 1) * width + j;
                    if here < cost[to] { cost[to] = here; back[to] = (p * width + j, usize::MAX); }
                }
                for &ai in &from[p] {
                    let k = keys[ai].len();
                    if j + k > m || keys[ai][..] != goal[j..j + k] { continue; }
                    let to = lat.arcs[ai].end * width + j + k;
                    let c = here + lat.base[ai];
                    if c < cost[to] { cost[to] = c; back[to] = (p * width + j, ai); }
                }
            }
        }
        let mut at = n * width + m;
        if !cost[at].is_finite() { return None; }
        let mut path = Vec::new();
        while at != 0 {
            let (prev, arc) = back[at];
            if arc != usize::MAX { path.push(arc); }
            at = prev;
        }
        path.reverse();
        Some(path)
    }

    /// 연구용: 아크 경로를 `analyze_topn` 후보와 같은 방식으로 토큰화·후처리한다.
    #[doc(hidden)]
    pub fn lab_process(&self, text: &str, lat: &LabLattice, path: &[usize]) -> Vec<Token> {
        let chars: Vec<char> = text.chars().collect();
        let raw = Self::path_tokens(&lat.arcs, path, &chars);
        Self::postprocess_candidate(&Self::eojeol_boundaries(text), raw)
    }

    /// Change one POS only when the final eojeol still exactly matches its cache.
    pub(crate) fn apply_context_cache(&self, text: &str, tokens: &mut [Token]) {
        let Some(context) = &self.context_cache else { return; };
        let words: Vec<&str> = text.split_whitespace().collect();
        let mut byte_offset = 0;
        for (i, &word) in words.iter().enumerate() {
            let start = byte_offset + text[byte_offset..].find(word).unwrap_or(0);
            byte_offset = start + word.len();
            let Some(alt) = context.entries.get(word) else { continue; };
            let Some(base) = self.eojeol_cache.get(word) else { continue; };
            let previous = i.checked_sub(1).map(|j| words[j]);
            let next = words.get(i + 1).copied();
            if !ContextCache::matches(&alt.guards, previous, next) { continue; }
            let char_start = text[..start].chars().count();
            let char_end = char_start + word.chars().count();
            let Some(first) = tokens.iter().position(|t| t.start < char_end && char_start < t.end)
                else { continue; };
            let count = tokens[first..].iter().take_while(|t| t.start < char_end).count();
            let local = &mut tokens[first..first + count];
            if local.len() != base.len() || alt.morphemes.len() != base.len() { continue; }
            if !local.iter().zip(base).all(|(t, (form, pos))|
                t.start == char_start && t.end == char_end && t.text == *form && t.pos == *pos)
            { continue; }
            if !base.iter().zip(&alt.morphemes).all(|((a, _), (b, _))| a == b) { continue; }
            let mut changed = base.iter().zip(&alt.morphemes).enumerate()
                .filter_map(|(i, ((_, old), (_, new)))| (old != new).then_some((i, *new)));
            let Some((index, pos)) = changed.next() else { continue; };
            if changed.next().is_some() { continue; }
            if self.user_dict.contains_key(word) || self.user_dict.contains_key(&base[index].0) {
                continue;
            }
            local[index].pos = pos;
        }
    }

    /// Section 17: 어절의 최종 형태·POS·span 열이 규칙의 원래 열과 같으면 POS 하나만 바꾼다.
    pub(crate) fn apply_context_rules(&self, text: &str, tokens: &mut [Token]) {
        let Some(rules) = &self.context_rules else { return; };
        let words: Vec<&str> = text.split_whitespace().collect();
        let mut byte_offset = 0;
        for (i, &word) in words.iter().enumerate() {
            let start = byte_offset + text[byte_offset..].find(word).unwrap_or(0);
            byte_offset = start + word.len();
            let Some(candidates) = rules.entries.get(word) else { continue; };
            let char_start = text[..start].chars().count();
            let char_end = char_start + word.chars().count();
            let Some(first) = tokens.iter().position(|t| t.start < char_end && char_start < t.end)
                else { continue; };
            let count = tokens[first..].iter().take_while(|t| t.start < char_end).count();
            let local = &mut tokens[first..first + count];
            if !local.iter().all(|t| t.start == char_start && t.end == char_end) { continue; }
            let Some(rule) = candidates.iter().find(|r| r.source.len() == local.len()
                && r.source.iter().zip(local.iter()).all(|((f, p), t)| t.text == *f && t.pos == *p))
                else { continue; };
            let previous = i.checked_sub(1).map(|j| words[j]);
            let next = words.get(i + 1).copied();
            if !ContextRules::matches(&rule.guards, previous, next) { continue; }
            if self.user_dict.contains_key(word)
                || rule.source.iter().any(|(form, _)| self.user_dict.contains_key(form)) {
                continue;
            }
            local[rule.index].pos = rule.pos;
        }
    }

    /// 토큰에 씌울 어절 단위 span을 고른다.
    ///
    /// 토큰이 한 어절 안에 있으면 그 어절 범위를 그대로 쓴다(기존 동작).
    /// 공백을 가로지르는 아크(사전의 다어절 고유명사 — `류마티스 관절염`,
    /// `바이에른 뮌헨` 등)는 겹치는 어절을 모두 합친다. 예전에는 `token.start`가
    /// 속한 **첫 어절로 잘려** `류마티스 관절염/NNP[0:4]`처럼 표면보다 짧은
    /// span이 나왔다.
    fn eojeol_span_for(boundaries: &[(usize, usize)], token: &Token) -> (usize, usize) {
        let mut it = boundaries.iter().filter(|&&(s, e)| s < token.end && e > token.start);
        match it.next() {
            Some(&(s0, e0)) => (s0, it.last().map_or(e0, |&(_, e)| e)),
            None => (token.start, token.end),
        }
    }

    /// Fallback tokenization when Viterbi fails to reach end.
    fn fallback_tokenize(&self, text: &str) -> (Vec<Token>, f32) {
        let chars: Vec<char> = text.chars().collect();
        let mut tokens = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            if chars[i].is_whitespace() {
                i += 1;
                continue;
            }
            let pos = classify_oov_char(chars[i]);
            tokens.push(Token {
                text: normalize_jamo(&chars[i].to_string()),
                pos,
                start: i,
                end: i + 1,
                score: None,
            });
            i += 1;
        }
        let tokens = Self::merge_sl_sn_tokens(tokens);
        (tokens, self.oov_penalty * chars.len() as f32)
    }

    // -----------------------------------------------------------------------
    // Public API
    // -----------------------------------------------------------------------

    /// Analyze text, returning morphological tokens.
    ///
    /// Builds a full-sentence lattice where eojeol cache entries are injected as
    /// low-cost arcs competing with Viterbi alternatives. This allows cross-eojeol
    /// trigram context to disambiguate homographs like "나는" (NP+JX vs VV+ETM).
    pub fn analyze(&self, text: &str) -> AnalyzeResult {
        if text.is_empty() {
            return AnalyzeResult {
                tokens: vec![],
                score: 0.0,
                elapsed_ms: 0.0,
            };
        }

        let t0 = now_ms();

        // Build full-sentence lattice with cache entries as arcs
        let mut arcs = self.build_lattice(text);

        self.inject_cache_arcs(text, &mut arcs);
        self.apply_search_costs(text, &mut arcs);

        // Run sentence-level Viterbi on the full lattice
        let (raw_tokens, score) = self.viterbi(text, &arcs);

        // Assign eojeol-level spans
        let mut tokens = Vec::with_capacity(raw_tokens.len());
        let mut eojeol_boundaries: Vec<(usize, usize)> = Vec::new();
        let mut char_offset = 0;
        for eojeol in text.split_whitespace() {
            let byte_start = text[char_offset..].find(eojeol)
                .map(|p| char_offset + p).unwrap_or(char_offset);
            let cs = text[..byte_start].chars().count();
            let ce = cs + eojeol.chars().count();
            eojeol_boundaries.push((cs, ce));
            char_offset = byte_start + eojeol.len();
        }

        for token in raw_tokens {
            let (es, ee) = Self::eojeol_span_for(&eojeol_boundaries, &token);
            tokens.push(Token { start: es, end: ee, ..token });
        }

        // Post-process
        Self::fix_vx(&mut tokens);
        Self::fix_vx_main(&mut tokens);
        Self::fix_jc_jkb(&mut tokens);
        Self::fix_nnb(&mut tokens);
        Self::fix_xsn_xpn(&mut tokens);
        Self::fix_mm(&mut tokens);
        Self::fix_jkc(&mut tokens);
        Self::fix_jx_jc(&mut tokens);
        Self::fix_nnb_no_etm(&mut tokens);
        Self::fix_xpn_standalone(&mut tokens);
        Self::fix_ec_eos(&mut tokens);
        Self::fix_imperative_ra(&mut tokens);
        Self::fix_deusi_honorific(&mut tokens);
        Self::fix_vcp(&mut tokens);
        Self::fix_noun_inga_copula(&mut tokens);
        Self::fix_present_copula(&mut tokens);
        Self::fix_it_copula(&mut tokens);
        Self::fix_colloquial_pronouns(&mut tokens);
        Self::fix_jeoneun_np(&mut tokens);
        Self::fix_vcp_eojeol_start_recovery(&mut tokens);
        Self::fix_nde_merge(&mut tokens);
        Self::fix_mag_ga_vv(&mut tokens);
        Self::fix_mag_wa_vv(&mut tokens);
        Self::fix_bwa_auxiliary(&mut tokens);
        Self::fix_mm_determiners(&mut tokens);
        Self::fix_geureon_mm(&mut tokens);
        Self::fix_seyo_merge(&mut tokens);
        Self::fix_geuraeseo_maj(&mut tokens);
        Self::fix_si_dependent_noun(&mut tokens);
        Self::fix_quote_jkq(&mut tokens);

        AnalyzeResult {
            tokens,
            score,
            elapsed_ms: now_ms() - t0,
        }
    }

    /// Re-apply the adjective-root XSV→XSA override. Called from the analyzer
    /// after CNN POS reranking, since CNN may flip XSA back to XSV based on its
    /// NIKL-trained distribution.
    pub fn apply_adj_root_xsa(tokens: &mut [Token]) {
        for i in 1..tokens.len() {
            if tokens[i].text != "하" {
                continue;
            }
            // XSV → XSA when prev NNG is in adjective root whitelist
            if tokens[i].pos == Pos::XSV
                && tokens[i - 1].pos == Pos::NNG
                && ADJ_ROOTS.binary_search(&tokens[i - 1].text.as_str()).is_ok()
            {
                tokens[i].pos = Pos::XSA;
            }
            // XR + 하 → always XSA (XR roots are unbound adjective stems)
            if tokens[i - 1].pos == Pos::XR
                && matches!(tokens[i].pos, Pos::XSV | Pos::VV | Pos::VA)
            {
                tokens[i].pos = Pos::XSA;
            }
        }
    }

    #[doc(hidden)]
    pub fn dump_arcs(&self, text: &str) -> Vec<(usize, usize, Vec<(String, Pos)>, f32)> {
        let arcs = self.build_lattice(text);
        arcs.into_iter().map(|a| (a.start, a.end, a.morphemes, a.cost)).collect()
    }

    /// Analyze returning top-N distinct results, sorted by Viterbi cost.
    /// 공백 어절별 문자 span.
    fn eojeol_boundaries(text: &str) -> Vec<(usize, usize)> {
        let mut eojeol_boundaries: Vec<(usize, usize)> = Vec::new();
        let mut char_offset = 0;
        for eojeol in text.split_whitespace() {
            let byte_start = text[char_offset..].find(eojeol)
                .map(|p| char_offset + p).unwrap_or(char_offset);
            let cs = text[..byte_start].chars().count();
            let ce = cs + eojeol.chars().count();
            eojeol_boundaries.push((cs, ce));
            char_offset = byte_start + eojeol.len();
        }
        eojeol_boundaries
    }

    /// N-best 후보 하나에 어절 span을 씌우고 `analyze_topn`의 후처리 체인을 적용한다.
    fn postprocess_candidate(eojeol_boundaries: &[(usize, usize)], raw_tokens: Vec<Token>) -> Vec<Token> {
        let mut tokens: Vec<Token> = raw_tokens.into_iter().map(|token| {
            let (es, ee) = Self::eojeol_span_for(&eojeol_boundaries, &token);
            Token { start: es, end: ee, ..token }
        }).collect();

        Self::fix_vx(&mut tokens);
        Self::fix_vx_main(&mut tokens);
        Self::fix_jc_jkb(&mut tokens);
        Self::fix_nnb(&mut tokens);
        Self::fix_xsn_xpn(&mut tokens);
        Self::fix_mm(&mut tokens);
        Self::fix_jkc(&mut tokens);
        Self::fix_jx_jc(&mut tokens);
        Self::fix_nnb_no_etm(&mut tokens);
        Self::fix_xpn_standalone(&mut tokens);
        Self::fix_ec_eos(&mut tokens);
        Self::fix_imperative_ra(&mut tokens);
        Self::fix_oneora(&mut tokens);
        Self::fix_deusi_honorific(&mut tokens);
        Self::fix_vcp(&mut tokens);
        Self::fix_noun_inga_copula(&mut tokens);
        Self::fix_present_copula(&mut tokens);
        Self::fix_it_copula(&mut tokens);
        Self::fix_vcp_eojeol_start_recovery(&mut tokens);
        Self::fix_nde_merge(&mut tokens);
        Self::fix_haeyo_endings(&mut tokens);
        Self::fix_yo_jx_merge(&mut tokens);
        Self::fix_extra_endings(&mut tokens);
        Self::fix_mag_copula_ya(&mut tokens);
        Self::fix_myeoch_si_ya(&mut tokens);
        Self::fix_sn_counter_copula(&mut tokens);
        Self::fix_han_standalone_mm(&mut tokens);
        Self::fix_lge_endings(&mut tokens);
        Self::fix_iri_mag(&mut tokens);
        Self::fix_mag_ga_vv(&mut tokens);
        Self::fix_mag_wa_vv(&mut tokens);
        Self::fix_bwa_auxiliary(&mut tokens);
        Self::fix_mm_determiners(&mut tokens);
        Self::fix_geureon_mm(&mut tokens);
        Self::fix_seyo_merge(&mut tokens);
        Self::fix_colloquial_pronouns(&mut tokens);
        Self::fix_jeoneun_np(&mut tokens);
        Self::fix_geuraeseo_maj(&mut tokens);
        Self::fix_si_dependent_noun(&mut tokens);
        Self::fix_quote_jkq(&mut tokens);
        tokens
    }

    pub fn analyze_topn(&self, text: &str, n: usize) -> Vec<AnalyzeResult> {
        if text.is_empty() || n == 0 {
            return vec![AnalyzeResult { tokens: vec![], score: 0.0, elapsed_ms: 0.0 }];
        }
        if n == 1 {
            return vec![self.analyze(text)];
        }

        let t0 = now_ms();

        // Build lattice with cache injection (same as analyze)
        let mut arcs = self.build_lattice(text);
        self.inject_cache_arcs(text, &mut arcs);
        self.apply_search_costs(text, &mut arcs);

        // Run N-best Viterbi
        let paths = self.viterbi_nbest(text, &arcs, n);

        // Build eojeol boundaries for span assignment
        let eojeol_boundaries = Self::eojeol_boundaries(text);

        // Post-process each path
        let processed: Vec<AnalyzeResult> = paths.into_iter().map(|(raw_tokens, score)| {
            let tokens = Self::postprocess_candidate(&eojeol_boundaries, raw_tokens);
            AnalyzeResult { tokens, score, elapsed_ms: now_ms() - t0 }
        }).collect();

        // viterbi_nbest의 dedup은 후처리 이전 형태를 비교하므로, fix_* 체인이
        // 서로 다른 경로를 같은 결과로 접으면 중복이 그대로 남는다(실측: 같은
        // 토큰열이 rank 1·2·6에 동시 등장). 재순위 feature에 rank가 들어가므로
        // 같은 분석이 서로 다른 점수로 경쟁하게 되어 후보 예산만 축낸다.
        let mut results: Vec<AnalyzeResult> = Vec::with_capacity(processed.len());
        for cand in processed {
            let dup = results.iter().any(|prev: &AnalyzeResult| {
                prev.tokens.len() == cand.tokens.len()
                    && prev.tokens.iter().zip(cand.tokens.iter())
                        .all(|(a, b)| a.text == b.text && a.pos == b.pos)
            });
            if !dup {
                results.push(cand);
                if results.len() >= n {
                    break;
                }
            }
        }
        results
    }

    /// Extract surface forms from analysis.
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        self.analyze(text)
            .tokens
            .into_iter()
            .map(|t| t.text)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_classify_oov() {
        assert_eq!(classify_oov_char('A'), Pos::SL);
        assert_eq!(classify_oov_char('z'), Pos::SL);
        assert_eq!(classify_oov_char('3'), Pos::SN);
        assert_eq!(classify_oov_char('.'), Pos::SF);
        assert_eq!(classify_oov_char(','), Pos::SP);
        assert_eq!(classify_oov_char('('), Pos::SS);
        assert_eq!(classify_oov_char('가'), Pos::NNG);
        assert_eq!(classify_oov_char('@'), Pos::SW);
    }

    #[test]
    fn test_classify_oov_hanja_sh() {
        // OOV Chinese ideographs → SH (gold convention: 89 SH tokens vs 1 NNG-hanja).
        assert_eq!(classify_oov_char('公'), Pos::SH);
        assert_eq!(classify_oov_char('海'), Pos::SH);
        assert_eq!(classify_oov_char('列'), Pos::SH); // CJK Ext handled via ranges below
        assert_eq!(classify_oov_char('湯'), Pos::SH);
        // Hangul syllables remain NNG.
        assert_eq!(classify_oov_char('가'), Pos::NNG);
    }

    #[test]
    fn test_merge_contiguous_sh() {
        // Contiguous OOV hanja merge into one SH span (gold: 公海, 大國往事 as single tokens).
        let toks = vec![
            Token { text: "公".into(), pos: Pos::SH, start: 0, end: 1, score: None },
            Token { text: "海".into(), pos: Pos::SH, start: 1, end: 2, score: None },
        ];
        let merged = CodebookAnalyzer::merge_sl_sn_tokens(toks);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].text, "公海");
        assert_eq!(merged[0].pos, Pos::SH);
        assert_eq!((merged[0].start, merged[0].end), (0, 2));
    }

    #[test]
    fn test_merge_sh_run_three() {
        // Runs longer than 2 fully merge (gold: 湯問篇 3-char SH).
        let toks = vec![
            Token { text: "湯".into(), pos: Pos::SH, start: 0, end: 1, score: None },
            Token { text: "問".into(), pos: Pos::SH, start: 1, end: 2, score: None },
            Token { text: "篇".into(), pos: Pos::SH, start: 2, end: 3, score: None },
        ];
        let merged = CodebookAnalyzer::merge_sl_sn_tokens(toks);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].text, "湯問篇");
    }

    #[test]
    fn test_merge_sh_not_across_gap() {
        // Non-adjacent SH (hyphen/space between) must NOT merge (gold: 韓-中 separate).
        let toks = vec![
            Token { text: "韓".into(), pos: Pos::SH, start: 0, end: 1, score: None },
            Token { text: "中".into(), pos: Pos::SH, start: 2, end: 3, score: None },
        ];
        let merged = CodebookAnalyzer::merge_sl_sn_tokens(toks);
        assert_eq!(merged.len(), 2);
    }

    #[test]
    fn test_fix_nnb_classifier_after_sn() {
        // 1시 → 시/NNB (gold: 시 18/18 NNB after numeral).
        let mut toks = vec![tok("1", Pos::SN, 0, 1), tok("시", Pos::NNG, 1, 2)];
        CodebookAnalyzer::fix_nnb(&mut toks);
        assert_eq!(toks[1].pos, Pos::NNB);
    }

    #[test]
    fn test_fix_nnb_classifier_after_nr() {
        // 십 박 → 박/NNB (gold: 박 3/3 NNB); NNP→NNB.
        let mut toks = vec![tok("십", Pos::NR, 0, 1), tok("박", Pos::NNP, 2, 3)];
        CodebookAnalyzer::fix_nnb(&mut toks);
        assert_eq!(toks[1].pos, Pos::NNB);
    }

    #[test]
    fn test_fix_nnb_classifier_xsn_after_sn() {
        // 50권 → 권/NNB (gold: 권 4/4 NNB); XSN→NNB.
        let mut toks = vec![tok("50", Pos::SN, 0, 2), tok("권", Pos::XSN, 2, 3)];
        CodebookAnalyzer::fix_nnb(&mut toks);
        assert_eq!(toks[1].pos, Pos::NNB);
    }

    #[test]
    fn test_fix_nnb_classifier_after_mm_numeral() {
        // 세 시 → 시/NNB (수관형사 뒤). prev MM must be a numeral word.
        let mut toks = vec![tok("세", Pos::MM, 0, 1), tok("시", Pos::NNG, 2, 3)];
        CodebookAnalyzer::fix_nnb(&mut toks);
        assert_eq!(toks[1].pos, Pos::NNB);
    }

    #[test]
    fn test_fix_nnb_not_after_generic_mm() {
        // 새 개 → 개 stays NNG (새 is not a numeral determiner).
        let mut toks = vec![tok("새", Pos::MM, 0, 1), tok("개", Pos::NNG, 2, 3)];
        CodebookAnalyzer::fix_nnb(&mut toks);
        assert_eq!(toks[1].pos, Pos::NNG);
    }

    #[test]
    fn test_fix_nnb_ambiguous_form_not_converted() {
        // 대 is ambiguous (gold 21 NNB / 4 NNG after num) → NOT in whitelist, stays NNG.
        let mut toks = vec![tok("3", Pos::SN, 0, 1), tok("대", Pos::NNG, 1, 2)];
        CodebookAnalyzer::fix_nnb(&mut toks);
        assert_eq!(toks[1].pos, Pos::NNG);
    }

    #[test]
    fn test_fix_it_copula_after_noun() {
        // 형이었다 (한 어절): 명사 뒤 같은 어절 잇/VV+EP → 이/VCP (계사).
        let mut toks = vec![
            tok("형", Pos::XSN, 0, 4), tok("잇", Pos::VV, 0, 4),
            tok("었", Pos::EP, 0, 4), tok("다", Pos::EF, 0, 4),
        ];
        CodebookAnalyzer::fix_it_copula(&mut toks);
        assert_eq!(toks[1].text, "이");
        assert_eq!(toks[1].pos, Pos::VCP);
    }

    #[test]
    fn test_fix_it_copula_not_across_eojeol() {
        // 실을 이었다: 잇/VV는 별도 어절(연결동사)이라 유지.
        let mut toks = vec![
            tok("실", Pos::NNG, 0, 2), tok("을", Pos::JKO, 0, 2),
            tok("잇", Pos::VV, 2, 5), tok("었", Pos::EP, 2, 5), tok("다", Pos::EF, 2, 5),
        ];
        CodebookAnalyzer::fix_it_copula(&mut toks);
        assert_eq!(toks[2].pos, Pos::VV);
    }

    #[test]
    fn test_fix_it_copula_not_when_ec() {
        // 맛잇어 (맛있어): 잇/VV+EC는 계사 아님 → 유지.
        let mut toks = vec![
            tok("맛", Pos::NNG, 0, 3), tok("잇", Pos::VV, 0, 3), tok("어", Pos::EC, 0, 3),
        ];
        CodebookAnalyzer::fix_it_copula(&mut toks);
        assert_eq!(toks[1].pos, Pos::VV);
    }

    #[test]
    fn test_is_content_pos() {
        assert!(is_content_pos(Pos::NNG));
        assert!(is_content_pos(Pos::VV));
        assert!(!is_content_pos(Pos::JKS));
        assert!(!is_content_pos(Pos::EF));
    }

    #[test]
    fn test_is_functional_pos() {
        assert!(is_functional_pos(Pos::JKS));
        assert!(is_functional_pos(Pos::EF));
        assert!(!is_functional_pos(Pos::NNG));
        assert!(!is_functional_pos(Pos::VV));
    }

    #[test]
    fn test_ascii_runs() {
        let chars: Vec<char> = "Hello 123 world".chars().collect();
        let runs = CodebookAnalyzer::find_ascii_runs(&chars);
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[0], (0, 5, Pos::SL));
        assert_eq!(runs[1], (6, 9, Pos::SN));
        assert_eq!(runs[2], (10, 15, Pos::SL));

        // Mixed alphanumeric: alpha-start includes digits/hyphens
        let chars2: Vec<char> = "b2b BM25 GPT-4o 2024".chars().collect();
        let runs2 = CodebookAnalyzer::find_ascii_runs(&chars2);
        assert_eq!(runs2.len(), 4);
        assert_eq!(runs2[0], (0, 3, Pos::SL));   // b2b
        assert_eq!(runs2[1], (4, 8, Pos::SL));   // BM25
        assert_eq!(runs2[2], (9, 15, Pos::SL));  // GPT-4o
        assert_eq!(runs2[3], (16, 20, Pos::SN)); // 2024

        // Glued date and view count
        let chars3: Vec<char> = "2026.04.0924,991".chars().collect();
        let runs3 = CodebookAnalyzer::find_ascii_runs(&chars3);
        assert_eq!(runs3.len(), 2);
        assert_eq!(runs3[0], (0, 10, Pos::SN));  // 2026.04.09
        assert_eq!(runs3[1], (10, 16, Pos::SN)); // 24,991

        let chars: Vec<char> = "C#tag C++D x++ A+B".chars().collect();
        let words: Vec<String> = CodebookAnalyzer::find_ascii_runs(&chars).into_iter()
            .map(|(start, end, _)| chars[start..end].iter().collect()).collect();
        assert_eq!(words, ["C", "tag", "C", "D", "x", "A", "B"]);
    }

    fn tok(text: &str, pos: Pos, start: usize, end: usize) -> Token {
        Token { text: text.into(), pos, start, end, score: None }
    }

    #[test]
    fn test_fix_yo_jx_merge_geodeun() {
        // 하/VV + 거든/EF + 요/JX + ?/SF → 하/VV + 거든요/EF + ?/SF
        let mut tokens = vec![
            tok("하", Pos::VV, 0, 4),
            tok("거든", Pos::EF, 0, 4),
            tok("요", Pos::JX, 0, 4),
            tok("?", Pos::SF, 4, 5),
        ];
        CodebookAnalyzer::fix_yo_jx_merge(&mut tokens);
        assert_eq!(tokens.len(), 3);
        assert_eq!(tokens[1].text, "거든요");
        assert_eq!(tokens[1].pos, Pos::EF);
    }

    #[test]
    fn test_fix_yo_jx_merge_nayo() {
        // 되/VV + 나/EF + 요/JX (eojeol-final) → 되/VV + 나요/EF
        let mut tokens = vec![
            tok("되", Pos::VV, 0, 3),
            tok("나", Pos::EF, 0, 3),
            tok("요", Pos::JX, 0, 3),
        ];
        CodebookAnalyzer::fix_yo_jx_merge(&mut tokens);
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens[1].text, "나요");
        assert_eq!(tokens[1].pos, Pos::EF);
    }

    #[test]
    fn test_fix_yo_jx_merge_eundae() {
        // 많/VA + 은데/EC + 요/JX → 많/VA + 은데요/EF
        let mut tokens = vec![
            tok("많", Pos::VA, 0, 4),
            tok("은데", Pos::EC, 0, 4),
            tok("요", Pos::JX, 0, 4),
        ];
        CodebookAnalyzer::fix_yo_jx_merge(&mut tokens);
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens[1].text, "은데요");
        assert_eq!(tokens[1].pos, Pos::EF);
    }

    #[test]
    fn test_fix_yo_jx_merge_skips_guyo() {
        // 좋/VA + 구/EC + 요/JX — 구는 whitelist 제외 (양립 분포)
        let mut tokens = vec![
            tok("좋", Pos::VA, 0, 3),
            tok("구", Pos::EC, 0, 3),
            tok("요", Pos::JX, 0, 3),
        ];
        let before = tokens.len();
        CodebookAnalyzer::fix_yo_jx_merge(&mut tokens);
        assert_eq!(tokens.len(), before);
        assert_eq!(tokens[1].text, "구");
    }

    #[test]
    fn test_fix_yo_jx_merge_skips_neundae() {
        // 있/VV + 는데/EC + 요/JX — 는데는 분리형이 우세, 제외
        let mut tokens = vec![
            tok("있", Pos::VV, 0, 4),
            tok("는데", Pos::EC, 0, 4),
            tok("요", Pos::JX, 0, 4),
        ];
        let before = tokens.len();
        CodebookAnalyzer::fix_yo_jx_merge(&mut tokens);
        assert_eq!(tokens.len(), before);
    }

    #[test]
    fn test_fix_yo_jx_merge_not_eojeol_final() {
        // 거든/EF + 요/JX 뒤에 다른 morpheme(SF 아님)이 같은 eojeol이면 skip
        // (이 패턴은 실제로는 드물지만, 가드 동작 확인)
        let mut tokens = vec![
            tok("하", Pos::VV, 0, 5),
            tok("거든", Pos::EF, 0, 5),
            tok("요", Pos::JX, 0, 5),
            tok("X", Pos::NNG, 0, 5), // same eojeol, not SF
        ];
        let before_len = tokens.len();
        CodebookAnalyzer::fix_yo_jx_merge(&mut tokens);
        assert_eq!(tokens.len(), before_len);
        assert_eq!(tokens[1].text, "거든");
    }

    #[test]
    fn test_fix_yo_jx_merge_copula_elided_stem() {
        // 이거든요: 이/VCP + 거든/EF + 요/JX → 이/VCP + 거든요/EF
        // (완화된 stem guard로 VCP/NNG 등 계사-생략 패턴도 병합)
        let mut tokens = vec![
            tok("이", Pos::VCP, 0, 4),
            tok("거든", Pos::EF, 0, 4),
            tok("요", Pos::JX, 0, 4),
        ];
        CodebookAnalyzer::fix_yo_jx_merge(&mut tokens);
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens[1].text, "거든요");
        assert_eq!(tokens[1].pos, Pos::EF);
    }

    #[test]
    fn test_fix_extra_endings_eodo() {
        let mut tokens = vec![
            tok("먹", Pos::VV, 0, 3),
            tok("어", Pos::EC, 0, 3),
            tok("도", Pos::JX, 0, 3),
        ];
        CodebookAnalyzer::fix_extra_endings(&mut tokens);
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens[1].text, "어도");
        assert_eq!(tokens[1].pos, Pos::EC);
    }

    #[test]
    fn test_fix_extra_endings_eosseosseo() {
        let mut tokens = vec![
            tok("먹", Pos::VV, 0, 3),
            tok("었", Pos::EP, 0, 3),
            tok("었", Pos::EP, 0, 3),
            tok("다", Pos::EF, 0, 3),
        ];
        CodebookAnalyzer::fix_extra_endings(&mut tokens);
        assert_eq!(tokens.len(), 3);
        assert_eq!(tokens[1].text, "었었");
        assert_eq!(tokens[1].pos, Pos::EP);
    }

    #[test]
    fn test_fix_extra_endings_skip_cross_eojeol() {
        // 다른 어절 경계면 합치지 않음
        let mut tokens = vec![
            tok("먹", Pos::VV, 0, 3),
            tok("어", Pos::EC, 0, 3),
            tok("도", Pos::JX, 4, 5),  // start 다름
        ];
        let before_len = tokens.len();
        CodebookAnalyzer::fix_extra_endings(&mut tokens);
        assert_eq!(tokens.len(), before_len);
    }

    #[test]
    fn test_merge_sl_sn() {
        let tokens = vec![
            Token { text: "H".into(), pos: Pos::SL, start: 0, end: 1, score: None },
            Token { text: "i".into(), pos: Pos::SL, start: 1, end: 2, score: None },
            Token { text: "3".into(), pos: Pos::SN, start: 3, end: 4, score: None },
        ];
        let merged = CodebookAnalyzer::merge_sl_sn_tokens(tokens);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].text, "Hi");
        assert_eq!(merged[1].text, "3");
    }

    #[test]
    fn test_fix_quote_jkq_go_after_closing_quote() {
        // ...있다”/SS + 고/EC → 고/JKQ (같은 어절, 저빈도 인용동사 문맥)
        let mut tokens = vec![
            tok("있", Pos::VA, 0, 4),
            tok("다", Pos::EF, 0, 4),
            tok("”", Pos::SS, 0, 4),
            tok("고", Pos::EC, 0, 4),
            tok("압박", Pos::NNG, 5, 7),
        ];
        CodebookAnalyzer::fix_quote_jkq(&mut tokens);
        assert_eq!(tokens[3].pos, Pos::JKQ);
    }

    #[test]
    fn test_fix_quote_jkq_rago_after_closing_quote() {
        // 것”/SS + 라고/EC → 라고/JKQ
        let mut tokens = vec![
            tok("것", Pos::NNB, 0, 4),
            tok("”", Pos::SS, 0, 4),
            tok("라고", Pos::EC, 0, 4),
        ];
        CodebookAnalyzer::fix_quote_jkq(&mut tokens);
        assert_eq!(tokens[2].pos, Pos::JKQ);
    }

    #[test]
    fn test_fix_quote_jkq_copula_split_merge() {
        // ’/SS + 이/VCP + 라고/EC → 이라고/JKQ (한 토큰으로 병합)
        let mut tokens = vec![
            tok("상한", Pos::NNG, 0, 8),
            tok("’", Pos::SS, 0, 8),
            tok("이", Pos::VCP, 0, 8),
            tok("라고", Pos::EC, 0, 8),
            tok("한글", Pos::NNG, 9, 11),
        ];
        CodebookAnalyzer::fix_quote_jkq(&mut tokens);
        assert_eq!(tokens.len(), 4);
        assert_eq!(tokens[2].text, "이라고");
        assert_eq!(tokens[2].pos, Pos::JKQ);
        assert_eq!(tokens[3].text, "한글");
    }

    #[test]
    fn test_fix_quote_jkq_skips_non_quote_go() {
        // 두/VV + 고/EC (앞이 SS 아님) → 그대로 EC (연결어미)
        let mut tokens = vec![
            tok("두", Pos::VV, 0, 2),
            tok("고", Pos::EC, 0, 2),
        ];
        CodebookAnalyzer::fix_quote_jkq(&mut tokens);
        assert_eq!(tokens[1].pos, Pos::EC);
    }

    #[test]
    fn test_fix_quote_jkq_skips_cross_eojeol() {
        // ”/SS (한 어절) + 고/EC (다른 어절) → 그대로 (붙어있지 않으면 인용격조사 아님)
        let mut tokens = vec![
            tok("”", Pos::SS, 0, 1),
            tok("고", Pos::EC, 2, 3),
        ];
        CodebookAnalyzer::fix_quote_jkq(&mut tokens);
        assert_eq!(tokens[1].pos, Pos::EC);
    }

    #[test]
    fn test_fix_geureon_mm_merges_determiner() {
        // 그런 (한 어절): 그렇/VA + 은/ETM → 그런/MM
        let mut toks = vec![
            tok("그렇", Pos::VA, 0, 2), tok("은", Pos::ETM, 0, 2),
            tok("사람", Pos::NNG, 3, 5),
        ];
        CodebookAnalyzer::fix_geureon_mm(&mut toks);
        assert_eq!(toks.len(), 2);
        assert_eq!((toks[0].text.as_str(), toks[0].pos), ("그런", Pos::MM));
    }

    #[test]
    fn test_fix_geureon_mm_verb_variant() {
        // 이런: 이러/VV + ㄴ/ETM → 이런/MM
        let mut toks = vec![tok("이러", Pos::VV, 0, 2), tok("ㄴ", Pos::ETM, 0, 2)];
        CodebookAnalyzer::fix_geureon_mm(&mut toks);
        assert_eq!(toks.len(), 1);
        assert_eq!((toks[0].text.as_str(), toks[0].pos), ("이런", Pos::MM));
    }

    #[test]
    fn test_fix_geureon_mm_skips_reul_etm() {
        // 그럴 (그렇/VA + ㄹ/ETM) is a genuine verb form, NOT a determiner → keep.
        let mut toks = vec![tok("그렇", Pos::VA, 0, 2), tok("ㄹ", Pos::ETM, 0, 2)];
        CodebookAnalyzer::fix_geureon_mm(&mut toks);
        assert_eq!(toks.len(), 2);
        assert_eq!(toks[0].pos, Pos::VA);
    }

    #[test]
    fn test_fix_geureon_mm_skips_neun_etm() {
        // 그러는 (그러/VV + 는/ETM) present adnominal → keep.
        let mut toks = vec![tok("그러", Pos::VV, 0, 2), tok("는", Pos::ETM, 0, 2)];
        CodebookAnalyzer::fix_geureon_mm(&mut toks);
        assert_eq!(toks.len(), 2);
        assert_eq!(toks[0].pos, Pos::VV);
    }

    #[test]
    fn test_fix_geureon_mm_skips_cross_eojeol() {
        // 다른 어절이면 병합하지 않음 (start 불일치).
        let mut toks = vec![tok("그렇", Pos::VA, 0, 2), tok("은", Pos::ETM, 3, 4)];
        CodebookAnalyzer::fix_geureon_mm(&mut toks);
        assert_eq!(toks.len(), 2);
    }

    #[test]
    fn test_fix_seyo_merge_vowel_stem() {
        // 주세요: 주/VV + 시/EP + 아요/EF → 주/VV + 세요/EF
        let mut toks = vec![
            tok("주", Pos::VV, 0, 3), tok("시", Pos::EP, 0, 3),
            tok("아요", Pos::EF, 0, 3),
        ];
        CodebookAnalyzer::fix_seyo_merge(&mut toks);
        assert_eq!(toks.len(), 2);
        assert_eq!((toks[1].text.as_str(), toks[1].pos), ("세요", Pos::EF));
    }

    #[test]
    fn test_fix_seyo_merge_consonant_stem() {
        // 넣으세요: 넣/VV + 으시/EP + 어요/EF → 넣/VV + 으세요/EF
        let mut toks = vec![
            tok("넣", Pos::VV, 0, 4), tok("으시", Pos::EP, 0, 4),
            tok("어요", Pos::EF, 0, 4),
        ];
        CodebookAnalyzer::fix_seyo_merge(&mut toks);
        assert_eq!(toks.len(), 2);
        assert_eq!((toks[1].text.as_str(), toks[1].pos), ("으세요", Pos::EF));
    }

    #[test]
    fn test_fix_seyo_merge_skips_non_yo_ef() {
        // 시/EP + 다/EF (세요 아님) → 병합하지 않음
        let mut toks = vec![tok("시", Pos::EP, 0, 2), tok("다", Pos::EF, 0, 2)];
        CodebookAnalyzer::fix_seyo_merge(&mut toks);
        assert_eq!(toks.len(), 2);
    }

    #[test]
    fn test_fix_jeoneun_np_recovers_pronoun() {
        // 저는 (한 어절): 절/VV + 는/ETM → 저/NP + 는/JX
        let mut toks = vec![tok("절", Pos::VV, 0, 2), tok("는", Pos::ETM, 0, 2)];
        CodebookAnalyzer::fix_jeoneun_np(&mut toks);
        assert_eq!((toks[0].text.as_str(), toks[0].pos), ("저", Pos::NP));
        assert_eq!(toks[1].pos, Pos::JX);
    }

    #[test]
    fn test_fix_present_copula_inserts_vcp() {
        // 최고다 (한 어절): 최고/NNG + 다/JX → 최고/NNG + 이/VCP + 다/EF
        let mut toks = vec![tok("최고", Pos::NNG, 0, 3), tok("다", Pos::JX, 0, 3)];
        CodebookAnalyzer::fix_present_copula(&mut toks);
        assert_eq!(toks.len(), 3);
        assert_eq!((toks[1].text.as_str(), toks[1].pos), ("이", Pos::VCP));
        assert_eq!((toks[2].text.as_str(), toks[2].pos), ("다", Pos::EF));
    }

    #[test]
    fn test_fix_present_copula_skips_mid_eojeol() {
        // 다/JX 뒤에 같은 어절 토큰이 있으면(어절 끝 아님) 미변환.
        let mut toks = vec![
            tok("최고", Pos::NNG, 0, 3), tok("다", Pos::JX, 0, 3),
            tok("고", Pos::EC, 0, 3),
        ];
        CodebookAnalyzer::fix_present_copula(&mut toks);
        assert_eq!(toks.len(), 3);
        assert_eq!(toks[1].pos, Pos::JX);
    }

    #[test]
    fn test_fix_jeoneun_np_skips_non_standalone() {
        // 절/는 앞에 같은 어절 토큰이 있으면(어절 시작 아님) 진짜 절다 활용이므로 미변환.
        let mut toks = vec![
            tok("얼", Pos::VV, 0, 3), tok("절", Pos::VV, 0, 3),
            tok("는", Pos::ETM, 0, 3),
        ];
        CodebookAnalyzer::fix_jeoneun_np(&mut toks);
        assert_eq!(toks[1].pos, Pos::VV);
    }

    fn without_context(model: &[u8]) -> Vec<u8> {
        let raw = if model.starts_with(b"GMDL") {
            model.to_vec()
        } else {
            decompress_brotli(model).unwrap()
        };
        let mut output = raw[..8].to_vec();
        let mut offset = 8;
        while offset < raw.len() {
            let size = u32::from_le_bytes(raw[offset + 1..offset + 5].try_into().unwrap()) as usize;
            let end = offset + 5 + size;
            if raw[offset] != 16 { output.extend_from_slice(&raw[offset..end]); }
            offset = end;
        }
        output
    }

    fn context_cache_model(blob: &[u8]) -> Vec<u8> {
        let mut raw = without_context(include_bytes!("../../../models/codebook.gmdl"));
        raw.push(16);
        raw.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        raw.extend_from_slice(blob);
        raw
    }

    fn context_fixture() -> Vec<u8> {
        context_fixture_for("네", &[("네", Pos::MM)], &[(5, "번째")])
    }

    fn context_fixture_for(surface: &str, morphs: &[(&str, Pos)], guards: &[(u8, &str)]) -> Vec<u8> {
        fn string(blob: &mut Vec<u8>, value: &str) {
            blob.extend_from_slice(&(value.len() as u16).to_le_bytes());
            blob.extend_from_slice(value.as_bytes());
        }
        let mut blob = b"GCAC\x01".to_vec();
        blob.extend_from_slice(&2.0f32.to_le_bytes());
        blob.extend_from_slice(&1u32.to_le_bytes());
        string(&mut blob, surface);
        blob.push(morphs.len() as u8);
        for (form, pos) in morphs {
            string(&mut blob, form);
            blob.push(*pos as u8);
        }
        blob.extend_from_slice(&(guards.len() as u16).to_le_bytes());
        for (kind, value) in guards {
            blob.push(*kind);
            string(&mut blob, value);
        }
        context_cache_model(&blob)
    }

    #[test]
    fn context_cache_never_expands() {
        let data = without_context(include_bytes!("../../../models/codebook.gmdl"));
        assert_eq!(without_context(&context_fixture()), data);
        let base = CodebookAnalyzer::from_bytes(&data).unwrap();
        let with_alt = CodebookAnalyzer::from_bytes(&context_fixture()).unwrap();
        for text in ["네 번째이며", "네 친구", "네"] {
            let mut original = Vec::new();
            let mut changed = Vec::new();
            base.inject_cache_arcs(text, &mut original);
            with_alt.inject_cache_arcs(text, &mut changed);
            assert_eq!(changed.len(), original.len(), "{text}");
        }
    }

    #[test]
    fn context_cache_edits_one_pos() {
        let analyzer = CodebookAnalyzer::from_bytes(&context_fixture()).unwrap();
        let mut tokens = vec![tok("네", Pos::IC, 0, 1), tok("번째", Pos::NNG, 2, 4)];
        tokens[1].score = Some(1.25);
        analyzer.apply_context_cache("네 번째", &mut tokens);
        assert_eq!(tokens.len(), 2);
        assert_eq!((tokens[0].text.as_str(), tokens[0].pos, tokens[0].start, tokens[0].end),
                   ("네", Pos::MM, 0, 1));
        assert_eq!((tokens[1].text.as_str(), tokens[1].pos, tokens[1].start, tokens[1].end, tokens[1].score),
                   ("번째", Pos::NNG, 2, 4, Some(1.25)));
        let mut different = vec![tok("네", Pos::NP, 0, 1), tok("번째", Pos::NNG, 2, 4)];
        analyzer.apply_context_cache("네 번째", &mut different);
        assert_eq!(different[0].pos, Pos::NP);
        let mut unguarded = vec![tok("네", Pos::IC, 0, 1), tok("친구", Pos::NNG, 2, 4)];
        analyzer.apply_context_cache("네 친구", &mut unguarded);
        assert_eq!(unguarded[0].pos, Pos::IC);
    }

    #[test]
    fn context_cache_public_paths() {
        let baseline = crate::model::Analyzer::from_bytes(&without_context(
            include_bytes!("../../../models/codebook.gmdl"))).unwrap();
        let changed = crate::model::Analyzer::from_bytes(&context_fixture()).unwrap();
        let original = baseline.analyze("네 번째다.");
        let actual = changed.analyze("네 번째다.");
        assert_eq!(original.tokens[0].pos, Pos::IC);
        assert_eq!(actual.tokens[0].pos, Pos::MM);
        assert_eq!(actual.score.to_bits(), original.score.to_bits());
        assert_eq!(actual.tokens.len(), original.tokens.len());
        for (a, b) in actual.tokens.iter().skip(1).zip(original.tokens.iter().skip(1)) {
            assert_eq!((&a.text, a.pos, a.start, a.end, a.score),
                       (&b.text, b.pos, b.start, b.end, b.score));
        }
        let top = changed.analyze_topn("네 번째다.", 10);
        assert_eq!(top[0].tokens[0].pos, Pos::MM);
        let training = changed.analyze_topn_for_rerank("네 번째다.", 10);
        let before = baseline.analyze_topn_for_rerank("네 번째다.", 10);
        assert_eq!(training[0].tokens[0].pos, Pos::IC);
        assert_eq!(training.len(), before.len());
        let book = CodebookAnalyzer::from_bytes(&context_fixture()).unwrap();
        let reranker = book.reranker().unwrap();
        for (i, (a, b)) in training.iter().zip(&before).enumerate() {
            assert_eq!(a.score.to_bits(), b.score.to_bits());
            let left: Vec<_> = a.tokens.iter().map(|t| (&t.text, t.pos, t.start, t.end)).collect();
            let right: Vec<_> = b.tokens.iter().map(|t| (&t.text, t.pos, t.start, t.end)).collect();
            assert_eq!(left, right);
            assert_eq!(reranker.score(&a.tokens, a.score - training[0].score, i + 1).to_bits(),
                       reranker.score(&b.tokens, b.score - before[0].score, i + 1).to_bits());
        }
    }

    #[test]
    fn context_cache_user_priority() {
        let stem = context_fixture_for("네가", &[("네", Pos::NNP), ("가", Pos::JKS)], &[(0, "")]);
        for (data, text, old, learned) in [(context_fixture(), "네 번째다.", Pos::IC, Pos::MM),
                                          (stem, "네가", Pos::NP, Pos::NNP)] {
            let mut analyzer = crate::model::Analyzer::from_bytes(&data).unwrap();
            assert_eq!(analyzer.analyze(text).tokens[0].pos, learned);
            analyzer.add_user_word("네", old, Some(1));
            assert_eq!(analyzer.analyze(text).tokens[0].pos, old);
            assert_eq!(analyzer.analyze_topn(text, 10)[0].tokens[0].pos, old);
            analyzer.clear_user_words();
            assert_eq!(analyzer.analyze(text).tokens[0].pos, learned);
            assert_eq!(analyzer.analyze_topn(text, 10)[0].tokens[0].pos, learned);
        }
    }

    #[test]
    fn context_cache_truncated() {
        assert!(CodebookAnalyzer::from_bytes(&context_cache_model(b"GCAC\x01")).is_err());
    }

    type RuleSpec<'a> = (&'a str, &'a [(&'a str, Pos)], u8, Pos, &'a [(u8, &'a str)]);

    fn rules_blob(rules: &[RuleSpec]) -> Vec<u8> {
        fn string(blob: &mut Vec<u8>, value: &str) {
            blob.extend_from_slice(&(value.len() as u16).to_le_bytes());
            blob.extend_from_slice(value.as_bytes());
        }
        let mut blob = b"GCPR\x01".to_vec();
        blob.extend_from_slice(&(rules.len() as u32).to_le_bytes());
        for (surface, source, index, pos, guards) in rules {
            string(&mut blob, surface);
            blob.push(source.len() as u8);
            for (form, p) in source.iter() {
                string(&mut blob, form);
                blob.push(*p as u8);
            }
            blob.push(*index);
            blob.push(*pos as u8);
            blob.extend_from_slice(&(guards.len() as u16).to_le_bytes());
            for (kind, value) in guards.iter() {
                blob.push(*kind);
                string(&mut blob, value);
            }
        }
        blob
    }

    /// 픽스처의 Section 17을 주어진 blob으로 바꾼 raw 모델 (None이면 제거).
    fn rules_model(blob: Option<&[u8]>) -> Vec<u8> {
        let raw = decompress_brotli(include_bytes!("../../../models/codebook.gmdl")).unwrap();
        let mut output = raw[..8].to_vec();
        let mut offset = 8;
        while offset < raw.len() {
            let size = u32::from_le_bytes(raw[offset + 1..offset + 5].try_into().unwrap()) as usize;
            let end = offset + 5 + size;
            if raw[offset] != 17 { output.extend_from_slice(&raw[offset..end]); }
            offset = end;
        }
        if let Some(blob) = blob {
            output.push(17);
            output.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            output.extend_from_slice(blob);
        }
        output
    }

    const SKY: RuleSpec = ("하늘을", &[("하늘", Pos::NNG), ("을", Pos::JKO)], 0, Pos::NNP,
                           &[(ContextRules::EXACT_PREV, "나는")]);

    #[test]
    fn context_rules_guard_semantics() {
        let g = |kind: u8, value: &str| vec![(kind, value.to_string())];
        let m = ContextRules::matches;
        assert!(m(&g(0, ""), None, Some("새")));
        assert!(!m(&g(0, ""), Some("나는"), None));
        assert!(m(&g(13, ""), Some("나는"), None));
        assert!(m(&g(2, "나는"), Some("그나는"), None));
        assert!(m(&g(1, "는"), Some("나는"), None));
        assert!(!m(&g(3, "나는"), Some("나는"), None), "n-gram 길이 불일치");
        assert!(!m(&g(3, "는"), Some("는"), None), "짧은 어절은 3-gram 조건을 만족하지 않음");
        assert!(m(&g(4, "번"), None, Some("번째")));
        assert!(m(&g(8, "째다"), None, Some("번째다")));
        assert!(m(&g(10, "그"), Some("그나는"), None));
        assert!(m(&g(14, "나는"), Some("나는"), None));
        assert!(!m(&g(14, "나는"), Some("그나는"), None));
        assert!(m(&g(15, "새"), None, Some("새")));
        assert!(!m(&g(15, "새"), None, None));
    }

    #[test]
    fn context_rules_edit_one_pos_on_exact_source() {
        let book = CodebookAnalyzer::from_bytes(&rules_model(Some(&rules_blob(&[SKY])))).unwrap();
        let text = "나는 하늘을 나는";
        let mut tokens = vec![tok("나", Pos::NP, 0, 2), tok("는", Pos::JX, 0, 2),
                              tok("하늘", Pos::NNG, 3, 6), tok("을", Pos::JKO, 3, 6),
                              tok("나", Pos::VV, 7, 9), tok("는", Pos::ETM, 7, 9)];
        tokens[3].score = Some(0.5);
        let before = tokens.clone();
        book.apply_context_rules(text, &mut tokens);
        assert_eq!(tokens[2].pos, Pos::NNP);
        for (i, (a, b)) in tokens.iter().zip(&before).enumerate() {
            assert_eq!((&a.text, a.start, a.end, a.score), (&b.text, b.start, b.end, b.score));
            if i != 2 { assert_eq!(a.pos, b.pos); }
        }

        let mut wrong_pos = before.clone();
        wrong_pos[3].pos = Pos::JKS;
        book.apply_context_rules(text, &mut wrong_pos);
        assert_eq!(wrong_pos[2].pos, Pos::NNG);

        let mut cross_span = before.clone();
        cross_span[3].end = 9;
        book.apply_context_rules(text, &mut cross_span);
        assert_eq!(cross_span[2].pos, Pos::NNG);

        let mut unguarded = before[2..].to_vec();
        for t in &mut unguarded { t.start -= 3; t.end -= 3; }
        book.apply_context_rules("하늘을 나는", &mut unguarded);
        assert_eq!(unguarded[0].pos, Pos::NNG);
    }

    #[test]
    fn context_rules_public_paths_and_user_priority() {
        let text = "나는 하늘을 나는 새";
        let baseline = crate::model::Analyzer::from_bytes(&rules_model(None)).unwrap();
        let mut changed = crate::model::Analyzer::from_bytes(
            &rules_model(Some(&rules_blob(&[SKY])))).unwrap();
        let original = baseline.analyze(text);
        let actual = changed.analyze(text);
        assert_eq!(original.tokens[2].pos, Pos::NNG);
        assert_eq!(actual.tokens[2].pos, Pos::NNP);
        assert_eq!(actual.score.to_bits(), original.score.to_bits());
        assert_eq!(changed.analyze_topn(text, 10)[0].tokens[2].pos, Pos::NNP);
        let training = changed.analyze_topn_for_rerank(text, 10);
        assert_eq!(training[0].tokens[2].pos, Pos::NNG);

        changed.add_user_word("하늘", Pos::NNG, Some(1));
        assert_eq!(changed.analyze(text).tokens[2].pos, Pos::NNG);
        changed.clear_user_words();
        assert_eq!(changed.analyze(text).tokens[2].pos, Pos::NNP);
    }

    /// 픽스처의 Section 18을 주어진 blob으로 바꾼 raw 모델 (None이면 제거).
    fn search_model(blob: Option<&[u8]>) -> Vec<u8> {
        let raw = decompress_brotli(include_bytes!("../../../models/codebook.gmdl")).unwrap();
        let mut output = raw[..8].to_vec();
        let mut offset = 8;
        while offset < raw.len() {
            let size = u32::from_le_bytes(raw[offset + 1..offset + 5].try_into().unwrap()) as usize;
            let end = offset + 5 + size;
            if raw[offset] != 18 { output.extend_from_slice(&raw[offset..end]); }
            offset = end;
        }
        if let Some(blob) = blob {
            output.push(18);
            output.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            output.extend_from_slice(blob);
        }
        output
    }

    /// buckets마다 i16 최댓값 × qscale 0.001 ≈ +32.8 비용. router가 있으면 v2(가중치 0, 임계값 지정).
    fn search_blob(buckets: &[u32], router_threshold: Option<f32>) -> Vec<u8> {
        let mut blob = if router_threshold.is_some() { b"GSCW\x02".to_vec() } else { b"GSCW\x01".to_vec() };
        blob.push(crate::search::DIM_LOG2);
        blob.extend_from_slice(&1.0f32.to_le_bytes());
        blob.extend_from_slice(&(buckets.len() as u32).to_le_bytes());
        blob.extend_from_slice(&0.001f32.to_le_bytes());
        let mut prev = 0u32;
        for &b in buckets {
            let mut d = b - prev;
            prev = b;
            loop {
                let byte = (d & 0x7F) as u8;
                d >>= 7;
                if d == 0 { blob.push(byte); break; }
                blob.push(byte | 0x80);
            }
        }
        for _ in buckets { blob.extend_from_slice(&i16::MAX.to_le_bytes()); }
        if let Some(threshold) = router_threshold {
            blob.push(4);
            for v in [1.0f32, 0.0, threshold] { blob.extend_from_slice(&v.to_le_bytes()); }
            blob.extend_from_slice(&[0u8; 16]);
        }
        blob
    }

    #[test]
    fn search_costs_change_paths_only_when_routed() {
        let text = "나는 하늘을 나는 새";
        let pairs = |r: &AnalyzeResult| r.tokens.iter().map(|t| (t.text.clone(), t.pos)).collect::<Vec<_>>();
        let base = CodebookAnalyzer::from_bytes(&search_model(None)).unwrap();
        let mut lat = base.lab_lattice(text);
        let path = base.lab_best(text, &mut lat, &vec![0f32; 1 << crate::search::DIM_LOG2], 0.0);
        let mut buckets: Vec<u32> = path.iter().map(|&i| *lat.features(i).last().unwrap()).collect();
        buckets.sort_unstable();
        buckets.dedup();

        let before = base.analyze_topn(text, 10);
        let penalized = CodebookAnalyzer::from_bytes(&search_model(Some(&search_blob(&buckets, None)))).unwrap();
        assert_ne!(pairs(&penalized.analyze_topn(text, 10)[0]), pairs(&before[0]));
        assert_ne!(pairs(&penalized.analyze(text)), pairs(&base.analyze(text)));

        // 판별 점수 0(가중치·bias 0)이 임계값 1.0을 넘지 못하면 보정하지 않는다.
        let gated = CodebookAnalyzer::from_bytes(&search_model(Some(&search_blob(&buckets, Some(1.0))))).unwrap();
        let after = gated.analyze_topn(text, 10);
        assert_eq!(after.len(), before.len());
        for (a, b) in after.iter().zip(&before) {
            assert_eq!(pairs(a), pairs(b));
            assert_eq!(a.score.to_bits(), b.score.to_bits());
        }
        let open = CodebookAnalyzer::from_bytes(&search_model(Some(&search_blob(&buckets, Some(-1.0))))).unwrap();
        assert_ne!(pairs(&open.analyze_topn(text, 10)[0]), pairs(&before[0]));
    }

    #[test]
    fn context_rules_reject_invalid() {
        let bad = |rules: &[RuleSpec]| CodebookAnalyzer::from_bytes(
            &rules_model(Some(&rules_blob(rules)))).is_err();
        assert!(CodebookAnalyzer::from_bytes(&rules_model(Some(b"GCPR\x01"))).is_err());
        assert!(CodebookAnalyzer::from_bytes(&rules_model(Some(b"GCPR\x02\0\0\0\0"))).is_err());
        assert!(bad(&[("하늘을", &[("하늘", Pos::NNG)], 1, Pos::NNP, &[(0, "")])]), "index 범위");
        assert!(bad(&[("하늘을", &[("하늘", Pos::NNG)], 0, Pos::NNG, &[(0, "")])]), "같은 POS");
        assert!(bad(&[("하늘을", &[("하늘", Pos::NNG)], 0, Pos::NNP, &[])]), "조건 없음");
        assert!(bad(&[("하늘을", &[("하늘", Pos::NNG)], 0, Pos::NNP, &[(16, "")])]), "조건 종류");
        assert!(bad(&[SKY, SKY]), "중복 원래 열");
    }

    fn analysis(tokens: &[Token]) -> Vec<(&str, Pos)> {
        tokens.iter().map(|t| (t.text.as_str(), t.pos)).collect()
    }

    fn owned(tokens: &[Token]) -> Vec<(String, Pos)> {
        tokens.iter().map(|t| (t.text.clone(), t.pos)).collect()
    }

    #[test]
    fn absorbed_connective_by_vowel() {
        assert_eq!(absorbed_connective("가"), Some("아"));
        assert_eq!(absorbed_connective("켜"), Some("어"));
        assert_eq!(absorbed_connective("보내"), Some("어"));
        assert_eq!(absorbed_connective("먹"), None, "받침이 있으면 연결어미가 표면에 남는다");
        assert_eq!(absorbed_connective("보"), None, "보+아는 봐로 모양이 바뀐다");
        assert_eq!(absorbed_connective("하"), None, "하+여는 해");
        assert_eq!(absorbed_connective("기억나"), Some("아"));
    }

    #[test]
    fn bwa_auxiliary_restores_connective() {
        let mut tokens = vec![
            tok("가", Pos::JKS, 0, 5), tok("보", Pos::VV, 0, 5),
            tok("아야", Pos::EC, 0, 5), tok("겠", Pos::EP, 0, 5), tok("다", Pos::EF, 0, 5),
        ];
        CodebookAnalyzer::fix_bwa_auxiliary(&mut tokens);
        assert_eq!(analysis(&tokens), [("가", Pos::VV), ("아", Pos::EC), ("보", Pos::VX),
            ("아야", Pos::EC), ("겠", Pos::EP), ("다", Pos::EF)]);

        // 어간 뒤의 어/EC는 이미 연결어미다(켜봐 = 켜/VV 어/EC 보/VX 아/EF).
        let mut tokens = vec![
            tok("켜", Pos::VV, 0, 2), tok("어", Pos::EC, 0, 2), tok("보", Pos::VX, 0, 2), tok("아", Pos::EF, 0, 2),
        ];
        let before = owned(&tokens);
        CodebookAnalyzer::fix_bwa_auxiliary(&mut tokens);
        assert_eq!(owned(&tokens), before);
    }

    #[test]
    fn bwa_auxiliary_after_initial_ending() {
        let mut tokens = vec![tok("자", Pos::EC, 0, 3), tok("보", Pos::VX, 0, 3), tok("ㄹ까", Pos::EF, 0, 3)];
        CodebookAnalyzer::fix_bwa_auxiliary(&mut tokens);
        assert_eq!(analysis(&tokens), [("자", Pos::VV), ("아", Pos::EC), ("보", Pos::VX), ("ㄹ까", Pos::EF)]);

        // 보 뒤에 체언이 붙으면 이름을 잘못 나눈 것이다(아본단자).
        let mut tokens = vec![
            tok("아", Pos::EC, 0, 4), tok("보", Pos::VX, 0, 4), tok("ㄴ", Pos::ETM, 0, 4), tok("단자", Pos::NNG, 0, 4),
        ];
        let before = owned(&tokens);
        CodebookAnalyzer::fix_bwa_auxiliary(&mut tokens);
        assert_eq!(owned(&tokens), before);
    }

    #[test]
    fn output_rules_name_suffix_and_copula() {
        let mut tokens = vec![tok("민영", Pos::NNG, 0, 5), tok("이", Pos::JKS, 0, 5), tok("한테", Pos::JKB, 0, 5)];
        CodebookAnalyzer::fix_name_suffix_i(&mut tokens);
        assert_eq!(tokens[1].pos, Pos::XSN);

        // 제가요의 요는 격조사가 아니므로 주격조사를 유지한다.
        let mut tokens = vec![tok("제", Pos::NP, 0, 3), tok("이", Pos::JKS, 0, 3), tok("요", Pos::JX, 0, 3)];
        CodebookAnalyzer::fix_name_suffix_i(&mut tokens);
        assert_eq!(tokens[1].pos, Pos::JKS);

        let mut tokens = vec![tok("날", Pos::NNG, 0, 3), tok("이야", Pos::JX, 0, 3), tok("?", Pos::SF, 0, 3)];
        CodebookAnalyzer::fix_final_iya(&mut tokens);
        assert_eq!(analysis(&tokens), [("날", Pos::NNG), ("이", Pos::VCP), ("야", Pos::EF), ("?", Pos::SF)]);

        // 모음 뒤에서는 계사가 표면에서 빠진다: 언제야 = 언제 + 이/VCP + 야/EF.
        let mut tokens = vec![tok("설날", Pos::NNG, 0, 2), tok("언제", Pos::NP, 3, 6), tok("야", Pos::JX, 3, 6)];
        CodebookAnalyzer::fix_final_iya(&mut tokens);
        assert_eq!(analysis(&tokens[1..]), [("언제", Pos::NP), ("이", Pos::VCP), ("야", Pos::EF)]);

        let mut tokens = vec![tok("이거", Pos::NP, 0, 4), tok("였", Pos::EP, 0, 4), tok("지", Pos::EF, 0, 4)];
        CodebookAnalyzer::fix_noun_yeot(&mut tokens);
        assert_eq!(analysis(&tokens), [("이거", Pos::NP), ("이", Pos::VCP), ("었", Pos::EP), ("지", Pos::EF)]);

        let mut tokens = vec![tok("언제", Pos::MAG, 0, 4), tok("이", Pos::VCP, 0, 4), tok("었", Pos::EP, 0, 4)];
        CodebookAnalyzer::fix_eonje_copula(&mut tokens);
        assert_eq!(tokens[0].pos, Pos::NP);
    }

    #[test]
    fn output_rules_bare_stem() {
        let mut tokens = vec![tok("그때", Pos::NNG, 0, 2), tok("기억나", Pos::VV, 3, 7), tok("?", Pos::SF, 3, 7)];
        CodebookAnalyzer::fix_bare_stem(&mut tokens, || Register::Written);
        assert_eq!(analysis(&tokens[1..]), [("기억나", Pos::VV), ("아", Pos::EF), ("?", Pos::SF)]);

        // 문장부호가 없는 문어는 표제형 어간일 수 있어 그대로 둔다.
        let mut tokens = vec![tok("안", Pos::MAG, 0, 1), tok("끝나", Pos::VV, 2, 4)];
        let before = owned(&tokens);
        CodebookAnalyzer::fix_bare_stem(&mut tokens, || Register::Written);
        assert_eq!(owned(&tokens), before);

        // 구어로 판별된 입력은 문장부호가 없어도 종결어미를 복원한다.
        let mut tokens = vec![tok("그때", Pos::NNG, 0, 2), tok("생각나", Pos::VV, 3, 6)];
        CodebookAnalyzer::fix_bare_stem(&mut tokens, || Register::Spoken);
        assert_eq!(analysis(&tokens[1..]), [("생각나", Pos::VV), ("아", Pos::EF)]);
    }

    #[test]
    fn output_rules_polite_yo() {
        let mut tokens = vec![
            tok("모르", Pos::VV, 0, 5), tok("겠", Pos::EP, 0, 5), tok("네", Pos::EF, 0, 5), tok("요", Pos::EC, 0, 5),
        ];
        CodebookAnalyzer::fix_polite_yo(&mut tokens);
        assert_eq!(analysis(&tokens), [("모르", Pos::VV), ("겠", Pos::EP), ("네요", Pos::EF)]);

        let mut tokens = vec![
            tok("학생", Pos::NNG, 0, 5), tok("이", Pos::JKS, 0, 5), tok("군", Pos::NNG, 0, 5), tok("요", Pos::JX, 0, 5),
        ];
        CodebookAnalyzer::fix_polite_yo(&mut tokens);
        assert_eq!(analysis(&tokens), [("학생", Pos::NNG), ("이", Pos::VCP), ("군요", Pos::EF)]);

        let mut tokens = vec![
            tok("종류", Pos::NNG, 0, 5), tok("이", Pos::VCP, 0, 5), tok("ㄴ가", Pos::EC, 0, 5), tok("요", Pos::JX, 0, 5),
        ];
        CodebookAnalyzer::fix_polite_yo(&mut tokens);
        assert_eq!(analysis(&tokens), [("종류", Pos::NNG), ("이", Pos::VCP), ("ㄴ가요", Pos::EF)]);

        // 명사 뒤 군(郡)과 보조사 요는 건드리지 않는다.
        let mut tokens = vec![tok("양평", Pos::NNP, 0, 4), tok("군", Pos::NNG, 0, 4), tok("요", Pos::JX, 0, 4)];
        let before = owned(&tokens);
        CodebookAnalyzer::fix_polite_yo(&mut tokens);
        assert_eq!(owned(&tokens), before);
    }

    #[test]
    fn output_rules_joined_hour() {
        let text = "벌써 열두시야. 두 시야를";
        let mut tokens = vec![
            tok("벌써", Pos::MAG, 0, 2), tok("열두", Pos::MM, 3, 8), tok("시야", Pos::NNG, 3, 8), tok(".", Pos::SF, 3, 8),
            tok("두", Pos::MM, 9, 10), tok("시야", Pos::NNG, 11, 14), tok("를", Pos::JKO, 11, 14),
        ];
        CodebookAnalyzer::fix_joined_hour(text, &mut tokens);
        assert_eq!(analysis(&tokens), [
            ("벌써", Pos::MAG), ("열두", Pos::MM), ("시", Pos::NNB), ("이", Pos::VCP), ("야", Pos::EF), (".", Pos::SF),
            ("두", Pos::MM), ("시야", Pos::NNG), ("를", Pos::JKO),
        ]);
    }

    #[test]
    fn counter_copula_after_myeoch() {
        let mut tokens = vec![tok("몇", Pos::NR, 0, 1), tok("도지", Pos::VV, 2, 5), tok("?", Pos::SF, 2, 5)];
        CodebookAnalyzer::fix_sn_counter_copula(&mut tokens);
        assert_eq!(analysis(&tokens), [
            ("몇", Pos::NR), ("도", Pos::NNB), ("이", Pos::VCP), ("지", Pos::EF), ("?", Pos::SF),
        ]);
    }

    #[test]
    fn counter_degree_in_number_eojeol() {
        // 수의 어절에서 조사 앞 도는 단위다(영하 5도만).
        let mut tokens = vec![tok("5", Pos::SN, 0, 3), tok("도", Pos::JX, 0, 3), tok("만", Pos::JX, 0, 3)];
        CodebookAnalyzer::fix_sn_counter_copula(&mut tokens);
        assert_eq!(analysis(&tokens), [("5", Pos::SN), ("도", Pos::NNB), ("만", Pos::JX)]);

        // 수 뒤에는 어미가 올 수 없다: 5도다 = 5 + 도/NNB + 이/VCP + 다/EF.
        let mut tokens = vec![tok("5", Pos::SN, 0, 4), tok("도다", Pos::EF, 0, 4), tok(".", Pos::SF, 0, 4)];
        CodebookAnalyzer::fix_sn_counter_copula(&mut tokens);
        assert_eq!(analysis(&tokens), [
            ("5", Pos::SN), ("도", Pos::NNB), ("이", Pos::VCP), ("다", Pos::EF), (".", Pos::SF),
        ]);

        // 다른 어절의 조사는 단위 근거가 아니다.
        let mut tokens = vec![tok("5", Pos::SN, 0, 2), tok("도", Pos::JX, 0, 2), tok("만", Pos::JX, 3, 4)];
        CodebookAnalyzer::fix_sn_counter_copula(&mut tokens);
        assert_eq!(tokens[1].pos, Pos::JX);

        // 어절 끝 도로는 단위 + 로다(20도로, 30도로,). 도로 이름은 그대로 둔다.
        let mut tokens = vec![tok("20", Pos::SN, 0, 4), tok("도로", Pos::NNG, 0, 4), tok("어제", Pos::NNG, 5, 7)];
        CodebookAnalyzer::fix_sn_counter_copula(&mut tokens);
        assert_eq!(analysis(&tokens), [("20", Pos::SN), ("도", Pos::NNB), ("로", Pos::JKB), ("어제", Pos::NNG)]);
        let mut tokens = vec![tok("30", Pos::SN, 0, 5), tok("도로", Pos::NNG, 0, 5), tok(",", Pos::SP, 0, 5)];
        CodebookAnalyzer::fix_sn_counter_copula(&mut tokens);
        assert_eq!(analysis(&tokens), [("30", Pos::SN), ("도", Pos::NNB), ("로", Pos::JKB), (",", Pos::SP)]);
        let mut tokens = vec![tok("16", Pos::SN, 0, 7), tok("도로", Pos::NNG, 0, 7), tok("교차로", Pos::NNG, 0, 7)];
        let before = owned(&tokens);
        CodebookAnalyzer::fix_sn_counter_copula(&mut tokens);
        assert_eq!(owned(&tokens), before);
    }

    #[test]
    fn gajigo_after_final_ending() {
        // 다음 어절의 가지고 앞 아/어는 보조 용언을 잇는 연결어미다(피곤해 가지고).
        let mut tokens = vec![
            tok("피곤", Pos::NNG, 0, 3), tok("하", Pos::XSA, 0, 3), tok("아", Pos::EF, 0, 3),
            tok("가지", Pos::VV, 4, 7), tok("고", Pos::EC, 4, 7),
        ];
        CodebookAnalyzer::fix_gajigo_after_ef(&mut tokens);
        assert_eq!(analysis(&tokens), [
            ("피곤", Pos::NNG), ("하", Pos::XSA), ("아", Pos::EC), ("가지", Pos::VX), ("고", Pos::EC),
        ]);

        // 문장부호로 끝난 문장 뒤의 가지고는 본용언이다(피곤해. 가지고 와).
        let mut tokens = vec![
            tok("피곤", Pos::NNG, 0, 4), tok("하", Pos::XSA, 0, 4), tok("아", Pos::EF, 0, 4), tok(".", Pos::SF, 0, 4),
            tok("가지", Pos::VV, 5, 8), tok("고", Pos::EC, 5, 8),
        ];
        let before = owned(&tokens);
        CodebookAnalyzer::fix_gajigo_after_ef(&mut tokens);
        assert_eq!(owned(&tokens), before);
    }

    #[test]
    fn vx_after_ge_is_main_verb() {
        // -게 뒤 어절 첫 보조 용언은 본용언이다(재밌게 봤다). -게 하다의 하는 그대로 둔다.
        let mut tokens = vec![
            tok("재밌", Pos::VA, 0, 3), tok("게", Pos::EC, 0, 3),
            tok("보", Pos::VX, 4, 6), tok("았", Pos::EP, 4, 6), tok("다", Pos::EF, 4, 6),
        ];
        CodebookAnalyzer::fix_vx_main(&mut tokens);
        assert_eq!(tokens[2].pos, Pos::VV);

        let mut tokens = vec![
            tok("웃", Pos::VV, 0, 2), tok("게", Pos::EC, 0, 2), tok("하", Pos::VX, 3, 4), tok("아", Pos::EF, 3, 4),
        ];
        CodebookAnalyzer::fix_vx_main(&mut tokens);
        assert_eq!(tokens[2].pos, Pos::VX);
    }

    #[test]
    fn output_rules_bare_degree() {
        // 문어의 맨 수 + 도는 단위다(서울 -1도, 인천).
        let weather = || vec![
            tok("서울", Pos::NNP, 0, 2), tok("-", Pos::SO, 3, 7), tok("1", Pos::SN, 3, 7), tok("도", Pos::JX, 3, 7),
            tok(",", Pos::SP, 3, 7), tok("인천", Pos::NNP, 8, 10),
        ];
        let mut tokens = weather();
        CodebookAnalyzer::fix_bare_degree(&mut tokens, || Register::Written);
        assert_eq!(tokens[3].pos, Pos::NNB);

        // 구어에서는 보조사다(50 대 50도 좋은).
        let mut tokens = weather();
        CodebookAnalyzer::fix_bare_degree(&mut tokens, || Register::Spoken);
        assert_eq!(tokens[3].pos, Pos::JX);

        // 이름 속 수(Z-2도)와 부정 앞의 1도(1도 안)는 보조사로 둔다.
        let mut tokens = vec![
            tok("Z", Pos::SL, 0, 4), tok("-", Pos::SO, 0, 4), tok("2", Pos::SN, 0, 4), tok("도", Pos::JX, 0, 4),
        ];
        CodebookAnalyzer::fix_bare_degree(&mut tokens, || Register::Written);
        assert_eq!(tokens[3].pos, Pos::JX);
        let mut tokens = vec![
            tok("1", Pos::SN, 0, 2), tok("도", Pos::JX, 0, 2), tok("안", Pos::MAG, 3, 4), tok("궁금하", Pos::VA, 5, 7),
        ];
        CodebookAnalyzer::fix_bare_degree(&mut tokens, || Register::Written);
        assert_eq!(tokens[1].pos, Pos::JX);
    }

    #[test]
    fn output_rules_initial_ramen() {
        let mut tokens = vec![tok("라면", Pos::EC, 0, 3), tok("은", Pos::JX, 0, 3), tok("좋", Pos::VA, 4, 6)];
        CodebookAnalyzer::fix_initial_ramen("라면은 좋아", &mut tokens);
        assert_eq!(analysis(&tokens[..2]), [("라면", Pos::NNG), ("은", Pos::JX)]);

        // 어절 첫머리의 생략 계사 분석도 명사로 돌린다.
        let mut tokens = vec![
            tok("이", Pos::VCP, 0, 3), tok("라면", Pos::EC, 0, 3), tok("에", Pos::JKB, 0, 3), tok("계란", Pos::NNG, 4, 6),
        ];
        CodebookAnalyzer::fix_initial_ramen("라면에 계란", &mut tokens);
        assert_eq!(analysis(&tokens), [("라면", Pos::NNG), ("에", Pos::JKB), ("계란", Pos::NNG)]);

        // 체언 뒤 조건 어미는 그대로 둔다.
        let mut tokens = vec![tok("학생", Pos::NNG, 0, 5), tok("이", Pos::VCP, 0, 5), tok("라면", Pos::EC, 0, 5)];
        let before = owned(&tokens);
        CodebookAnalyzer::fix_initial_ramen("학생이라면", &mut tokens);
        assert_eq!(owned(&tokens), before);

        // 표면에 이가 있으면 계사를 지우지 않는다.
        let mut tokens = vec![tok("이", Pos::VCP, 0, 3), tok("라면", Pos::EC, 0, 3)];
        let before = owned(&tokens);
        CodebookAnalyzer::fix_initial_ramen("이라면", &mut tokens);
        assert_eq!(owned(&tokens), before);
    }

    #[test]
    fn output_rules_mwo_exist() {
        // 있다의 종결형 앞 뭐는 대명사다(공휴일 뭐 있어).
        let mut tokens = vec![
            tok("공휴일", Pos::NNG, 0, 3), tok("뭐", Pos::IC, 4, 5), tok("있", Pos::VA, 6, 8), tok("어", Pos::EF, 6, 8),
        ];
        CodebookAnalyzer::fix_mwo_exist(&mut tokens);
        assert_eq!(tokens[1].pos, Pos::NP);

        // 관형형 앞의 군말 뭐는 그대로 둔다(뭐 있을 수 없다).
        let mut tokens = vec![
            tok("뭐", Pos::IC, 0, 1), tok("있", Pos::VA, 2, 4), tok("을", Pos::ETM, 2, 4), tok("수", Pos::NNB, 5, 6),
        ];
        CodebookAnalyzer::fix_mwo_exist(&mut tokens);
        assert_eq!(tokens[0].pos, Pos::IC);
    }

    #[test]
    fn output_rules_counter_gaji() {
        // 수 계열 뒤가 아닌 어절 첫 가지/NNB는 나뭇가지다(소나무 가지 위에).
        let mut tokens = vec![tok("소나무", Pos::NNG, 0, 3), tok("가지", Pos::NNB, 4, 6), tok("위", Pos::NNG, 7, 9)];
        CodebookAnalyzer::fix_counter_gaji(&mut tokens);
        assert_eq!(tokens[1].pos, Pos::NNG);

        // 관형사 뒤(한 가지)와 어절 안(열세가지)의 가지는 그대로 둔다.
        let mut tokens = vec![
            tok("한", Pos::MM, 0, 1), tok("가지", Pos::NNB, 2, 4),
            tok("열세", Pos::NNG, 5, 9), tok("가지", Pos::NNB, 5, 9),
        ];
        let before = owned(&tokens);
        CodebookAnalyzer::fix_counter_gaji(&mut tokens);
        assert_eq!(owned(&tokens), before);
    }

    #[test]
    fn output_rules_dae_bo() {
        // 하나·둘·셋·넷 뒤 대는 단위가 아니다: 하나 대 봐 = 대/VV + 어/EC + 보/VX.
        let mut tokens = vec![
            tok("하나", Pos::NR, 0, 2), tok("대", Pos::NNB, 3, 4), tok("보", Pos::VV, 5, 6), tok("아", Pos::EF, 5, 6),
        ];
        CodebookAnalyzer::fix_dae_bo(&mut tokens);
        assert_eq!(analysis(&tokens), [
            ("하나", Pos::NR), ("대", Pos::VV), ("어", Pos::EC), ("보", Pos::VX), ("아", Pos::EF),
        ]);

        // 대 뒤가 보다가 아니면 그대로 둔다(하나 대 둘).
        let mut tokens = vec![tok("하나", Pos::NR, 0, 2), tok("대", Pos::NNB, 3, 4), tok("둘", Pos::NR, 5, 6)];
        let before = owned(&tokens);
        CodebookAnalyzer::fix_dae_bo(&mut tokens);
        assert_eq!(owned(&tokens), before);
    }
}
