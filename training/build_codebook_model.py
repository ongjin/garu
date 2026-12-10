"""Build GMDL v3 codebook model from extracted data.

Reads codebook_data/ and produces models/codebook.gmdl in GMDL v3 binary format.

Usage:
    python training/build_codebook_model.py
"""
import gzip
import json
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "training" / "codebook_data"
OUT_PATH = ROOT / "models" / "codebook.gmdl"

POS_TAGS = [
    "NNG", "NNP", "NNB", "NR", "NP",
    "VV", "VA", "VX", "VCP", "VCN",
    "MAG", "MAJ", "MM", "IC",
    "JKS", "JKC", "JKG", "JKO", "JKB", "JKV", "JKQ", "JX", "JC",
    "EP", "EF", "EC", "ETN", "ETM",
    "XPN", "XSN", "XSV", "XSA", "XR",
    "SF", "SP", "SS", "SE", "SO", "SW", "SH", "SL", "SN",
]
POS_TO_BYTE = {p: i for i, p in enumerate(POS_TAGS)}
NUM_POS = len(POS_TAGS)  # 42


def write_section(buf: bytearray, section_type: int, data: bytes):
    """Append a section header (type u8 + len u32) and data to buf."""
    buf.extend(struct.pack("B", section_type))
    buf.extend(struct.pack("<I", len(data)))
    buf.extend(data)


def pos_byte(tag: str) -> int:
    """Map POS tag string to byte. Falls back to NNP(1) for unknown tags."""
    return POS_TO_BYTE.get(tag, 1)


def build_content_dict_fst(dict_path: Path) -> tuple[bytes, int]:
    """Build Dict v2 (FST) format from content_dict.txt using the Rust build-dict tool.

    Reads content_dict.txt (word, pos_tag, freq), keeps highest-freq POS per word,
    shells out to `cargo run --release --bin build-dict` to produce FST binary.
    Returns (dict_bytes, max_freq).
    """
    # Parse content dict: keep highest-freq POS per word, filter by min freq
    MIN_CONTENT_FREQ = 7
    best = {}  # {word: (tag, freq)}
    max_freq = 0
    with open(dict_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            word, tag, freq_str = parts[0], parts[1], parts[2]
            freq = int(freq_str)
            # Floor low-freq verb/adj stems with 2+ syl pure Hangul before filtering,
            # so rare stems (뒤척이/VV freq=6, 편찮/VA freq=6) survive the
            # MIN_CONTENT_FREQ cutoff and can compete with the eojeol-span NNG
            # fallback (else 편찮으시다 collapses to one NNG — GitHub issue #3).
            VV_FLOOR = 80
            is_verb_stem = tag in ("VV", "VA", "VX") and len(word) >= 2 and all(
                '\uAC00' <= c <= '\uD7A3' for c in word)
            if is_verb_stem and freq < VV_FLOOR:
                freq = VV_FLOOR
            if freq < MIN_CONTENT_FREQ:
                continue
            # Skip punctuation/symbols in content dict — they should be handled by OOV classifier
            if len(word) == 1 and not ('\uAC00' <= word <= '\uD7A3') and not word.isalnum():
                continue
            if freq > max_freq:
                max_freq = freq
            if word not in best or freq > best[word][1]:
                best[word] = (tag, freq)

    # Number + unit entries that beat the number + unit analysis (issue #16):
    # 1가지씩 → 1가/NNG 지/XSN, 5도에 → 5도/NNG 에/JKB. NIKL 2021 splits these
    # eojeols (one token : split = 1가 2:12, 2가 0:21, 3가 0:30, 4가 0:30,
    # 3상 0:1, 5도 8:18). 3가 and 4가 already fall under MIN_CONTENT_FREQ.
    DIGIT_UNIT_DROPS = {"1가", "2가", "3가", "4가", "3상", "5도"}
    for word in DIGIT_UNIT_DROPS:
        best.pop(word, None)

    if max_freq == 0:
        max_freq = 1

    # Reviewed manual terms bypass suffix-conflict removal; bulk imports do not.
    supplement_paths = [dict_path.parent / name for name in
                        ("tech_supplement.txt", "bulk_supplement.tsv")]
    supplement_words = set()
    for supplement_path in supplement_paths:
        if not supplement_path.exists():
            continue
        n_supp = 0
        with open(supplement_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    word, tag, freq_str = parts[0], parts[1], parts[2]
                    freq = int(freq_str)
                    if supplement_path.name == "tech_supplement.txt":
                        supplement_words.add(word)
                    if word not in best or freq > best[word][1]:
                        best[word] = (tag, freq)
                        n_supp += 1
        print(f"  Supplement: +{n_supp} entries from {supplement_path.name}")

    # Wiki NNP disabled — experiments show removing wiki entries
    # improves F1 (+0.4%p) while halving model size (4.4MB → 2.0MB).
    # Wiki NNP entries collide with common words and suffix patterns.
    print(f"  Wiki NNP: disabled (improves F1 and reduces size)")

    # Remove content dict entries that conflict with suffix codebook.
    # This prevents low-freq nouns (배가/NNG, 긴/NNP, etc.) from blocking
    # correct morpheme analysis (배+가, 길+ᆫ).
    REMOVABLE_POS = {"NNG", "NNP", "NNB", "MM", "MAG", "IC"}
    FUNC_POS_SET = {"JKS","JKC","JKG","JKO","JKB","JKV","JKQ","JX","JC",
                    "EP","EF","EC","ETN","ETM","XPN","XSN","XSV","XSA"}
    codebook_path = DATA_DIR / "suffix_codebook.json"
    if codebook_path.exists():
        cb = json.load(open(codebook_path))
        removed = 0
        for word in list(best.keys()):
            if word not in cb:
                continue
            # Protect supplement words from removal
            if word in supplement_words:
                continue
            content_tag, content_freq = best[word]
            # Only remove nouns/adverbs — never remove pronouns, verbs, copulas
            if content_tag not in REMOVABLE_POS:
                continue
            # Check if ANY analysis has at least one functional morpheme
            max_func_freq = 0
            for a in cb[word]:
                has_func = False
                for m in a["morphemes"]:
                    mpos = m[1] if isinstance(m, list) else m
                    if mpos in FUNC_POS_SET:
                        has_func = True
                        break
                if has_func and a["freq"] > max_func_freq:
                    max_func_freq = a["freq"]
            # Remove if suffix is more common than content entry.
            # Aggressive for multi-char: these are almost always suffix patterns (e.g., 해서→하+어서)
            word_len = len(word)
            threshold = 2 if word_len >= 2 else 5
            if max_func_freq > content_freq * threshold:
                del best[word]
                removed += 1
        print(f"  Removed {removed} entries conflicting with suffix codebook")

    # Build multi-POS content dict: for ambiguous words, include top 2 POS
    # Load NIKL word→POS distribution for secondary POS
    nikl_word_pos = {}
    nikl_dir = Path(os.environ.get("NIKL_MP_DIR", str(Path.home() / "workspace" / "data" / "nikl_mp_2021")))
    NIKL_MAP_LOCAL = {'MMD':'MM','MMN':'MM','MMA':'MM','NA':'NNG','NAP':'NNG','NF':'NNG','NV':'VV'}
    POS_SET_LOCAL = set(POS_TAGS)
    def np_local(t):
        if t in POS_SET_LOCAL: return t
        if t in NIKL_MAP_LOCAL: return NIKL_MAP_LOCAL[t]
        b = t.split('-')[0]
        return b if b in POS_SET_LOCAL else 'SW'
    for npath in sorted(nikl_dir.glob("*.json")):
        with open(npath) as nf:
            ndata = json.load(nf)
        for doc in ndata["document"]:
            if doc is None: continue
            for sent in (doc.get("sentence") or []):
                for m in (sent.get("MP") or sent.get("morpheme") or []):
                    form = m.get("form", "").strip()
                    label = np_local(m.get("label", ""))
                    if form and label:
                        if form not in nikl_word_pos:
                            nikl_word_pos[form] = {}
                        nikl_word_pos[form][label] = nikl_word_pos[form].get(label, 0) + 1

    # Build input lines: word\tpos_byte\tfreq (allow duplicate words for 2nd POS)
    sorted_words = sorted(best.keys(), key=lambda w: w.encode("utf-8"))
    dual_count = 0

    # ㄹ-irregular verb/adjective stems that have a dominant homonym noun (NNG/NNB)
    # which would otherwise hide the verbal reading. Forced as secondary POS so
    # the lattice ㄹ-drop strategy (codebook.rs A4) can fire for 무니/돌면/풀세요 etc.
    # Format: stem -> (POS, freq_override)
    RIEUL_DUAL = {
        "물": ("VV", 12000), # 물다 (to bite)
        "굴": ("VV", 1500),  # 굴다 (to behave/roll)
        "길": ("VA", 8000),  # 길다 (long)
        "달": ("VA", 6000),  # 달다 (sweet/hang)
        "돌": ("VV", 8000),  # 돌다 (to turn)
        "밀": ("VV", 4000),  # 밀다 (to push)
        "불": ("VV", 5000),  # 불다 (to blow)
        "얼": ("VV", 1500),  # 얼다 (to freeze)
        "줄": ("VV", 5000),  # 줄다 (to decrease)
        "풀": ("VV", 6000),  # 풀다 (to untie)
        "말": ("VV", 12000), # 말다 (to roll/stop)
        "졸": ("VV", 1000),  # 졸다 (to doze)
        "절": ("VV", 1200),  # 절다 (to limp)
    }

    # Predicate stems hidden behind a dominant noun/proper-noun homograph: the
    # content dict only carries the NNG/NNP/NNB reading, so the verb/adjective
    # reading is never generated and the eojeol collapses to an NNG span or a
    # nonsensical NNP+ending split (e.g. 박았다→박았다/NNG, 빌어줄→빌어줄/NNG).
    # Forced as a secondary POS (noun primary preserved) with a MODERATE freq so
    # the verb arc merely competes — POS-trigram naturally segregates 조사-after-
    # noun from 어미-after-stem, so noun+particle cases do not regress.
    # Curated from training/find_missing_verb_stems.py; excludes RIEUL_DUAL stems,
    # 의존명사/관형사 homographs (차/세/대/두/새/식), and 감기 (cold dominates).
    # NOTE: high-freq single-syllable Sino/native noun homographs (주/사/서/자/적/비)
    # and contraction-only forms (재→쟀다, 뿌리→뿌렸다) are excluded:
    # the former regress noun readings, the latter need vowel-contraction
    # reconstruction (a separate gap) so the bare stem does not help.
    HOMOGRAPH_VERB_DUAL = {
        "박": ("VV", 3000),   # 박다 (to hammer/drive in)
        "파": ("VV", 1500),   # 파다 (to dig)
        "추": ("VV", 1500),   # 추다 (to dance)
        "패": ("VV", 1200),   # 패다 (to split/chop)
        "젖": ("VV", 1500),   # 젖다 (to get wet)
        "빌": ("VV", 2000),   # 빌다 (to pray/beg)
        "널": ("VV", 1000),   # 널다 (to hang out)
        "팔": ("VV", 2000),   # 팔다 (to sell)
        "번지": ("VV", 1500), # 번지다 (to spread)
        "비치": ("VV", 1500), # 비치다 (to shine through)
        "반기": ("VV", 1200), # 반기다 (to welcome)
        "내치": ("VV", 1000), # 내치다 (to cast out)
        "망치": ("VV", 1500), # 망치다 (to ruin)
        "우기": ("VV", 1200), # 우기다 (to insist)
        "배우": ("VV", 2500), # 배우다 (to learn)
        "개": ("VV", 1500),   # 개다 (to fold/clear up)
        "감치": ("VV", 200),  # 감치다 (to hem), also 감치/NNG (detention)
        "조이": ("VV", 18),   # NIKL 2021 verb count; keep standalone 조이/NNP
    }

    # Bound-noun unit readings that lose the secondary slot to a more frequent
    # one (issue #16). NIKL 2021 tags 가지 VX 44%, VV 32%, NNB 23%; with VX as
    # the secondary, 1가지·두 가지씩 had no NNB arc and came out as 가지/VV.
    # The auxiliary 가지고 still comes from the suffix codebook (가지/VX + 고/EC).
    # Format: word -> (POS, freq); 10880 ≈ 23% of the 가지/VV entry (47,329).
    UNIT_NOUN_DUAL = {
        "가지": ("NNB", 10880),
    }

    # 위키 제목 유입으로 NNP 단독 등재된 일반명사(대역폭·디코더·쿼리·노드 등)에
    # NNG를 secondary로 주입. 사전이 이들의 일반명사 읽기를 아예 안 만들어 top-100
    # 후보에도 정답이 없던 클래스 — 아크가 없으니 재순위로는 접근 불가였다.
    # freq는 NNP와 동일하게 줘 trigram이 문맥으로 결정한다. 무차별 적용(위키 제목
    # 전량 51,529개)은 인명·작품명이 침식돼 v15k -0.88pp라 근거 있는 목록만 쓴다.
    nng_dual_path = DATA_DIR / "nng_dual.txt"
    NNG_DUAL = set()
    if nng_dual_path.exists():
        with open(nng_dual_path, encoding="utf-8") as nf:
            NNG_DUAL = {ln.strip() for ln in nf
                        if ln.strip() and not ln.startswith("#")}

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = Path(tmpdir) / "dict_input.txt"
        output_path = Path(tmpdir) / "dict_output.bin"

        rieul_added = 0
        homograph_added = 0
        nng_dual_added = 0
        with open(input_path, "w", encoding="utf-8") as f:
            for word in sorted_words:
                tag, freq = best[word]
                pb = pos_byte(tag) if isinstance(tag, str) else tag
                f.write(f"{word}\t{pb}\t{freq}\n")

                secondary_written = False

                # Forced ㄹ-irregular dual-POS override (highest priority)
                if word in RIEUL_DUAL:
                    alt_tag, alt_freq = RIEUL_DUAL[word]
                    if alt_tag != tag:
                        f.write(f"{word}\t{pos_byte(alt_tag)}\t{alt_freq}\n")
                        secondary_written = True
                        rieul_added += 1

                # Forced homograph verb/adjective dual-POS override
                if not secondary_written and word in HOMOGRAPH_VERB_DUAL:
                    alt_tag, alt_freq = HOMOGRAPH_VERB_DUAL[word]
                    if alt_tag != tag:
                        f.write(f"{word}\t{pos_byte(alt_tag)}\t{alt_freq}\n")
                        secondary_written = True
                        homograph_added += 1

                # Forced bound-noun unit dual-POS override
                if not secondary_written and word in UNIT_NOUN_DUAL:
                    alt_tag, alt_freq = UNIT_NOUN_DUAL[word]
                    f.write(f"{word}\t{pos_byte(alt_tag)}\t{alt_freq}\n")
                    secondary_written = True

                # NNP 단독 등재된 일반명사에 NNG secondary (동일 freq)
                if not secondary_written and tag == "NNP" and word in NNG_DUAL:
                    f.write(f"{word}\t{pos_byte('NNG')}\t{freq}\n")
                    secondary_written = True
                    nng_dual_added += 1

                # Add secondary POS from NIKL if significantly different
                if not secondary_written and word in nikl_word_pos:
                    total = sum(nikl_word_pos[word].values())
                    if total >= 100:
                        for alt_tag, alt_count in sorted(nikl_word_pos[word].items(), key=lambda x: -x[1]):
                            if alt_tag == tag: continue
                            alt_pct = alt_count / total
                            if alt_pct >= 0.15:  # at least 15%
                                alt_freq = int(alt_pct * freq)  # scale to content dict range
                                alt_pb = pos_byte(alt_tag)
                                f.write(f"{word}\t{alt_pb}\t{alt_freq}\n")
                                dual_count += 1
                                break  # only 1 secondary
        print(f"  Dual-POS words: {dual_count} (NIKL) + {rieul_added} (ㄹ-irregular forced) + {homograph_added} (homograph verb forced) + {nng_dual_added} (NNG dual)")

        # Run build-dict from repo root
        result = subprocess.run(
            ["cargo", "run", "--release", "--bin", "build-dict", "--",
             str(input_path), str(output_path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print("build-dict stderr:", result.stderr)
            raise RuntimeError(f"build-dict failed with code {result.returncode}")

        # Print build-dict info
        for line in result.stderr.strip().splitlines():
            print(f"  [build-dict] {line}")

        dict_bytes = output_path.read_bytes()

    return dict_bytes, max_freq


MIN_SUFFIX_FREQ = 75


def decompose_hangul(ch):
    """Decompose Hangul syllable -> (lead, vowel, tail) indices."""
    code = ord(ch) - 0xAC00
    if code < 0 or code > 11171:
        return None
    return (code // (21 * 28), (code % (21 * 28)) // 28, code % 28)


def compose_hangul(lead, vowel, tail=0):
    """Compose Hangul syllable from (lead, vowel, tail) indices."""
    return chr(0xAC00 + lead * 21 * 28 + vowel * 28 + tail)


# Tail consonant indices
TAIL_NONE = 0; TAIL_BIEUP = 17; TAIL_DIGEUT = 7; TAIL_RIEUL = 8
TAIL_HIEUT = 27; TAIL_SIOT = 19
# Vowel indices
V_A = 0; V_AE = 1; V_EO = 4; V_E = 5; V_O = 8; V_WA = 9; V_WEO = 14
V_U = 13; V_EU = 18; V_I = 20
# Lead consonant indices (for reference)
L_RIEUL = 5

# Known irregular ㄷ stems
IRREG_DIGEUT_STEMS = {"걷", "듣", "묻", "싣", "깨닫", "일컫", "걷잡"}
# Known irregular ㅅ stems (ㅅ drops before vowel; regular 벗/씻/웃/솟 excluded).
# 잇 excluded on purpose: its 이어/이었다 forms collide with 계사 이/VCP + 었.
IRREG_SIOT_STEMS = {"짓", "젓", "긋", "낫", "붓"}
# Known irregular ㅎ stems (VA only)
IRREG_HIEUT_STEMS = {"빨갛", "파랗", "노랗", "하얗", "까맣", "그렇", "이렇",
                      "저렇", "어떻", "아무렇", "누렇", "허옇", "시뻘겋",
                      "뻘겋", "벌겋", "발갛", "새빨갛", "시퍼렇", "퍼렇"}

# Suffixes to generate: (suffix_str, list_of_pos_tags)
# The first element of the suffix is what attaches directly to the stem
SUFFIX_COMBOS = [
    ("어", ["EC"]),
    ("어서", ["EC"]),
    ("어야", ["EC"]),
    ("었", ["EP"]),
    ("었다", ["EP", "EF"]),
    ("은", ["ETM"]),
    ("을", ["ETM"]),
    ("으니", ["EC"]),
    ("으면", ["EC"]),
]


def _make_suffix_morphemes(suffix_str, suffix_tags):
    """Break suffix string into morpheme pairs based on tags.

    For single-tag suffixes like ("어서", ["EC"]), return [["어서", "EC"]].
    For multi-tag like ("었다", ["EP", "EF"]), return [["었", "EP"], ["다", "EF"]].
    """
    if len(suffix_tags) == 1:
        return [[suffix_str, suffix_tags[0]]]
    # Multi-tag: first morpheme is first char, rest mapped to remaining tags
    # "었다" -> [["었","EP"],["다","EF"]]
    result = [[suffix_str[0], suffix_tags[0]]]
    remaining = suffix_str[1:]
    for i, tag in enumerate(suffix_tags[1:]):
        if i < len(remaining):
            result.append([remaining[i:] if i == len(suffix_tags) - 2 else remaining[i], tag])
    return result


def augment_irregular_conjugations(codebook: dict, content_dict_path: Path) -> dict:
    """Add irregular verb/adjective conjugation forms to the codebook.

    Reads stems from content_dict.txt, applies Korean irregular conjugation
    rules, and adds generated surface forms to the codebook.
    """
    # Read stems from content_dict
    stems = {}  # {stem_str: (pos, freq)}
    with open(content_dict_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            word, tag, freq_str = parts[0], parts[1], parts[2]
            if tag not in ("VA", "VV"):
                continue
            freq = int(freq_str)
            if word not in stems or freq > stems[word][1]:
                stems[word] = (tag, freq)

    added = 0

    def add_entry(surface, stem_form, stem_pos, suffix_str, suffix_tags, stem_freq):
        """Add a codebook entry or boost freq of existing matching analysis."""
        nonlocal added
        morphemes = [[stem_form, stem_pos]]
        morphemes.extend(_make_suffix_morphemes(suffix_str, suffix_tags))
        freq = max(stem_freq, 100)

        if surface not in codebook:
            codebook[surface] = [{"morphemes": morphemes, "freq": freq}]
            added += 1
        else:
            # Check if this exact analysis already exists
            new_key = tuple(tuple(m) for m in morphemes)
            found = False
            for a in codebook[surface]:
                existing_key = tuple(tuple(m) for m in a["morphemes"])
                if existing_key == new_key:
                    # Boost freq if our generated freq is higher
                    if freq > a["freq"]:
                        a["freq"] = freq
                    found = True
                    break
            if not found:
                codebook[surface].append({"morphemes": morphemes, "freq": freq})
                added += 1

    def is_bright_vowel(vowel_idx):
        """Check if vowel is 'bright' (양성모음: ㅏ, ㅗ, ㅘ)."""
        return vowel_idx in (V_A, V_O, V_WA)

    for stem, (pos, freq) in stems.items():
        if len(stem) < 1:
            continue
        last_ch = stem[-1]
        dec = decompose_hangul(last_ch)
        if dec is None:
            continue
        lead, vowel, tail = dec

        # === ㅂ불규칙 (VA only, stem ends in ㅂ) ===
        if pos == "VA" and tail == TAIL_BIEUP:
            # Remove ㅂ from last syllable
            stem_base = stem[:-1] + compose_hangul(lead, vowel, TAIL_NONE)
            stem_form = stem  # dictionary form of the stem

            for suffix_str, suffix_tags in SUFFIX_COMBOS:
                first_suffix_ch = suffix_str[0]
                if first_suffix_ch in ("어", "아"):
                    # ㅂ -> 우 + 어/아 -> 워/와
                    # Only 곱다/돕다 use 와; all other ㅂ-irregular use 워
                    conj_char = "와" if stem in ("곱", "돕") else "워"
                    rest = suffix_str[1:]
                    surface = stem_base + conj_char + rest
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "은":
                    # ㅂ -> 우 + ㄴ -> 운
                    surface = stem_base + "운"
                    if len(suffix_str) > 1:
                        surface += suffix_str[1:]
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "을":
                    # ㅂ -> 울
                    surface = stem_base + "울"
                    if len(suffix_str) > 1:
                        surface += suffix_str[1:]
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "으":
                    # ㅂ -> 우 + 으 contracts: 우면, 우니
                    rest = suffix_str[1:]
                    surface = stem_base + "우" + rest
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "었":
                    # ㅂ -> 우 + 어 + ㅆ -> 웠 (곱/돕만 왔). 추웠다/무거웠다/고왔다
                    conj_char = "왔" if stem in ("곱", "돕") else "웠"
                    rest = suffix_str[1:]
                    surface = stem_base + conj_char + rest
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)

        # === ㄷ불규칙 (known irregular ㄷ stems) ===
        elif tail == TAIL_DIGEUT and stem in IRREG_DIGEUT_STEMS:
            # ㄷ -> ㄹ before vowel suffixes
            stem_with_rieul = stem[:-1] + compose_hangul(lead, vowel, TAIL_RIEUL)
            stem_form = stem

            use_a = is_bright_vowel(vowel)
            for suffix_str, suffix_tags in SUFFIX_COMBOS:
                first_suffix_ch = suffix_str[0]
                if first_suffix_ch in ("어", "아"):
                    surface = stem_with_rieul + suffix_str
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "었":
                    # ㄷ→ㄹ + 과거: 걷+었→걸었, 싣+었다→실었다, 깨닫+았→깨달았
                    # (분석 morpheme은 었으로 두고 decode 내부 모음조화가 았 복원)
                    # 듣·묻은 제외 — 들다/물다 동형어가 압도해 v15k 순회귀 실측
                    if stem in ("듣", "묻"):
                        continue
                    surface = stem_with_rieul + ("았" if use_a else "었") + suffix_str[1:]
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch in ("은", "을"):
                    surface = stem_with_rieul + suffix_str
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "으":
                    # ㄹ tail + 으 -> ㄹ contracts: 걸으니 -> valid
                    surface = stem_with_rieul + suffix_str
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)

        # === ㅅ불규칙 (known irregular ㅅ stems; ㅅ 탈락, 축약 없음) ===
        elif tail == TAIL_SIOT and stem in IRREG_SIOT_STEMS:
            stem_base = stem[:-1] + compose_hangul(lead, vowel, TAIL_NONE)  # ㅅ 탈락
            stem_form = stem
            use_a = is_bright_vowel(vowel)
            for suffix_str, suffix_tags in SUFFIX_COMBOS:
                first_suffix_ch = suffix_str[0]
                if first_suffix_ch in ("어", "아"):
                    # 젓+어→저어, 낫+아→나아 (hiatus 유지, 축약 없음)
                    surface = stem_base + ("아" if use_a else "어") + suffix_str[1:]
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "었":
                    # 젓+었다→저었다, 낫+았다→나았다
                    surface = stem_base + ("았" if use_a else "었") + suffix_str[1:]
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch in ("은", "을", "으"):
                    # ㅅ drops before 으-suffixes too: 짓+으니→지으니, 낫+은→나은
                    surface = stem_base + suffix_str
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)

        # === 르불규칙 (stem ends in 르) ===
        elif len(stem) >= 2 and tail == TAIL_NONE and vowel == V_EU and lead == L_RIEUL:
            prev_ch = stem[-2]
            prev_dec = decompose_hangul(prev_ch)
            if prev_dec and prev_dec[2] == TAIL_NONE:
                # Add ㄹ to previous syllable's tail
                prev_with_rieul = compose_hangul(prev_dec[0], prev_dec[1], TAIL_RIEUL)
                stem_prefix = stem[:-2] + prev_with_rieul
                stem_form = stem

                # Determine 러 vs 라 based on previous vowel
                use_ra = is_bright_vowel(prev_dec[1])

                for suffix_str, suffix_tags in SUFFIX_COMBOS:
                    first_suffix_ch = suffix_str[0]
                    if first_suffix_ch in ("어", "아"):
                        conj_ch = "라" if use_ra else "러"
                        rest = suffix_str[1:]
                        surface = stem_prefix + conj_ch + rest
                        add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                    elif first_suffix_ch == "었":
                        conj_ch = "랐" if use_ra else "렀"
                        rest = suffix_str[1:]
                        surface = stem_prefix + conj_ch + rest
                        add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                    elif first_suffix_ch in ("은", "을", "으"):
                        # 르 + 은/을/으 -> regular: 흐르 + 는 etc.
                        # Actually 르 stems: 흐른 (흐르+ㄴ), treat as regular
                        surface = stem + suffix_str
                        add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)

        # === ㅡ탈락 (stem vowel ㅡ, no tail) ===
        elif tail == TAIL_NONE and vowel == V_EU and lead != L_RIEUL:
            stem_form = stem
            # Determine 아 vs 어 based on previous syllable
            if len(stem) >= 2:
                prev_ch = stem[-2]
                prev_dec = decompose_hangul(prev_ch)
                use_a = prev_dec and is_bright_vowel(prev_dec[1])
            else:
                use_a = False

            for suffix_str, suffix_tags in SUFFIX_COMBOS:
                first_suffix_ch = suffix_str[0]
                if first_suffix_ch in ("어", "아"):
                    # ㅡ drops, lead consonant attaches to 아/어
                    attach_vowel = V_A if use_a else V_EO
                    new_ch = compose_hangul(lead, attach_vowel, TAIL_NONE)
                    rest = suffix_str[1:]
                    if len(stem) >= 2:
                        surface = stem[:-1] + new_ch + rest
                    else:
                        surface = new_ch + rest
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "었":
                    attach_vowel = V_A if use_a else V_EO
                    # ㅡ 탈락 후 아/어 + ㅆ 병합: 아프+었다 → 아팠다 (기존 버그: 아파었다)
                    new_ch = compose_hangul(lead, attach_vowel, 20)  # ㅆ tail
                    rest = suffix_str[1:]
                    if len(stem) >= 2:
                        surface = stem[:-1] + new_ch + rest
                    else:
                        surface = new_ch + rest
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch in ("은", "을", "으"):
                    surface = stem + suffix_str
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)

        # === ㅎ불규칙 (VA only, known stems) ===
        if pos == "VA" and tail == TAIL_HIEUT and stem in IRREG_HIEUT_STEMS:
            # ㅎ drops
            stem_no_hieut = stem[:-1] + compose_hangul(lead, vowel, TAIL_NONE)
            stem_form = stem

            for suffix_str, suffix_tags in SUFFIX_COMBOS:
                first_suffix_ch = suffix_str[0]
                if first_suffix_ch in ("어", "아"):
                    # ㅎ drops + 어/아 -> 애/에
                    # If vowel is ㅏ: 빨갛+어 -> 빨개 (ㅏ+ㅎ+어 -> 애)
                    # If vowel is ㅓ: 그렇+어 -> 그래... actually 그러+ㅎ+어 -> 그래
                    # ㅎ-irregular: vowel becomes ㅐ (if bright) or ㅐ (for 렇 type too)
                    new_vowel = V_AE
                    new_ch = compose_hangul(lead, new_vowel, TAIL_NONE)
                    rest = suffix_str[1:]
                    surface = stem[:-1] + new_ch + rest
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "었":
                    new_vowel = V_AE
                    # 빨개 + ㅆ -> not quite; 빨갛+었 -> 빨갰
                    new_ch = compose_hangul(lead, new_vowel, TAIL_NONE)
                    rest = suffix_str  # 었다 etc
                    surface = stem[:-1] + new_ch + rest
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "은":
                    # ㅎ + ㄴ -> ㄴ: 빨갛+은 -> 빨간
                    new_ch = compose_hangul(lead, vowel, 4)  # tail ㄴ=4
                    rest = suffix_str[1:]
                    surface = stem[:-1] + new_ch + rest
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "을":
                    # ㅎ + ㄹ -> ㄹ: 빨갛+을 -> 빨갈
                    new_ch = compose_hangul(lead, vowel, TAIL_RIEUL)
                    rest = suffix_str[1:]
                    surface = stem[:-1] + new_ch + rest
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)
                elif first_suffix_ch == "으":
                    # ㅎ drops before 으: 빨갛+으면 -> 빨가면?
                    # Actually ㅎ-irregular + 으면 -> ㅎ drops: 그렇+으면 -> 그러면
                    rest = suffix_str[1:]
                    surface = stem_no_hieut + rest
                    add_entry(surface, stem_form, pos, suffix_str, suffix_tags, freq)

    print(f"  Irregular conjugation augmentation: {added} new entries added")

    # === 모음 축약 규칙 (VV/VA, open syllable stems) ===
    # ㅣ+어→여(셔/져/쳐/여...), ㅜ+어→워(줘/둬...), ㅗ+아→와(봐/와...)
    V_YEO = 6   # ㅕ
    contraction_added = 0

    for stem, (pos, freq) in stems.items():
        if len(stem) < 2:
            continue
        # Lower freq cutoff for 3+ syl stems so rare verbs like 뒤척이/VV (freq=6)
        # still get vowel-contraction surfaces (뒤척였다 etc.) in the codebook.
        min_stem_freq = 5 if len(stem) >= 3 else 30
        if freq < min_stem_freq:
            continue
        last_ch = stem[-1]
        dec = decompose_hangul(last_ch)
        if dec is None:
            continue
        lead, vowel, tail = dec
        if tail != TAIL_NONE:
            continue  # 받침 있는 어간은 축약 없음

        for suffix_str, suffix_tags in SUFFIX_COMBOS:
            first_ch = suffix_str[0]
            if first_ch not in ("어", "아", "었"):
                continue

            # ㅣ-contraction: 시+어→셔, 기+어→겨, 리+어→려, 지+어→져
            if vowel == V_I:
                new_ch = compose_hangul(lead, V_YEO, TAIL_NONE)  # ㅕ
                if first_ch in ("어", "아"):
                    rest = suffix_str[1:]
                    surface = stem[:-1] + new_ch + rest
                    add_entry(surface, stem, pos, suffix_str, suffix_tags, freq)
                    contraction_added += 1
                elif first_ch == "었":
                    new_ch_t = compose_hangul(lead, V_YEO, 20)  # ㅕ+ㅆ
                    rest = suffix_str[1:]
                    surface = stem[:-1] + new_ch_t + rest
                    add_entry(surface, stem, pos, suffix_str, suffix_tags, freq)
                    contraction_added += 1

            # ㅜ-contraction: 주+어→줘, 두+어→둬, 추+어→춰
            elif vowel == V_U:
                new_ch = compose_hangul(lead, V_WEO, TAIL_NONE)  # ㅝ
                if first_ch in ("어", "아"):
                    rest = suffix_str[1:]
                    surface = stem[:-1] + new_ch + rest
                    add_entry(surface, stem, pos, suffix_str, suffix_tags, freq)
                    contraction_added += 1
                elif first_ch == "었":
                    new_ch_t = compose_hangul(lead, V_WEO, 20)  # ㅝ+ㅆ
                    rest = suffix_str[1:]
                    surface = stem[:-1] + new_ch_t + rest
                    add_entry(surface, stem, pos, suffix_str, suffix_tags, freq)
                    contraction_added += 1

            # ㅗ-contraction: 보+아→봐, 오+아→와
            elif vowel == V_O:
                new_ch = compose_hangul(lead, V_WA, TAIL_NONE)  # ㅘ
                if first_ch in ("어", "아"):
                    rest = suffix_str[1:]
                    surface = stem[:-1] + new_ch + rest
                    add_entry(surface, stem, pos, suffix_str, suffix_tags, freq)
                    contraction_added += 1
                elif first_ch == "었":
                    new_ch_t = compose_hangul(lead, V_WA, 20)  # ㅘ+ㅆ
                    rest = suffix_str[1:]
                    surface = stem[:-1] + new_ch_t + rest
                    add_entry(surface, stem, pos, suffix_str, suffix_tags, freq)
                    contraction_added += 1

    print(f"  Vowel contraction augmentation: {contraction_added} new entries added")
    return codebook


def augment_contractions(codebook: dict) -> dict:
    """Add prefix entries derived from multi-char codebook entries.

    For each multi-char entry (e.g., 걸었다 → [걸,VV][었,EP][다,EF]):
    - Generate 1-char prefix: 걸 → [걸,VV][었,EP]  (if not in codebook)
    - Generate 2-char prefix: 걸었 → [걸,VV][었,EP]  (if not in codebook)

    Also adds hardcoded contractions for forms not derivable from data.
    """

    # Part A: derive 1-char and 2-char prefixes from multi-char entries
    derived = {}  # {surface: {morph_tuple: freq}}

    for surface, analyses in codebook.items():
        if len(surface) < 2:
            continue

        for a in analyses:
            morphs = a["morphemes"]
            if not isinstance(morphs[0], list):
                continue
            # First morpheme must be content POS
            if morphs[0][1] not in ("VV","VA","VX","VCP","VCN","NNG","NNP","NNB","NR","NP","MAG","MAJ","MM","IC","XR"):
                continue
            # Find prefix morphemes: all up to and including first EP
            prefix = []
            for m in morphs:
                prefix.append(tuple(m))
                if m[1] == "EP":
                    break
            if len(prefix) < 2 or prefix[-1][1] != "EP":
                continue

            key = tuple(prefix)
            # Generate 1-char prefix (from surface[0])
            p1 = surface[0]
            if '\uAC00' <= p1 <= '\uD7A3' and p1 not in codebook:
                if p1 not in derived:
                    derived[p1] = {}
                derived[p1][key] = derived[p1].get(key, 0) + a["freq"]
            # Generate 2-char prefix (from surface[:2]) for 3+ char entries
            if len(surface) >= 3:
                p2 = surface[:2]
                if p2 not in codebook:
                    if p2 not in derived:
                        derived[p2] = {}
                    derived[p2][key] = derived[p2].get(key, 0) + a["freq"]

    # Part B: hardcoded contraction table for entries not derivable from data
    # These are contracted syllables where stem + 었/았 merge into one syllable
    hardcoded = {
        "셨": [[["시", "EP"], ["었", "EP"]], 10000],   # honorific past
        "녔": [[["니", "VV"], ["었", "EP"]], 100],
        "렸": [[["리", "VV"], ["었", "EP"]], 100],
        "몄": [[["미", "VV"], ["었", "EP"]], 100],
        "텄": [[["터", "VV"], ["었", "EP"]], 100],
        "켰": [[["켜", "VV"], ["었", "EP"]], 500],    # 켜+었; NIKL 2021 stem 켜/VV 11, 키/VV 0 (issue #16)
        "빴": [[["빠", "VV"], ["았", "EP"]], 100],
        "꼈": [[["끼", "VV"], ["었", "EP"]], 100],
        "팠": [[["파", "VV"], ["았", "EP"]], 100],
        "잤": [[["자", "VV"], ["았", "EP"]], 500],
        "뤘": [[["루", "VV"], ["었", "EP"]], 50],
        "뒀": [[["두", "VV"], ["었", "EP"]], 500],   # 두+었 (뒀어/뒀다)
        "챘": [[["채", "VV"], ["었", "EP"]], 100],
        "맸": [[["매", "VV"], ["었", "EP"]], 100],
        "댔": [[["대", "VV"], ["었", "EP"]], 100],
        "랐": [[["라", "VV"], ["았", "EP"]], 100],
        "뺐": [[["빼", "VV"], ["었", "EP"]], 100],
        "샜": [[["새", "VV"], ["었", "EP"]], 50],
    }

    # Merge into codebook
    added = 0
    for prefix_surface, morph_freqs in derived.items():
        if prefix_surface not in codebook:
            entries = []
            for morph_tuple, freq in sorted(morph_freqs.items(), key=lambda x: -x[1]):
                if freq >= 10:  # minimum threshold
                    entries.append({"morphemes": [list(m) for m in morph_tuple], "freq": freq})
            if entries:
                codebook[prefix_surface] = entries
                added += 1

    for char, (morphs, freq) in hardcoded.items():
        if char not in codebook:
            codebook[char] = [{"morphemes": morphs, "freq": freq}]
            added += 1
        # If it exists, add the analysis or raise it to the table frequency.
        # Part A derives some of these from rare data (뒀 → 두+었 at 30), and
        # MIN_SUFFIX_FREQ would then drop the entry despite the table value.
        else:
            same = [a for a in codebook[char] if a["morphemes"] == morphs]
            if not same:
                codebook[char].append({"morphemes": morphs, "freq": freq})
            for a in same:
                a["freq"] = max(a["freq"], freq)

    # Dialect endings: bypass MIN_SUFFIX_FREQ filter (same as jamo suffixes above)
    DIALECT_SUFFIXES = {
        "유":   [{"morphemes": [["유",  "EF"]], "freq": 200}],   # 충청 ~유
        "어유": [{"morphemes": [["어유","EF"]], "freq": 200}],   # 충청 먹+어유
        "아유": [{"morphemes": [["아유","EF"]], "freq": 200}],   # 충청 봐유
        "슈":   [{"morphemes": [["슈",  "EF"]], "freq": 300}],   # 충청 ~슈 (EF 신규)
        "제":   [{"morphemes": [["제",  "EF"]], "freq": 300}],   # 경상 ~제
        "노":   [{"morphemes": [["노",  "EF"]], "freq": 800}],   # 경상 가노
        "당게": [{"morphemes": [["당게","EF"]], "freq": 200}],   # 전라 ~당게
        "당께": [{"morphemes": [["당께","EF"]], "freq": 200}],   # 전라 ~당께
        "랑께": [{"morphemes": [["랑께","EF"]], "freq": 200}],   # 전라 ~랑께
        "쿠다": [{"morphemes": [["쿠다","EF"]], "freq": 200}],   # 제주 ~쿠다
    }
    dialect_added = 0
    for surface, analyses in DIALECT_SUFFIXES.items():
        if surface not in codebook:
            codebook[surface] = analyses
            dialect_added += len(analyses)
        else:
            for a in analyses:
                new_key = tuple(tuple(m) for m in a["morphemes"])
                found = any(tuple(tuple(m) for m in e["morphemes"]) == new_key
                            for e in codebook[surface])
                if not found:
                    codebook[surface].append(a)
                    dialect_added += 1
    print(f"  Dialect suffix augmentation: {dialect_added} entries added")

    # Spoken endings present in the raw codebook but below MIN_SUFFIX_FREQ:
    # bump freq so the filter keeps them (gold: 구요/EF 15 vs 구+요 8).
    SPOKEN_SUFFIX_BUMPS = {
        "구요": ([["구요", "EF"]], 200),   # 구어 ~구요 (raw freq 26)
        # 개(동물)/NNG+조사: 코드북에 정답 분석이 있는데 임계 미만이라 탈락해
        # 아크 자체가 없었다(개가 72·개는 62·개와 50·개도 13). 임계를 넘긴
        # 개를(144)·개의(127)는 문맥이 강하면 이미 NNG를 고른다.
        "개가": ([["개", "NNG"], ["가", "JKS"]], 100),
        "개는": ([["개", "NNG"], ["는", "JX"]], 100),
        "개와": ([["개", "NNG"], ["와", "JC"]], 80),
        "개도": ([["개", "NNG"], ["도", "JX"]], 80),
        # 모음 뒤 계사 과거 축약(언제였지·어디였어). 문어 위주 원 빈도가 임계
        # 미만(였지 16·였어 44·였어요 12)이라 남는 아크는 였/EP뿐이었고, 대명사·
        # 부사 뒤 였/EP는 전이 비용 탓에 어절 전체 NNG에 졌다.
        "였지": ([["이", "VCP"], ["었", "EP"], ["지", "EF"]], 80),
        "였어": ([["이", "VCP"], ["었", "EP"], ["어", "EF"]], 80),
        "였어요": ([["이", "VCP"], ["었", "EP"], ["어요", "EF"]], 80),
    }
    spoken_bumped = 0
    for surface, (morphs, freq) in SPOKEN_SUFFIX_BUMPS.items():
        key = tuple(tuple(m) for m in morphs)
        entries = codebook.setdefault(surface, [])
        for e in entries:
            if tuple(tuple(m) for m in e["morphemes"]) == key:
                if e["freq"] < freq:
                    e["freq"] = freq
                    spoken_bumped += 1
                break
        else:
            entries.append({"morphemes": morphs, "freq": freq})
            spoken_bumped += 1
    print(f"  Spoken suffix bumps: {spoken_bumped}")

    print(f"  Contraction augmentation: {added} new entries added")
    return codebook


def augment_jamo_suffixes(codebook: dict) -> dict:
    """Add standalone jamo-initial suffix patterns to the codebook.

    Korean morpheme analysis often requires splitting a syllable's tail consonant
    (받침) from the stem. For example, "온다" = 오/VV + ㄴ다/EF. These jamo-initial
    suffix patterns must exist in the codebook for correct analysis.
    """
    JAMO_SUFFIXES = {
        "ㄴ": [{"morphemes": [["ㄴ", "ETM"]], "freq": 1000000}],
        "ㄹ": [{"morphemes": [["ㄹ", "ETM"]], "freq": 500000}],
        "ㅂ니다": [{"morphemes": [["ㅂ니다", "EF"]], "freq": 100000}],
        "ㅂ니까": [{"morphemes": [["ㅂ니까", "EF"]], "freq": 50000}],
        "ㅂ시다": [{"morphemes": [["ㅂ시다", "EF"]], "freq": 10000}],
        "ㄴ다": [{"morphemes": [["ㄴ다", "EF"]], "freq": 200000}],
        "ㄴ다고": [{"morphemes": [["ㄴ다고", "EC"]], "freq": 50000}],
        "ㄴ다면": [{"morphemes": [["ㄴ다면", "EC"]], "freq": 20000}],
        "ㄴ다며": [{"morphemes": [["ㄴ다며", "EC"]], "freq": 10000}],
        "ㄴ다는": [{"morphemes": [["ㄴ다는", "ETM"]], "freq": 30000}],
        "ㄴ데": [{"morphemes": [["ㄴ데", "EC"]], "freq": 300000}],
        "ㄴ지": [{"morphemes": [["ㄴ지", "EC"]], "freq": 20000}],
        "ㄴ가": [{"morphemes": [["ㄴ가", "EF"]], "freq": 30000}],
        "ㄹ까": [{"morphemes": [["ㄹ까", "EF"]], "freq": 20000}],
        "ㄹ지": [{"morphemes": [["ㄹ지", "EC"]], "freq": 10000}],
        "ㄹ수록": [{"morphemes": [["ㄹ수록", "EC"]], "freq": 10000}],
        "ㄹ려고": [{"morphemes": [["ㄹ려고", "EC"]], "freq": 5000}],
        "ㅁ": [{"morphemes": [["ㅁ", "ETN"]], "freq": 50000}],
    }

    added = 0
    for surface, analyses in JAMO_SUFFIXES.items():
        if surface not in codebook:
            codebook[surface] = analyses
            added += len(analyses)
        else:
            # Add any missing analyses
            for a in analyses:
                new_key = tuple(tuple(m) for m in a["morphemes"])
                found = False
                for existing in codebook[surface]:
                    existing_key = tuple(tuple(m) for m in existing["morphemes"])
                    if existing_key == new_key:
                        # Boost freq if ours is higher
                        if a["freq"] > existing["freq"]:
                            existing["freq"] = a["freq"]
                        found = True
                        break
                if not found:
                    codebook[surface].append(a)
                    added += 1

    print(f"  Jamo suffix augmentation: {added} new entries added")
    return codebook


def augment_dependent_noun_patterns(codebook: dict) -> dict:
    """Keep high-value ETM+NNB adjective patterns above the suffix filter.

    NIKL data contains low-frequency entries such as 만해, but the global
    suffix threshold can remove them. These patterns are productive and fix
    common colloquial forms like 갈만해 and 올만한데.
    """
    patterns = {
        "만한데": {
            "morphemes": [["만", "NNB"], ["하", "XSA"], ["ㄴ데", "EC"]],
            "freq": 5000,
        },
        "만해": {
            "morphemes": [["만", "NNB"], ["하", "XSA"], ["어", "EF"]],
            "freq": 5000,
        },
        "ㄹ만한데": {
            "morphemes": [["ㄹ", "ETM"], ["만", "NNB"], ["하", "XSA"], ["ㄴ데", "EC"]],
            "freq": 50000,
        },
        "을만한데": {
            "morphemes": [["을", "ETM"], ["만", "NNB"], ["하", "XSA"], ["ㄴ데", "EC"]],
            "freq": 50000,
        },
    }

    added = 0
    boosted = 0
    for surface, analysis in patterns.items():
        if surface not in codebook:
            codebook[surface] = [analysis]
            added += 1
            continue

        new_key = tuple(tuple(m) for m in analysis["morphemes"])
        for existing in codebook[surface]:
            existing_key = tuple(tuple(m) for m in existing["morphemes"])
            if existing_key == new_key:
                if existing["freq"] < analysis["freq"]:
                    existing["freq"] = analysis["freq"]
                    boosted += 1
                break
        else:
            codebook[surface].append(analysis)
            added += 1

    print(f"  Dependent noun pattern augmentation: {added} added, {boosted} boosted")
    return codebook


def augment_contracted_suffixes(codebook: dict) -> dict:
    """Add contracted form suffix entries for colloquial Korean patterns.

    Handles:
    - 와 = 오+아 (come): enables 이리와, 저리와, 빨리와 etc.
    - 건데/거야/텐데 = 것이ㄴ데/것이야/터이ㄴ데: enables 할건데, 갈거야 etc.
    - 봐라/줘라: enables 가봐라, 해줘라 etc.
    """
    CONTRACTED = {
        "와": [{"morphemes": [["오", "VV"], ["아", "EC"]], "freq": 3000}],
        "봐라": [{"morphemes": [["보", "VX"], ["아라", "EF"]], "freq": 3000}],
        "줘라": [{"morphemes": [["주", "VX"], ["어라", "EF"]], "freq": 3000}],
        # 너래 = 너라고 해 (quotative imperative): 오너래 → 오/VV + 너래/EF
        "너래": [{"morphemes": [["너래", "EF"]], "freq": 3000}],
        "너래요": [{"morphemes": [["너래요", "EF"]], "freq": 3000}],
        "ㄹ건데": [{"morphemes": [["ㄹ", "ETM"], ["것", "NNB"], ["이", "VCP"], ["ㄴ데", "EC"]], "freq": 10000}],
        "을건데": [{"morphemes": [["을", "ETM"], ["것", "NNB"], ["이", "VCP"], ["ㄴ데", "EC"]], "freq": 10000}],
        "ㄹ거야": [{"morphemes": [["ㄹ", "ETM"], ["것", "NNB"], ["이", "VCP"], ["야", "EF"]], "freq": 10000}],
        "을거야": [{"morphemes": [["을", "ETM"], ["것", "NNB"], ["이", "VCP"], ["야", "EF"]], "freq": 10000}],
        "ㄹ텐데": [{"morphemes": [["ㄹ", "ETM"], ["터", "NNB"], ["이", "VCP"], ["ㄴ데", "EC"]], "freq": 5000}],
        "을텐데": [{"morphemes": [["을", "ETM"], ["터", "NNB"], ["이", "VCP"], ["ㄴ데", "EC"]], "freq": 5000}],
        "었을텐데": [{"morphemes": [["었", "EP"], ["을", "ETM"], ["터", "NNB"], ["이", "VCP"], ["ㄴ데", "EC"]], "freq": 5000}],
        "았을텐데": [{"morphemes": [["았", "EP"], ["을", "ETM"], ["터", "NNB"], ["이", "VCP"], ["ㄴ데", "EC"]], "freq": 5000}],

        # -스럽- irregular forms
        "스러워": [{"morphemes": [["스럽", "XSA"], ["어", "EC"]], "freq": 10000}, {"morphemes": [["스럽", "XSA"], ["어", "EF"]], "freq": 10000}],
        "스러운": [{"morphemes": [["스럽", "XSA"], ["은", "ETM"]], "freq": 10000}],
        "스러울": [{"morphemes": [["스럽", "XSA"], ["을", "ETM"]], "freq": 10000}],
        "스러움": [{"morphemes": [["스럽", "XSA"], ["음", "ETN"]], "freq": 10000}],
        "스러웠다": [{"morphemes": [["스럽", "XSA"], ["었", "EP"], ["다", "EF"]], "freq": 10000}],
        "스러웠고": [{"morphemes": [["스럽", "XSA"], ["었", "EP"], ["고", "EC"]], "freq": 10000}],
        "스러웠어": [{"morphemes": [["스럽", "XSA"], ["었", "EP"], ["어", "EC"]], "freq": 10000}, {"morphemes": [["스럽", "XSA"], ["었", "EP"], ["어", "EF"]], "freq": 10000}],
        "스러웠어요": [{"morphemes": [["스럽", "XSA"], ["었", "EP"], ["어요", "EF"]], "freq": 10000}],
        "스러워서": [{"morphemes": [["스럽", "XSA"], ["어서", "EC"]], "freq": 10000}],
        "스러우면": [{"morphemes": [["스럽", "XSA"], ["으면", "EC"]], "freq": 10000}],
        "스러우니": [{"morphemes": [["스럽", "XSA"], ["으니", "EC"]], "freq": 10000}],
        "스러우니까": [{"morphemes": [["스럽", "XSA"], ["으니까", "EC"]], "freq": 10000}],
        "스러워도": [{"morphemes": [["스럽", "XSA"], ["어도", "EC"]], "freq": 10000}],
        "스러우면서": [{"morphemes": [["스럽", "XSA"], ["으면서", "EC"]], "freq": 10000}],
        "스러워요": [{"morphemes": [["스럽", "XSA"], ["어요", "EF"]], "freq": 10000}],

        # -답- irregular forms
        "다워": [{"morphemes": [["답", "XSA"], ["어", "EC"]], "freq": 10000}, {"morphemes": [["답", "XSA"], ["어", "EF"]], "freq": 10000}],
        "다운": [{"morphemes": [["답", "XSA"], ["은", "ETM"]], "freq": 10000}],
        "다울": [{"morphemes": [["답", "XSA"], ["을", "ETM"]], "freq": 10000}],
        "다움": [{"morphemes": [["답", "XSA"], ["음", "ETN"]], "freq": 10000}],
        "다웠다": [{"morphemes": [["답", "XSA"], ["었", "EP"], ["다", "EF"]], "freq": 10000}],
        "다웠고": [{"morphemes": [["답", "XSA"], ["었", "EP"], ["고", "EC"]], "freq": 10000}],
        "다웠어": [{"morphemes": [["답", "XSA"], ["었", "EP"], ["어", "EC"]], "freq": 10000}, {"morphemes": [["답", "XSA"], ["었", "EP"], ["어", "EF"]], "freq": 10000}],
        "다웠어요": [{"morphemes": [["답", "XSA"], ["었", "EP"], ["어요", "EF"]], "freq": 10000}],
        "다워서": [{"morphemes": [["답", "XSA"], ["어서", "EC"]], "freq": 10000}],
        "다우면": [{"morphemes": [["답", "XSA"], ["으면", "EC"]], "freq": 10000}],
        "다우니": [{"morphemes": [["답", "XSA"], ["으니", "EC"]], "freq": 10000}],
        "다우니까": [{"morphemes": [["답", "XSA"], ["으니까", "EC"]], "freq": 10000}],
        "다워도": [{"morphemes": [["답", "XSA"], ["어도", "EC"]], "freq": 10000}],
        "다우면서": [{"morphemes": [["답", "XSA"], ["으면서", "EC"]], "freq": 10000}],
        "다워요": [{"morphemes": [["답", "XSA"], ["어요", "EF"]], "freq": 10000}],
    }

    added = 0
    for surface, analyses in CONTRACTED.items():
        if surface not in codebook:
            codebook[surface] = analyses
            added += len(analyses)
        else:
            for a in analyses:
                new_key = tuple(tuple(m) for m in a["morphemes"])
                found = any(
                    tuple(tuple(m) for m in e["morphemes"]) == new_key
                    for e in codebook[surface]
                )
                if not found:
                    codebook[surface].append(a)
                    added += 1

    print(f"  Contracted suffix augmentation: {added} entries added")
    return codebook


def augment_honorific(codebook: dict) -> dict:
    """Add consonant-stem honorific 으시- contraction surfaces (GitHub follow-up).

    Vowel-stem (가셔서, 오세요) and XSV (공부하셨다) honorific contractions already
    resolve, but consonant-stem 으- forms with a CONTRACTED tail (셔/셨/십) are
    absent from the suffix codebook, so eojeols like 편찮으십니다 collapse to a
    single NNG. Gold decomposes maximally (으시/EP + un-contracted ending), and
    ep_norm does not touch 시/셔/셨, so morphemes must match literally:
      으셔서 = 으시/EP + 어서/EC ; 으십니다 = 으시/EP + ㅂ니다/EF ;
      으셨X  = 으시/EP + 었/EP + X.
    Only 으- prefixed (≥3 syllable) surfaces are added — they are absent from the
    content dict, so there is no noun-collision risk (unlike bare 셔/셨/신/실).
    """
    EP = ["으시", "EP"]
    PAST = ["었", "EP"]
    HONORIFIC = {
        # 으시 + 어(요/서/야/도) — 셔 contraction
        "으셔": [[EP, ["어", "EF"]]],
        "으셔서": [[EP, ["어서", "EC"]]],
        "으셔요": [[EP, ["어요", "EF"]]],
        "으셔야": [[EP, ["어야", "EC"]]],
        "으셔도": [[EP, ["어도", "EC"]]],
        "으세요": [[EP, ["어요", "EF"]]],
        # 으시 + ㅂ니다/ㅂ니까 — 십 contraction (jamo-exempt from freq filter)
        "으십니다": [[EP, ["ㅂ니다", "EF"]]],
        "으십니까": [[EP, ["ㅂ니까", "EF"]]],
        # 으시 + 었 + tail — 셨 contraction
        "으셨": [[EP, PAST]],
        "으셨다": [[EP, PAST, ["다", "EF"]]],
        "으셨어": [[EP, PAST, ["어", "EF"]]],
        "으셨어요": [[EP, PAST, ["어요", "EF"]]],
        "으셨습니다": [[EP, PAST, ["습니다", "EF"]]],
        "으셨고": [[EP, PAST, ["고", "EC"]]],
        "으셨는데": [[EP, PAST, ["는데", "EC"]]],
        "으셨던": [[EP, PAST, ["던", "ETM"]]],
        # 으시 + ㄴ/ㄹ-initial endings — 신/실 jamo merge (시+ㄴ→신, 시+ㄹ→실).
        # Un-contracted 으시 stays; only the ㄴ/ㄹ merges, so the suffix surface
        # 으신/으실 cannot be split by the jongseong-split path and otherwise
        # collapses to a single NNG (잡으신다, 앉으신다, 읽으신다 …).
        "으신다": [[EP, ["ㄴ다", "EF"]]],
        "으신": [[EP, ["ㄴ", "ETM"]]],
        "으실": [[EP, ["ㄹ", "ETM"]]],
        "으신다고": [[EP, ["ㄴ다고", "EC"]]],
        "으신다는": [[EP, ["ㄴ다는", "ETM"]]],
        "으신데": [[EP, ["ㄴ데", "EC"]]],
        "으신지": [[EP, ["ㄴ지", "EC"]]],
        "으실까": [[EP, ["ㄹ까", "EF"]]],
        "으실래": [[EP, ["ㄹ래", "EF"]]],
    }

    added = 0
    for surface, analyses_morphs in HONORIFIC.items():
        analyses = [{"morphemes": [list(m) for m in morphs], "freq": 10000}
                    for morphs in analyses_morphs]
        if surface not in codebook:
            codebook[surface] = analyses
            added += len(analyses)
        else:
            for a in analyses:
                new_key = tuple(tuple(m) for m in a["morphemes"])
                found = any(
                    tuple(tuple(m) for m in e["morphemes"]) == new_key
                    for e in codebook[surface]
                )
                if not found:
                    codebook[surface].append(a)
                    added += 1

    print(f"  Honorific 으시- augmentation: {added} entries added")
    return codebook


def augment_vowel_honorific(codebook: dict) -> dict:
    """Add vowel-stem honorific 셔 contractions (issue #16 follow-up).

    After a vowel stem 시/EP + 어 contracts to 셔: 아프셔서 = 아프 + 시/EP + 어서/EC.
    The suffix codebook keeps only surfaces that spell out their morphemes, so
    these were missing; the eojeol collapsed to one NNG (아프셔서, 만지셔서) or
    셔 read as 시다 (친절하셔 → 시/VA 어/EC). 셨 (A3v), 신·실 (A3) and 세요
    already resolve.
    """
    EP = ["시", "EP"]
    # Frequencies are NIKL 2021 eojeol counts × 3.5, the ratio of the codebook's
    # 시면 (3,663) and 시고 (3,268) to their NIKL 2021 counts (1,111 and 877).
    HONORIFIC = {
        "셔": [([EP, ["어", "EC"]], 250), ([EP, ["어", "EF"]], 150)],
        "셔서": [([EP, ["어서", "EC"]], 900)],
        "셔요": [([EP, ["어요", "EF"]], 75)],
        "셔야": [([EP, ["어야", "EC"]], 750)],
        "셔도": [([EP, ["어도", "EC"]], 1150)],
    }
    added = 0
    for surface, analyses in HONORIFIC.items():
        entries = codebook.setdefault(surface, [])
        for morphs, freq in analyses:
            if any(e["morphemes"] == morphs for e in entries):
                continue
            entries.append({"morphemes": [list(m) for m in morphs], "freq": freq})
            added += 1
    # 나다 has no VV slot in the dictionary (나 keeps NP and JC there), so its
    # honorific eojeols carry the stem too: 생각이 나실 = 나/VV + 시/EP + ㄹ/ETM,
    # not 나시/NNP + ㄹ/ETM or 나/VV + 아/EC + 시/EP. 나신 is left out (裸身).
    # The lattice also matches these entries inside a word. At frequency 1,000
    # they split compound stems (기억나시죠 → 기억/NNG + 나/VV, 잘나셨다 → 잘/MAG
    # + 나/VV), at 300 still 잘나셨다; at 100 the stand-alone forms still win.
    TAILS = {
        "시다": [EP, ["다", "EF"]],
        "신다": [EP, ["ㄴ다", "EF"]],
        "실": [EP, ["ㄹ", "ETM"]],
        "시는": [EP, ["는", "ETM"]],
        "시면": [EP, ["면", "EC"]],
        "시고": [EP, ["고", "EC"]],
        "시니까": [EP, ["니까", "EC"]],
        "시는데": [EP, ["는데", "EC"]],
        "시죠": [EP, ["죠", "EF"]],
        "시나요": [EP, ["나요", "EF"]],
        "셔": [EP, ["어", "EF"]],
        "셔서": [EP, ["어서", "EC"]],
        "셔도": [EP, ["어도", "EC"]],
        "셔야": [EP, ["어야", "EC"]],
        "세요": [["세요", "EF"]],
        "십니다": [EP, ["ㅂ니다", "EF"]],
        "셨다": [EP, ["었", "EP"], ["다", "EF"]],
        "셨어": [EP, ["었", "EP"], ["어", "EF"]],
        "셨어요": [EP, ["었", "EP"], ["어요", "EF"]],
        "셨습니다": [EP, ["었", "EP"], ["습니다", "EF"]],
        "셨고": [EP, ["었", "EP"], ["고", "EC"]],
        "셨는데": [EP, ["었", "EP"], ["는데", "EC"]],
        "셨던": [EP, ["었", "EP"], ["던", "ETM"]],
    }
    for tail, morphs in TAILS.items():
        analysis = [["나", "VV"], *morphs]
        entries = codebook.setdefault("나" + tail, [])
        if any(e["morphemes"] == analysis for e in entries):
            continue
        entries.append({"morphemes": analysis, "freq": 100})
        added += 1
    print(f"  Honorific 셔 augmentation: {added} entries added")
    return codebook


def augment_irregular_honorific(codebook: dict, content_dict_path: Path) -> dict:
    """불규칙 어간(ㅂ/ㄷ/ㅅ) + 으시- 존댓말 어절을 복원형으로 주입.

    augment_honorific은 자음어간 접미사 표면(으신다/으셨다…)만 다룬다. 그래서 불규칙
    어간의 존댓말(고우시다/걸으신다/저으시다)은 FST가 surface prefix(고우/걸/저)를 못
    잡아 NNG로 붕괴한다. 여기서 어간 복원형 전체 어절을 [어간, 으시/EP, 어미]로 넣는다.
    ㅂ불규칙은 ㅂ→우가 으를 흡수(곱→고우+시다), ㄷ/ㅅ는 으 유지(걷→걸/젓→저 +으시다).
    """
    EP = ["으시", "EP"]; PAST = ["었", "EP"]
    # 으-prefixed surface tail -> morphemes following the stem (으시/EP …)
    TAILS = {
        "으시다":    [EP, ["다", "EF"]],
        "으신다":    [EP, ["ㄴ다", "EF"]],
        "으신":      [EP, ["ㄴ", "ETM"]],
        "으실":      [EP, ["ㄹ", "ETM"]],
        "으시는":    [EP, ["는", "ETM"]],
        "으시면":    [EP, ["면", "EC"]],
        "으시고":    [EP, ["고", "EC"]],
        "으셔":      [EP, ["어", "EF"]],
        "으셔서":    [EP, ["어서", "EC"]],
        "으세요":    [EP, ["어요", "EF"]],
        "으십니다":  [EP, ["ㅂ니다", "EF"]],
        "으십니까":  [EP, ["ㅂ니까", "EF"]],
        "으셨다":    [EP, PAST, ["다", "EF"]],
        "으셨어요":  [EP, PAST, ["어요", "EF"]],
        "으셨습니다": [EP, PAST, ["습니다", "EF"]],
    }

    stems = {}  # {stem: (pos, freq)} — same source as augment_irregular_conjugations
    with open(content_dict_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or parts[1] not in ("VA", "VV"):
                continue
            word, freq = parts[0], int(parts[2])
            if word not in stems or freq > stems[word][1]:
                stems[word] = (parts[1], freq)

    def restore(stem, pos):
        """(surface_prefix, elide_eu) for an irregular stem, else None."""
        dec = decompose_hangul(stem[-1])
        if dec is None:
            return None
        lead, vowel, tail = dec
        if pos == "VA" and tail == TAIL_BIEUP:                    # ㅂ: 곱→고우, 으 흡수
            return stem[:-1] + compose_hangul(lead, vowel, TAIL_NONE) + "우", True
        if tail == TAIL_DIGEUT and stem in IRREG_DIGEUT_STEMS:    # ㄷ: 걷→걸, 으 유지
            return stem[:-1] + compose_hangul(lead, vowel, TAIL_RIEUL), False
        if tail == TAIL_SIOT and stem in IRREG_SIOT_STEMS:        # ㅅ: 젓→저, 으 유지
            return stem[:-1] + compose_hangul(lead, vowel, TAIL_NONE), False
        return None

    added = 0
    for stem, (pos, freq) in stems.items():
        r = restore(stem, pos)
        if r is None:
            continue
        prefix, elide_eu = r
        for tail_surface, tail_morphs in TAILS.items():
            surface = prefix + (tail_surface[1:] if elide_eu else tail_surface)
            morphemes = [[stem, pos]] + [list(m) for m in tail_morphs]
            new_key = tuple(tuple(m) for m in morphemes)
            entry = {"morphemes": morphemes, "freq": max(freq, 100)}
            if surface not in codebook:
                codebook[surface] = [entry]; added += 1
            elif not any(tuple(tuple(m) for m in a["morphemes"]) == new_key
                         for a in codebook[surface]):
                codebook[surface].append(entry); added += 1
    print(f"  Irregular honorific 으시- augmentation: {added} entries added")
    return codebook


def build_suffix_codebook(codebook_path: Path, min_freq: int = MIN_SUFFIX_FREQ) -> tuple[bytes, int]:
    """Build Section 7: Suffix Codebook.

    Format:
      num_entries [u32]
      For each entry (sorted by surface UTF-8):
        surface_len [u16] + surface_bytes
        num_analyses [u16]
        For each analysis:
          freq [u32] + num_morphemes [u8]
          For each morpheme: form_len [u16] + form_bytes + pos_byte [u8]
    """
    with open(codebook_path, "r", encoding="utf-8") as f:
        codebook = json.load(f)

    # Augment with contraction entries
    codebook = augment_contractions(codebook)

    # Augment with irregular verb/adjective conjugation forms
    content_dict_path = DATA_DIR / "content_dict.txt"
    codebook = augment_irregular_conjugations(codebook, content_dict_path)

    # Augment with jamo-initial suffix patterns (ㄴ, ㄹ, ㅂ니다, etc.)
    codebook = augment_jamo_suffixes(codebook)

    # Preserve productive ETM+NNB adjective patterns filtered out by raw freq.
    codebook = augment_dependent_noun_patterns(codebook)

    # Add contracted form suffixes (와=오+아, 건데=것이ㄴ데, etc.)
    codebook = augment_contracted_suffixes(codebook)

    # Add consonant-stem honorific 으시- contractions (으십니다, 으셔서, 으셨다 …)
    codebook = augment_honorific(codebook)

    # Add irregular-stem honorific forms (고우시다=곱+으시+다, 걸으신다, 저으시다 …)
    codebook = augment_irregular_honorific(codebook, content_dict_path)

    # Add vowel-stem honorific 셔 contractions (아프셔서, 친절하셔 …)
    codebook = augment_vowel_honorific(codebook)

    # Count total entries before filtering
    total_before = sum(len(analyses) for analyses in codebook.values())

    # Filter analyses by freq >= min_freq, drop surfaces with no remaining analyses.
    # Exempt entries whose morphemes contain compatibility jamo (ㄱ-ㅎ, U+3131-U+314E):
    # these are high-value grammatical endings that should be kept at a lower threshold.
    JAMO_MIN_FREQ = 5

    def _has_jamo_morpheme(analysis):
        """Check if any morpheme form contains a jamo character.

        Covers both compatibility jamo (ㄱ-ㅎ, U+3131-U+314E) and
        Hangul Jamo trailing consonants (ᆨ-ᇂ, U+11A8-U+11C2).
        """
        for form, _tag in analysis["morphemes"]:
            if any(('\u3131' <= ch <= '\u314e') or ('\u11a8' <= ch <= '\u11c2') for ch in form):
                return True
        return False

    filtered = {}
    jamo_exempted = 0
    for surface, analyses in codebook.items():
        kept = []
        for a in analyses:
            if a["freq"] >= min_freq:
                kept.append(a)
            elif a["freq"] >= JAMO_MIN_FREQ and _has_jamo_morpheme(a):
                kept.append(a)
                jamo_exempted += 1
        if kept:
            filtered[surface] = kept

    total_after = sum(len(analyses) for analyses in filtered.values())
    print(f"  Suffix filter: {total_before:,} → {total_after:,} entries (freq >= {min_freq})")
    print(f"    Jamo-exempted entries: {jamo_exempted} (freq >= {JAMO_MIN_FREQ})")

    # Sort entries by surface UTF-8
    sorted_surfaces = sorted(filtered.keys(), key=lambda s: s.encode("utf-8"))

    # Collect max_suffix_freq and unique morpheme forms
    max_suffix_freq = 0
    all_forms = set()
    for surface in sorted_surfaces:
        for analysis in filtered[surface]:
            if analysis["freq"] > max_suffix_freq:
                max_suffix_freq = analysis["freq"]
            for form, _tag in analysis["morphemes"]:
                all_forms.add(form)

    # Build deduplicated string table
    sorted_forms = sorted(all_forms, key=lambda s: s.encode("utf-8"))
    form_to_index = {f: i for i, f in enumerate(sorted_forms)}
    string_table = bytearray()
    string_offsets = []
    for form in sorted_forms:
        string_offsets.append(len(string_table))
        string_table.extend(form.encode("utf-8"))
    string_offsets.append(len(string_table))  # sentinel

    print(f"  String table: {len(sorted_forms)} unique forms, {len(string_table):,} bytes")

    def quantize_freq(freq, max_freq):
        if freq <= 0 or max_freq <= 0:
            return 0
        ratio = math.log(max(freq, 1)) / math.log(max(max_freq, 2))
        return max(1, min(255, round(ratio * 255)))

    # Build compact binary (v1 format)
    buf = bytearray()
    # string table이 u16 오프셋 한계(65,535)를 넘으면 sub-version 2(u32 오프셋)로 승격.
    # 넘지 않으면 기존 포맷 그대로라 기존 모델과 byte-identical.
    wide_offsets = len(string_table) > 0xFFFF
    buf.extend(struct.pack("<I", 0xFFFFFFFF))  # format marker
    buf.extend(struct.pack("B", 2 if wide_offsets else 1))

    # String table
    buf.extend(struct.pack("<I", len(string_table)))
    buf.extend(string_table)
    buf.extend(struct.pack("<H", len(sorted_forms)))
    off_fmt = "<I" if wide_offsets else "<H"
    for off in string_offsets:
        buf.extend(struct.pack(off_fmt, off))

    # Max freq for dequantization
    buf.extend(struct.pack("<I", max_suffix_freq))

    # Entries
    buf.extend(struct.pack("<I", len(sorted_surfaces)))
    for surface in sorted_surfaces:
        analyses = filtered[surface]
        surface_bytes = surface.encode("utf-8")
        buf.extend(struct.pack("B", len(surface_bytes)))
        buf.extend(surface_bytes)
        buf.extend(struct.pack("B", len(analyses)))

        for analysis in analyses:
            freq_q = quantize_freq(analysis["freq"], max_suffix_freq)
            morphemes = analysis["morphemes"]
            buf.extend(struct.pack("B", freq_q))
            buf.extend(struct.pack("B", len(morphemes)))
            for form, tag in morphemes:
                buf.extend(struct.pack("<H", form_to_index[form]))
                buf.extend(struct.pack("B", pos_byte(tag)))

    return bytes(buf), max_suffix_freq


def build_trigram_costs(costs_path: Path) -> bytes:
    """Build Section 8: Sparse trigram cost table with u8 quantization.

    Format v2 (sparse bitmap + quantized values):
      num_pos [u32] = 42
      default_cost [f32]
      tg_min [f32], tg_max [f32]  — quantization range for trigrams
      bg_min [f32], bg_max [f32]  — quantization range for bigrams
      tg_bitmap [ceil(42^3/8) bytes] — 1 bit per trigram entry (1=present)
      tg_values [N_tg u8]         — quantized costs for present entries
      bg_bitmap [ceil(42^2/8) bytes]
      bg_values [N_bg u8]
    """
    with open(costs_path, "r", encoding="utf-8") as f:
        costs = json.load(f)

    default_cost = costs.get("default_cost", 15.0)
    trigrams = costs.get("trigram", {})
    bigrams = costs.get("bigram", {})

    tg_count = NUM_POS * NUM_POS * NUM_POS
    bg_count = NUM_POS * NUM_POS

    # Build dense arrays first
    tg_data = [0.0] * tg_count
    bg_data = [0.0] * bg_count

    for key, cost in bigrams.items():
        parts = key.split(",")
        if len(parts) != 2: continue
        i, j = POS_TO_BYTE.get(parts[0].strip()), POS_TO_BYTE.get(parts[1].strip())
        if i is not None and j is not None:
            bg_data[i * NUM_POS + j] = cost

    for key, cost in trigrams.items():
        parts = key.split(",")
        if len(parts) != 3: continue
        i, j, k = POS_TO_BYTE.get(parts[0].strip()), POS_TO_BYTE.get(parts[1].strip()), POS_TO_BYTE.get(parts[2].strip())
        if i is not None and j is not None and k is not None:
            tg_data[i * NUM_POS * NUM_POS + j * NUM_POS + k] = cost

    # Compute min/max for quantization (non-zero values only)
    tg_nz = [v for v in tg_data if v != 0.0]
    bg_nz = [v for v in bg_data if v != 0.0]
    tg_min = min(tg_nz) if tg_nz else 0.0
    tg_max = max(tg_nz) if tg_nz else 1.0
    bg_min = min(bg_nz) if bg_nz else 0.0
    bg_max = max(bg_nz) if bg_nz else 1.0

    def quantize_u8(val, vmin, vmax):
        if vmax == vmin: return 128
        return max(0, min(255, int((val - vmin) / (vmax - vmin) * 255 + 0.5)))

    # Build bitmaps and quantized values
    def build_sparse(data, count, vmin, vmax):
        bitmap = bytearray((count + 7) // 8)
        values = bytearray()
        for idx, v in enumerate(data):
            if v != 0.0:
                bitmap[idx // 8] |= (1 << (idx % 8))
                values.append(quantize_u8(v, vmin, vmax))
        return bytes(bitmap), bytes(values)

    tg_bitmap, tg_values = build_sparse(tg_data, tg_count, tg_min, tg_max)
    bg_bitmap, bg_values = build_sparse(bg_data, bg_count, bg_min, bg_max)

    buf = bytearray()
    buf.extend(struct.pack("<I", NUM_POS))
    buf.extend(struct.pack("<f", default_cost))
    buf.extend(struct.pack("<f", tg_min))
    buf.extend(struct.pack("<f", tg_max))
    buf.extend(struct.pack("<f", bg_min))
    buf.extend(struct.pack("<f", bg_max))
    buf.extend(tg_bitmap)
    buf.extend(tg_values)
    buf.extend(bg_bitmap)
    buf.extend(bg_values)

    n_tg = sum(1 for v in tg_data if v != 0.0)
    n_bg = sum(1 for v in bg_data if v != 0.0)
    print(f"  Sparse trigram: {n_tg} nonzero/{tg_count} total, {n_bg} nonzero/{bg_count} bigram")

    return bytes(buf)


def build_word_frequencies(max_freq: int, max_suffix_freq: int) -> bytes:
    """Build Section 9: Word frequency metadata."""
    buf = bytearray()
    buf.extend(struct.pack("<I", max_freq))
    buf.extend(struct.pack("<I", max_suffix_freq))
    return bytes(buf)


def build_analyzer_params() -> bytes:
    """Build Section 10: Analyzer parameters."""
    buf = bytearray()
    buf.extend(struct.pack("<f", 0.25))  # morpheme_penalty (tuned)
    buf.extend(struct.pack("<f", 4.75))  # oov_penalty (grid search optimized)
    buf.extend(struct.pack("<f", 1.5))   # length_bonus (tuned)
    buf.extend(struct.pack("<f", 3.5))   # single_char_content_penalty
    return bytes(buf)


def main():
    print("Building GMDL v3 codebook model...")
    print(f"  Input:  {DATA_DIR}")
    print(f"  Output: {OUT_PATH}")
    print()

    # Section 6: Content dict (Dict v2 FST format)
    print("Building content dict (Dict v2 FST)...")
    dict_data, max_freq = build_content_dict_fst(DATA_DIR / "content_dict.txt")
    print(f"  Content dict: {len(dict_data):,} bytes, max_freq={max_freq}")

    # Section 7: Suffix codebook
    print("Building suffix codebook...")
    codebook_data, max_suffix_freq = build_suffix_codebook(DATA_DIR / "suffix_codebook.json")
    print(f"  Suffix codebook: {len(codebook_data):,} bytes, max_suffix_freq={max_suffix_freq}")

    # Section 8: Trigram cost table
    print("Building trigram cost table...")
    trigram_data = build_trigram_costs(DATA_DIR / "trigram_costs.json")
    print(f"  Trigram costs: {len(trigram_data):,} bytes")

    # Section 9: Word frequencies
    freq_data = build_word_frequencies(max_freq, max_suffix_freq)

    # Section 10: Analyzer parameters
    params_data = build_analyzer_params()

    # Section 11: Word ambiguity table (disabled)
    ambig_data = b'\x00\x00\x00\x00'

    # Section 12: Word-bigram cost bonuses
    wbigram_path = DATA_DIR / "word_bigrams.bin"
    if wbigram_path.exists():
        wbigram_data = wbigram_path.read_bytes()
        n_entries = int.from_bytes(wbigram_data[:4], 'little')
        print(f"  Word bigrams: {n_entries} entries, {len(wbigram_data)} bytes")
    else:
        wbigram_data = b'\x00\x00\x00\x00'
        print(f"  Word bigrams: none")

    # Assemble GMDL v3
    print()
    print("Assembling GMDL v3...")
    buf = bytearray()
    buf.extend(b"GMDL")
    buf.extend(struct.pack("<I", 3))  # version 3

    write_section(buf, 6, dict_data)
    write_section(buf, 7, codebook_data)
    write_section(buf, 8, trigram_data)
    write_section(buf, 9, freq_data)
    write_section(buf, 10, params_data)
    write_section(buf, 11, ambig_data)
    write_section(buf, 12, wbigram_data)

    # Section 13: Smart eojeol cache
    ecache_path = DATA_DIR / "eojeol_cache.bin"
    if ecache_path.exists():
        ecache_data = ecache_path.read_bytes()
        marker = int.from_bytes(ecache_data[:4], 'little')
        if marker == 0xFFFFFFFF:
            sub_ver = ecache_data[4]
            st_len = int.from_bytes(ecache_data[5:9], 'little')
            ns = int.from_bytes(ecache_data[9+st_len:11+st_len], 'little')
            off_size = 4 if sub_ver >= 2 else 2
            ec_off = 11 + st_len + (ns + 1) * off_size
            n_ec = int.from_bytes(ecache_data[ec_off:ec_off+4], 'little')
        else:
            n_ec = marker
        print(f"  Eojeol cache: {n_ec} entries, {len(ecache_data):,} bytes")
        write_section(buf, 13, ecache_data)
    else:
        print(f"  Eojeol cache: none")

    # Section 14: N-best 재순위 perceptron 가중치 (passthrough, optional)
    # 갱신은 training/rerank/export_weights.py --blob 으로 재생성
    rerank_path = DATA_DIR / "rerank_section14.bin"
    if rerank_path.exists():
        rr_data = rerank_path.read_bytes()
        n_w = int.from_bytes(rr_data[6:10], 'little')
        print(f"  Rerank perceptron: {n_w} weights, {len(rr_data):,} bytes")
        write_section(buf, 14, rr_data)
    else:
        print(f"  Rerank perceptron: none")

    # Section 16: learned context-dependent POS corrections (optional).
    context_path = DATA_DIR / "context_pos.bin"
    if context_path.exists():
        context_data = context_path.read_bytes()
        write_section(buf, 16, context_data)
        print(f"  Context POS: {len(context_data):,} bytes")

    # Section 17: learned one-POS rules over final eojeol outputs (optional).
    # 갱신은 training/ambiguity/context_rules.py export ... --blob 으로 재생성
    rules_path = DATA_DIR / "context_rules.bin"
    if rules_path.exists():
        rules_data = rules_path.read_bytes()
        write_section(buf, 17, rules_data)
        print(f"  Context POS rules: {len(rules_data):,} bytes")

    # Section 18: learned arc-cost correction before Viterbi, gated by a spoken router (optional).
    # 갱신은 training/search/export.py ... --router ... --blob 으로 재생성
    search_path = DATA_DIR / "search_cost.bin"
    if search_path.exists():
        search_data = search_path.read_bytes()
        write_section(buf, 18, search_data)
        print(f"  Search cost: {len(search_data):,} bytes")

    homograph_path = DATA_DIR / "homograph.q8"
    if homograph_path.exists():
        homograph_data = homograph_path.read_bytes()
        write_section(buf, 19, homograph_data)
        print(f"  사/살 context weights: {len(homograph_data):,} bytes")

    # Write output with brotli compression (q=11, max)
    import brotli as _brotli
    raw_bytes = bytes(buf)
    compressed = _brotli.compress(raw_bytes, quality=11)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "wb") as f:
        f.write(compressed)

    # Copy to JS models
    js_model = ROOT / "js" / "models" / "base.gmdl"
    if js_model.parent.exists():
        import shutil
        shutil.copy2(OUT_PATH, js_model)

    total = len(raw_bytes)
    print()
    print("=== Section Size Report ===")
    print(f"  Header:              8 bytes")
    print(f"  Section 6 (dict):    {len(dict_data):>10,} bytes  ({len(dict_data)/total*100:.1f}%)")
    print(f"  Section 7 (suffix):  {len(codebook_data):>10,} bytes  ({len(codebook_data)/total*100:.1f}%)")
    print(f"  Section 8 (trigram): {len(trigram_data):>10,} bytes  ({len(trigram_data)/total*100:.1f}%)")
    print(f"  Section 9 (freq):    {len(freq_data):>10,} bytes  ({len(freq_data)/total*100:.1f}%)")
    print(f"  Section 10 (params): {len(params_data):>10,} bytes  ({len(params_data)/total*100:.1f}%)")
    print(f"  Section headers:     {5 * 5:>10,} bytes")
    print(f"  ---")
    print(f"  Total (raw):         {total:>10,} bytes  ({total/1024/1024:.2f} MB)")
    print(f"  Total (Brotli):        {len(compressed):>10,} bytes  ({len(compressed)/1024:.0f} KB, {len(compressed)/total*100:.0f}% of raw)")
    print()
    print(f"Output written to: {OUT_PATH}")
    if js_model.parent.exists():
        print(f"Copied to: {js_model}")


if __name__ == "__main__":
    main()
