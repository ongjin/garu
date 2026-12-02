"""Extract lexical witnesses for ambiguous -는 modifiers from the 2021 training split."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from textwrap import wrap

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "training/rerank/data/train.jsonl"
OUTPUT = ROOT / "crates/garu-core/src/adnominal_context/witnesses.rs"
VERBS = ("가", "오", "치", "파", "팔")


def rust_words(words):
    values = ", ".join(json.dumps(w, ensure_ascii=False) for w in sorted(words))
    if not values:
        return "&[]"
    return "&[\n        " + "\n        ".join(wrap(values, 85, break_long_words=False)) + "\n    ]"


def main():
    arguments, present, heads = Counter(), Counter(), Counter()
    head_verbs = defaultdict(set)
    with SOURCE.open() as source:
        for line in source:
            morphs = json.loads(line)["morphemes"]
            for i, (verb, pos) in enumerate(morphs):
                if pos != "VV":
                    continue
                adnominal = morphs[i + 1:i + 2] == [["는", "ETM"]]
                if adnominal and i + 2 < len(morphs):
                    head, tag = morphs[i + 2]
                    if tag in {"NNG", "NNB"}:
                        heads[verb, head] += 1
                        head_verbs[head].add(verb)
                if verb not in VERBS or i < 2:
                    continue
                (noun, noun_pos), (_, case) = morphs[i - 2:i]
                if noun_pos == "NNG" and case in {"JKO", "JKS", "JKC", "JKB"}:
                    arguments[verb, noun] += 1
                    present[verb, noun] += int(adnominal)

    totals = Counter()
    for (_, head), count in heads.items():
        totals[head] += count
    general = [h for h, count in totals.items() if count >= 50 and len(head_verbs[h]) >= 12]
    lines = ["// Generated from NIKL 2021 by training/ambiguity/mine_adnominal_pairs.py.",
             "pub(super) const COMMON_HEADS: &[&str] = " + rust_words(general) + ";",
             "pub(super) const WITNESSES: &[(&str, &[&str], &[&str])] = &["]
    for v in VERBS:
        nouns = [n for (s, n), k in arguments.items() if s == v and k >= 3 and present[s, n]]
        following = [n for (s, n), k in heads.items() if s == v and k >= 2]
        lines.append(f'    ("{v}", {rust_words(nouns)}, {rust_words(following)}),')
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text("\n".join(lines + ["];"]) + "\n")


if __name__ == "__main__":
    main()
