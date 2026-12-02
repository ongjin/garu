"""원래 띄어쓰기를 유지한 NIKL MP 2025 v1.0의 명사 어절에서 새 관형형 과분할을 센다.

    python3 training/ambiguity/audit_joined_nouns.py \\
        --baseline-binary BASE_BIN --baseline-model BASE_GMDL \\
        --candidate-binary CAND_BIN --candidate-model CAND_GMDL

원문 어절이 한글이고 정답이 독립 NNG/NNP 또는 그 명사와 조사로만 이루어진 경우를 포함한다.
new_vv_etm은 기준 예측에 없던 VV + EP 0개 이상 + ETM이 후보에서 생긴 어절 수다.
"""
import argparse
import json
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_joined_adnominals import hangul, nikl_sentences, predict_span_lines, region
from gate.sets import NIKL_2025
from gold_testset.expand.ep_norm import normalize_ep_morphemes

BATCH_SIZE = 3000


def is_noun(word):
    if not word.morphs or not hangul(word.form):
        return False
    form, pos = word.morphs[0]
    return (pos in ("NNG", "NNP") and word.form.startswith(form)
            and all(tag.startswith("J") for _, tag in word.morphs[1:]))


def noun_sentences(folder):
    for source, sid, text, words in nikl_sentences(folder):
        targets = [word for word in words if is_noun(word)]
        if targets:
            yield source, sid, text, targets


def has_verb_ending(morphs):
    verb = False
    for _, pos in morphs or ():
        if verb and pos == "ETM":
            return True
        verb = pos == "VV" or (verb and pos == "EP")
    return False


def scan(args):
    counts = Counter()
    changes = []
    source = noun_sentences(args.nikl_dir)
    while batch := list(islice(source, BATCH_SIZE)):
        texts = [text for _, _, text, _ in batch]
        before = predict_span_lines(texts, args.baseline_binary.resolve(), args.baseline_model.resolve())
        after = predict_span_lines(texts, args.candidate_binary.resolve(), args.candidate_model.resolve())
        counts["sentences"] += len(batch)
        for (corpus, sid, _, words), old, new in zip(batch, before, after):
            counts["noun_words"] += len(words)
            if old == new:
                continue
            old_tokens, new_tokens = json.loads(old), json.loads(new)
            for w in words:
                first = region(old_tokens, w.begin, w.end)
                last = region(new_tokens, w.begin, w.end)
                if first == last:
                    continue
                gold = normalize_ep_morphemes(w.morphs)
                added = has_verb_ending(last) and not has_verb_ending(first)
                counts["changed"] += 1
                counts["new_vv_etm"] += added
                counts["exact_losses"] += first == gold
                counts["exact_gains"] += last == gold
                changes.append({"source": corpus, "sentence_id": sid, "word_id": w.id, "gold": gold,
                                "baseline": first, "candidate": last, "new_vv_etm": added})
    return counts, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nikl-dir", type=Path, default=NIKL_2025)
    parser.add_argument("--baseline-binary", required=True, type=Path)
    parser.add_argument("--baseline-model", required=True, type=Path)
    parser.add_argument("--candidate-binary", required=True, type=Path)
    parser.add_argument("--candidate-model", required=True, type=Path)
    parser.add_argument("--changes", type=Path, help="바뀐 어절 ID와 형태소 비교 JSONL (원문 제외)")
    args = parser.parse_args()
    counts, changes = scan(args)
    if args.changes:
        args.changes.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in changes), encoding="utf-8")
    for metric in ("sentences", "noun_words", "changed", "new_vv_etm", "exact_losses", "exact_gains"):
        print(metric, counts[metric], sep="\t")


if __name__ == "__main__":
    main()
