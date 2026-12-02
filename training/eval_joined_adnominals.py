"""이슈 #12. 명사와 동사 관형형 사이 공백 한 칸을 지운 NIKL MP 2025 v1.0 고정 평가.

    cargo build --release --example analyze_batch
    python3 training/eval_joined_adnominals.py --public-pos ~/workspace/data/korean_pos

--public-pos는 KLUE-DP v1.1·UD KAIST/KSL의 정제된 공식 dev/test에서 자연 붙임도 찾는다.
표적 전부의 원형·품사·순서를 ep_norm으로 비교하고 뒤 어절 첫 명사까지 맞은 수도 센다.
검색구·수작업은 뒤 공백만(head_joined), 두 공백 모두(both_joined) 제거한 형태도 채점한다.
collision_*은 일반 음성 대조와 일부 겹친다. --details의 행 키는 (kind, id, mode)이며 원문은 쓰지 않는다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from eval_nikl2025_guueh import npos
from gate.sets import MIN_CHARS, MAX_CHARS, NIKL_2025, NX_FILE, ROOT, SX_FILE
from gold_testset.expand.ep_norm import normalize_ep_morphemes
from reverse_2025_to_2021 import reverse_convert

NEGATIVES_PER_STRATUM = 40
REPORTED = {"귀 뚫는", "재 거르는", "털 깎는", "옷단 감치는", "말굽 깎는", "고기 다지는"}
FIXTURE = Path(__file__).with_name("ambiguity") / "joined_adnominals.tsv"


@dataclass
class Word:
    id: int
    form: str
    begin: int
    end: int
    morphs: list


@dataclass
class Case:
    id: str
    group: str
    source: str
    ending: str
    text: str
    bounds: tuple
    cut: int | None
    gold: list
    head: list


def hangul(surface):
    return bool(surface) and all("가" <= c <= "힣" for c in surface)


def pred_word(morphs):
    tags = [pos for _, pos in morphs]
    return len(tags) >= 2 and tags[0] == "VV" and tags[-1] == "ETM" and all(pos == "EP" for pos in tags[1:-1])


def nikl_sentences(folder):
    for source, filename in (("NX", NX_FILE), ("SX", SX_FILE)):
        for doc in json.loads((folder / filename).read_text(encoding="utf-8"))["document"]:
            for sent in (doc or {}).get("sentence") or []:
                raw = sent["form"]
                if not MIN_CHARS <= len(raw) <= MAX_CHARS or "\n" in raw or "\r" in raw:
                    continue
                text = raw.replace("_", " ")
                padding = len(text) - len(text.lstrip())  # analyze_batch trims each input.
                groups = defaultdict(list)
                for m in sent.get("MP") or []:
                    if m["form"].strip():
                        groups[m["word_id"]].append((m["form"], m["label"]))
                words = []
                for w in sent.get("word") or []:
                    start, end, form = w["begin"], w["end"], w["form"]
                    raw_tags = groups[w["id"]]
                    valid = (raw[start:end] == form and "_" not in form and " " not in form
                             and all(p not in {"NA", "NAP", "NF", "NV"} for _, p in raw_tags))
                    tokens = reverse_convert([[f, npos(p)] for f, p in raw_tags]) if valid else []
                    words.append(Word(w["id"], form, start - padding, end - padding, tokens))
                yield source, sent["id"], text.strip(), words


def public_sentences(folder):
    # 정제된 참조의 origin.line과 원본 어절별 XPOS 수로 검증된 원형을 다시 묶는다.
    for split in ("klue_dev", "kaist_dev", "kaist_test", "ksl_dev", "ksl_test"):
        records = (folder / "normalized" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        raw = (folder / json.loads(records[0])["origin"]["file"]).read_text(encoding="utf-8").splitlines()
        for line in records:
            record = json.loads(line)
            text = record["text"]
            if len(text) > MAX_CHARS:
                continue
            words = []
            cursor = count = 0
            at = record["origin"]["line"] - 1
            while at < len(raw) and raw[at].strip():
                line = raw[at]
                at += 1
                if line.startswith("#"):
                    continue
                cols = line.split("\t")
                form = unicodedata.normalize("NFC", cols[1])
                begin = text.find(form, cursor)
                if begin < 0 or text[cursor:begin].strip():
                    break
                size = len(cols[3 if record["src"] == "klue" else 4].split("+"))
                cursor = begin + len(form)
                words.append(Word(int(cols[0]), form, begin, cursor, record["morphemes"][count:count + size]))
                count += size
            else:
                assert count == len(record["morphemes"]) and not text[cursor:].strip()
                yield split, record["id"], text, words


def negative_group(word):
    tags = [pos for _, pos in word.morphs]
    if tags in (["NNG"], ["NNP"]) and len(word.form) >= 2:
        last = word.form[-1]
        tail = last if last in "는은을던" else {"ᆫ": "ㄴ", "ᆯ": "ㄹ"}.get(unicodedata.normalize("NFD", last)[-1])
        if tail:
            return "lexical_noun", tail
    if tags in (["NNG", "JX"], ["NNP", "JX"]) and word.morphs[-1][0] in ("은", "는"):
        return "topic_particle", word.morphs[-1][0]
    if pred_word(word.morphs) and len(word.form) >= 3:
        return "lexical_verb", word.morphs[-1][0]
    return None


def collect(sentences):
    positives, negatives = [], defaultdict(list)
    nouns, verbs = set(), set()
    for source, sid, text, words in sentences:
        native_group = "native" if source in ("SX", "NX") else "native_external"
        for i, word in enumerate(words):
            m = word.morphs
            if not m or not hangul(word.form):
                continue
            if m == [[word.form, "NNG"]]:
                nouns.add(word.form)
            if pred_word(m):
                verbs.add(word.form)
            if i + 1 == len(words):
                continue
            head = words[i + 1]
            if (not head.morphs or head.morphs[0][1] != "NNG" or not head.form.startswith(head.morphs[0][0])
                    or text[word.end:head.begin] != " "):
                continue

            def case(group, ending, left=None):
                first = left or word
                gold = left.morphs + m if left else m
                return Case(f"{source}:{sid}:{first.id}:{group}", group, source, ending, text,
                            (first.begin, word.end, head.begin, head.end), left.end if left else None,
                            normalize_ep_morphemes(gold), head.morphs[0])

            if m[0][1] == "NNG" and pred_word(m[1:]) and word.form.startswith(m[0][0]):
                split = f"{m[0][0]} {word.form[len(m[0][0]):]}"
                if split not in REPORTED:
                    positives.append(case(native_group, m[-1][0]))
            if native_group == "native_external":
                continue
            contrast = negative_group(word)
            if contrast:
                group, ending = contrast
                negatives[group, source, ending].append(case(group, ending))

            if not i or not pred_word(m):
                continue
            left = words[i - 1]
            tags = [p for _, p in left.morphs]
            if (not tags or tags[0] != "NNG" or not all(p.startswith("J") for p in tags[1:])
                    or not hangul(left.form) or text[left.end:word.begin] != " "
                    or f"{left.form} {word.form}" in REPORTED):
                continue
            positives.append(case("bare" if len(tags) == 1 else "particle", m[-1][0], left))

    for rows in negatives.values():
        rows.sort(key=lambda r: hashlib.sha256(("garu12-v1|" + r.id).encode()).digest())
        positives.extend(rows[:NEGATIVES_PER_STRATUM])
        # 진짜 명사와 관형형이 따로 관측되지만 이 위치의 원래 분석에는 그 경계가 없는 전수 대조군.
        for row in rows:
            word = row.text[row.bounds[0]:row.bounds[1]]
            if any(word[:i] in nouns and word[i:] in verbs for i in range(1, len(word))):
                positives.append(replace(row, group="collision_" + row.group))
    return positives


def hand_cases():
    for i, row in enumerate(FIXTURE.read_text(encoding="utf-8").splitlines()[1:], 1):
        noun, pred, stem, ending, head = row.split("\t")
        text = f"{noun} {pred} {head}"
        start = len(noun) + len(pred) + 2
        gold = normalize_ep_morphemes([[noun, "NNG"], [stem, "VV"], [ending, "ETM"]])
        yield Case(f"manual:{i:02d}", "hand", "manual", ending, text,
                   (0, start - 1, start, len(text)), len(noun), gold, [head, "NNG"])


def short_query(row):
    begin, end, _, _ = row.bounds
    head_at = end - begin + 1
    text = row.text[begin:end] + " " + row.head[0]
    return replace(row, id=row.id + ":query", group="short_query", text=text, cut=row.cut - begin,
                   bounds=(0, head_at - 1, head_at, len(text)))


def drop_space(text, bounds, cut):
    assert text[cut] == " "
    return text[:cut] + text[cut + 1:], tuple(b - (b > cut) for b in bounds)


def inputs(row):
    if row.cut is None:
        yield "original", row.text, row.bounds
        return
    yield "spaced", row.text, row.bounds
    joined, moved = drop_space(row.text, row.bounds, row.cut)
    yield "joined", joined, moved
    if row.group in {"short_query", "hand"}:
        yield "head_joined", *drop_space(row.text, row.bounds, row.bounds[1])
        yield "both_joined", *drop_space(joined, moved, moved[1])


def region(tokens, begin, end):
    # Garu는 같은 어절의 여러 형태소에 동일한 문자 범위를 줄 수 있다.
    hits = [t for t in tokens if (t[2] < end and t[3] > begin) or begin <= t[2] == t[3] < end]
    if not hits or min(t[2] for t in hits) != begin or max(t[3] for t in hits) != end:
        return None
    return normalize_ep_morphemes([t[:2] for t in hits])


def query_parts(pairs, head):
    # 뒤 명사는 무조사 원문 표면 그대로다. 어절 범위가 겹치면 그 표면을 복원하는
    # 마지막 형태소(들)를 머리로 본다. 복원할 수 없으면 마지막 토큰을 머리 후보로 둔다.
    if not pairs:
        return [], []
    tail = ""
    for i in range(len(pairs) - 1, -1, -1):
        tail = pairs[i][0] + tail
        if tail == head:
            return pairs[:i], pairs[i:]
        if not head.endswith(tail):
            break
    return pairs[:-1], pairs[-1:]


def predict_span_lines(texts, binary, model):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8") as batch:
        batch.writelines(text + "\n" for text in texts)
        batch.flush()
        env = {**os.environ, "GARU_MODEL": str(model), "GARU_PROMISE_ENDINGS": "standard"}
        output = subprocess.check_output([str(binary), batch.name, "--json-spans"], env=env, encoding="utf-8")
    lines = output.splitlines()
    if len(lines) != len(texts):
        raise ValueError(f"analyze_batch returned {len(lines)} rows for {len(texts)} inputs")
    return lines


def score(cases, binary, model):
    jobs = [(r, mode, text, bounds) for r in cases for mode, text, bounds in inputs(r)]
    lines = predict_span_lines([text for _, _, text, _ in jobs], binary, model)
    for (r, mode, _, (begin, end, hb, he)), line in zip(jobs, lines):
        tokens = json.loads(line)
        core, head = region(tokens, begin, end), region(tokens, hb, he)
        if mode in {"head_joined", "both_joined"}:
            if core is None or head is None:
                core, head = query_parts(region(tokens, begin, he), r.head[0])
            head_ok = head == [r.head]
        else:
            head_ok = bool(head and head[0] == r.head)
        core_ok = core == r.gold
        yield {"id": r.id, "kind": r.group, "register": r.source, "ending": r.ending, "mode": mode,
               "core_ok": core_ok, "head_ok": head_ok, "both_ok": core_ok and head_ok,
               "pred": core, "pred_head": head[0] if head else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nikl-dir", type=Path, default=NIKL_2025)
    parser.add_argument("--public-pos", type=Path, help="korean_pos 원본·정제 자료 경로 (선택)")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/examples/analyze_batch")
    parser.add_argument("--model", type=Path, default=ROOT / "js/models/base.gmdl")
    parser.add_argument("--details", type=Path, help="사례별 채점 결과 JSONL")
    args = parser.parse_args()

    cases = collect(nikl_sentences(args.nikl_dir))
    cases.extend([short_query(row) for row in cases if row.group == "bare"])
    cases.extend(hand_cases())
    if args.public_pos:
        cases.extend(collect(public_sentences(args.public_pos)))
    results = list(score(cases, args.binary.resolve(), args.model.resolve()))
    if args.details:
        args.details.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")

    totals = defaultdict(Counter)
    for r in results:
        labels = [r["kind"]]
        if r["kind"] in {"bare", "hand"} and r["ending"] == "는":
            labels.append(r["kind"] + "(-는)")
        if r["kind"] == "native_external":
            labels.append(r["kind"] + "(" + r["register"] + ")")
        for label in labels:
            counts = totals[label, r["mode"]]
            counts["total"] += 1
            counts["core"] += r["core_ok"]
            counts["with_head"] += r["both_ok"]
    print("group\tinput\ttotal\tcore_exact\twith_head_exact")
    for (label, mode), c in sorted(totals.items()):
        print(label, mode, c["total"], c["core"], c["with_head"], sep="\t")


if __name__ == "__main__":
    main()
