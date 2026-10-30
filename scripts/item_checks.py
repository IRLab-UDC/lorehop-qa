#!/usr/bin/env python3
"""Deterministic item checks for a LoreHopQA build.

Each check is decidable from a single item, without a reader and without the world
specification.  They detect question/answer mismatches that cost a correct reader
credit under token-overlap scoring.

    python3 scripts/item_checks.py --dist-dir dist
    python3 scripts/item_checks.py --dist-dir dist --json item_checks.json

Exit status is 1 if any check reports a finding, so the script can gate a build.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------- shared helpers

NUM, ERA = r"\d[\d,\.]*", r"\d[\d,\.]*\s*[A-Z]{2}"
UNIT = r"(?:[a-z][a-z\-]*\s?){0,3}"
_VALUE_FORMS = [
    rf"^(?:the\s+)?{ERA}$",
    rf"^(?:the\s+)?{NUM}\s*{UNIT}$",
    rf"^(?:the\s+)?{NUM}\s*(?:st|nd|rd|th)?\s+(?:of\s+)?[A-Z][a-z]+,?\s*(?:{ERA}|{NUM})?$",
    rf"^the\s+[a-z\-]+(?:\s+[a-z\-]+)*\s+of\s+[A-Z][a-z]+,\s*{ERA}$",
]

VALUE_NOUNS = set("""year years date dates day days night nights month months season seasons
decade decades century centuries time times number numbers count counts amount amounts total
totals figure figures tonnage acreage duration output enrollment volume quantity length depth
height weight distance population price cost value rate size age edition performance running
anniversary birthdate birthday hour hours minute minutes week weeks quarter term capacity
frequency code fee limit rank elevation throughput channel generation""".split())

_WH = re.compile(r"\b(which|what)\s+((?:[a-z\-]+\s+){0,2}[a-z\-]+)\b", re.I)
_EXPLICIT_VALUE = re.compile(
    r"\b(when|how many|how much|how long|how far|how old|how deep|how high|how tall|how wide|"
    r"how heavy|how fast|what day|what date|what year|birth ?date|birthday)\b", re.I)
_TIME_HEAD = re.compile(r"\bthe following\s+(year|season|month|day|week|quarter|decade)\b", re.I)


def norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("—", " ").replace("–", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s)).strip()


def strip_article(s: str) -> str:
    return re.sub(r"^(the|a|an) ", "", s)


def value_like(answer: str) -> bool:
    a = answer.strip()
    if a.lower() in ("yes", "no"):
        return False
    if re.fullmatch(r"\d+(?:st|nd|rd|th)", a, re.I):   # "12th" answers "which Nth ...?"
        return False
    return any(re.fullmatch(r, a) for r in _VALUE_FORMS)


def asks_value(q: str) -> bool:
    ql = q.lower()
    if _EXPLICIT_VALUE.search(ql):
        return True
    if any(w in VALUE_NOUNS for m in _WH.finditer(ql) for w in m.group(2).split()):
        return True
    for m in re.finditer(r"\bwhat (?:was|is|were|are)\s+(?:that|the|its|their|this)\s+((?:[a-z\-]+\s*){1,3})", ql):
        if any(w in VALUE_NOUNS for w in m.group(1).split()):
            return True
    return False


_WHICH = re.compile(r"\bwhich\s+((?:[a-z\-]+\s+){0,2}[a-z\-]+)\b", re.I)


def asks_entity(q: str) -> bool:
    """True only for 'which <entity>' / 'who'.  'What is the X of Y' asks for a property."""
    ql = q.lower()
    if re.search(r"\bwho\b", ql):
        return True
    for m in _WHICH.finditer(ql):
        before = ql[:m.start()].rstrip()
        # a relative "which" follows its antecedent noun; an interrogative one opens
        # the question or follows a comma, a dash, or a set-introducing preposition.
        if before and not re.search(r"(?:[,:;\(\u2014\u2013]|\b(?:of|between|among|and|or))$", before):
            continue
        if not any(w in VALUE_NOUNS for w in m.group(1).split()):
            return True
    return bool(re.search(r"\bwhich (?:was|were|is|are|one|had|has|of the)\b", ql))


def enumerates(q: str) -> bool:
    """Does the question itself spell out its candidate list?"""
    if ":" in q:
        return True
    if re.search(r"\b(or|and)\s+(?:the\s+)?(?:one\b|[\'\"‘“A-Z])", q):
        return True
    if re.search(r"[—–].+[—–]", q):
        return True
    return len(re.findall(r",\s*(?:the\s+)?[A-Z]", q)) >= 2


# ---------------------------------------------------------------- the checks

_EXTREME = re.compile(
    r"\b(earlier|earliest|later|latest|first|last|older|oldest|newer|newest|larger|largest|"
    r"longer|longest|shorter|shortest|higher|highest|lower|lowest|greater|greatest|more|most|"
    r"fewer|fewest|bigger|biggest|smaller|smallest|deeper|deepest|heavier|heaviest|better|best)\b",
    re.I)


def _has_extreme(q: str) -> bool:
    """True if the question really compares, not merely says 'first place'."""
    scrubbed = re.sub(r"\b(first|last)\b(?=\s*,\s*second|\s+place\b)", " ", q, flags=re.I)
    scrubbed = re.sub(r"\bthe (first|last) what\b", " ", scrubbed, flags=re.I)
    return bool(_EXTREME.search(scrubbed))


def check_value_for_entity(item: dict) -> str | None:
    """A comparison asks only which entity holds the extreme; the key records the value."""
    q, a = item["question"], item["answer"]
    if not _has_extreme(q):
        return None
    if value_like(a) and asks_entity(q) and not asks_value(q):
        return f"question asks which entity holds the extreme, key is the value {a!r}"
    return None


def passages(item: dict):
    """Yield (title, sentences) for either published context layout.

    The ``data`` configuration stores the context column-wise, as HuggingFace
    datasets expects; ``scorer`` keeps the HotpotQA list of ``[title, sentences]``.
    """
    ctx = item["context"]
    if isinstance(ctx, dict):
        return list(zip(ctx["title"], ctx["sentences"]))
    return [(title, sentences) for title, sentences in ctx]


def check_sentence_for_span(item: dict) -> str | None:
    """Key is a whole evidence sentence rather than the answer span inside it."""
    a = item["answer"].strip()
    if len(a.split()) < 8:
        return None
    na = norm(a)
    for _title, sentences in passages(item):
        for s in sentences:
            ns = norm(s)
            if na == ns or (na in ns and len(na) > 0.8 * len(ns)):
                return f"key reproduces a whole evidence sentence ({len(a.split())} words)"
    return None


def check_candidate_set(item: dict) -> str | None:
    """When the question names its candidates, the key must be one of them."""
    q, a = item["question"], item["answer"].strip()
    if a.lower() in ("yes", "no") or value_like(a):
        return None
    if not enumerates(q):
        return None
    na, nq = strip_article(norm(a)), norm(q)
    if na and na in nq:
        return None
    hon = re.match(r"^(prof|dr|mr|mrs|ms|sir|lady|rev)\b\.?\s+(.*)$", na)
    if hon and hon.group(2) in nq and hon.group(1) not in nq:
        return f"question names {hon.group(2)!r}, key prefixes the honorific {hon.group(1)!r}"
    toks_a = na.split()
    for title, _ in passages(item):
        nt = strip_article(norm(title))
        toks_t = nt.split()
        if len(toks_t) < 2 or nt not in nq:
            continue
        if not set(toks_t) < set(toks_a) or not 1 <= len(toks_a) - len(toks_t) <= 2:
            continue
        # only an insertion *between* the offered tokens is a defect; a prefix or
        # suffix usually names a different entity ("X" vs "Charter of X").
        first, last = toks_a.index(toks_t[0]), toks_a.index(toks_t[-1])
        if first == 0 and last == len(toks_a) - 1:
            extra = " ".join(w for w in toks_a if w not in toks_t)
            return f"question names {title!r}, key inserts {extra!r}"
    return None


def check_dangling_reference(item: dict) -> str | None:
    """Question promises a list ('the following', 'listed below') and gives none."""
    q = item["question"]
    if _TIME_HEAD.search(q):
        return None
    cue = re.search(r"\bof the following\b|\blisted below\b|\bdescribed below\b|\blisted above\b", q, re.I)
    if cue and not enumerates(q):
        return f"question says {cue.group(0)!r} but names no candidates"
    return None


CHECKS = {
    "value-for-entity": check_value_for_entity,
    "sentence-for-span": check_sentence_for_span,
    "candidate-set": check_candidate_set,
    "dangling-reference": check_dangling_reference,
}


# ---------------------------------------------------------------- driver

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dist-dir", type=Path, required=True,
                    help="directory holding test.jsonl / validation.jsonl")
    ap.add_argument("--splits", nargs="+", default=["test", "validation"])
    ap.add_argument("--json", type=Path, default=None, help="write findings here")
    args = ap.parse_args()

    findings: list[dict] = []
    totals: collections.Counter = collections.Counter()
    for split in args.splits:
        path = args.dist_dir / f"{split}.jsonl"
        if not path.exists():
            print(f"[warn] missing {path}", file=sys.stderr)
            continue
        for line in path.open(encoding="utf-8"):
            item = json.loads(line)
            totals[split] += 1
            for name, fn in CHECKS.items():
                detail = fn(item)
                if detail:
                    findings.append({"check": name, "split": split, "_id": item["_id"],
                                     "type": item.get("type"), "detail": detail,
                                     "question": item["question"], "answer": item["answer"]})

    scanned = sum(totals.values())
    by_check = collections.Counter(f["check"] for f in findings)
    print(f"scanned {scanned} items from {args.dist_dir}")
    for name in CHECKS:
        n = by_check[name]
        print(f"  {name:20s} {n:5d}" + ("" if n else "   ok"))
    print(f"  {'TOTAL':20s} {len(findings):5d}")

    if args.json:
        args.json.write_text(json.dumps(findings, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\n[report] -> {args.json}")
    for f in findings[:40]:
        print(f"\n  [{f['check']}] {f['split']} {f['_id']}\n    {f['detail']}\n    Q: {f['question']}\n    A: {f['answer']!r}")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
