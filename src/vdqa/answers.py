"""Parse and score model outputs. Copied from the notebook file common.py with no change."""
import json
import re

_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def norm_number(text):
    """First number in the text as a float; thousands separators (space, comma) removed."""
    t = str(text).replace(" ", " ").replace(" ", " ")
    prev = None
    while prev != t:
        prev, t = t, re.sub(r"(?<=\d)[ ,](?=\d{3}(?!\d))", "", t)
    m = _NUM.search(t)
    return float(m.group(0)) if m else None


def is_not_found(text):
    t = str(text).lower().replace("_", " ")
    return "not found" in t or t.strip() in ("", "n/a", "na", "none", "null", "unknown")


def score_answer(pred, gold):
    """1/0. Gold NOT_FOUND: correct only if the model abstains. Otherwise exact numeric match."""
    if gold == "NOT_FOUND":
        return int(is_not_found(pred))
    if is_not_found(pred):
        return 0
    p = norm_number(pred)
    return int(p is not None and abs(p - float(gold)) < 1e-9)


def clean_note(raw):
    """Page-reading output -> one line of facts, or "NONE"."""
    t = " ".join(str(raw).strip().strip("`").split())
    return "NONE" if not t or t.upper().startswith("NONE") else t[:800]


def parse_combine(raw):
    """Combine-step output -> (answer, short, [labels]). Tolerates code fences, extra text and cut-off JSON."""
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            j = json.loads(m.group(0))
            if isinstance(j, dict) and "answer" in j:
                pages = j.get("pages") or []
                pages = pages if isinstance(pages, list) else [pages]
                return (str(j["answer"]).strip(), str(j.get("short") or "").strip(),
                        [str(p).strip().upper()[-1:] for p in pages if str(p).strip()])
        except Exception:
            pass
    get = lambda k: re.search(rf'"{k}"\s*:\s*"(.*?)(?<!\\)"', raw, re.S)
    a, s = get("answer"), get("short")
    ans = a.group(1) if a else re.sub(r'^.*?"answer"\s*:\s*"?', "", raw, flags=re.S)
    tail = raw.split('"pages"')[-1] if '"pages"' in raw else ""
    return ans.strip().strip('"')[:800], (s.group(1).strip() if s else ""), re.findall(r"\b([A-E])\b", tail)
