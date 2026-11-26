"""Common, method-independent scoring for the study.

Every method is reduced to the same input before scoring:
  header words : list of {"t": text, "box": [x0, y0, x1, y1]} in pixel coordinates of the embedded header image
  page words   : list of {"p": page index, "t": text, "box": [...]} in PDF points (top-left origin)
The same post-processing (line grouping, segmentation, spatial label-value pairing, cell assignment) is then
applied to all methods, so that differences come from recognition and not from the output format.

Measures
  fields_exact   : fields whose value is extracted exactly (labelled fields: value found next to its label;
                   unlabelled fields: a text segment equal to the value)         -> primary measure
  fields_lenient : fields whose value appears anywhere in the output (lenient measure of the pilot evaluation; open to chance hits)
  cer, wer       : character / word error rate of the header text in a common reading order
  tok_p, tok_r   : token multiset precision / recall on the header (measure of the pilot evaluation)
  cells          : table cells correct by position (word centre inside the ruled cell, cell text exact)
"""
import json, unicodedata, statistics as st
from collections import Counter

LINE_TOL = 0.5      # a word joins a line when its centre is within 0.5 word heights of the line centre
SEG_GAP = 2.0       # a gap wider than 2 word heights starts a new segment


def nfkc(s): return unicodedata.normalize("NFKC", s)
def toks(s): return nfkc(s).split()
def ns(s): return "".join(toks(s))


def split_line(text, box, conf=None):
    """Split a recognised text line into word boxes, proportional to character positions (for line-level engines)."""
    words = []; x0, y0, x1, y1 = box; n = max(len(text), 1); pos = 0
    for w in text.split(" "):
        if w:
            a = x0 + (x1 - x0) * pos / n; b = x0 + (x1 - x0) * (pos + len(w)) / n
            d = {"t": w, "box": [a, y0, b, y1]}
            if conf is not None: d["c"] = conf
            words.append(d)
        pos += len(w) + 1
    return words


def lines_of(words):
    ws = sorted((w for w in words if w["t"].strip()), key=lambda w: (w["box"][1] + w["box"][3]) / 2)
    lines = []
    for w in ws:
        cy = (w["box"][1] + w["box"][3]) / 2; h = max(w["box"][3] - w["box"][1], 1)
        for L in lines:
            if abs(cy - L["cy"]) < LINE_TOL * min(h, L["h"]):
                L["w"].append(w); L["cy"] = st.mean((x["box"][1] + x["box"][3]) / 2 for x in L["w"]); break
        else:
            lines.append({"cy": cy, "h": h, "w": [w]})
    lines.sort(key=lambda L: L["cy"])
    for L in lines: L["w"].sort(key=lambda w: w["box"][0])
    return lines


def segments(words):
    segs = []
    for li, L in enumerate(lines_of(words)):
        h = st.median(max(w["box"][3] - w["box"][1], 1) for w in L["w"]); cur = [L["w"][0]]
        for a, b in zip(L["w"], L["w"][1:]):
            if b["box"][0] - a["box"][2] > SEG_GAP * h: segs.append((li, cur)); cur = [b]
            else: cur.append(b)
        segs.append((li, cur))
    return [dict(line=li, toks=[nfkc(w["t"]) for w in ws], x=ws[0]["box"][0]) for li, ws in segs]


def reading_text(words): return "\n".join(" ".join(nfkc(w["t"]) for w in L["w"]) for L in lines_of(words))


def _lab(t): return t.rstrip(":").rstrip("-")


def extract_fields(words, ref):
    """Spatial label-value pairing, identical for every method."""
    segs = segments(words); out = {}
    for k, fb in ref["field_boxes"].items():
        val = None
        if "label" in fb:
            lt = [_lab(t) for t in toks(fb["label"]["text"]) if _lab(t)]
            for i, s in enumerate(segs):
                head = [_lab(t) for t in s["toks"][:len(lt)]]
                if head == lt and len(s["toks"]) >= len(lt):
                    rest = s["toks"][len(lt):]
                    while rest and rest[0] in ("-", ":"): rest = rest[1:]
                    if not rest:                                   # value in the next segment on the same line
                        nxt = [x for x in segs[i + 1:] if x["line"] == s["line"] and x["x"] > s["x"]]
                        rest = nxt[0]["toks"] if nxt else []
                    val = " ".join(rest); break
        else:
            v = " ".join(toks(fb["value"]["text"]))
            val = v if any(" ".join(s["toks"]) == v for s in segs) else None
        out[k] = val
    return out


def _lev(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ref_words(ref): return [w for it in ref["image_items"] for w in it["words"]]


def header_scores(words, ref):
    F = ref["fields"]; ext = extract_fields(words, ref)
    exact = {k: (ext.get(k) == " ".join(toks(v))) for k, v in F.items()}
    hyp = reading_text(words); rtxt = reading_text(ref_words(ref))
    flat = ns(hyp); lenient = {k: ns(v) in flat for k, v in F.items()}
    out = Counter(toks(hyp)); rc = Counter(toks(rtxt)); hit = sum((out & rc).values()); n = sum(out.values())
    return dict(fields_exact=sum(exact.values()), fields_lenient=sum(lenient.values()),
                exact=exact, extracted=ext,
                cer=_lev(hyp, rtxt) / max(len(rtxt), 1), wer=_lev(hyp.split(), rtxt.split()) / max(len(rtxt.split()), 1),
                tok_p=hit / n if n else 0.0, tok_r=hit / sum(rc.values()), n_tok=n)


# ---------------------------------------------------------------- tables
def table_grid(pdf_path):
    """Ruled cells of every table, from the drawing operators of the PDF: list of (page, row, col, rect)."""
    import pymupdf
    d = pymupdf.open(pdf_path); cells = []
    for p in d:
        hs, vs = set(), set()
        for dr in p.get_drawings():
            for it in dr["items"]:
                if it[0] == "l":
                    a, b = it[1], it[2]
                    if abs(a.y - b.y) < 0.5: hs.add(round(a.y, 1))
                    elif abs(a.x - b.x) < 0.5: vs.add(round(a.x, 1))
        hs = sorted(hs); vs = sorted(vs)
        groups, cur = [], [hs[0]] if hs else []
        for y in hs[1:]:
            if y - cur[-1] < 15: cur.append(y)
            else: groups.append(cur); cur = [y]
        if cur: groups.append(cur)
        for g in groups:
            if len(g) != 5 or len(vs) != 17: raise ValueError(f"unexpected ruling on page {p.number}: {len(g)} x {len(vs)}")
            for r in range(4):
                for c in range(16): cells.append((p.number, r, c, (vs[c], g[r], vs[c + 1], g[r + 1])))
    return cells


def cell_accuracy(page_words, grid, ref):
    want = [v for tb in ref["tables"] for row in tb for v in row]
    got = [[] for _ in grid]
    index = {}
    for i, (pg, r, c, rect) in enumerate(grid): index.setdefault(pg, []).append((i, rect))
    for w in page_words:
        cx = (w["box"][0] + w["box"][2]) / 2; cy = (w["box"][1] + w["box"][3]) / 2
        for i, (x0, y0, x1, y1) in index.get(w["p"], []):
            if x0 <= cx <= x1 and y0 <= cy <= y1: got[i].append(w); break
    ok = [" ".join(nfkc(x["t"]) for x in sorted(g, key=lambda x: x["box"][0])) == nfkc(v) for g, v in zip(got, want)]
    return sum(ok) / len(want)


def summarise(rows, keys=("fields_exact", "fields_lenient", "cer", "wer", "tok_p", "tok_r", "cells", "sec")):
    o = {}
    for k in keys:
        v = [r[k] for r in rows if r.get(k) is not None]
        if v: o[k] = st.mean(v); o[k + "_sd"] = st.pstdev(v)
    if rows and "exact" in rows[0]:
        o["missed"] = dict(Counter(k for r in rows for k, ok in r["exact"].items() if not ok).most_common())
    return o
