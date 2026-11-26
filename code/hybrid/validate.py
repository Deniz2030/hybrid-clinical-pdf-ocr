"""Rule-based validation of the extracted header fields.

The rules use only the extracted values (never the reference) and a ward list that a hospital information system
would provide. Each field ends as 'accepted', 'corrected' (a unique valid form was found after replacing
known OCR confusions) or 'flagged' (sent to human review).

  python validate.py <data_v2> <results.json> <out.json>        results.json: test.json of bench.py (rows with 'extracted')
"""
import sys, re, json, glob, os, math, datetime as dt, unicodedata
from collections import Counter, defaultdict

BLOOD = {"A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"}
WARDS = {"Yoğun Bakım 1", "Yoğun Bakım 2", "Koroner Yoğun Bakım", "Göğüs Cerrahisi YB", "Nöroloji YB", "Dahiliye YB",
         "Kalp Damar Cerrahisi YB", "Genel Cerrahi YB"}
# confusions observed on the pilot documents (D1, D2) and the selection reports (H01-H10), never on the test reports
CONF = [("0", "O"), ("t", "+"), ("*", "+"), ("O0", "O"), ("4", "+"), ("Ib", "lb"), ("1b", "lb"), ("16", "lb"), ("|b", "lb"), ("im", "in"), ("m?", "m2"), ("m", "m2"),
        ("mz", "m2"), ("O", "0"), ("o", "0"), ("l", "1"), ("I", "1"), (".", ",")]
NUM = r"(\d+,\d)"


def N(s): return None if s is None else " ".join(unicodedata.normalize("NFKC", s).split())


def fnum(s): return float(s.replace(",", "."))


def parse_date(s):
    try: return dt.datetime.strptime(s, "%d.%m.%Y").date()
    except Exception: return None


CANON = {  # tolerant parsers for structured fields: spacing is normalised, the value itself is not changed
    "Height": (r"(\d+,\d)\s*cm\s*\(\s*(\d)\s*ft\s*(\d+,\d)\s*in\s*\)", "{} cm ({} ft {} in)"),
    "Weight": (r"(\d+,\d)\s*kg\s*\(\s*(\d+,\d)\s*lb\s*\)", "{} kg ({} lb)"),
    "BSA": (r"(\d,\s*\d\d)\s*m2", "{} m2"),
    "Age": (r"(\d+)\s*years\s*(\d+)\s*months", "{} years {} months"),
}


def canon(k, v):
    if v is None or k not in CANON: return v
    m = re.fullmatch(CANON[k][0], v)
    return CANON[k][1].format(*[g.replace(" ", "") for g in m.groups()]) if m else v


def checks(f):
    """Returns {field: True/False/None}; None = no rule for this field. Cross-field rules mark every field involved."""
    ok = {}
    g = lambda k: f.get(k)
    ok["Blood Type"] = g("Blood Type") in BLOOD
    ok["Sex"] = g("Sex") in ("Male", "Female")
    ok["ID"] = bool(g("ID") and re.fullmatch(r"\d{8}", g("ID")))
    ok["Report time"] = bool(g("Report time") and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", g("Report time")))
    ok["Unit"] = g("Unit") in WARDS
    h = re.fullmatch(NUM + r" cm \((\d) ft " + NUM + r" in\)", g("Height") or "")
    w = re.fullmatch(NUM + r" kg \(" + NUM + r" lb\)", g("Weight") or "")
    b = re.fullmatch(r"(\d,\d\d) m2", g("BSA") or "")
    ok["Height"] = bool(h) and abs(fnum(h.group(1)) / 2.54 - (12 * int(h.group(2)) + fnum(h.group(3)))) < 0.1
    ok["Weight"] = bool(w) and abs(fnum(w.group(1)) * 2.20462 - fnum(w.group(2))) < 0.1
    ok["BSA"] = bool(b) and bool(h) and bool(w) and abs(math.sqrt(fnum(h.group(1)) * fnum(w.group(1)) / 3600) - fnum(b.group(1))) < 0.011
    rd, bd = parse_date(g("Report date") or ""), parse_date(g("Birth Date") or "")
    a = re.fullmatch(r"(\d+) years (\d+) months", g("Age") or "")
    p = re.fullmatch(r"(\d\d)\.(\d\d) (\d\d:\d\d) to (\d\d)\.(\d\d) (\d\d:\d\d)", g("Period") or "")
    age_ok = False
    if rd and bd and a:
        y = rd.year - bd.year - ((rd.month, rd.day) < (bd.month, bd.day)); m = (rd.month - bd.month - (rd.day < bd.day)) % 12
        age_ok = (y, m) == (int(a.group(1)), int(a.group(2)))
    per_ok = bool(p and rd) and (int(p.group(4)), int(p.group(5))) == (rd.day, rd.month) and p.group(3) <= p.group(6)
    ok["Age"] = age_ok; ok["Birth Date"] = bool(bd) and age_ok
    ok["Report date"] = bool(rd) and age_ok and per_ok; ok["Period"] = per_ok
    for k in ("Patient", "Physician", "Diagnosis"): ok[k] = None if g(k) else False   # free text: only presence
    return ok


def candidates(v, depth=2):
    out = {v}
    for _ in range(depth):
        new = set()
        for s in out:
            for a, b in CONF:
                i = s.find(a)
                while i >= 0:
                    new.add(s[:i] + b + s[i + len(a):]); i = s.find(a, i + 1)
        out |= new
    return out - {v}


def validate(f):
    raw = {k: N(v) for k, v in f.items()}; f = {k: canon(k, v) for k, v in raw.items()}; ok = checks(f); status = {}
    for k in f:
        if ok.get(k) is None: status[k] = "accepted" if f[k] else "flagged"
        elif ok[k]: status[k] = "accepted"
        else: status[k] = "flagged"
    for k in [k for k, s in status.items() if s == "flagged" and f.get(k)]:        # try known confusions
        good = set()
        for c in candidates(f[k]) | {canon(k, x) for x in candidates(f[k])}:
            g = dict(f); g[k] = c
            if checks(g).get(k): good.add(c)
        if len(good) == 1:
            f[k] = good.pop(); status[k] = "corrected"
    ok2 = checks(f)                                                              # corrections can rescue cross-field checks
    for k, s in status.items():
        if s == "flagged" and ok2.get(k): status[k] = "accepted"
        if status[k] == "accepted" and f[k] != raw.get(k): status[k] = "corrected"   # spacing normalised
    return f, status


def evaluate(rows, refs):
    out = {}
    by = defaultdict(list)
    for r in rows: by[r["method"]].append(r)
    for m, L in by.items():
        if "extracted" not in L[0]: continue
        c = Counter(); flagged_docs = 0; per_field = defaultdict(Counter)
        for r in L:
            ref = refs[r["id"]]; f, st = validate(r["extracted"]); doc_flag = False
            for k, v in ref["fields"].items():
                truth = N(v); before = N(r["extracted"].get(k)) == truth; after = f.get(k) == truth; s = st[k]
                c["n"] += 1; c["correct_before"] += before
                c[s] += 1; per_field[k][s] += 1
                if s in ("accepted", "corrected"):
                    c["correct_after"] += after
                    if not after: c["undetected_error"] += 1; per_field[k]["undetected_error"] += 1
                else:
                    doc_flag = True
                    if before: c["false_alarm"] += 1
                    else: c["caught_error"] += 1
                if s == "corrected": c["corrected_right" if after else "corrected_wrong"] += 1
            flagged_docs += doc_flag
        n = c["n"]
        out[m] = dict(fields=n, acc_before=c["correct_before"] / n, acc_after_auto=c["correct_after"] / n,
                      corrected=c["corrected"], corrected_right=c["corrected_right"], corrected_wrong=c["corrected_wrong"],
                      flagged=c["flagged"], caught_errors=c["caught_error"], false_alarms=c["false_alarm"],
                      false_alarm_rate=c["false_alarm"] / max(c["correct_before"], 1),
                      undetected_errors=c["undetected_error"], undetected_rate=c["undetected_error"] / n,
                      reports_to_review=flagged_docs, reports=len(L), per_field={k: dict(v) for k, v in per_field.items()})
    return out


if __name__ == "__main__":
    data, res, outp = sys.argv[1:4]
    refs = {json.load(open(f, encoding="utf-8"))["id"]: json.load(open(f, encoding="utf-8")) for f in glob.glob(os.path.join(data, "H*.json"))}
    rows = json.load(open(res, encoding="utf-8"))["rows"]
    R = evaluate(rows, refs); json.dump(R, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for m, v in R.items():
        print(f"{m:30s} before={v['acc_before']*100:.1f}% auto={v['acc_after_auto']*100:.1f}% corrected={v['corrected']} (wrong {v['corrected_wrong']}) "
              f"flagged={v['flagged']} caught={v['caught_errors']} false_alarm={v['false_alarms']} undetected={v['undetected_errors']} review={v['reports_to_review']}/{v['reports']}")
