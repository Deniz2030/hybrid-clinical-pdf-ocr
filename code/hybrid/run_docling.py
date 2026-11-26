"""Docling experiments of the study. Run on the same computer as bench.py.

  python run_docling.py <data_v2> <stage1_folder> <robust_folder> <out> [--threads 4] [--tesseract PATH]

Steps (each finished document is skipped when the script is started again):
  1. selection grid on the selection reports: OCR engine (RapidOCR, EasyOCR, Tesseract CLI) x OCR scale (2, 3, 4)
     x OCR mode (default = bitmap regions only, full_page); selection criterion as for the OCR engines
  2. test reports: untouched default converter, tuned converter, tuned converter without the table structure model
  3. tuned converter on the extracted header images given directly as image input
  4. tuned converter on the degraded reports (robustness)
  5. stage-1 documents D1 and D2 with the default converter and with each OCR engine set explicitly (1 warm-up + 3 runs)
For every conversion the Markdown, the table cells with boxes, the text-line cells with boxes and the time are saved.
"""
import sys, os, json, glob, time, argparse, traceback, platform, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import header_scores, table_grid, cell_accuracy, summarise, split_line

ENGINES = ("rapidocr", "easyocr", "tesseract")
SCALES = (2.0, 3.0, 4.0)
MODES = ("default", "full_page")
LOG = None


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    if LOG: open(LOG, "a", encoding="utf-8").write(s + "\n")


def make_converter(engine, scale=3.0, mode="default", tables=True, threads=4, tess_cmd=None, image_input=False):
    from docling.document_converter import DocumentConverter, PdfFormatOption, ImageFormatOption
    from docling.datamodel.base_models import InputFormat
    import docling.datamodel.pipeline_options as po
    from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice
    opts = po.PdfPipelineOptions(); opts.generate_parsed_pages = True; opts.do_table_structure = tables; opts.do_ocr = True
    opts.accelerator_options = AcceleratorOptions(num_threads=threads, device=AcceleratorDevice.CPU)
    if engine != "default":
        if engine == "rapidocr": o = po.RapidOcrOptions()
        elif engine == "easyocr": o = po.EasyOcrOptions(lang=["tr", "en"])
        elif engine == "tesseract":
            o = po.TesseractCliOcrOptions(lang=["eng", "tur"])
            if tess_cmd: o.tesseract_cmd = tess_cmd
        o.scale = scale; o.mode = po.OcrMode(mode); opts.ocr_options = o
    fo = ImageFormatOption(pipeline_options=opts) if image_input else PdfFormatOption(pipeline_options=opts)
    fmt = InputFormat.IMAGE if image_input else InputFormat.PDF
    # "default": no option changed except keeping the parsed text cells for scoring (does not alter the conversion)
    return DocumentConverter(format_options={fmt: fo})


def _tl(bb, h):
    b = bb.to_top_left_origin(page_height=h); return [b.l, b.t, b.r, b.b]


def dump_result(res, base):
    """Saves markdown, table cells and text-line cells (top-left page coordinates, points)."""
    doc = res.document
    open(base + ".md", "w", encoding="utf-8").write(doc.export_to_markdown())
    first = min(p.page_no for p in res.pages) if res.pages else 0       # page indices stored 0-based
    heights = {p.page_no - first: (p.size.width, p.size.height) for p in res.pages if p.size is not None}
    cells = []
    for p in res.pages:
        if p.parsed_page is None or p.size is None: continue
        for c in p.parsed_page.textline_cells:
            cells.append({"p": p.page_no - first, "t": c.text, "box": _tl(c.rect.to_bounding_box(), p.size.height),
                          "ocr": bool(getattr(c, "from_ocr", False)), "c": float(getattr(c, "confidence", 1.0) or 0)})
    tables = []
    for t in doc.tables:
        pg = t.prov[0].page_no - 1 if t.prov else 0; h = heights.get(pg, (0, 842))[1]
        tc = [{"t": c.text, "r": c.start_row_offset_idx, "col": c.start_col_offset_idx, "rs": c.row_span, "cs": c.col_span,
               "box": _tl(c.bbox, h) if c.bbox is not None else None} for c in t.data.table_cells]
        tables.append({"page": pg, "nrows": t.data.num_rows, "ncols": t.data.num_cols, "cells": tc})
    json.dump({"pages": {str(k): v for k, v in heights.items()}, "cells": cells, "tables": tables},
              open(base + ".json", "w", encoding="utf-8"), ensure_ascii=False)


def convert_all(conv, items, outdir, tag, warm=True):
    os.makedirs(outdir, exist_ok=True); tf = os.path.join(outdir, "timings.jsonl")
    done = set()
    if os.path.exists(tf): done = {json.loads(l)["id"] for l in open(tf, encoding="utf-8") if l.strip()}
    todo = [(n, p) for n, p in items if n not in done]
    if not todo: return
    if warm:
        t0 = time.perf_counter(); conv.convert(todo[0][1]); log(f"  warm-up {tag}: {time.perf_counter() - t0:.1f} s")
    for k, (name, path) in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            res = conv.convert(path); dt = time.perf_counter() - t0; dump_result(res, os.path.join(outdir, name))
            rec = {"id": name, "seconds": dt, "tables": len(res.document.tables)}
        except Exception as e:
            rec = {"id": name, "error": repr(e)}
        open(tf, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
        log(f"  [{tag} {k}/{len(todo)}] {name}: {rec.get('seconds', 'ERROR')}")


# ------------------------------------------------------------------ scoring (same post-processing as the OCR engines)
def header_words_from(dj, ref, rect, image_input=False):
    W, H = ref["image_size"]; out = []
    if image_input:
        pw, ph = dj["pages"].get("0", [W, H]); sx, sy = W / pw, H / ph
        for c in dj["cells"]:
            b = c["box"]; out += split_line(c["t"], [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy])
        return out
    x0, y0, x1, y1 = rect; sx = W / (x1 - x0); sy = H / (y1 - y0)
    for c in dj["cells"]:
        if c["p"] != 0: continue
        b = c["box"]; cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            out += split_line(c["t"], [(b[0] - x0) * sx, (b[1] - y0) * sy, (b[2] - x0) * sx, (b[3] - y0) * sy])
    return out


def table_words_from(dj):
    out = []
    for t in dj["tables"]:
        for c in t["cells"]:
            if c["box"] is not None and c["t"].strip(): out.append({"p": t["page"], "t": c["t"], "box": c["box"]})
    return out


def score_dir(outdir, refs, data, image_input=False, with_tables=True):
    rows = []; tm = {}
    tf = os.path.join(outdir, "timings.jsonl")
    if os.path.exists(tf): tm = {json.loads(l)["id"]: json.loads(l) for l in open(tf, encoding="utf-8") if l.strip()}
    import pymupdf
    for r in refs:
        f = os.path.join(outdir, r["id"] + ("_header" if image_input else "") + ".json")
        if not os.path.exists(f): continue
        dj = json.load(open(f, encoding="utf-8")); pdf = os.path.join(data, r["id"] + ".pdf")
        d = pymupdf.open(pdf); rect = tuple(d[0].get_image_rects(d[0].get_images()[0][0])[0])
        s = header_scores(header_words_from(dj, r, rect, image_input), r)
        if with_tables and not image_input: s["cells"] = cell_accuracy(table_words_from(dj), table_grid(pdf), r)
        t = tm.get(r["id"] + ("_header" if image_input else ""), {}); s.update(id=r["id"], sec=t.get("seconds"))
        rows.append(s)
    return rows


def main():
    global LOG
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("stage1"); ap.add_argument("robust"); ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--tesseract", default=None)
    ap.add_argument("--only", default="1,2,3,4,5"); ap.add_argument("--grid-tag", default=None); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); LOG = os.path.join(a.out, "log.txt"); steps = a.only.split(",")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OMP_THREAD_LIMIT", "DOCLING_NUM_THREADS"): os.environ[v] = str(a.threads)
    try:
        import torch; torch.set_num_threads(a.threads)
    except Exception: pass
    import importlib.metadata as md
    env = {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(), "threads": a.threads}
    for p in ("docling", "docling-slim", "docling-core", "easyocr", "rapidocr", "rapidocr-onnxruntime", "onnxruntime", "torch"):
        try: env[p] = md.version(p)
        except Exception: env[p] = None
    json.dump(env, open(os.path.join(a.out, "env.json"), "w"), indent=1)
    refs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(a.data, "H*.json")))]
    sel = [r for r in refs if r["split"] == "selection"][:5]; test = [r for r in refs if r["split"] == "test"]
    P = lambda rs: [(r["id"], os.path.join(a.data, r["id"] + ".pdf")) for r in rs]
    K = lambda **k: dict(threads=a.threads, tess_cmd=a.tesseract, **k)
    S = os.path.join(a.out, "selection.json")
    # ---- 1. selection grid; every configuration runs in its own process, so that a crash (e.g. out of memory) only loses that one
    if a.grid_tag:
        e_, sc_, mode_ = a.grid_tag.split("|"); d = os.path.join(a.out, "sel", a.grid_tag.replace("|", "_"))
        convert_all(make_converter(e_, float(sc_), mode_, **K()), P(sel), d, a.grid_tag); return
    if "1" in steps:
        import subprocess
        grid = {}; crashed = []
        for eng in ENGINES:
            for sc in SCALES:
                for mode in MODES:
                    tag = f"{eng}|{sc:g}|{mode}"; d = os.path.join(a.out, "sel", tag.replace("|", "_"))
                    tf = os.path.join(d, "timings.jsonl")
                    done = sum(1 for l in open(tf, encoding="utf-8") if l.strip()) if os.path.exists(tf) else 0
                    if done < len(sel):
                        cmd = [sys.executable, os.path.abspath(__file__), a.data, a.stage1, a.robust, a.out, "--threads", str(a.threads), "--grid-tag", tag]
                        if a.tesseract: cmd += ["--tesseract", a.tesseract]
                        rc = subprocess.run(cmd).returncode
                        if rc != 0:
                            crashed.append(tag); log("CRASHED", tag, "exit code", rc)
                            open(os.path.join(a.out, "errors.txt"), "a", encoding="utf-8").write(f"== {tag}: process ended with exit code {rc}; a Python error is shown in the console, no error at all usually means out of memory\n")
                    rows = score_dir(d, sel, a.data) if os.path.isdir(d) else []
                    if len(rows) == len(sel):
                        grid[tag] = summarise(rows); log(tag, {k: round(v, 3) for k, v in grid[tag].items() if isinstance(v, float)})
                    else:
                        log("incomplete, not used for selection:", tag, f"({len(rows)}/{len(sel)})")
        ok = [k for k in grid if grid[k].get("fields_exact") is not None]
        if not ok: log("no configuration finished - stopping"); return
        best = max(ok, key=lambda k: (round(grid[k]["fields_exact"], 6), -grid[k]["cer"]))
        json.dump({"grid": grid, "selected": best, "crashed": crashed}, open(S, "w", encoding="utf-8"), indent=1); log("selected", best)
    if len(steps) > 1:                                   # parent: steps 2-5 each in their own process as well
        import subprocess
        for stp in [x for x in ("2", "3", "4", "5") if x in steps]:
            cmd = [sys.executable, os.path.abspath(__file__), a.data, a.stage1, a.robust, a.out, "--threads", str(a.threads), "--only", stp]
            if a.tesseract: cmd += ["--tesseract", a.tesseract]
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                log("CRASHED step", stp, "exit code", rc)
                open(os.path.join(a.out, "errors.txt"), "a", encoding="utf-8").write(f"== step {stp}: process ended with exit code {rc}\n")
        log("finished"); return
    best = json.load(open(S, encoding="utf-8"))["selected"]; e, sc, mode = best.split("|"); sc = float(sc)
    # ---- 2. test reports
    if "2" in steps:
        for tag, conv in (("default", lambda: make_converter("default", **K())),
                          ("tuned", lambda: make_converter(e, sc, mode, **K())),
                          ("tuned_notables", lambda: make_converter(e, sc, mode, tables=False, **K()))):
            try: convert_all(conv(), P(test), os.path.join(a.out, "test", tag), tag)
            except Exception: log("FAILED", tag, traceback.format_exc().splitlines()[-1])
    # ---- 3. header image as direct input
    if "3" in steps:
        try:
            items = [(r["id"] + "_header", os.path.join(a.data, r["id"] + "_header.png")) for r in test]
            convert_all(make_converter(e, sc, mode, image_input=True, **K()), items, os.path.join(a.out, "test", "tuned_image_input"), "image input")
        except Exception: log("FAILED image input", traceback.format_exc().splitlines()[-1])
    # ---- 4. robustness
    if "4" in steps and os.path.isdir(a.robust):
        items = [(os.path.splitext(os.path.basename(p))[0], p) for p in sorted(glob.glob(os.path.join(a.robust, "*.pdf")))]
        try: convert_all(make_converter(e, sc, mode, **K()), items, os.path.join(a.out, "robust", "tuned"), "robust")
        except Exception: log("FAILED robust", traceback.format_exc().splitlines()[-1])
    # ---- 5. stage 1 with the engine recorded
    if "5" in steps and os.path.isdir(a.stage1):
        docs = [(os.path.splitext(os.path.basename(p))[0], p) for p in sorted(glob.glob(os.path.join(a.stage1, "*.pdf")))]
        for eng in ("default",) + ENGINES:
            d = os.path.join(a.out, "stage1", eng)
            try:
                conv = make_converter(eng, 3.0, "default", **K())
                for rep in range(3):
                    convert_all(conv, [(f"{n}_run{rep + 1}", p) for n, p in docs], d, f"stage1 {eng}", warm=(rep == 0))
            except Exception: log("FAILED stage1", eng, traceback.format_exc().splitlines()[-1])
    log("finished")


if __name__ == "__main__":
    main()
