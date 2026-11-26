"""Extraction methods of the study, each returning words in the common format of scoring.

All methods use PyMuPDF to read the PDF (text layer, embedded image, page rendering), so that no external
renderer (Poppler) is needed and the same code runs on Linux and Windows.
The number of CPU threads is fixed with set_threads() before any engine is created.
"""
import io, os, time

THREADS = 4


def set_threads(n):
    global THREADS
    THREADS = n
    for v in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "DOCLING_NUM_THREADS"):
        os.environ[v] = str(n)
    try:
        import torch; torch.set_num_threads(n)
    except Exception:
        pass


import pymupdf
from PIL import Image
import numpy as np
from scoring import split_line


# ------------------------------------------------------------------ PDF helpers
def header_image(pdf):
    """Embedded header image (PIL, greyscale) and its rectangle on page 1 (points)."""
    d = pymupdf.open(pdf); xref = d[0].get_images(full=True)[0][0]
    pix = pymupdf.Pixmap(d, xref)
    if pix.n - pix.alpha > 3 or pix.alpha: pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    im = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
    return im, tuple(d[0].get_image_rects(xref)[0])


def text_layer(pdf):
    d = pymupdf.open(pdf)
    return [{"p": p.number, "t": w[4], "box": list(w[:4])} for p in d for w in p.get_text("words", sort=True)]


def up(im, s): return im if s == 1 else im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)


# ------------------------------------------------------------------ Tesseract
TESS_CMD = None


def _tess():
    import pytesseract
    if TESS_CMD: pytesseract.pytesseract.tesseract_cmd = TESS_CMD
    return pytesseract


def tesseract_words(im, psm, lang="eng", scale=1.0, extra=""):
    # Use the local Tesseract CLI's TSV output directly; this keeps the runner
    # independent of pytesseract while preserving the same word boxes/confidence.
    import csv, io, subprocess, tempfile, shlex
    from pathlib import Path
    exe = TESS_CMD
    if not exe: raise RuntimeError("TESS_CMD must point to a local Tesseract executable")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf: path = tf.name
    try:
        im.save(path)
        cmd = [exe, path, "stdout", "-l", lang, "--oem", "1", "--psm", str(psm)] + shlex.split(extra) + ["tsv"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, encoding="utf-8", errors="replace")
    finally:
        Path(path).unlink(missing_ok=True)
    out = []
    for w in csv.DictReader(io.StringIO(proc.stdout), delimiter="\t"):
        if w.get("text", "").strip():
            x, y, ww, hh = (int(w[k]) for k in ("left", "top", "width", "height"))
            out.append({"t": w["text"], "c": float(w["conf"]), "box": [x / scale, y / scale, (x + ww) / scale, (y + hh) / scale]})
    return out


def region_tesseract(pdf, scale, psm, lang="eng", extra="", im=None):
    if im is None: im, _ = header_image(pdf)
    return tesseract_words(up(im, scale), psm, lang, scale, extra)


def fullpage_tesseract(pdf, dpi, psm, lang="eng"):
    """Every page rendered at dpi (greyscale) and recognised; words returned in page points."""
    d = pymupdf.open(pdf); out = []
    for p in d:
        pix = p.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        im = Image.open(io.BytesIO(pix.tobytes("png")))
        for w in tesseract_words(im, psm, lang, scale=dpi / 72):
            w["p"] = p.number; out.append(w)
    return out


# ------------------------------------------------------------------ RapidOCR (PP-OCR, ONNX Runtime)
_RO = None


def _rapid():
    global _RO
    if _RO is None:
        import rapidocr_onnxruntime.utils as U
        base = U.SessionOptions

        class SO(base):
            def __init__(self, *a, **k):
                super().__init__(*a, **k); self.intra_op_num_threads = THREADS; self.inter_op_num_threads = 1
        U.SessionOptions = SO
        from rapidocr_onnxruntime import RapidOCR
        _RO = RapidOCR()
    return _RO


def region_rapid(pdf, scale, im=None):
    if im is None: im, _ = header_image(pdf)
    r, _ = _rapid()(np.asarray(up(im, scale).convert("RGB")))
    out = []
    for quad, text, score in (r or []):
        xs = [float(p[0]) for p in quad]; ys = [float(p[1]) for p in quad]
        out += split_line(text, [min(xs) / scale, min(ys) / scale, max(xs) / scale, max(ys) / scale], float(score))
    return out


# ------------------------------------------------------------------ RapidOCR 3 (PP-OCRv6 models shipped with the package; the engine inside Docling 2.150)
_RO3 = None


def region_rapid3(pdf, scale, im=None):
    global _RO3
    if _RO3 is None:
        from rapidocr import RapidOCR as R3
        _RO3 = R3(params={"EngineConfig.onnxruntime.intra_op_num_threads": THREADS, "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                          "Global.log_level": "warning"})
    if im is None: im, _ = header_image(pdf)
    r = _RO3(np.asarray(up(im, scale).convert("RGB"))); out = []
    if r.boxes is not None:
        for quad, text, score in zip(r.boxes, r.txts, r.scores):
            xs = [float(p[0]) for p in quad]; ys = [float(p[1]) for p in quad]
            out += split_line(text, [min(xs) / scale, min(ys) / scale, max(xs) / scale, max(ys) / scale], float(score))
    return out


# ------------------------------------------------------------------ EasyOCR
_EO = None


def region_easyocr(pdf, scale, im=None, lang=("en",)):
    global _EO
    if _EO is None:
        import easyocr; _EO = easyocr.Reader(list(lang), gpu=False)
    if im is None: im, _ = header_image(pdf)
    out = []
    for quad, text, score in _EO.readtext(np.asarray(up(im, scale))):
        xs = [float(p[0]) for p in quad]; ys = [float(p[1]) for p in quad]
        out += split_line(text, [min(xs) / scale, min(ys) / scale, max(xs) / scale, max(ys) / scale], float(score))
    return out


# ------------------------------------------------------------------ conversions between frames
def page_to_header(words, rect, size):
    """Words on page 1 (points) whose centre lies in the image rectangle -> header pixel frame."""
    x0, y0, x1, y1 = rect; sx = size[0] / (x1 - x0); sy = size[1] / (y1 - y0); out = []
    for w in words:
        if w.get("p", 0) != 0: continue
        cx = (w["box"][0] + w["box"][2]) / 2; cy = (w["box"][1] + w["box"][3]) / 2
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            b = w["box"]; out.append({"t": w["t"], "box": [(b[0] - x0) * sx, (b[1] - y0) * sy, (b[2] - x0) * sx, (b[3] - y0) * sy]})
    return out


def conf_filter(words, th): return [w for w in words if w.get("c", 100) >= th]


def timed(f, *a, **k):
    t0 = time.perf_counter(); r = f(*a, **k); return r, time.perf_counter() - t0
