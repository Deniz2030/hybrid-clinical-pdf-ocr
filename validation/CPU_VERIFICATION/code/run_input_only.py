"""Fresh CPU OCR inference on staged PDFs only; no reference answers are mounted."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time


def block_network() -> None:
    """Block Python network APIs before loading any OCR/model code."""
    def blocked(*args, **kwargs):
        raise PermissionError("network APIs disabled for IJDAR inference")

    socket.create_connection = blocked
    socket.getaddrinfo = blocked
    socket.gethostbyname = blocked
    socket.gethostbyaddr = blocked
    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.socket.sendto = blocked
    socket.socket.sendmsg = blocked
    socket.socket.sendall = blocked
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.connect(("127.0.0.1", 9))
    except PermissionError:
        pass
    else:
        raise RuntimeError("network self-check unexpectedly succeeded")
    finally:
        probe.close()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("rapid1", "rapid3", "easy", "hybrid_rapid3", "docling_tuned", "tesseract", "hybrid_tesseract", "tesseract_fullpage"), required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--first", type=int, default=11)
    ap.add_argument("--last", type=int, default=50)
    a = ap.parse_args()
    if not 11 <= a.first <= a.last <= 50:
        ap.error("Require an H11-H50 held-out range")
    inputs = a.inputs.resolve()
    files = sorted(inputs.glob("H*.pdf"))
    expected = [f"H{i:02d}.pdf" for i in range(a.first, a.last + 1)]
    if [p.name for p in files if a.first <= int(p.stem[1:]) <= a.last] != expected:
        raise RuntimeError("staged PDF inventory differs from the requested H-series range")
    if any(p.suffix.lower() != ".pdf" for p in inputs.iterdir() if p.is_file()):
        raise RuntimeError("inputs-only directory contains a non-PDF file")
    if any(inputs.rglob("*.json")):
        raise RuntimeError("reference/answer JSON found in inputs-only directory")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", DO_NOT_TRACK="1", OTEL_SDK_DISABLED="true",
        TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1",
    )
    block_network()
    sys.path.insert(0, str(a.code.resolve()))
    import methods as M
    if a.model in ("tesseract", "hybrid_tesseract", "tesseract_fullpage"):
        tess_cmd = os.environ.get("IJDAR_TESSERACT_CMD")
        if not tess_cmd or not Path(tess_cmd).is_file(): raise RuntimeError("IJDAR_TESSERACT_CMD must point to the verified local Tesseract executable")
        M.TESS_CMD = tess_cmd
    from run_docling import make_converter, dump_result, header_words_from, table_words_from
    M.set_threads(4)

    cfg = {
        "rapid1": {"selection": "rapid|3|0.5", "scale": 3, "confidence": 0.5},
        "rapid3": {"selection": "rapid3|2|0.7", "scale": 2, "confidence": 0.7},
        "easy": {"selection": "easy|4|tr+en|0.3", "scale": 4, "confidence": 0.3, "languages": ["tr", "en"]},
        "hybrid_rapid3": {"selection": "hybrid|rapid3|2|0.7", "scale": 2, "confidence": 0.7},
        "tesseract": {"selection": "tess|2|11|tur|40", "scale": 2, "psm": 11, "lang": "tur", "confidence": 40},
        "hybrid_tesseract": {"selection": "hybrid|tess|2|11|tur|40", "scale": 2, "psm": 11, "lang": "tur", "confidence": 40},
        "tesseract_fullpage": {"selection": "full|200|11|tur", "dpi": 200, "psm": 11, "lang": "tur"},
        "docling_tuned": {"selection": "rapidocr|3|default", "engine": "rapidocr", "scale": 3, "mode": "default", "tables": True, "device": "CPU"},
    }[a.model]
    if a.model == "easy":
        import easyocr
        model_dir = os.environ["EASYOCR_MODULE_PATH"]
        M._EO = easyocr.Reader(cfg["languages"], gpu=False, model_storage_directory=model_dir, download_enabled=False, verbose=False)
    conv = make_converter("rapidocr", 3.0, "default", tables=True, threads=4) if a.model == "docling_tuned" else None
    versions = {}
    for name in ("rapidocr-onnxruntime", "rapidocr", "onnxruntime", "easyocr", "docling", "docling-slim", "PyMuPDF", "numpy", "Pillow", "torch", "torchvision", "pytesseract"):
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    env = {"python": platform.python_version(), "platform": platform.platform(), "cpu_threads": 4,
           "cuda_used": False, "network_guard": "Python socket APIs blocked; IPv4/IPv6 socket self-check rejected",
           "input_directory": str(inputs), "output_directory": str(out), "repeat": a.rep,
           "model": a.model, "selected_config": cfg, "versions": versions}
    env_path = out / "environment.json"
    if env_path.exists():
        previous = json.loads(env_path.read_text(encoding="utf-8"))
        for key in ("model", "repeat", "selected_config", "input_directory"):
            if previous.get(key) != env.get(key):
                raise RuntimeError(f"resume metadata mismatch: {key}")
    elif any(out.iterdir()):
        raise RuntimeError("output directory has files but no valid environment checkpoint")
    else:
        save(env_path, env)
    print("INPUTS_ONLY", len(expected), "PDFs; answer JSON absent; network socket guard active", flush=True)
    if a.model in ("tesseract", "hybrid_tesseract", "tesseract_fullpage"):
        import subprocess
        tver=subprocess.run([M.TESS_CMD,"--version"],capture_output=True,text=True,check=True).stdout.splitlines()[0]
        env["tesseract"]={"version":tver,"executable":M.TESS_CMD,"sha256":digest(Path(M.TESS_CMD)),"language":"tur","traineddata":"tur.traineddata","traineddata_sha256":digest(Path(os.environ["TESSDATA_PREFIX"])/"tur.traineddata")}
        save(env_path,env)
    for pdf in (inputs / f"H{i:02d}.pdf" for i in range(a.first, a.last + 1)):
        rid = pdf.stem
        existing = out / f"{rid}.json"
        if existing.exists():
            prior = json.loads(existing.read_text(encoding="utf-8"))
            if prior.get("id") != rid or prior.get("model") != a.model or prior.get("repeat") != a.rep or prior.get("input_sha256") != digest(pdf):
                raise RuntimeError(f"resume prediction integrity mismatch for {rid}")
            print(rid, "checkpoint present; verified and skipped", flush=True)
            continue
        started = time.perf_counter()
        im, rect = M.header_image(str(pdf))
        docling_rel = None
        if a.model == "rapid1":
            words = M.conf_filter(M.region_rapid(str(pdf), cfg["scale"], im=im), cfg["confidence"])
            page_words = None
        elif a.model in ("rapid3", "hybrid_rapid3"):
            words = M.conf_filter(M.region_rapid3(str(pdf), cfg["scale"], im=im), cfg["confidence"])
            page_words = M.text_layer(str(pdf)) if a.model == "hybrid_rapid3" else None
        elif a.model in ("tesseract", "hybrid_tesseract"):
            words = M.conf_filter(M.region_tesseract(str(pdf), cfg["scale"], cfg["psm"], lang=cfg["lang"], im=im), cfg["confidence"])
            page_words = M.text_layer(str(pdf)) if a.model == "hybrid_tesseract" else None
        elif a.model == "tesseract_fullpage":
            page_words = M.fullpage_tesseract(str(pdf), cfg["dpi"], cfg["psm"], lang=cfg["lang"])
            W,H=im.size; x0,y0,x1,y1=rect; sx=W/(x1-x0); sy=H/(y1-y0); words=[]
            for w in page_words:
                if w["p"] != 0: continue
                bx0,by0,bx1,by1=w["box"]; cx=(bx0+bx1)/2; cy=(by0+by1)/2
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    words.append({"t":w["t"],"c":w["c"],"box":[(bx0-x0)*sx,(by0-y0)*sy,(bx1-x0)*sx,(by1-y0)*sy]})
        elif a.model == "easy":
            words = M.conf_filter(M.region_easyocr(str(pdf), cfg["scale"], im=im, lang=tuple(cfg["languages"])), cfg["confidence"])
            page_words = None
        else:
            result = conv.convert(str(pdf))
            status = getattr(result.status, "value", str(result.status))
            if str(status).lower() != "success":
                raise RuntimeError(f"{rid}: Docling conversion failed: {status} {result.errors}")
            export = out / "docling_exports" / rid
            export.parent.mkdir(parents=True, exist_ok=True)
            dump_result(result, str(export))
            dj = json.loads(export.with_suffix(".json").read_text(encoding="utf-8"))
            words = header_words_from(dj, {"image_size": list(im.size)}, rect)
            page_words = table_words_from(dj)
            docling_rel = str(export.with_suffix(".json").relative_to(out))
            if len(dj["pages"]) != 2:
                raise RuntimeError(f"{rid}: expected two pages, saw {len(dj['pages'])}")
        raw = {
            "id": rid, "model": a.model, "repeat": a.rep, "selected_config": cfg,
            "input_sha256": digest(pdf), "image_size": list(im.size), "image_rect": list(rect),
            "header_words": words, "page_text_words": page_words, "docling_json": docling_rel,
            "elapsed_s": time.perf_counter() - started,
        }
        save(out / f"{rid}.json", raw)
        print(rid, "done", len(words), "header words", round(raw["elapsed_s"], 3), "s", flush=True)
    print("COMPLETE", a.model, "repeat", a.rep, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
