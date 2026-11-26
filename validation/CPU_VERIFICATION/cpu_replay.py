"""Portable verification, scoring and CPU inference for the eight primary IJDAR routes.

Use "python cpu_replay.py --help" from the CPU_VERIFICATION directory. All
model runs start in separate processes. A scoring command is a separate phase.
"""
import argparse
import csv
import hashlib
import importlib.metadata as md
import io
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
HERE=Path(__file__).resolve().parent
IDS=[f"H{i}" for i in range(11,51)]
BENCHMARK=HERE.parents[1]/"data/hybrid_reports/reports"
BENCHMARK_MANIFEST=HERE/"benchmark_manifest.csv"
class Benchmark:
    def __enter__(self): return self
    def __exit__(self,*args): return False
    def read(self,name):
        if Path(name).name!=name: raise ValueError("Invalid benchmark filename")
        return (BENCHMARK/name).read_bytes()

ROUTES={"rapid1":"rapidocr_onnxruntime_py311","rapid3":"rapidocr3_py311","easy":"easyocr_py311","docling_tuned":"docling_py311","hybrid_rapid3":"rapidocr3_py311",
        "tesseract_selected":"rapidocr3_py311","hybrid_tesseract_selected":"rapidocr3_py311","tesseract_fullpage_selected":"rapidocr3_py311"}
def hashfile(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def verify():
    with (HERE/"kit_manifest.csv").open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
    for row in rows:
        path=HERE/row["path"]
        if not path.is_file() or path.stat().st_size!=int(row["bytes"]) or hashfile(path)!=row["sha256"]: raise ValueError("Kit file mismatch: "+str(path))
    with BENCHMARK_MANIFEST.open(encoding="utf-8-sig") as f: benchmark=list(csv.DictReader(f))
    expected={r["path"] for r in benchmark}
    assert len(benchmark)==150 and len(expected)==150 and expected=={p.name for p in BENCHMARK.iterdir() if p.is_file()}
    for r in benchmark:
        p=BENCHMARK/r["path"]
        if p.stat().st_size!=int(r["bytes"]) or hashfile(p)!=r["sha256"]: raise ValueError("Benchmark mismatch: "+str(p))
    print(len(rows),"portable kit files and",len(benchmark),"benchmark files verified",flush=True)
def rescore(output=None, raw_directory=None):
    import numpy as np
    sys.path.insert(0,str(HERE/"code"));import scoring as sc,run_docling as rd
    import contextlib
    raw_context=contextlib.nullcontext(None) if raw_directory else zipfile.ZipFile(HERE/"primary_predictions.zip")
    csvref=list(csv.DictReader((HERE/"primary_independent_by_report.csv").open(encoding="utf-8-sig")))
    expected={(r["route"],r["id"]):r for r in csvref}
    def digest_bytes(data):return hashlib.sha256(data).hexdigest()
    counts={}
    with Benchmark() as bench,raw_context as raw,tempfile.TemporaryDirectory() as tmp:
        inputs={}
        for rid in IDS:
            f=Path(tmp)/(rid+".pdf");b=bench.read(rid+".pdf");f.write_bytes(b)
            inputs[rid]=(digest_bytes(b),json.loads(bench.read(rid+".json")),sc.table_grid(str(f)))
        def item(rel):return (raw_directory/rel).read_bytes() if raw_directory else raw.read(rel)
        for route in ROUTES:
            fields=[];cells=[];times=[];labels=[];changed=[]
            repeat_counts=[{"mixed_exact":0,"labelled_exact":0,"cell_correct":None} for _ in range(3)]
            for rid in IDS:
                digest,ref,grid=inputs[rid]
                rr=[json.loads(item(f"{route}/rep{rep}/{rid}.json")) for rep in (1,2,3)]
                diffs={}
                for rep,v in enumerate(rr,1):
                    assert v["id"]==rid and v["model"]==route and v["repeat"]==rep and v["input_sha256"]==digest,(route,rid,rep)
                    diffs[rep]=[key for key in ("header_words","page_text_words","image_rect","image_size","selected_config") if v[key]!=rr[0][key]]
                if route=="docling_tuned":
                    for ext in ("json","md"):
                        hashes=[digest_bytes(item(f"{route}/rep{rep}/docling_exports/{rid}.{ext}")) for rep in (1,2,3)]
                        for rep,hsh in enumerate(hashes,1):
                            if hsh!=hashes[0]:diffs[rep].append("docling_export_"+ext)
                def score_pass(rep):
                    pred=rr[rep-1];h=sc.header_scores(pred["header_words"],ref)
                    w=pred["page_text_words"]
                    if route=="docling_tuned":
                        w=rd.table_words_from(json.loads(item(f"{route}/rep{rep}/docling_exports/{rid}.json")))
                    label_count=sum(h["exact"][k] for k,v in ref["field_boxes"].items() if "label" in v)
                    cell_count=None if w is None else round(640*sc.cell_accuracy(w,grid,ref))
                    return h["fields_exact"],label_count,cell_count
                first=score_pass(1);exact,labelled,n=first
                for rep in (1,2,3):
                    if diffs[rep]:
                        if not raw_directory:raise ValueError(f"Archived repetition differs: {route}/{rid}/{rep}: {diffs[rep]}")
                        changed.append({"report":rid,"repeat":rep,"components":diffs[rep]})
                    e,l,c=score_pass(rep) if diffs[rep] else first
                    total=repeat_counts[rep-1];total["mixed_exact"]+=e;total["labelled_exact"]+=l
                    if c is not None:total["cell_correct"]=(total["cell_correct"] or 0)+c
                exp=expected[route,rid];fields.append(exact);labels.append(labelled);times.append(float(np.mean([r["elapsed_s"] for r in rr])))
                if n is not None:cells.append(n)
                if not raw_directory:
                    assert (exact,labelled,n)==(int(exp["mixed_correct"]),int(exp["labelled_correct"]),int(exp["cell_correct"]) if exp["cell_correct"] else None)
                    assert abs(times[-1]-float(exp["mean3_s"]))<1e-8
            counts[route]={"mixed_exact":sum(fields),"denominator":600,"labelled_exact":sum(labels),"labelled_denominator":520,"cell_correct":sum(cells) if cells else None,
                           "runtime_q1_median_q3_s":np.quantile(times,[.25,.50,.75]).tolist()}
            if raw_directory:
                counts[route].update(first_pass_accuracy_fields_above=True,each_pass=repeat_counts,repeat_differences=changed)
            print(route,counts[route]["mixed_exact"],"/ 600",flush=True)
    print("960 report-run files processed",flush=True)
    if output:
        with output.open("x",encoding="utf-8") as f:json.dump(counts,f,indent=2)
    return counts
def infer(args):
    w=args.weights.resolve();out=args.output.resolve()
    marker=out/"cpu_replay_run.json"
    base=args.venvs.resolve()
    envs={v:base/v/("Scripts/python.exe" if os.name=="nt" else "bin/python") for v in set(ROUTES.values())}
    if not all(exe.is_file() for exe in envs.values()):raise FileNotFoundError("One of the four named OCR environments is missing")
    inventory_code="import sys,json,platform;from importlib.metadata import distributions;print(json.dumps([platform.python_version(),sorted([(d.metadata['Name'],d.version) for d in distributions()])]))"
    inventories={k:json.loads(subprocess.check_output([str(exe),"-B","-c",inventory_code],text=True)) for k,exe in envs.items()}
    signature={"benchmark_manifest_sha256":hashfile(BENCHMARK_MANIFEST),"weights_ledger_sha256":hashfile(HERE/"weights.csv"),"wrapper_sha256":hashfile(Path(__file__)),
               "code_sha256":{f.relative_to(HERE).as_posix():hashfile(f) for d in ("code","selected_code") for f in sorted((HERE/d).glob("*.py"))},
               "selection_sha256":{f.name:hashfile(f) for f in sorted((HERE/"selection").glob("*.json"))},
               "host":{"node":platform.node(),"platform":platform.platform(),"machine":platform.machine(),"processor":platform.processor(),"logical_processors":os.cpu_count()},
               "software":inventories,"cpu_threads_requested":4,"repeats":3,"routes":list(ROUTES)}
    if out.exists() and any(out.iterdir()):
        if not args.resume or not marker.is_file() or json.loads(marker.read_text(encoding="utf-8"))!=signature:
            raise ValueError("Use a new directory or explicitly resume a matching CPU replay")
    out.mkdir(parents=True,exist_ok=True)
    cloud=w/"downloaded/docling";easy=w/"downloaded/easyocr/model";native=w/"tesseract553"
    exe=native/"tesseract.exe" if os.name=="nt" else native/"tesseract"
    with (HERE/"weights.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if hashfile(w/row["relative_path"])!=row["sha256"]:raise RuntimeError("Weight mismatch: "+row["relative_path"])
    if not exe.is_file():raise FileNotFoundError(exe)
    # The wheel-installed ONNX files also have to match the retained copies.
    for v,sub,pkg in (("rapidocr3_py311","rapidocr","rapidocr"),("docling_py311","rapidocr","rapidocr"),("rapidocr_onnxruntime_py311","rapidocr_onnxruntime","rapidocr-onnxruntime")):
        snippet="from importlib.metadata import distribution;import sys;print(distribution(sys.argv[1]).locate_file(sys.argv[2]))"
        cmd=[str(envs[v]),"-B","-c",snippet,pkg,sub+"/models"]
        installed=Path(subprocess.check_output(cmd,text=True).strip());original=w/"downloaded"/pkg/sub/"models"
        for f in original.glob("*.onnx"):
            if hashfile(installed/f.name)!=hashfile(f):raise RuntimeError(f"Installed model differs in {v}: {f.name}")
    if not marker.exists():marker.write_text(json.dumps(signature,indent=2),encoding="utf-8")
    inputs=out/"input_pdfs";inputs.mkdir(exist_ok=True);input_hashes={}
    with Benchmark() as z:
        for rid in IDS:
            data=z.read(rid+".pdf");input_hashes[rid]=hashlib.sha256(data).hexdigest();f=inputs/(rid+".pdf")
            if f.exists() and hashfile(f)!=input_hashes[rid]:raise ValueError(f"Existing staged input differs: {rid}")
            if not f.exists():f.write_bytes(data)
    locks=HERE/"selection"; raw=out/"raw"; logs=out/"logs";logs.mkdir(exist_ok=True)
    for rep in (1,2,3):
        for key,v in ROUTES.items():
            stage=raw/key/f"rep{rep}";receipt=logs/f"{key}_rep{rep}.sha256.json"
            if receipt.exists():
                checks=json.loads(receipt.read_text(encoding="utf-8"))
                if not all((stage/n).is_file() and hashfile(stage/n)==h for n,h in checks.items()):raise ValueError(f"Sealed replay files changed in {stage}")
                continue
            for f in stage.glob("H*.json"):
                row=json.loads(f.read_text(encoding="utf-8"))
                if row["id"]!=f.stem or row["repeat"]!=rep or row["model"]!=key or row["input_sha256"]!=input_hashes[f.stem] or not isinstance(row["header_words"],list):raise ValueError(f"Invalid partial record: {f}")
                if key=="docling_tuned":
                    export=stage/"docling_exports"/f.stem
                    if not export.with_suffix(".md").is_file() or "cells" not in json.loads(export.with_suffix(".json").read_text(encoding="utf-8")):raise ValueError(f"Invalid partial converter export: {f}")
            env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                     HF_HOME=str(cloud),EASYOCR_MODULE_PATH=str(easy.parent if key=="docling_tuned" else easy),IJDAR_TESSERACT_CMD=str(exe),IJDAR_CPU_MODELS=str(w),
                     TESSDATA_PREFIX=str(native/"tessdata"),PATH=str(native)+os.pathsep+os.environ.get("PATH",""),PYTHONIOENCODING="utf-8")
            selected=key.endswith("_selected");script=HERE/"code"/("run_selected_replay.py" if selected else "run_input_only.py")
            implementation=HERE/("selected_code" if selected else "code")
            cmd=[str(envs[v]),"-B",str(HERE/"code/run_guarded_worker.py"),script.name,"--model",key,"--inputs",str(inputs),"--code",str(implementation),"--out",str(raw/key/f"rep{rep}"),"--rep",str(rep)]
            if selected:cmd+=["--selection",str(locks/"region.json"),"--fullpage-selection",str(locks/"fullpage.json")]
            with (logs/f"{key}_rep{rep}.log").open("a",encoding="utf-8") as f:subprocess.run(cmd,env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
            assert {f.stem for f in stage.glob("H*.json")}==set(IDS)
            checks={f.relative_to(stage).as_posix():hashfile(f) for f in sorted(stage.rglob("*")) if f.is_file()}
            tmp=receipt.with_suffix(".pending");tmp.write_text(json.dumps(checks,indent=2),encoding="utf-8");tmp.replace(receipt)
            print(key,"repeat",rep,"complete",flush=True)
    print("Raw predictions sealed in",raw,flush=True)
def main():
    ap=argparse.ArgumentParser(description=__doc__);cmd=ap.add_subparsers(dest="mode",required=True)
    cmd.add_parser("verify");p=cmd.add_parser("rescore");p.add_argument("--output",type=Path);p.add_argument("--raw-directory",type=Path)
    p=cmd.add_parser("infer");p.add_argument("--venvs",type=Path,required=True);p.add_argument("--weights",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--resume",action="store_true")
    a=ap.parse_args();verify()
    if a.mode=="rescore":rescore(a.output,a.raw_directory)
    if a.mode=="infer":infer(a)
if __name__=="__main__":main()
