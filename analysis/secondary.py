"""Score complete secondary raw output only after every two-pass route has finished.

Reuse the archived Markdown-line and coordinate definitions. Save repeated
payload differences even if an accuracy aggregate happens to agree.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
import pymupdf
from common import ROOT, CPU as HERE, DATA, KIT, TABLES, require
from zipfile import ZipFile
import argparse
import methods
import scoring
import run_docling

def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def writecsv(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def md_words(text):
    # Same non-table lines, artificial line spacing and word widths as collect.py.
    words=[]
    y=0
    for line in text.splitlines():
        line=line.strip().lstrip("#").strip()
        if not line or line.startswith(("|","<!--")):continue
        x=0
        for token in line.split():
            width=10*len(token);words.append({"t":token,"box":[x,y,x+width,y+10]});x+=width+6
        y+=20
    return words
def bootstrap(v,seed=302):
    a=np.asarray(v);g=np.random.default_rng(seed)
    return np.percentile(a[g.integers(0,len(a),size=(20000,len(a)))].mean(axis=1),[2.5,97.5]).tolist()
def main(output):
    global OUT
    OUT=output
    OUT.mkdir(parents=True, exist_ok=True)
    plan=read(HERE/"cpu_protocol.json")
    signature=sha(HERE/"cpu_protocol.json")
    agree=[]; expected=0
    for tag,cfg in plan["routes"].items():
        for rel in cfg["files"]:
            name=Path(rel).stem;marks=[]
            for rep in (1,2):
                dest=HERE/"raw"/tag/f"rep{rep}"
                mark=read(dest/(name+".complete.json"))
                assert mark["input"]==rel and mark["protocol_sha256"]==signature and mark["input_sha256"]==plan["inputs"][rel]
                assert all(sha(dest/k)==v for k,v in mark["output_sha256"].items())
                marks.append(mark["output_sha256"]);expected+=1
            agree.append({"route":tag,"input":rel,"json_identical":marks[0][name+".json"]==marks[1][name+".json"],
                "markdown_identical":None if tag=="pdf_text" else marks[0][name+".md"]==marks[1][name+".md"]})
    ids=[f"H{i}" for i in range(11,51)]
    refs={k:read(DATA/(k+".json")) for k in ids}
    assert all(x["split"]=="test" for x in refs.values())
    rect={};grid={}
    for k in ids:
        with pymupdf.open(DATA/(k+".pdf")) as pdf:rect[k]=tuple(pdf[0].get_image_rects(pdf[0].get_images()[0][0])[0])
        grid[k]=scoring.table_grid(str(DATA/(k+".pdf")))
    rows=[]
    def score(tag,condition,rep,k,raw,md):
        ref=refs[k];image=(tag=="image_input")
        if tag=="pdf_text":
            cells=[w for page in raw["pages"] for w in page];hw=methods.page_to_header(cells,rect[k],ref["image_size"])
        else:
            hw=run_docling.header_words_from(raw,ref,rect[k],image_input=image)
            cells=run_docling.table_words_from(raw) if not image and tag!="no_table" else None
        s=scoring.header_scores(hw,ref)
        md_score=None if md is None or image else sum(v==" ".join(scoring.toks(ref["fields"][f])) for f,v in scoring.extract_fields(md_words(md),ref).items())
        rows.append({"route":tag,"condition":condition,"repeat":rep,"id":k,"mixed_exact":s["fields_exact"],
                     "labelled_correct":sum(s["exact"][f] for f,box in ref["field_boxes"].items() if "label" in box),
                     "lenient":s["fields_lenient"],"cer":s["cer"],"wer":s["wer"],
                     "native_markdown_mixed":md_score,"cell_correct":None if cells is None else round(640*scoring.cell_accuracy(cells,grid[k],ref))})
    for tag,cfg in plan["routes"].items():
        for rel in cfg["files"]:
            name=Path(rel).stem;k=name[:3];cond=name.partition("_")[2] if tag=="degraded" else "clean"
            for rep in (1,2):
                dest=HERE/"raw"/tag/f"rep{rep}"
                score(tag,cond,rep,k,read(dest/(name+".json")),None if tag=="pdf_text" else (dest/(name+".md")).read_text(encoding="utf-8"))
    with ZipFile(KIT/"primary_predictions.zip") as primary:
        for k in ids:
            name=f"docling_tuned/rep1/docling_exports/{k}"
            score("tuned_main","clean",1,k,json.loads(primary.read(name+".json")),primary.read(name+".md").decode("utf-8"))
    writecsv("secondary_by_report.csv",rows);writecsv("secondary_repeat_integrity.csv",agree)
    summary={}
    for tag,cond in sorted(set((r["route"],r["condition"]) for r in rows)):
        group=[r for r in rows if r["route"]==tag and r["condition"]==cond and r["repeat"]==1]
        vals=[r["mixed_exact"] for r in group]
        md=[r["native_markdown_mixed"] for r in group if r["native_markdown_mixed"] is not None]
        cell=[r["cell_correct"] for r in group if r["cell_correct"] is not None]
        summary[tag+"/"+cond]={"n_reports":len(group),"mixed_correct":sum(vals),"fields_mean":float(np.mean(vals)),"fields_ci":bootstrap(vals),
             "labelled_correct":sum(r["labelled_correct"] for r in group),"native_markdown_mean":float(np.mean(md)) if md else None,
             "correct_cells":sum(cell) if cell else None,"n_cells":len(cell)*640 if cell else None,"mean_cer":float(np.mean([r["cer"] for r in group]))}
    base_exact={r["id"]:r["mixed_exact"] for r in rows if r["route"]=="tuned_main"}
    comparisons={}
    for cond in ("blur","combined","down50","jpeg20"):
        rr=[r for r in rows if r["route"]=="degraded" and r["condition"]==cond and r["repeat"]==1]
        delta=np.array([r["mixed_exact"]-base_exact[r["id"]] for r in rr])
        # Paired sign permutation of the mean over all 2^10 label exchanges.
        masks=np.arange(1<<len(delta))[:,None]>>np.arange(len(delta)) & 1
        perm=((2*masks-1)*delta).mean(axis=1)
        p=float(np.mean(np.abs(perm)>=abs(delta.mean())-1e-12))
        comparisons[cond]={"n_pairs":len(delta),"mean_delta":float(delta.mean()),"ci95":bootstrap(delta),"exact_permutation_p":p}
    prev=0
    for rank,(key,r) in enumerate(sorted(comparisons.items(),key=lambda x:x[1]["exact_permutation_p"])):
        prev=max(prev,min(1,(len(comparisons)-rank)*r["exact_permutation_p"]));r["holm_p"]=prev
    writecsv("secondary_table_S2.csv",[{"route_condition":k,**{a:b for a,b in v.items() if a!="fields_ci"},"CI_low":v["fields_ci"][0],"CI_high":v["fields_ci"][1]} for k,v in summary.items()])
    writecsv("secondary_table_S2_paired.csv",[{"condition":key,"paired_H11_H20_reports":v["n_pairs"],
        "mean_change_in_fields_out_of_15":v["mean_delta"],"bootstrap_95_low":v["ci95"][0],
        "bootstrap_95_high":v["ci95"][1],"two_sided_exact_p":v["exact_permutation_p"],"holm_p":v["holm_p"]}
        for key,v in sorted(comparisons.items())])
    combo={"complete_new_conversions_and_text_extractions":expected,"paired_inputs":len(agree),"json_identical":sum(r["json_identical"] for r in agree),
           "markdown_pairs":sum(r["markdown_identical"] is not None for r in agree),"markdown_identical":sum(r["markdown_identical"] is True for r in agree),
           "summary":summary,"paired_degradation":comparisons}
    (OUT/"secondary_stats.json").write_text(json.dumps(combo,indent=2),encoding="utf-8")
    print(combo["complete_new_conversions_and_text_extractions"],"raw records;",[(k,v["fields_mean"]) for k,v in summary.items()])
    for name in ("secondary_by_report.csv","secondary_table_S2.csv","secondary_table_S2_paired.csv"):
        with (TABLES/name).open(encoding="utf-8-sig", newline="") as source, (OUT/name).open(encoding="utf-8-sig", newline="") as generated:
            actual=list(csv.DictReader(generated)); expected=list(csv.DictReader(source))
        require(len(actual)==len(expected), f"{name} record count")
        for i,(a,b) in enumerate(zip(actual,expected)):
            for key,val in a.items():
                if val==b[key]:continue
                require(np.isclose(float(val),float(b[key]), atol=1e-12, rtol=1e-10),f"{name} row {i+1}, {key}")
    print("Verified all 440 secondary report rows, nine Table S2 conditions and four paired degradation tests.")
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
