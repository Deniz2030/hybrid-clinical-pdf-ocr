"""Audit stored experimental outputs. Run with Python, NumPy, SciPy, PyMuPDF and Pillow."""
import argparse
import json
from pathlib import Path
from collections import Counter
from statistics import mean
import sys
import math

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def audit(root):
    import pymupdf
    from scipy import stats
    import numpy as np
    sys.path.insert(0,str(root/"code/hybrid"))
    from scoring import header_scores, extract_fields, table_grid, cell_accuracy
    from methods import text_layer
    from run_docling import header_words_from, table_words_from
    reports=root/"data/hybrid_reports/reports"
    main=root/"results/hybrid/main_computer"
    refs={p.stem:read(p) for p in sorted(reports.glob("H*.json"))}
    ids=[f"H{i:02d}" for i in range(11,51)]
    errors=[]; grids={}; rects={}
    def check(ok,msg):
        if not ok: errors.append(msg)
    check(list(refs)==[f"H{i:02d}" for i in range(1,51)],"report IDs")
    for idx,(rid,ref) in enumerate(refs.items(),1):
        pdf=reports/(rid+".pdf")
        with pymupdf.open(pdf) as doc:
            imgs=doc[0].get_images()
            check(len(doc)==2 and bool(imgs),rid+" PDF structure")
            rects[rid]=tuple(doc[0].get_image_rects(imgs[0][0])[0])
        check(ref["id"]==rid and ref["split"]==("selection" if idx<=10 else "test") and len(ref["fields"])==15,rid+" split/fields")
        grids[rid]=table_grid(str(pdf))
        check(len(grids[rid])==640 and cell_accuracy(text_layer(str(pdf)),grids[rid],ref)==1,rid+" born-digital cells")
    summary=read(root/"results/hybrid/summary.json")
    indexed={(r["method"],r["id"]):r for r in summary["rows"]}
    check(len(indexed)==len(summary["rows"]),"duplicate method/report keys")
    ocr=0; docling=0; mask_tests=0
    def check_words(words,reference,stored,identifier):
        nonlocal mask_tests
        result=header_scores(words,reference)
        for k in ("fields_exact","fields_lenient","exact","cer","wer","tok_p","tok_r","n_tok"):
            check(result[k]==stored[k],identifier+" "+k)
        if "extracted" in stored:check(result["extracted"]==stored["extracted"],identifier+" extracted")
        # This object contains fixed printed labels only. No values, truth boxes or image annotations.
        masked={"field_boxes":{k:{"label":{"text":v["label"]["text"]}} for k,v in reference["field_boxes"].items() if "label" in v}}
        got=extract_fields(words,masked)
        check(all(got[k]==result["extracted"][k] for k in got),identifier+" labelled-value mask")
        mask_tests+=1
    for folder in ("ocr_engines","ocr_rapidocr3"):
        data=read(main/folder/"test.json")
        keys=set()
        for r in data["rows"]:
            rid=r["id"];k=(r["method"],rid)
            check(rid in ids and k not in keys,"OCR duplicate or non-test "+str(k));keys.add(k)
            check_words(r["header_words"],refs[rid],r,folder+"/"+str(k));ocr+=1
    dc={}
    for tag,name in [("default","default"),("tuned","tuned"),("tuned_notables","tuned, no table model"),("tuned_image_input","tuned, image input")]:
        sub=main/"docling/test"/tag;dc[tag]=[]
        for rid in ids:
            p=sub/(rid+("_header" if tag=="tuned_image_input" else "")+".json")
            if not p.exists():continue
            dj=read(p);ref=refs[rid]
            stored=indexed[("Docling, "+name,rid)]
            words=header_words_from(dj,{"image_size":ref["image_size"]},rects[rid],tag=="tuned_image_input")
            check_words(words,ref,stored,tag+"/"+rid)
            if tag in ("default","tuned"):
                check(cell_accuracy(table_words_from(dj),grids[rid],ref)==stored["cells"],tag+"/"+rid+" cells")
            dc[tag].append(rid);docling+=1
    methods=["Hybrid pipeline (RapidOCR 3)","Hybrid pipeline (Tesseract)","Region OCR, RapidOCR 1.2","Region OCR, EasyOCR","Full-page OCR, Tesseract","Docling, tuned"]
    keys={rid:[k for k,v in refs[rid]["field_boxes"].items() if "label" in v] for rid in ids}
    labelled=sum(map(len,keys.values()));metrics={};full=[];lab=[]
    for m in methods:
        rows=[indexed[(m,rid)] for rid in ids]; seq=[r["fields_exact"] for r in rows]
        cnt=[sum(r["exact"][k] for k in keys[r["id"]]) for r in rows]
        full.append(seq);lab.append([v/len(keys[rid]) for rid,v in zip(ids,cnt)])
        metrics[m]={"full_mean_exact":mean(seq),"labelled_correct":sum(cnt),"labelled_total":labelled,"runtime_median_archived_seconds":float(np.median([r["sec"] for r in rows]))}
    def test(a):return {"statistic":float(a.statistic),"p":float(a.pvalue)}
    return {"evidence":"rescoring stored predictions and parsing supplied PDFs","reports":len(refs),"born_digital_cells_checked":sum(map(len,grids.values())),"layouts":dict(Counter(r["layout"] for r in refs.values())),"fonts":dict(Counter(r["font"] for r in refs.values())),"ocr_rows":ocr,"docling_rows":docling,"label_only_value_withholding_tests":mask_tests,"docling_completed_ids":dc,"metrics":metrics,"labelled_instances":labelled,"unlabelled_instances":len(ids)*15-labelled,"fullpage_correct_table_cells":sum(round(indexed[("Full-page OCR, Tesseract",i)]["cells"]*640) for i in ids),"test_table_cells":len(ids)*640,"friedman_full_six":test(stats.friedmanchisquare(*full)),"friedman_labelled_six":test(stats.friedmanchisquare(*lab)),"wilcoxon_labelled_rapid3_docling_unadjusted":test(stats.wilcoxon(lab[0],lab[-1],zero_method="wilcox")),"issues":errors}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--out",type=Path)
    a=p.parse_args();result=audit(a.root.resolve());blob=json.dumps(result,ensure_ascii=False,indent=2)
    if a.out:a.out.write_text(blob+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("reports","ocr_rows","docling_rows","label_only_value_withholding_tests","fullpage_correct_table_cells","issues")},ensure_ascii=False))
    raise SystemExit(bool(result["issues"]))
