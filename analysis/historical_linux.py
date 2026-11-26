"""Audit fresh predictions against archived H11–H50 word and field outputs."""
import argparse, csv, hashlib, json, math, sys
from pathlib import Path
from collections import Counter
from statistics import mean
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def dump(p,body):p.write_text(json.dumps(body,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
def table(p,fields,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fields,extrasaction="ignore");wr.writeheader();wr.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cell_texts(page_words,grid,ref,normalize):
    # Preserve the archived scorer's first enclosing cell, page number and horizontal reading order.
    page_cells={}
    for i,(page,_,_,rect) in enumerate(grid):
        page_cells.setdefault(page,[]).append((i,rect))
    buckets=[[] for _ in grid]
    for word in page_words:
        left,top,right,bottom=word["box"]
        x=(left+right)/2;y=(top+bottom)/2
        for i,(xmin,ymin,xmax,ymax) in page_cells.get(word["p"],[]):
            if xmin<=x<=xmax and ymin<=y<=ymax:
                buckets[i].append(word);break
    actual=[" ".join(normalize(item["t"]) for item in sorted(cell,key=lambda w:w["box"][0])) for cell in buckets]
    expected=[normalize(value) for tbl in ref["tables"] for row in tbl for value in row]
    assert len(expected)==len(grid)==640
    return actual,[x==y for x,y in zip(actual,expected)]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--repo",type=Path,required=True);ap.add_argument("--runs",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--required",default="rapid3,rapid1,easy,hybrid-rapid3,turkish-5.5.3,docling-tuned",help="Comma-separated required complete modes; add turkish-5.5.0 to check optional historical control.");a=ap.parse_args();r=a.repo.resolve();t=a.runs.resolve();o=a.out.resolve();o.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(r/"code/hybrid"))
    from scoring import header_scores,extract_fields,table_grid,cell_accuracy,nfkc
    import methods as M,run_docling as D
    b=r/"results/hybrid/main_computer";reports=r/"data/hybrid_reports/reports";orig={}
    for folder in ("ocr_engines","ocr_rapidocr3"):
        for x in read(b/folder/"test.json")["rows"]:orig[(x["method"],x["id"])]=x
    sel=read(b/"ocr_engines/selection.json")["selected"];r3=read(b/"ocr_rapidocr3/selection.json")["selected"]["rapid3"]
    conf={"rapid3":r3,"rapid1":sel["rapid"],"easy":sel["easy"],"hybrid-rapid3":"hybrid|"+r3,"turkish-5.5.0":sel["tess"],"turkish-5.5.3":sel["tess"],"docling-tuned":"tuned","docling-default":"default","docling-notables":"tuned_notables","docling-image":"tuned_image_input"}
    ids=[f"H{x:02d}" for x in range(11,51)];refs={i:read(reports/(i+".json")) for i in ids}
    grids={};rects={};docs={}
    for i in ids:
        f=reports/(i+".pdf");grids[i]=table_grid(str(f));rects[i]=M.header_image(str(f))[1]
    norm={k:{} for k in conf};overlaps=[]
    def add(mode,row,source):
        rid=row["id"];assert rid in refs
        if rid in norm[mode]:
            old,_=norm[mode][rid]
            assert old["fresh_header_words"]==row["fresh_header_words"] and old["fresh_exact"]==row["fresh_exact"],(mode,rid,"Restart overlap differed")
            overlaps.append((mode,rid));return
        norm[mode][rid]=(row,source)
    for mode,folder,engine in [("rapid3","offline_rapid3","rapid3"),("rapid1","offline_rapid1","rapid1"),("easy","offline_easy","easy")]:
        p=t/folder/"replay_results.json"
        if p.exists():
            for row in read(p)["results"][engine]["rows"]:add(mode,row,folder)
    for mode,folder in [("easy","easy_continuation"),("turkish-5.5.0","offline_turkish550"),("turkish-5.5.3","offline_turkish553"),("hybrid-rapid3","hybrid-rapid3")]+[(x,x) for x in conf if x.startswith("docling-")]:
        for p in sorted((t/folder).glob("H??.json")):add(mode,read(p),folder)
    required=a.required.split(",")
    if not required or any(m not in norm for m in required): raise SystemExit("Unknown required mode")
    missing={m:sorted(set(ids)-set(norm[m])) for m in required if set(norm[m])!=set(ids)}
    if missing: raise SystemExit("INCOMPLETE_REQUIRED_RUNS: "+json.dumps(missing))
    results=[];changes=[];values=[];words_changes=[];summaries={};cell_changes=[]
    for mode,byid in norm.items():
        rule=conf[mode]
        for rid,(fresh,folder) in sorted(byid.items()):
            same_cell_text=None;same_cell_mask=None
            ref=refs[rid];lab={n for n,v in ref["field_boxes"].items() if "label" in v};fw=fresh["fresh_header_words"]
            fpath=reports/(rid+("_header.png" if mode=="docling-image" else ".pdf"))
            if mode.startswith("docling-"):
                image=(mode=="docling-image");origfile=b/"docling/test"/rule/(rid+("_header.json" if image else ".json"))
                dj=read(origfile);ow=D.header_words_from(dj,ref,rects[rid],image)
                oldcell=None if mode in ("docling-notables","docling-image") else cell_accuracy(D.table_words_from(dj),grids[rid],ref)
                # Independently score the new converter export just as the original one.
                raw=read(t/folder/"exports"/(rid+".json"))
                assert D.header_words_from(raw,ref,rects[rid],image)==fw
                if oldcell is not None:
                    assert math.isclose(cell_accuracy(D.table_words_from(raw),grids[rid],ref),fresh["fresh_cells"],abs_tol=1e-12)
                    old_txt,old_mask=cell_texts(D.table_words_from(dj),grids[rid],ref,nfkc)
                    new_txt,new_mask=cell_texts(D.table_words_from(raw),grids[rid],ref,nfkc)
                    assert sum(old_mask)==round(oldcell*640) and sum(new_mask)==round(fresh["fresh_cells"]*640)
                    same_cell_text=sum(x==y for x,y in zip(old_txt,new_txt));same_cell_mask=sum(x==y for x,y in zip(old_mask,new_mask))
                    for idx,(ot,nt,om,nm) in enumerate(zip(old_txt,new_txt,old_mask,new_mask)):
                        if ot!=nt or om!=nm:
                            cell_changes.append(dict(method=mode,id=rid,table=idx//64+1,row=(idx%64)//16+1,column=idx%16+1,archive_text=ot,fresh_text=nt,archive_correct=om,fresh_correct=nm))
            else:
                prev=orig[(rule,rid)];ow=prev["header_words"];oldcell=prev.get("cells")
            fs=header_scores(fw,ref);s=header_scores(ow,ref)
            assert fs["fields_exact"]==fresh["fresh_exact"] and fs["exact"]==fresh["fresh_exact_by_field"]
            if not mode.startswith("docling-"):
                assert s["fields_exact"]==prev["fields_exact"] and s["exact"]==prev["exact"] and s["extracted"]==prev["extracted"]
            masked={"field_boxes":{k:{"label":{"text":ref["field_boxes"][k]["label"]["text"]}} for k in lab}}
            fl=extract_fields(fw,masked);ol=extract_fields(ow,masked)
            assert all(fl[k]==fs["extracted"][k] and ol[k]==s["extracted"][k] for k in lab)
            ft=[w["t"] for w in fw];ot=[w["t"] for w in ow];same_word=ft==ot
            if not same_word:words_changes.append({"method":mode,"id":rid,"archived_tokens":len(ot),"fresh_tokens":len(ft)})
            boxes=(max((abs(float(aa)-float(bb)) for x,y in zip(fw,ow) for aa,bb in zip(x["box"],y["box"])),default=0) if same_word else None)
            cf_pairs=[(float(x["c"]),float(y["c"])) for x,y in zip(fw,ow) if "c" in x and "c" in y]
            confdiff=max((abs(u-v) for u,v in cf_pairs),default=None) if same_word else None
            fcell=fresh.get("fresh_cells")
            row=dict(method=mode,id=rid,archived_exact=s["fields_exact"],fresh_exact=fs["fields_exact"],delta=fs["fields_exact"]-s["fields_exact"],archived_labelled=sum(s["exact"][k] for k in lab),fresh_labelled=sum(fs["exact"][k] for k in lab),labelled_total=len(lab),report_score_match=fs["fields_exact"]==s["fields_exact"],field_correctness_match=fs["exact"]==s["exact"],extracted_values_match=fs["extracted"]==s["extracted"],word_sequence_match=same_word,archived_tokens=len(ot),fresh_tokens=len(ft),max_box_delta_same_tokens=boxes,max_conf_delta_same_tokens=confdiff,archived_cer=s["cer"],fresh_cer=fs["cer"],archived_correct_cells=round(oldcell*640) if oldcell is not None else None,fresh_correct_cells=round(fcell*640) if fcell is not None else None,input_sha256=sha(fpath),fresh_run=folder,cell_texts_agree=same_cell_text,cell_judgments_agree=same_cell_mask)
            if fresh.get("input_sha256"):assert row["input_sha256"]==fresh["input_sha256"]
            results.append(row)
            for key in ref["fields"]:
                field={"method":mode,"id":rid,"field":key,"printed_label":key in lab,"archived_correct":s["exact"][key],"fresh_correct":fs["exact"][key],"reference_value":ref["fields"][key],"archived_extracted":s["extracted"][key],"fresh_extracted":fs["extracted"][key]}
                if fs["exact"][key]!=s["exact"][key]:changes.append(field)
                if fs["extracted"][key]!=s["extracted"][key]:values.append(field)
        rows=[p for p in results if p["method"]==mode]
        if not rows:continue
        num=len(rows)
        sums={k:sum(p[k] for p in rows) for k in ["archived_exact","fresh_exact","archived_labelled","fresh_labelled","labelled_total","report_score_match","field_correctness_match","extracted_values_match","word_sequence_match"]}
        summaries[mode]={"n":num,"ids":[x["id"] for x in rows],"archived_mean":sums["archived_exact"]/num,"fresh_mean":sums["fresh_exact"]/num,"field_instances":15*num,**sums,"changed_correctness_fields":sum(v["method"]==mode for v in changes),"changed_extracted_values":sum(v["method"]==mode for v in values),"archived_correct_cells":sum(x["archived_correct_cells"] for x in rows) if all(x["archived_correct_cells"] is not None for x in rows) else None,"fresh_correct_cells":sum(x["fresh_correct_cells"] for x in rows) if all(x["fresh_correct_cells"] is not None for x in rows) else None,"cell_texts_agree":sum(x["cell_texts_agree"] for x in rows) if all(x["cell_texts_agree"] is not None for x in rows) else None,"cell_judgments_agree":sum(x["cell_judgments_agree"] for x in rows) if all(x["cell_judgments_agree"] is not None for x in rows) else None,"token_comparison":"exact ordered strings; geometry and confidence checked separately where alignable"}
    paired=None
    if len(norm["hybrid-rapid3"])==40 and len(norm["docling-tuned"])==40:
        from scipy.stats import wilcoxon
        paired={}
        for period in ("archived","fresh"):
            a1=[p[period+"_labelled"]/p["labelled_total"] for p in results if p["method"]=="hybrid-rapid3"]
            b1=[p[period+"_labelled"]/p["labelled_total"] for p in results if p["method"]=="docling-tuned"]
            obj=wilcoxon(a1,b1,zero_method="wilcox");paired[period]={"w":float(obj.statistic),"unadjusted_p":float(obj.pvalue),"outcome":"per-report proportion correct among fields with printed labels","unit":"paired held-out report","n":40}
    table(o/"PER_REPORT.csv",list(results[0]),results)
    fields=["method","id","field","printed_label","archived_correct","fresh_correct","reference_value","archived_extracted","fresh_extracted"]
    table(o/"FIELD_CORRECTNESS_CHANGES.csv",fields,changes);table(o/"EXTRACTED_VALUE_CHANGES.csv",fields,values)
    table(o/"WORD_SEQUENCE_DIFFERENCES.csv",["method","id","archived_tokens","fresh_tokens"],words_changes)
    table(o/"DOCLING_CELL_CHANGES.csv",["method","id","table","row","column","archive_text","fresh_text","archive_correct","fresh_correct"],cell_changes)
    dump(o/"REPLAY_AUDIT.json",{"methods":summaries,"duplicate_resume_reports_exact_raw_match":overlaps,"rapid3_docling_paired_labelled":paired,"held_out_ids":ids,"full_score_qualification":"Four unlabelled fields in layout A use reference strings in assignment. Labelled assignment was also verified with those true values withheld.","runtime_scope":"One inference per report for this validation; original timing protocol is outside scope."})
    print([(k,v["n"],v["report_score_match"],v["word_sequence_match"],v["fresh_mean"]) for k,v in summaries.items()])
if __name__=="__main__":main()

