"""Post-inference field parsing and fixed-rule evaluation without test answers.

The prediction-to-field stage reads OCR tokens plus visible label strings from the
selection split only. It writes that output before test answer JSON is opened.
Unlabelled values are recovered only with fixed surface-form patterns/ward list.
"""
from __future__ import annotations
import json, re, sys, unicodedata
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from scipy import stats

from common import DATA as SEL, KIT, ROOT, STATS, TABLES, csvrows, read, require
from zipfile import ZipFile
import scoring
from scoring import segments, toks
from validate import validate, WARDS, N
ROUTES={'RapidOCR ONNX Runtime 1.2.3':'rapid1', 'RapidOCR 3.10.0':'rapid3', 'EasyOCR 1.7.2':'easy', 'Docling 2.150.1':'docling_tuned', 'Tesseract region, selected':'tesseract_selected', 'Tesseract full-page, selected':'tesseract_fullpage_selected'}
FIELDS=['Patient','Report date','Unit','Report time','ID','Birth Date','Blood Type','BSA','Physician','Diagnosis','Age','Sex','Height','Weight','Period']

def repair(s:str)->str:
    # Tesseract's Windows stdout was decoded as CP1252 in this run. Repair common
    # UTF-8 mojibake sequences when present; leave all other strings untouched.
    pairs={'Ã¶':'ö','Ã–':'Ö','Ã¼':'ü','Ãœ':'Ü','Ã§':'ç','Ã‡':'Ç','Ä±':'ı','Ä°':'İ','ÄŸ':'ğ','Äž':'Ğ','ÅŸ':'ş','Åž':'Ş','Ã©':'é','Ã¡':'á','Ã£':'ã','Ãº':'ú','Ã³':'ó','Ã±':'ñ','Ã½':'ý','Ã½':'ý','Ã¹':'ù','Ã¨':'è','Ãª':'ê','Ã¢':'â','Ã®':'î','Ã´':'ô','Ã»':'û','Ã¤':'ä','Ã„':'Ä','Ã¥':'å','Ã…':'Å','Ã¹':'ù','ÃŸ':'ß','Ã1⁄4':'ü'}
    for a,b in pairs.items():s=s.replace(a,b)
    return unicodedata.normalize('NFKC',s)

def build_label_map():
    labels=defaultdict(set)
    for i in range(1,11):
        r=json.loads((SEL/f'H{i:02d}.json').read_text(encoding='utf-8'))
        for field,box in r['field_boxes'].items():
            if field in FIELDS and box.get('label',{}).get('text'):
                labels[field].add(' '.join(toks(repair(box['label']['text']))))
    return {k:sorted(v,key=lambda x:(-len(x),x)) for k,v in labels.items()}

def extract(words, labels):
    segs=segments(words); lines=[' '.join(repair(w) for w in s['toks']) for s in segs]
    out={k:None for k in FIELDS}; norm=[[' '.join(toks(repair(t))) for t in s['toks']] for s in segs]
    for field,variants in labels.items():
        for i,s in enumerate(segs):
            row=norm[i]
            for lab in variants:
                lt=lab.split()
                head=[t.rstrip(':').rstrip('-') for t in row[:len(lt)]]
                if head==[t.rstrip(':').rstrip('-') for t in lt]:
                    rest=[repair(t) for t in s['toks'][len(lt):]]
                    while rest and rest[0].strip(': -')=='':rest=rest[1:]
                    if not rest:
                        nxt=[j for j,x in enumerate(segs[i+1:],i+1) if x['line']==s['line'] and x['x']>s['x']]
                        if nxt:rest=[repair(t) for t in segs[nxt[0]]['toks']]
                    if rest:out[field]=' '.join(rest).strip(' :.-')
                    break
            if out[field] is not None:break
    text='\n'.join(lines)
    if out['Height']:
        m=re.search(r'\d+,\d\s*cm\s*\(\s*\d\s*ft\s*\d+,\d\s*in\s*\)',text,re.I);out['Height']=m.group(0) if m else out['Height']
    if out['Weight']:
        m=re.search(r'\d+,\d\s*kg\s*\(\s*\d+[,.]?\d*\s*(?:lb|1b)\s*\)',text,re.I);out['Weight']=m.group(0).replace('1b','lb') if m else out['Weight']
    if out['BSA']:
        m=re.search(r'\d,\s*\d\d\s*m\s*(?:2|²)',text,re.I);out['BSA']=re.sub(r'\s+','',m.group(0)).replace('²','2').replace('m2',' m2') if m else out['BSA']
    # Fixed patterns for the four fields without printed labels in one layout.
    periods=re.findall(r'\b(\d{2}\.\d{2})\s*(\d{2}:\d{2})\s*to\s*(\d{2}\.\d{2})\s*(\d{2}:\d{2})\b',text,re.I)
    if periods:out['Period']=' '.join(periods[0][0:2])+' to '+' '.join(periods[0][2:4])
    dates=re.findall(r'\b\d{2}\.\d{2}\.\d{4}\b',text)
    if out['Birth Date']:
        bd=re.search(r'\b\d{2}\.\d{2}\.\d{4}\b',out['Birth Date'])
        if bd:dates=[d for d in dates if d!=bd.group(0)]
    if dates and not out['Report date']:out['Report date']=dates[0]
    if not out['Unit']:
        for ward in WARDS:
            if repair(ward).casefold() in repair(text).casefold():out['Unit']=ward;break
    if not out['Report time']:
        times=re.findall(r'(?<!\d)(?:[01]\d|2[0-3]):[0-5]\d(?!:\d)',text)
        period_times={x for p in periods for x in (p[1],p[3])}
        remaining=[x for x in times if x not in period_times]
        if remaining:out['Report time']=remaining[0]
    # Strip unrelated OCR spillover from common label-driven structured values.
    for k,pat in {'Age':r'\d+\s*years\s*\d+\s*months','ID':r'\d{8}','Blood Type':r'(?:AB|A|B|O)[+-]','Sex':r'(?:Male|Female)'}.items():
        if out[k]:
            m=re.search(pat,out[k],re.I)
            if m:out[k]=m.group(0)
    return out

def main():
    labels=build_label_map()
    frozen={}
    with ZipFile(KIT/"primary_predictions.zip") as raw:
        for route,code in ROUTES.items():
            frozen[route]={}
            for i in range(11,51):
                rid=f"H{i:02d}"
                rec=json.loads(raw.read(f"{code}/rep1/{rid}.json"))
                parsed=extract(rec["header_words"],labels)
                fixed,status=validate(parsed)
                frozen[route][rid]={"extracted":parsed,"validated":fixed,"status":status,"input_sha256":rec["input_sha256"]}
    require(frozen==read(ROOT/"evidence/frozen_rule_outputs.json")["routes"],"frozen field assignments")
    refs={f'H{i:02d}':json.loads((SEL/f'H{i:02d}.json').read_text(encoding='utf-8')) for i in range(11,51)}
    summary={}
    detail=[]
    report_effects={}
    for route,rows in frozen.items():
        c=Counter();per=defaultdict(Counter);flagged_reports=0;report_effects[route]=[]
        for rid,row in rows.items():
            ref=refs[rid]['fields'];bad_doc=False
            for k in FIELDS:
                before=N(row['extracted'].get(k))==N(ref.get(k));after=N(row['validated'].get(k))==N(ref.get(k));st=row['status'].get(k,'flagged')
                c['n']+=1;c['before']+=before;c[st]+=1;per[k][st]+=1
                if st in ('accepted','corrected'):
                    c['after']+=after
                    if not after:c['undetected']+=1;per[k]['undetected']+=1
                else:
                    bad_doc=True
                    if before:c['false_alarm']+=1
                    else:c['caught_error']+=1
                if st=='corrected':c['corrected_right' if after else 'corrected_wrong']+=1
            flagged_reports+=bad_doc
            before_n=sum(N(row['extracted'].get(k))==N(ref.get(k)) for k in FIELDS)
            after_n=sum(N(row['validated'].get(k))==N(ref.get(k)) and row['status'].get(k) in ('accepted','corrected') for k in FIELDS)
            report_effects[route].append((before_n/len(FIELDS),after_n/len(FIELDS)))
            detail.append({'route':route,'id':rid,'exact_before':before_n,'exact_after':after_n,'input_sha256':row['input_sha256']})
        summary[route]={'n_reports':40,'fields':c['n'],'accuracy_before':c['before']/c['n'],'accuracy_after':c['after']/c['n'],'corrected':c['corrected'],'corrected_right':c['corrected_right'],'corrected_wrong':c['corrected_wrong'],'flagged':c['flagged'],'caught_errors':c['caught_error'],'false_alarms':c['false_alarm'],'undetected_errors':c['undetected'],'reports_to_review':flagged_reports,'per_field_status':{k:dict(v) for k,v in per.items()}}

    recorded=csvrows(STATS/"fresh_rule_validation_by_report.csv")
    require(len(recorded)==len(detail)==240,"rule ledger record count")
    require([{k:str(v) for k,v in row.items()} for row in detail]==recorded,"rule ledger")
    table=csvrows(TABLES/"Table_3_current.csv")
    rng=np.random.default_rng(20261125)
    for record,(route,counts) in zip(table,summary.items()):
        vals=[f"{100*counts['accuracy_before']:.1f}",f"{100*counts['accuracy_after']:.1f}",f"{counts['corrected']} ({counts['corrected_wrong']})",str(counts['caught_errors']),str(counts['false_alarms']),str(counts['undetected_errors']),f"{counts['reports_to_review']} of 40"]
        require(vals==list(record.values())[1:],f"table 3 {route}")
        pair=np.array(report_effects[route])
        delta=pair[:,1]-pair[:,0]
        samples=rng.integers(0,40,size=(20000,40))
        ci=np.percentile(delta[samples].mean(axis=1),[2.5,97.5])*100
        if route.startswith('Tesseract'):
            actual=[round(x,1) for x in [100*delta.mean(),*ci]]
            require(actual==([11.3,9.8,12.8] if 'region' in route else [11.2,9.0,13.3]),f"rule gain and interval {route}")
    print("Verified 3,600 exploratory field decisions from frozen token predictions, all 240 report scores and Table 3.")
if __name__=="__main__":main()
