"""Score frozen independent control words after inference; no OCR performed here."""
import argparse,csv,json,hashlib,sys,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('--predictions',type=Path,default=Path(__file__).parent/'predictions');p.add_argument('--check',type=Path,default=None);p.add_argument('--output',type=Path);a=p.parse_args()
sys.path.insert(0,str(a.study/'code/hybrid'));import scoring
D=a.study/'data/hybrid_reports/reports'; rows=[];profiles={}
for i in range(1,11):
 ref=json.loads((D/f'H{i:02d}.json').read_text(encoding='utf-8'));profiles[(i-1)%8]={k:{'label':{'text':v['label']['text']}} for k,v in ref['field_boxes'].items() if 'label' in v}
for i in range(11,51):
 rid=f'H{i:02d}'; pred=json.loads((a.predictions/f'{rid}.json').read_text(encoding='utf-8'));assert pred['pdf_sha256']==hashlib.sha256((D/f'{rid}.pdf').read_bytes()).hexdigest();ref=json.loads((D/f'{rid}.json').read_text(encoding='utf-8'));h=scoring.header_scores(pred['words'],ref); labels=scoring.extract_fields(pred['words'],{'field_boxes':profiles[(i-1)%8]});n=sum(v==' '.join(scoring.toks(ref['fields'][k])) for k,v in labels.items());rows.append(dict(report=rid,mixed=h['fields_exact'],labelled=n,labelled_total=len(labels),cer=h['cer'],wer=h['wer']))
if a.check:
 with a.check.open(newline='',encoding='utf-8-sig') as f: old=list(csv.DictReader(f))
 assert len(old)==len(rows)
 for x,y in zip(rows,old):
  assert x['report']==y['report']
  for k in ('mixed','labelled','labelled_total','cer','wer'):assert math.isclose(float(x[k]),float(y[k]),rel_tol=1e-12,abs_tol=1e-12),(x['report'],k,x[k],y[k])
if a.output:
 with a.output.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Reports:',len(rows),'mixed:',sum(r['mixed'] for r in rows),'/600; labelled:',sum(r['labelled'] for r in rows),'/',sum(r['labelled_total'] for r in rows))
