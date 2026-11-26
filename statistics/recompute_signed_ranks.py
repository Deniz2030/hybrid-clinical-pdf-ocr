#!/usr/bin/env python3
"""Current signed-rank analysis from saved, independently rescored report-level evidence.
No model inference or historical outputs are modified. Run: python recompute_signed_ranks.py --data-dir DIR --output FILE
"""
import argparse,csv,json
from pathlib import Path
from fractions import Fraction
from scipy.stats import wilcoxon

def test(d,zero='wilcox'):
    order={v:i+1 for i,v in enumerate(sorted(set(abs(x) for x in d if x)))}
    signed=[0 if not x else (1 if x>0 else -1)*order[abs(x)] for x in d]
    if not any(signed):return {'W':0.,'p':1.}
    result=wilcoxon(signed,zero_method=zero,alternative='two-sided',method='auto')
    return {'W':float(result.statistic),'p':float(result.pvalue)}
def holm(d):
    previous=0.
    for i,k in enumerate(sorted(d,key=lambda k:d[k]['p'])):
        previous=max(previous,min(1.,(len(d)-i)*d[k]['p']));d[k]['holm']=previous
    return d
def cer_delta(a,b,n):
    x,y=float(a)*n,float(b)*n
    assert abs(x-round(x))<1e-8 and abs(y-round(y))<1e-8
    return Fraction(round(x)-round(y),n)
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def calculate(D):
    rr=json.loads((D/'primary_independent_rows.json').read_text()); mp={(r['route'],r['id']):r for r in rr};ids=sorted({r['id'] for r in rr});assert len(ids)==40
    label=test([Fraction(mp['docling_tuned',i]['labelled']-mp['rapid3',i]['labelled'],mp['rapid3',i]['labelled_den']) for i in ids])
    primary=holm({k:test([cer_delta(mp[k,i]['cer'],mp['rapid3',i]['cer'],mp['rapid3',i]['cer_den']) for i in ids]) for k in ('rapid1','easy','docling_tuned','tesseract_selected','tesseract_fullpage_selected')})
    r=csvrows(D/'fresh_rule_validation_by_report.csv');rule=holm({k:test([int(v['exact_after'])-int(v['exact_before']) for v in r if v['route']==k],'pratt') for k in sorted({v['route'] for v in r})})
    a=csvrows(D/'supplementary_raw_rescore.csv');am={(r['suite'],r['condition'],r['id']):r for r in a};assert len(am)==1600
    robustness={}
    for m in ('robust_tess','robust_rapid','robust_rapid3'):
        robustness[m]={}
        for met in ('exact','cer'):
            family={}
            for c in ('blur','combined','down50','down67','jpeg20','jpeg50','noise'):
                deltas=[]
                for i in ids:
                    x,y=am[m,c,i],am[m,'clean',i];n=int(x['cer_den']);assert n==int(y['cer_den'])
                    deltas.append(cer_delta(x['cer'],y['cer'],n) if met=='cer' else int(float(x['exact']))-int(float(y['exact'])))
                family[c]=test(deltas)
            robustness[m][met]=holm(family)
    return {'labelled':label,'primary_cer':primary,'rule_validation':rule,'robustness':robustness}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(calculate(a.data_dir),indent=2)+'\n');print('Recalculated 54 contrasts (1 labelled, 5 CER, 6 rules, 42 robustness).')
