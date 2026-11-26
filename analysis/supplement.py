"""Check both archived ablation passes, the Figure 5 intervals, OCRmyPDF and weights."""
from collections import defaultdict
from functools import lru_cache
import numpy as np
import pymupdf
from common import CPU, EXT, SUP, DATA, FIG, ROOT, STATS, TABLES, TEST, csvrows, digest, interval, near, read, require
import methods
import scoring

DEGS=('clean','blur','combined','down50','down67','jpeg20','jpeg50','noise')
MODES=('skip-text','redo-ocr','force-ocr')
PREP=('grey','fixed160','otsu','sauvola','niblack','gridremoval')

def main():
    refs={rid:read(DATA/(rid+'.json')) for rid in TEST}
    grids={rid:scoring.table_grid(str(DATA/(rid+'.pdf'))) for rid in TEST}
    rects={}
    for rid in TEST:
        with pymupdf.open(DATA/(rid+'.pdf')) as d:
            rects[rid]=tuple(d[0].get_image_rects(d[0].get_images()[0][0])[0])
    @lru_cache(maxsize=400)
    def load(path):return read(path)
    rows=csvrows(STATS/'supplementary_raw_rescore.csv')
    groups=defaultdict(list)
    for row in rows:
        suite,condition,rid=(row[k] for k in ('suite','condition','id'))
        key=condition.split('_')[0] if suite=='preprocessing' else condition
        directory=CPU/'repeat_experiments/raw'
        second=directory/suite if suite.startswith('robust_') else directory/'ablations'/suite
        for prefix,src in [('',EXT/'test_protocol_raw'/suite),('repeat_',second)]:
            raw=load(src/(rid+'.json'))
            require(raw['id']==rid, f'ablation ID {rid}')
            words=raw['raw'][key]['words']
            if not condition.endswith('_no_filter'):
                words=methods.conf_filter(words,{'robust_rapid':.5,'robust_rapid3':.7}.get(suite,0))
            score=scoring.header_scores(words,refs[rid])
            for k,col in [('exact','fields_exact'),('lenient','fields_lenient'),('cer','cer'),('wer','wer')]:
                near(score[col],row[prefix+k],f'ablation {prefix}{suite}/{condition}/{rid}/{k}')
            groups[prefix+suite,condition].append((rid,score['fields_exact']))
    require(len(rows)==1600,'ablation ledger length')
    for row in csvrows(FIG/'Fig5_fresh_supplementary_data.csv'):
        condition=row['condition']
        if row['panel']=='tesseract_ablation':
            if condition in ('English','Turkish','Eng+Tur'):
                i=('English','Turkish','Eng+Tur').index(condition)
                suite,key,seed='language',('eng','tur','eng+tur')[i],10+10*i
            elif condition=='whitelist':suite,key,seed='whitelist','selected',200
            else:suite,key,seed='preprocessing',condition+'_filtered',51+PREP.index(condition)*20
        else:
            i=('Tesseract','RapidOCR 1.2.3','RapidOCR 3.10.0').index(row['model'])
            suite,key=('robust_tess','robust_rapid','robust_rapid3')[i],condition
            seed=300+(i+(0 if condition=='clean' else 1))*100+DEGS.index(condition)*10
        vals=[n for rid,n in sorted(groups[suite,key])]
        require(len(vals)==int(row['n_reports'])==40,'Figure 5 group')
        for val,col in zip([np.mean(vals),*interval(vals,seed)],['fields_exact_mean','ci95_low','ci95_high']):
            near(val,row[col],f'Figure 5 {suite}/{key}/{col}')
    near(np.mean([v for _,v in groups['whitelist','selected']]),12.025,'first whitelist')
    near(np.mean([v for _,v in groups['repeat_whitelist','selected']]),11.750,'repeat whitelist')
    receipts={(r['mode'],int(r['repeat']),r['id']):r for r in csvrows(ROOT/'evidence/ocrmypdf_conversion_receipts.csv')}
    require(len(receipts)==360,'conversion receipts')
    for index,(mode,table) in enumerate(zip(MODES,csvrows(TABLES/'Table_4_current.csv'))):
        exact=[];cer=[];cells=[]
        for rid in TEST:
            for rep in (1,2,3):
                folder=EXT/'ocrmypdf_text_raw' if rep==1 else EXT/'ocrmypdf_repeat_text_raw'/f'rep{rep}'
                raw=read(folder/mode/(rid+'.json'))
                rec=receipts[mode,rep,rid]
                require(int(rec['exit_code'])==0 and rec['input_sha256']==digest(DATA/(rid+'.pdf')) and raw['output_sha256']==rec['output_sha256'],f'conversion {mode}/{rep}/{rid}')
                if rep==1:first=raw['page_words']
                require(raw['page_words']==first,f'archived text repeat {mode}/{rid}')
            h=scoring.header_scores(methods.page_to_header(first,rects[rid],refs[rid]['image_size']),refs[rid])
            exact.append(h['fields_exact']);cer.append(h['cer']);cells.append(round(640*scoring.cell_accuracy(first,grids[rid],refs[rid])))
        lo,hi=interval(exact,100+index*10)
        display=[mode,f'{np.mean(exact):.3f} ({lo:.3f}–{hi:.3f})',f'{100*np.mean(cer):.2f} / {100*sum(cells)/(40*640):.2f}']
        require(display==list(table.values()),f'Table 4 {mode}: {display}')
    public_weights=read(ROOT/'validation/CPU_VERIFICATION/weight_protocol.json')['weights']
    primary_weight=next(r['sha256'] for r in csvrows(ROOT/'validation/CPU_VERIFICATION/weights.csv') if r['relative_path']=='tesseract553/tessdata/tur.traineddata')
    for name,expected_counts in [('retained_primary',(470,468)),('tessdata',(492,492)),('tessdata_best',(493,492))]:
        totals=[0,0]
        for rid in TEST:
            files=[CPU/'weight_raw'/name/f'rep{i}'/(rid+'.json') for i in (1,2)]
            expected_sha=primary_weight if name=='retained_primary' else public_weights[name]['sha256']
            require(all(digest(f)==f.with_suffix('.sha256').read_text().strip() for f in files),f'weight record hashes {name}/{rid}')
            pair=[read(f) for f in files]
            require(all(rec['weight_sha256']==expected_sha for rec in pair),f'weight identity {name}/{rid}')
            require(pair[0]['words']==pair[1]['words'] and pair[0]['weight_sha256']==pair[1]['weight_sha256'] and all(v['input_sha256']==digest(DATA/(rid+'.pdf')) for v in pair),f'weight repeat {name}/{rid}')
            for j,th in enumerate((0,40)):
                totals[j]+=scoring.header_scores(methods.conf_filter(pair[0]['words'],th),refs[rid])['fields_exact']
        require(tuple(totals)==expected_counts,'weight totals '+name)
    exact=cells=0
    for rid in TEST:
        group=[read(SUP/'fresh_evidence/fresh/tesseract_fullpage'/f'rep{i}'/(rid+'.json')) for i in (1,2,3)]
        require(all(x['input_sha256']==digest(DATA/(rid+'.pdf')) and x['header_words']==group[0]['header_words'] and x['page_text_words']==group[0]['page_text_words'] for x in group),f'earlier full-page cohort {rid}')
        exact+=scoring.header_scores(group[0]['header_words'],refs[rid])['fields_exact']
        cells+=round(640*scoring.cell_accuracy(group[0]['page_text_words'],grids[rid],refs[rid]))
    require((exact,cells)==(469,25599),'earlier PSM 11 full-page comparison')
    print('Verified 1,600 ablation score rows on both passes, 34 Figure 5 means and intervals, 360 OCRmyPDF text exports and receipts, 120 weight repeat pairs, and the earlier PSM 11 comparison.')
if __name__=='__main__':main()
