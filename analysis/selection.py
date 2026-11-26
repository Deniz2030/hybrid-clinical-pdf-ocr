"""Rescore both setting searches and both passes in the selection/ablation comparison."""
from collections import defaultdict
import json
from functools import lru_cache
import numpy as np
from common import CPU, EXT, DATA, FIG, KIT, SELECT, TABLES, csvrows, digest, near, read, require
import methods
import scoring
import run_docling

REPEAT=CPU/'repeat_experiments/raw'

def check_grids():
    refs={rid:read(DATA/f'{rid}.json') for rid in SELECT}
    geometry={}
    for rid in SELECT:
        im,rect=methods.header_image(str(DATA/f'{rid}.pdf'))
        geometry[rid]=(rect,list(im.size))
    led={(r['cohort'],r['setting']):r for r in csvrows(TABLES/'selection_language_provenance_by_setting.csv')}
    figs=csvrows(FIG/'Fig3_fresh_selection_data.csv')
    region=read(KIT/'selection/region.json')['selected']
    full=read(KIT/'selection/fullpage.json')['selected']
    # Exact/CER use normalized transcription and boxes. Changes in confidence matter only through filtering.
    @lru_cache(maxsize=1800)
    def score(rid,words_key):
        words=[{'t':t,'box':list(b)} for t,b in words_key]
        rec=scoring.header_scores(words,refs[rid])
        return rec['fields_exact'],rec['cer']
    def get_score(rid,words):
        return score(rid,tuple((w['t'],tuple(w['box'])) for w in words))
    def best(grid):
        require(all(len(v)==10 for v in grid.values()),'ten selection reports per setting')
        return max(grid,key=lambda k:(round(float(np.mean([v[0] for v in grid[k]])),6),-float(np.mean([v[1] for v in grid[k]]))))
    for cohort in ('first','uniform_direct'):
        repeated=(cohort=='uniform_direct')
        lang_pairs=0
        easy_all={}
        for engine,stage in [('tess','selection_tess'),('rapid','selection_rapid'),('rapid3','selection_rapid3'),('easy_en','selection_easy'),('easy_tr_en','selection_easy')]:
            base=REPEAT/stage/engine if repeated else EXT/'selection_raw'/engine
            grid=defaultdict(list)
            for rid in SELECT:
                source=read(base/(rid+'.json'))
                require(source['id']==rid and source['input_sha256']==digest(DATA/f'{rid}.pdf'),f'selection {engine}/{rid}')
                for cfg,item in source['raw'].items():
                    for th in ((0,40,60,80) if engine=='tess' else ((0,.3,.5,.7) if engine.startswith('easy') else (.5,.7,.8,.9))):
                        prefix='easy' if engine.startswith('easy') else engine
                        suffix='|en' if engine=='easy_en' else '|tr+en' if engine=='easy_tr_en' else ''
                        key=f'{prefix}|{cfg}{suffix}|{th}'
                        grid[key].append(get_score(rid,methods.conf_filter(item['words'],th)))
                    if engine=='tess' and cfg.endswith('|tur'):
                        lang_pairs+=item['words']==source['raw'][cfg[:-3]+'eng+tur']['words']
            require(len(grid)==(192 if engine=='tess' else 16),f'grid size {engine}')
            require(best(grid)==region[engine],f'selection {cohort}/{engine}')
            if engine=='tess':
                for key,vals in grid.items():
                    row=led[cohort,key]
                    near(np.mean([v[0] for v in vals]),row['mean_exact_fields'],key)
                    near(np.mean([v[1] for v in vals]),row['cer'],key)
                if repeated:
                    for f in figs:
                        if f['panel']=='region_tesseract':
                            k='tess|{}|{}|{}|0'.format(f['scale_or_psm'],f['psm_or_value'],f['language_or_dpi'])
                            near(np.mean([v[0] for v in grid[k]]),f['exact_fields_or_cells_percent'],k)
            if engine.startswith('easy'):easy_all.update(grid)
        require(best(easy_all)==region['easy_tr_en'],f'pooled 32-setting EasyOCR search {cohort}')
        require(lang_pairs==(0 if repeated else 160),f'language pairs {cohort}')
        grid=defaultdict(list)
        for rid in SELECT:
            src=read((REPEAT/'fullpage' if repeated else EXT/'selection_fullpage_raw')/f'{rid}.json')
            require(src['input_sha256']==digest(DATA/f'{rid}.pdf'),rid)
            for config,item in src['raw'].items():
                grid[config].append(get_score(rid,methods.page_to_header(item['words'],*geometry[rid])))
        require(len(grid)==16 and 'full|'+best(grid)==full,'full-page grid')
        for f in figs:
            if f['panel']=='fullpage_fields':
                k='{}|{}|tur'.format(f['scale_or_psm'],f['psm_or_value'])
                near(np.mean([v[0] for v in grid[k]]),f['exact_fields_or_cells_percent'],k)
        grid={}
        gridroot=(REPEAT/'docling' if repeated else EXT/'docling_selection_raw')/'grid'
        for folder in sorted(gridroot.iterdir()):
            records=[json.loads(line) for line in (folder/'timings.jsonl').read_text().splitlines() if line.strip()]
            # Some initial EasyOCR-backed conversions failed before the final successful attempt.
            latest={r['id']:r for r in records}
            require(set(latest)==set(SELECT[:5]) and all(r['status']=='success' for r in latest.values()),folder.name)
            records=[r for r in records if r['status']=='success']
            require(len(records)==5,folder.name)
            for r in records:require(r['status']=='success' and r['input_sha256']==digest(DATA/(r['id']+'.pdf')),folder.name)
            tag=records[0]['config']
            vals=[get_score(rid,run_docling.header_words_from(read(folder/f'{rid}.json'),refs[rid],geometry[rid][0])) for rid in SELECT[:5]]
            grid[tag]=np.mean(vals,axis=0)
        winner=max(grid,key=lambda k:(grid[k][0],-grid[k][1]))
        require(len(grid)==18 and winner=='rapidocr|3|default' and grid[winner][0]==13.6,'Docling selection')
    print('Both passes verified for 192 regional Tesseract, 16 full-page, 16 + 16 RapidOCR, 32 EasyOCR and 18 Docling configurations. All 64 Figure 3 values verified.')

def check_repeats():
    rows=csvrows(TABLES/'selection_and_ablation_repeat_by_item.csv')
    @lru_cache(maxsize=50)
    def cached(path):return read(path)
    counts=[0,0]
    for row in rows:
        stage,suite,rid,cfg=(row[k] for k in ('stage','suite','report','setting'))
        if stage=='docling':
            first=EXT/'docling_selection_raw/grid'/cfg/f'{rid}.json';second=REPEAT/'docling/grid'/cfg/f'{rid}.json'
            a,b=cached(first)['cells'],cached(second)['cells']
            results={'identical_payload':digest(first)==digest(second),'identical_transcription':[w['t'] for w in a]==[w['t'] for w in b],'identical_boxes':[w['box'] for w in a]==[w['box'] for w in b],'identical_markdown':digest(first.with_suffix('.md'))==digest(second.with_suffix('.md'))}
        else:
            if stage=='ablations':first=EXT/'test_protocol_raw'/suite;second=REPEAT/stage/suite
            elif stage.startswith('robust_'):first=EXT/'test_protocol_raw'/stage;second=REPEAT/stage
            elif stage=='fullpage':first=EXT/'selection_fullpage_raw';second=REPEAT/stage
            else:first=EXT/'selection_raw'/suite;second=REPEAT/stage/suite
            a,b=(cached(directory/f'{rid}.json')['raw'][cfg]['words'] for directory in (first,second))
            results={'identical_payload':a==b,'identical_transcription':[w.get('t') for w in a]==[w.get('t') for w in b],'identical_boxes':[(w.get('p'),w.get('box')) for w in a]==[(w.get('p'),w.get('box')) for w in b],'identical_confidence':[w.get('c') for w in a]==[w.get('c') for w in b]}
        for key,v in results.items():require(str(v)==row[key],f'repeat {stage}/{suite}/{rid}/{cfg}/{key}')
        counts[0]+=results['identical_payload'];counts[1]+=results['identical_transcription']
    require(len(rows)==2250 and counts==[1050,2060],'repeat totals')
    print('2,250 paired archived cases checked, with 1,050 identical payloads and 2,060 identical transcriptions.')
if __name__=='__main__':
    check_repeats()
    check_grids()
