"""Check the generator, primary raw outputs, Table 2, Table S3 and Figure 4."""
from collections import Counter
from fractions import Fraction
from io import BytesIO
import json
from zipfile import ZipFile

from PIL import Image
import numpy as np
import pymupdf
from scipy import stats

from common import DATA, KIT, FIG, CPU, STATS, TABLES, SELECT, TEST, csvrows, digest, holm, interval, near, read, require
import make_reports
import scoring

ALL = ('rapid1','rapid3','easy','docling_tuned','hybrid_rapid3','tesseract_selected','hybrid_tesseract_selected','tesseract_fullpage_selected')
PRIMARY = ('rapid1','rapid3','easy','docling_tuned','tesseract_selected','tesseract_fullpage_selected')
TABLE_ORDER = PRIMARY + ('hybrid_rapid3','hybrid_tesseract_selected')
def main():
    refs = {rid:read(DATA / f'{rid}.json') for rid in SELECT + TEST}
    profile = {}
    combos = {'selection':set(),'test':set()}
    for i, (rid, ref) in enumerate(refs.items(),1):
        fields, tables, meta = make_reports.content(i)
        require((fields,tables,meta)==(ref['fields'],ref['tables'],ref['meta']), f'generator records {rid}')
        require(ref['split']==('selection' if rid in SELECT else 'test'), f'split {rid}')
        combos[ref['split']].add((ref['layout'],ref['font']))
        with pymupdf.open(DATA / f'{rid}.pdf') as doc:
            require(len(doc)==2, f'page count {rid}')
            img = doc[0].get_images(full=True)
            require(len(img)==1, f'header image count {rid}')
            with Image.open(BytesIO(doc.extract_image(img[0][0])['image'])) as embedded, Image.open(DATA / f'{rid}_header.png') as png:
                require(embedded.size==png.size and embedded.convert('RGB').tobytes()==png.convert('RGB').tobytes(),f'header pixels {rid}')
        if rid in SELECT:
            labels={k:{'label':{'text':v['label']['text']}} for k,v in ref['field_boxes'].items() if 'label' in v}
            key=(i-1)%8
            require(profile.setdefault(key,labels)==labels,f'layout cycle {rid}')
    require(len(combos['selection'])==len(combos['test'])==8,'layout/font coverage')
    source=read(STATS / 'primary_independent_rows.json')
    rows={(v['route'],v['id']):v for v in source}
    require(len(rows)==len(source)==320,'primary ledger length')
    frozen=read(CPU/'analysis/labelled_assignments_before_scoring.json')
    fig={v['route']:v for v in csvrows(FIG/'fresh_exact_fields_figure4.csv')}
    with ZipFile(KIT/'primary_predictions.zip') as raw:
        for index,route in enumerate(ALL):
            field_counts=Counter()
            for rid in TEST:
                ref=refs[rid]
                key=(int(rid[1:])-1)%8
                r=rows[route,rid]
                pred=json.loads(raw.read(f'{route}/rep1/{rid}.json'))
                require(pred['input_sha256']==digest(DATA/f'{rid}.pdf'),f'{route}/{rid} input')
                h=scoring.header_scores(pred['header_words'],ref)
                labelled=scoring.extract_fields(pred['header_words'],{'field_boxes':profile[key]})
                require(labelled==frozen[route][rid], f'printed-label assignments {route}/{rid}')
                correct=sum(val==' '.join(scoring.toks(ref['fields'][field])) for field,val in labelled.items())
                require((len(labelled),correct)==(r['labelled_den'],r['labelled']),f'printed fields {route}/{rid}')
                require((h['exact'],h['fields_exact'],h['fields_lenient'])==(r['masks'],r['exact'],r['lenient']),f'field ledger {route}/{rid}')
                near(h['cer'],r['cer'],f'CER {route}/{rid}')
                near(h['wer'],r['wer'],f'WER {route}/{rid}')
                reference_text=scoring.reading_text(scoring.ref_words(ref))
                require(r['cer_den']==len(reference_text),f'CER denominator {rid}')
                field_counts.update(k for k,v in h['exact'].items() if v)
            if route in fig:
                require(all(field_counts[k]==int(v) for k,v in fig[route].items() if k!='route'),f'Fig. 4 {route}')
            group=[rows[route,rid] for rid in TEST]
            x=np.array([r['exact'] for r in group])
            lo,hi=interval(x,100+index*20)
            q1,median,q3=np.quantile([r['mean_time'] for r in group],[.25,.5,.75])
            cells=[r['cell_correct'] for r in group if r['cell_correct'] is not None]
            values=[f'{x.mean():.3f} ({lo:.3f}–{hi:.3f})',f'{np.mean([r["lenient"] for r in group]):.3f}',f'{100*np.mean([r["cer"] for r in group]):.2f}',f'{100*sum(cells)/(640*len(cells)):.2f}' if cells else '—',f'{median:.2f} ({q1:.2f}–{q3:.2f})']
            table=csvrows(TABLES/'Table_2_current.csv')[TABLE_ORDER.index(route)]
            require(list(table.values())[1:]==values,f'Table 2 {route}: {values}')
    require(len(fig)==6,'Figure 4 method count')
    def vec(route,key):
        return np.array([rows[route,rid][key] for rid in TEST])
    pairs=csvrows(TABLES/'Table_S3_paired.csv')
    others=[r for r in PRIMARY if r!='rapid3']
    for j,key in enumerate(('exact','cer')):
        pvals={}
        for i,route in enumerate(others):
            rec=pairs[j*5+i]
            left,right=vec(route,key),vec('rapid3',key)
            d=left-right
            if key=='cer':
                # Equal rational differences must tie even when two floats round differently.
                ds=[Fraction(round(a*n)-round(b*n),int(n)) for a,b,n in zip(left,right,vec(route,'cer_den'))]
                order={x:i+1 for i,x in enumerate(sorted({abs(d) for d in ds if d}))}
                ranks=[0 if d==0 else (1 if d>0 else -1)*order[abs(d)] for d in ds]
            else:ranks=d
            out=stats.wilcoxon(ranks,zero_method='wilcox',method='auto')
            factor=100 if key=='cer' else 1
            ci=interval(d,900+PRIMARY.index(route)*20+j)*factor
            for val,col in [(out.statistic,'Wilcoxon_W'),(out.pvalue,'p'),(ci[0],'CI_low'),(ci[1],'CI_high'),(d.mean()*factor,'mean_difference')]:
                near(val,rec[col],f'Table S3 {route} {col}')
            pvals[route]=out.pvalue
        corrected=holm(pvals)
        for i,route in enumerate(others):near(corrected[route],pairs[j*5+i]['p_Holm'],f'Holm {key} {route}')
    for vectors,expected_chi,expected_p in [
        ([vec(r,'exact') for r in PRIMARY],129.47,3.08e-26),
        ([vec(r,'labelled')/vec(r,'labelled_den') for r in PRIMARY],115.12,3.39e-23)]:
        test=stats.friedmanchisquare(*vectors)
        require(round(float(test.statistic),2)==expected_chi and float(f'{test.pvalue:.3g}')==expected_p, 'Friedman result')
    d=(vec('docling_tuned','labelled')-vec('rapid3','labelled'))/vec('rapid3','labelled_den')
    require([round(x,2) for x in [d.mean()*100,*interval(d,627)*100]]==[-1.21,-4.74,2.18],'labelled paired mean/CI')
    print('50 generator records and embedded header images, 320 report-level primary results, Table 2, 10 Table S3 contrasts, both Friedman tests and 90 Figure 4 counts verified.')
if __name__=='__main__':main()
