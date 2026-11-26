"""Verify Table S1 against its own Windows cohort and the separate fixed-weight control."""
import numpy as np
from common import DATA, ROOT, TABLES, TEST, csvrows, digest, read, require
from historical_stats import boot_ci
import scoring

def main():
    rows=read(ROOT/'results/hybrid/summary.json')['rows']
    for row in csvrows(TABLES/'historical_windows_table_S1.csv'):
        route=row['Method'].removesuffix(' ‡')
        rr=sorted((r for r in rows if r['method']==route),key=lambda r:r['id'])
        n=len(rr)
        require(n==int(row['number_of_reports']),f'historical case count {route}')
        scores=[r['fields_exact'] for r in rr]
        label=f'{np.mean(scores):.2f}'
        if n==40:
            lo,hi=boot_ci(scores)
            label+=f' ({lo:.2f}–{hi:.2f})'
        require(label==row['Exact fields (95% CI)'],f'S1 exact {route}: {label}')
        require(f'{np.mean([r["fields_lenient"] for r in rr]):.2f}'==row['Lenient fields'],f'S1 lenient {route}')
        require(f'{100*np.mean([r["cer"] for r in rr]):.1f}'==row['CER (%)'],f'S1 CER {route}')
        if row['Cells (%)'] not in ('–','—',''):
            cells=[r['cells'] for r in rr]
            precision=len(row['Cells (%)'].partition('.')[2])
            require(f'{100*np.mean(cells):.{precision}f}'==row['Cells (%)'],f'S1 cells {route}')
        t=sorted(r['sec'] for r in rr)
        display=row['Time, median (IQR)']
        points=[np.median(t),t[int((n-1)*.25)],t[int((n-1)*.75)]]
        is_ms=display.endswith(' ms')
        fmt=0 if is_ms else (1 if points[0]>=10 else 2)
        x=[f'{(v*1000 if is_ms else v):.{fmt}f}' for v in points]
        require(f'{x[0]} ({x[1]}–{x[2]}) '+('ms' if is_ms else 's')==display,f'S1 time {route}: {x}')
    base=ROOT/'validation/prospective_fixed_weight/new_tess_run'
    count=labelled=0
    for rid in TEST:
        p=read(base/'run_1'/f'{rid}.json');q=read(base/'run_2'/f'{rid}.json')
        require(p['pdf_sha256']==digest(DATA/f'{rid}.pdf') and p==q,f'fixed-weight repeat {rid}')
        ref=read(DATA/f'{rid}.json')
        score=scoring.header_scores(p['header_words'],ref)
        count+=score['fields_exact']
        labelled+=sum(score['exact'][k] for k,v in ref['field_boxes'].items() if 'label' in v)
    require((count,labelled)==(474,397),'fixed-weight Linux totals')
    print('Table S1 historical Windows estimates, 10,000-resample intervals and local timings verified. Fixed-weight Linux control verified on 40 report pairs.')
if __name__=='__main__':main()
