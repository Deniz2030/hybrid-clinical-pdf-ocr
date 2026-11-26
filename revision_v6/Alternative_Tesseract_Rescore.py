import sys, pathlib,json,hashlib,csv,statistics
sys.path.insert(0,str(pathlib.Path(sys.argv[1])/'code/hybrid')); import scoring
p=pathlib.Path(sys.argv[1]); d=p/'data/hybrid_reports/reports'; rows=[]
for i in range(11,51):
 r=f'H{i:02d}'; ref=json.loads((d/f'{r}.json').read_text()); group=[json.loads((p/f'evidence/supplement/fresh_evidence/fresh/tesseract_fullpage/rep{j}/{r}.json').read_text()) for j in (1,2,3)]; a=group[0]; assert all(x['input_sha256']==hashlib.sha256((d/f'{r}.pdf').read_bytes()).hexdigest() and x['header_words']==a['header_words'] and x['page_text_words']==a['page_text_words'] for x in group); ext=scoring.extract_fields(a['header_words'],ref); n=sum(ext.get(k)==' '.join(scoring.toks(v)) for k,v in ref['fields'].items()); c=round(640*scoring.cell_accuracy(a['page_text_words'],scoring.table_grid(d/f'{r}.pdf'),ref)); rows.append([r,n,c]);
with open(sys.argv[2],'w') as f: w=csv.writer(f);w.writerow(['report','mixed_correct','cells_correct']);w.writerows(rows)
print(sum(r[1] for r in rows),sum(r[2] for r in rows))
