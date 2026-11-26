import sys,pathlib,zipfile,json,csv,hashlib
sys.path.insert(0,str(pathlib.Path(sys.argv[1])/'code/hybrid'));import scoring
p=pathlib.Path(sys.argv[1]);d=p/'data/hybrid_reports/reports'; routes=['docling_tuned','hybrid_rapid3','hybrid_tesseract_selected','tesseract_fullpage_selected']; rows=[]
with zipfile.ZipFile(p/'validation/CPU_VERIFICATION/primary_predictions.zip') as z:
 for i in range(11,51):
  r=f'H{i:02d}';ref=json.loads((d/f'{r}.json').read_text());grid=scoring.table_grid(d/f'{r}.pdf'); sha=hashlib.sha256((d/f'{r}.pdf').read_bytes()).hexdigest();assert len(grid)==640
  for route in routes:
   records=[json.loads(z.read(f'{route}/rep{j}/{r}.json')) for j in (1,2,3)];a=records[0];assert all(x['input_sha256']==sha and x['header_words']==a['header_words'] and x['page_text_words']==a['page_text_words'] for x in records);n=round(640*scoring.cell_accuracy(a['page_text_words'],grid,ref));rows.append([route,r,n])
with open(sys.argv[2],'w') as f:w=csv.writer(f);w.writerow(['route','report','correct_cells']);w.writerows(rows)
for route in routes:print(route,sum(r[2] for r in rows if r[0]==route))
