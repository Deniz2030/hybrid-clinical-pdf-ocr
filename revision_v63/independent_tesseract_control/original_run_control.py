# Fresh Turkish regional OCR using local Tesseract. No annotations or saved predictions read.
import os,sys,json,hashlib,subprocess,pathlib,io,csv,concurrent.futures
os.environ['OMP_THREAD_LIMIT']='1'
import pymupdf
from PIL import Image
base=pathlib.Path(__file__).resolve().parent

def run(pdf):
 d=pymupdf.open(pdf); pix=pymupdf.Pixmap(d,d[0].get_images(full=True)[0][0]); im=Image.open(io.BytesIO(pix.tobytes('png'))).convert('L');im=im.resize((im.width*2,im.height*2),Image.Resampling.LANCZOS);b=io.BytesIO();im.save(b,format='PNG'); result=subprocess.run(['tesseract','stdin','stdout','-l','tur','--oem','1','--psm','11','tsv'],input=b.getvalue(),capture_output=True,check=True); words=[]
 for r in csv.DictReader(io.StringIO(result.stdout.decode()),delimiter='\t'):
  if r['text'] and r['text'].strip() and float(r['conf'])>=0:
   x,y,w,h=[int(r[k]) for k in ['left','top','width','height']];words.append(dict(t=r['text'],c=float(r['conf']),box=[x/2,y/2,(x+w)/2,(y+h)/2]))
 (base/'predictions'/f'{pdf.stem}.json').write_text(json.dumps(dict(pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),words=words),ensure_ascii=False));return pdf.stem
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 for rid in ex.map(run,sorted((base/'pdfs').glob('*.pdf'))):print(rid,flush=True)
