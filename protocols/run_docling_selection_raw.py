"""Inference-only Docling selection grid; inputs are H01-H05 PDFs only."""
import argparse,hashlib,importlib.metadata as md,json,os,platform,socket,sys,time
from pathlib import Path
def deny_network():
 def blocked(*a,**k):raise PermissionError('network APIs disabled in Docling inference')
 socket.create_connection=blocked;socket.getaddrinfo=blocked;socket.gethostbyname=blocked;socket.gethostbyaddr=blocked
 socket.socket.connect=blocked;socket.socket.connect_ex=blocked;socket.socket.sendto=blocked;socket.socket.sendmsg=blocked;socket.socket.sendall=blocked
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--code',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--threads',type=int,default=4);a=ap.parse_args()
 files=sorted(a.inputs.glob('H*.pdf'));expected=[f'H{i:02d}.pdf' for i in range(1,6)]
 if [p.name for p in files]!=expected or any(a.inputs.rglob('*.json')) or any(p.suffix.lower()!='.pdf' for p in a.inputs.iterdir() if p.is_file()):raise RuntimeError('Docling selection inference requires exactly H01-H05 PDFs; answer keys are excluded')
 os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',DO_NOT_TRACK='1',OTEL_SDK_DISABLED='true',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OMP_THREAD_LIMIT=str(a.threads),DOCLING_NUM_THREADS=str(a.threads),PYTHONDONTWRITEBYTECODE='1')
 deny_network();sys.path.insert(0,str(a.code.resolve()));import torch;torch.set_num_threads(a.threads)
 from run_docling import make_converter,dump_result
 import importlib.metadata as md
 env={'python':platform.python_version(),'platform':platform.platform(),'threads':a.threads,'device':'CPU','network_guard':'Python socket APIs blocked; no OS sandbox','ground_truth_present':False,'easyocr_module_path':os.environ.get('EASYOCR_MODULE_PATH'),'selection_pdf_sha256':{p.name:sha(p) for p in files}}
 for n in ('docling','docling-core','easyocr','rapidocr','rapidocr-onnxruntime','onnxruntime','torch','torchvision','pytesseract'):
  try:env[n]=md.version(n)
  except md.PackageNotFoundError:env[n]=None
 a.out.mkdir(parents=True,exist_ok=True);(a.out/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
 tess=os.environ.get('IJDAR_TESSERACT_CMD')
 for engine in ('rapidocr','easyocr','tesseract'):
  for scale in (2.,3.,4.):
   for mode in ('default','full_page'):
    tag=f'{engine}|{scale:g}|{mode}';base=a.out/'grid'/tag.replace('|','_');base.mkdir(parents=True,exist_ok=True);tf=base/'timings.jsonl';done={}
    if tf.exists():
     for line in tf.read_text(encoding='utf-8').splitlines():
      if line.strip():
       rec=json.loads(line);done[rec['id']]=rec
    todo=[p for p in files if p.stem not in done or not (base/(p.stem+'.json')).exists()]
    if todo:
     try:conv=make_converter(engine,scale,mode,tables=True,threads=a.threads,tess_cmd=tess)
     except Exception as e:
      error={'config':tag,'error':repr(e),'type':'converter_initialization'};(base/'config_error.json').write_text(json.dumps(error,indent=2),encoding='utf-8');continue
     for p in todo:
      t=time.perf_counter();rec={'id':p.stem,'config':tag,'input_sha256':sha(p)}
      try:
       res=conv.convert(str(p));status=str(getattr(res.status,'value',res.status)).lower()
       if status!='success':raise RuntimeError(f'Docling conversion status: {status}; errors={getattr(res,"errors",None)}')
       dump_result(res,str(base/p.stem));rec.update(seconds=time.perf_counter()-t,tables=len(res.document.tables),status=status)
      except Exception as e:rec.update(seconds=time.perf_counter()-t,error=repr(e),status='error')
      with tf.open('a',encoding='utf-8') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
      print(tag,p.stem,rec['status'],round(rec['seconds'],2),flush=True)
    print('GRID_DONE',tag,flush=True)
 print('Docling raw selection complete; no reference files opened',flush=True)
if __name__=='__main__':main()
