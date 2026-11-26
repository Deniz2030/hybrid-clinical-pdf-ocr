"""Repeat selected post-grid Tesseract routes on isolated H11-H50 PDFs."""
from __future__ import annotations
import argparse,hashlib,importlib.metadata as md,json,os,platform,socket,sys,time
from pathlib import Path

def deny_network():
 def blocked(*a,**k):raise PermissionError('network APIs disabled in IJDAR inference')
 socket.create_connection=blocked;socket.getaddrinfo=blocked;socket.gethostbyname=blocked;socket.gethostbyaddr=blocked
 socket.socket.connect=blocked;socket.socket.connect_ex=blocked;socket.socket.sendto=blocked;socket.socket.sendmsg=blocked;socket.socket.sendall=blocked

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False),encoding='utf-8');t.replace(p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',choices=('tesseract_selected','hybrid_tesseract_selected','tesseract_fullpage_selected'),required=True);ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--selection',type=Path,required=True);ap.add_argument('--fullpage-selection',type=Path,required=True);ap.add_argument('--code',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--rep',type=int,required=True);a=ap.parse_args()
 ids=[f'H{i:02d}' for i in range(11,51)]; files=sorted(a.inputs.glob('H*.pdf'))
 if [p.stem for p in files]!=ids or any(a.inputs.rglob('*.json')) or any(p.suffix.lower()!='.pdf' for p in a.inputs.iterdir() if p.is_file()):raise RuntimeError('inference input must be exactly H11-H50 PDFs, without labels')
 sel=json.loads(a.selection.read_text(encoding='utf-8'))['selected']['tess']; fsel=json.loads(a.fullpage_selection.read_text(encoding='utf-8'))['selected']
 _,scale,psm,lang,conf=sel.split('|'); scale=int(scale);psm=int(psm);conf=float(conf); _,dpi,fpsm,flang=fsel.split('|');dpi=int(dpi);fpsm=int(fpsm)
 cfg={'tesseract_selected':{'selection':sel,'scale':scale,'psm':psm,'lang':lang,'confidence':conf},'hybrid_tesseract_selected':{'selection':sel,'scale':scale,'psm':psm,'lang':lang,'confidence':conf},'tesseract_fullpage_selected':{'selection':fsel,'dpi':dpi,'psm':fpsm,'lang':flang}}[a.model]
 os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',OTEL_SDK_DISABLED='true',PYTHONDONTWRITEBYTECODE='1')
 deny_network();sys.path.insert(0,str(a.code.resolve()));import methods as M
 M.set_threads(4);M.TESS_CMD=os.environ['IJDAR_TESSERACT_CMD']
 env={'python':platform.python_version(),'platform':platform.platform(),'cpu_threads':4,'cuda_used':False,'network_guard':'Python socket APIs blocked; no OS sandbox','input_directory':str(a.inputs.resolve()),'model':a.model,'repeat':a.rep,'selected_config':cfg,'ground_truth_present':False,'input_sha256':{p.name:sha(p) for p in files}}
 for pkg in ('pytesseract','PyMuPDF','numpy','Pillow','rapidocr','onnxruntime'):
  try:env[pkg]=md.version(pkg)
  except md.PackageNotFoundError:env[pkg]=None
 tess=Path(M.TESS_CMD);td=Path(os.environ['TESSDATA_PREFIX']);env['tesseract']={'executable':str(tess.resolve()),'exe_sha256':sha(tess),'eng_sha256':sha(td/'eng.traineddata'),'tur_sha256':sha(td/'tur.traineddata')}
 a.out.mkdir(parents=True,exist_ok=True); ep=a.out/'environment.json'
 if ep.exists():
  old=json.loads(ep.read_text(encoding='utf-8'))
  if old['model']!=a.model or old['repeat']!=a.rep or old['selected_config']!=cfg:raise RuntimeError('resume environment does not match selected config')
 else:save(ep,env)
 for pdf in files:
  out=a.out/(pdf.stem+'.json')
  if out.exists():
   old=json.loads(out.read_text(encoding='utf-8'))
   if old.get('input_sha256')!=env['input_sha256'][pdf.name]:raise RuntimeError('resume input hash mismatch')
   continue
  start=time.perf_counter();im,rect=M.header_image(str(pdf));page_words=None
  if a.model=='tesseract_fullpage_selected':
   page_words=M.fullpage_tesseract(str(pdf),dpi,fpsm,flang); words=M.page_to_header(page_words,rect,list(im.size))
  else:
   words=M.conf_filter(M.region_tesseract(str(pdf),scale,psm,lang=lang,im=im),conf)
   if a.model=='hybrid_tesseract_selected':page_words=M.text_layer(str(pdf))
  raw={'id':pdf.stem,'model':a.model,'repeat':a.rep,'selected_config':cfg,'input_sha256':env['input_sha256'][pdf.name],'image_size':list(im.size),'image_rect':list(rect),'header_words':words,'page_text_words':page_words,'elapsed_s':time.perf_counter()-start}
  save(out,raw);print(pdf.stem,'done',len(words),'words',round(raw['elapsed_s'],3),'s',flush=True)
 print('COMPLETE',a.model,'repeat',a.rep,flush=True)
if __name__=='__main__':main()
