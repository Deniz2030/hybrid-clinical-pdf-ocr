"""Inference-only original OCR setting grids on PDFs only; writes raw words, never scores."""
from __future__ import annotations
import argparse, hashlib, importlib.metadata as md, json, os, platform, socket, sys, time
from pathlib import Path

def deny_network():
    def blocked(*a, **k): raise PermissionError("network APIs disabled in IJDAR inference")
    socket.create_connection=blocked; socket.getaddrinfo=blocked; socket.gethostbyname=blocked
    socket.socket.connect=blocked; socket.socket.connect_ex=blocked; socket.socket.sendto=blocked

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def put(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(v,ensure_ascii=False),encoding='utf-8');t.replace(p)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--code',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--engines',default='tess,rapid,rapid3,easy');a=ap.parse_args()
    deny_network();os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',OMP_THREAD_LIMIT='4',OPENBLAS_NUM_THREADS='4')
    sys.path.insert(0,str(a.code.resolve()));import methods as M
    M.set_threads(4);M.TESS_CMD=os.environ['IJDAR_TESSERACT_CMD']
    files=sorted(a.inputs.glob('H*.pdf'));expected=[f'H{i:02d}.pdf' for i in range(1,11)]
    if [p.name for p in files]!=expected or any(a.inputs.glob('*.json')):raise RuntimeError('selection inputs must contain only H01-H10 PDFs')
    a.out.mkdir(parents=True,exist_ok=True);eng=set(a.engines.split(',')); ids=[p.stem for p in files]
    env={'python':platform.python_version(),'platform':platform.platform(),'cpu_threads':4,'input_sha256':{p.name:sha(p) for p in files},'network_guard':'Python socket API guard; no OS sandbox','ground_truth_present':False}
    for pkg in ('rapidocr-onnxruntime','rapidocr','onnxruntime','easyocr','PyMuPDF','Pillow','numpy','torch'):
        try:env[pkg]=md.version(pkg)
        except md.PackageNotFoundError:env[pkg]=None
    put(a.out/('environment_'+'_'.join(sorted(eng))+'.json'),env)
    def record(engine,report,key,fn):
        path=a.out/engine/(report+'.json');obj=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'id':report,'input_sha256':env['input_sha256'][report+'.pdf'],'raw':{}}
        if key in obj['raw'] and 'words' in obj['raw'][key]:return
        start=time.perf_counter()
        try:obj['raw'][key]={'words':fn(),'seconds':time.perf_counter()-start}
        except Exception as e:obj['raw'][key]={'error':repr(e),'seconds':time.perf_counter()-start}
        put(path,obj)
    if 'tess' in eng:
        for p in files:
            im,_=M.header_image(str(p))
            for s in (1,2,3,4):
                for psm in (3,4,6,11):
                    for lang in ('eng','tur','eng+tur'):
                        key=f'{s}|{psm}|{lang}';record('tess',p.stem,key,lambda s=s,psm=psm,lang=lang,p=p,im=im:M.region_tesseract(str(p),s,psm,lang,im=im))
            print('Tesseract selection',p.stem,flush=True)
    for engine,scales,func in (('rapid',(1,2,3,4),M.region_rapid),('rapid3',(1,2,3,4),M.region_rapid3)):
        if engine not in eng:continue
        for p in files:
            im,_=M.header_image(str(p))
            for s in scales:record(engine,p.stem,str(s),lambda s=s,p=p,im=im:func(str(p),s,im=im))
            print(engine,'selection',p.stem,flush=True)
    if 'easy' in eng:
        import easyocr
        model_dir=Path(os.environ['EASYOCR_MODULE_PATH']).resolve()
        if not (model_dir/'craft_mlt_25k.pth').is_file() or not (model_dir/'latin_g2.pth').is_file():raise RuntimeError('verified local EasyOCR weight files are not present')
        for lang in (('en',),('tr','en')):
            label='+'.join(lang);M._EO=easyocr.Reader(list(lang),gpu=False,model_storage_directory=str(model_dir),download_enabled=False,verbose=False)
            for p in files:
                im,_=M.header_image(str(p))
                for s in (1,2,3,4):record('easy_'+label.replace('+','_'),p.stem,str(s),lambda s=s,p=p,im=im,lang=lang:M.region_easyocr(str(p),s,im=im,lang=lang))
                print('EasyOCR',label,p.stem,flush=True)
    print('selection raw inference complete; no reference JSON was opened',flush=True)
if __name__=='__main__':main()
