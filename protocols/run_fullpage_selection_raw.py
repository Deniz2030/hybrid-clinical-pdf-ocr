"""Label-free Tesseract full-page setting grid on H01-H10 selection PDFs."""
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
    ap=argparse.ArgumentParser(); ap.add_argument('--inputs',type=Path,required=True); ap.add_argument('--code',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--lang',required=True); a=ap.parse_args()
    if a.lang not in ('eng','tur','eng+tur'): raise ValueError('language must match the selection-stage setting')
    deny_network(); os.environ.update(OMP_NUM_THREADS='4',OMP_THREAD_LIMIT='4',OPENBLAS_NUM_THREADS='4')
    sys.path.insert(0,str(a.code.resolve())); import methods as M
    M.set_threads(4); M.TESS_CMD=os.environ['IJDAR_TESSERACT_CMD']
    files=sorted(a.inputs.glob('H*.pdf')); expected=[f'H{i:02d}.pdf' for i in range(1,11)]
    if [p.name for p in files]!=expected or any(a.inputs.glob('*.json')): raise RuntimeError('expected only H01-H10 PDFs; no labels')
    env={'python':platform.python_version(),'platform':platform.platform(),'input_sha256':{p.name:sha(p) for p in files},'network_guard':'Python socket API guard; no OS sandbox','ground_truth_present':False,'lang':a.lang}
    for pkg in ('pytesseract','PyMuPDF','numpy','Pillow'):
        try: env[pkg]=md.version(pkg)
        except md.PackageNotFoundError: env[pkg]=None
    put(a.out/'environment.json',env)
    for p in files:
        path=a.out/(p.stem+'.json'); obj=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'id':p.stem,'input_sha256':env['input_sha256'][p.name],'raw':{}}
        for dpi in (150,200,300,400):
            for psm in (3,4,6,11):
                key=f'{dpi}|{psm}|{a.lang}'
                if key in obj['raw'] and 'words' in obj['raw'][key]: continue
                st=time.perf_counter()
                try: obj['raw'][key]={'words':M.fullpage_tesseract(str(p),dpi,psm,a.lang),'seconds':time.perf_counter()-st}
                except Exception as e: obj['raw'][key]={'error':repr(e),'seconds':time.perf_counter()-st}
                put(path,obj)
        print('full-page selection',p.stem,flush=True)
    print('selection-only raw inference complete; no reference JSON was opened',flush=True)
if __name__=='__main__': main()
