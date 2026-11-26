"""Raw-only, label-isolated ablation/robustness inference for H11-H50."""
from __future__ import annotations
import argparse, hashlib, importlib.metadata as md, json, os, platform, socket, sys, time
from pathlib import Path
from PIL import Image

def deny_network():
    def blocked(*a, **k): raise PermissionError('network APIs disabled in IJDAR inference')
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
    ap=argparse.ArgumentParser(); ap.add_argument('--inputs',type=Path,required=True); ap.add_argument('--robust',type=Path,required=True); ap.add_argument('--config',type=Path,required=True); ap.add_argument('--code',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--suite',default='lang,prep,whitelist,robust'); a=ap.parse_args()
    deny_network(); os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',OMP_THREAD_LIMIT='4',OPENBLAS_NUM_THREADS='4')
    sys.path.insert(0,str(a.code.resolve())); import methods as M
    M.set_threads(4); M.TESS_CMD=os.environ['IJDAR_TESSERACT_CMD']
    cfg=json.loads(a.config.read_text(encoding='utf-8')); ts=cfg['selected']['tess'].split('|'); _,s,psm,lang,conf=ts; s=int(s);psm=int(psm);conf=float(conf)
    rs=int(cfg['selected']['rapid'].split('|')[1]); rc=float(cfg['selected']['rapid'].split('|')[2]); r3s=int(cfg['selected']['rapid3'].split('|')[1]);r3c=float(cfg['selected']['rapid3'].split('|')[2])
    files=sorted(a.inputs.glob('H*.pdf')); expected=[f'H{i:02d}.pdf' for i in range(11,51)]
    if [p.name for p in files]!=expected or any(a.inputs.glob('*.json')): raise RuntimeError('test inference requires H11-H50 PDFs only; no labels')
    env={'python':platform.python_version(),'platform':platform.platform(),'network_guard':'Python socket API guard; no OS sandbox','ground_truth_present':False,'selected_config':cfg['selected'],'test_pdf_sha256':{p.name:sha(p) for p in files},'robust_sha256':{p.relative_to(a.robust).as_posix():sha(p) for p in sorted(a.robust.rglob('*')) if p.is_file()}}
    for pkg in ('rapidocr','rapidocr-onnxruntime','easyocr','onnxruntime','numpy','opencv-python','scikit-image','PyMuPDF','Pillow'):
        try: env[pkg]=md.version(pkg)
        except md.PackageNotFoundError: env[pkg]=None
    env_name='environment_rapid1.json' if env.get('rapidocr-onnxruntime') else 'environment.json'
    put(a.out/env_name,env); suites=set(a.suite.split(',')); ids=[p.stem for p in files]
    def record(suite,rid,key,fn):
        out=a.out/suite/(rid+'.json'); obj=json.loads(out.read_text(encoding='utf-8')) if out.exists() else {'id':rid,'raw':{}}
        if key in obj['raw'] and 'words' in obj['raw'][key]: return
        t=time.perf_counter()
        try: obj['raw'][key]={'words':fn(),'seconds':time.perf_counter()-t}
        except Exception as e: obj['raw'][key]={'error':repr(e),'seconds':time.perf_counter()-t}
        put(out,obj)
    if 'lang' in suites:
        for p in files:
            im,_=M.header_image(str(p))
            for lg in ('eng','tur','eng+tur'):
                record('language',p.stem,lg,lambda p=p,im=im,lg=lg:M.region_tesseract(str(p),s,psm,lg,im=im))
            print('language',p.stem,flush=True)
    if 'prep' in suites:
        import numpy as np, cv2
        from skimage.filters import threshold_sauvola,threshold_niblack
        def prep(im,how):
            aa=np.asarray(im)
            if how=='grey': return im
            if how=='fixed160': return Image.fromarray(((aa>160)*255).astype(np.uint8))
            if how=='otsu': _,b=cv2.threshold(aa,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU);return Image.fromarray(b)
            if how in ('sauvola','niblack'):
                w=25*s+1-(25*s)%2; th=threshold_sauvola(aa,window_size=w,k=.2) if how=='sauvola' else threshold_niblack(aa,window_size=w,k=.2);return Image.fromarray(((aa>th)*255).astype('uint8'))
            if how=='gridremoval':
                _,inv=cv2.threshold(aa,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU);hl=cv2.morphologyEx(inv,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(30*s,1)));vl=cv2.morphologyEx(inv,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,30*s)));clean=cv2.subtract(inv,cv2.bitwise_or(hl,vl));n,lab,stats,_=cv2.connectedComponentsWithStats(clean,8);small=np.isin(lab,[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]<=2*s*s]);clean[small]=0;return Image.fromarray(255-clean)
            raise ValueError(how)
        for p in files:
            im,_=M.header_image(str(p))
            for how in ('grey','fixed160','otsu','sauvola','niblack','gridremoval'):
                record('preprocessing',p.stem,how,lambda p=p,im=im,how=how:M.tesseract_words(prep(M.up(im,s),how),psm,lang,s))
            print('preprocessing',p.stem,flush=True)
    if 'whitelist' in suites:
        cfgpath=a.out/'whitelist.cfg';cfgpath.parent.mkdir(parents=True,exist_ok=True);cfgpath.write_text('tessedit_char_whitelist ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyzÇĞİÖŞÜçğıöşü0123456789.,:-+()/²\n',encoding='utf-8')
        for p in files:
            im,_=M.header_image(str(p));record('whitelist',p.stem,'selected',lambda p=p,im=im:M.region_tesseract(str(p),s,psm,lang,extra=str(cfgpath),im=im));print('whitelist',p.stem,flush=True)
    if 'robust' in suites:
        conds=[('clean',None)]+[(d,a.robust/d) for d in sorted(x.name for x in a.robust.iterdir() if x.is_dir())]
        for deg,folder in conds:
            for rid in ids:
                f=(a.inputs/(rid+'_header.png')) if folder is None else next(folder.glob(rid+'.*'))
                im=Image.open(f).convert('L'); k=860/im.width
                record('robust_tess',rid,deg,lambda im=im,k=k:M.tesseract_words(M.up(im,s*k) if s*k!=1 else im,psm,lang,s*k))
                record('robust_rapid',rid,deg,lambda im=im,k=k:M.region_rapid(None,rs*k,im=im))
                record('robust_rapid3',rid,deg,lambda im=im,k=k:M.region_rapid3(None,r3s*k,im=im))
            print('robustness',deg,flush=True)
    print('test raw inference complete; reference labels were not opened',flush=True)
if __name__=='__main__': main()
