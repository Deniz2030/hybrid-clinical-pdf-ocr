"""Recreate isolated CPU environments from the recorded Windows inventories.

Requires CPython 3.11.1, package index access or compatible pip caches, and
sufficient disk space. Each invocation creates new virtual environments.
"""
import argparse,hashlib,json,os,subprocess,sys,venv
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True);p.add_argument("--only",nargs="+");a=p.parse_args()
    if sys.version_info[:3]!=(3,11,1) or os.name!="nt":raise ValueError("The saved software inventory targets Windows x64 with CPython 3.11.1.")
    dest=a.destination.resolve();locks=sorted((HERE/"locks").glob("*_pip_list.json"))
    if a.only:
        names={x.name.removesuffix("_pip_list.json") for x in locks}
        if set(a.only)-names:raise ValueError("Unknown environment name")
        locks=[f for f in locks if f.name.removesuffix("_pip_list.json") in a.only]
    for path in locks:
        name=path.name.removesuffix("_pip_list.json");env=dest/name
        if env.exists():raise FileExistsError(env)
        venv.EnvBuilder(with_pip=True).create(env);exe=env/"Scripts/python.exe"
        rows=json.loads(path.read_text(encoding="utf-8"));pkgs={r["name"].lower().replace("_","-"):r["version"] for r in rows}
        common=dict(os.environ,PIP_DISABLE_PIP_VERSION_CHECK="1",PYTHONDONTWRITEBYTECODE="1")
        tools=[f"{key}=={pkgs[key]}" for key in ("pip","setuptools","wheel") if key in pkgs]
        subprocess.run([str(exe),"-m","pip","install",*tools],env=common,check=True)
        tv=[(key,pkgs[key]) for key in ("torch","torchvision","torchaudio") if key in pkgs]
        if tv:
            flavor="cu118" if any("+cu118" in v for k,v in tv) else "cpu"
            subprocess.run([str(exe),"-m","pip","install","--index-url","https://download.pytorch.org/whl/"+flavor,*[f"{key}=={ver}" for key,ver in tv]],env=common,check=True)
        req=env/"recorded-requirements.txt";items=[]
        for key,val in sorted(pkgs.items()):
            wheelname=f"{key.replace('-','_')}-{val}-py3-none-any.whl"
            wheel=a.weights/"wheels"/wheelname
            if key in ("rapidocr","rapidocr-onnxruntime") and wheel.exists():items.append(wheel.resolve().as_uri())
            else:items.append(f"{key}=={val}")
        req.write_text("\n".join(items)+"\n",encoding="utf-8")
        subprocess.run([str(exe),"-m","pip","install","--requirement",str(req)],env=common,check=True)
        subprocess.run([str(exe),"-m","pip","check"],env=common,check=True)
        print("Verified",name,flush=True)
if __name__=="__main__":main()
