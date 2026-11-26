"""Run a portable inference entry point with input-only access to the research package."""
import argparse
import os
from pathlib import Path
import runpy
import sys

KIT=Path(__file__).resolve().parent.parent


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("entry",choices=("run_input_only.py","run_selected_replay.py"))
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--code",type=Path,required=True)
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--fullpage-selection",type=Path)
    args,_=parser.parse_known_args()
    work=args.out.resolve()
    inputs=args.inputs.resolve()
    staged=tuple(inputs.glob("*.pdf"))
    if len(staged)!=40 or {p.name for p in staged}!={f"H{i}.pdf" for i in range(11,51)}:
        raise ValueError("The portable inference worker requires the forty staged test PDFs")
    if any(p.suffix.lower()!=".pdf" for p in inputs.iterdir()):
        raise ValueError("A non-PDF file is present in the inference input directory")
    temp=work.parent/(work.name+"_worker_tmp");temp.mkdir(exist_ok=True,parents=True)
    os.environ.update(TEMP=str(temp),TMP=str(temp),TMPDIR=str(temp))
    protected={KIT,KIT.parents[1],inputs.parent.resolve(),*(p for p in KIT.parents if p.name=="IJDAR_FINAL_VERIFIED")}
    protected.update(p.parent for p in KIT.parents if p.name in ("02_OCR_Model_Reproduction_Kit","03_GitHub_Repository_Materials"))
    if os.getenv("IJDAR_EVIDENCE_ROOT"):
        protected.add(Path(os.environ["IJDAR_EVIDENCE_ROOT"]).resolve())
    weights=Path(os.environ["IJDAR_CPU_MODELS"]).resolve()
    allowed_dirs={args.code.resolve(),work,temp,weights,Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve()}
    entry=KIT/"code"/args.entry
    allowed_files={p.resolve() for p in staged}|{entry}
    allowed_files.update(p.resolve() for p in (args.selection,args.fullpage_selection) if p)
    def enforce(event,argv):
        if event in {"socket.connect","socket.getaddrinfo","socket.sendto","socket.gethostbyname"}:
            raise PermissionError("Network access is disabled during inference")
        if event=="open" and isinstance(argv[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(argv[0])).resolve()
            if any(p==path or p in path.parents for p in protected):
                if path not in allowed_files and not any(p==path or p in path.parents for p in allowed_dirs):
                    raise PermissionError("File outside the inference worker's staged PDFs, code, settings, models and output")
    sys.addaudithook(enforce)
    for name in (KIT/"primary_predictions.zip",KIT/"primary_independent_by_report.csv",KIT.parents[1]/"data/hybrid_reports/reports/H11.json"):
        try:
            with name.open("rb"):pass
        except PermissionError:continue
        raise RuntimeError("Input-isolation self-check failed for "+str(name))
    sys.argv=[str(entry),*sys.argv[2:]]
    runpy.run_path(str(entry),run_name="__main__")


if __name__=="__main__":
    main()
