"""Verify, prepare or replay the archived synthetic OCR study."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent

def csvrows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def checked_name(name):
    p=PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name or str(p)!=name:
        raise ValueError(f'Unexpected path in evidence manifest: {name}')
    return name

def verify_stream(stream, expected, label, target=None):
    digest=hashlib.sha256()
    total=0
    for chunk in iter(lambda:stream.read(1024*1024),b''):
        digest.update(chunk)
        total+=len(chunk)
        if target is not None:target.write(chunk)
    if total!=int(expected['bytes']) or digest.hexdigest()!=expected['sha256']:
        raise ValueError(f'Size or SHA-256 mismatch: {label}')

def verify_repository():
    manifest=csvrows(HERE/'REPOSITORY_MANIFEST.csv')
    names=set()
    for row in manifest:
        name=checked_name(row['path'])
        if name in names:raise ValueError(f'Duplicate repository entry: {name}')
        names.add(name)
        with (HERE/name).open('rb') as stream:verify_stream(stream,row,name)
    print(f'Verified {len(names)} distributed files against the repository manifest.',flush=True)

def visit_evidence(destination=None):
    entries=csvrows(HERE/'EVIDENCE_INDEX.csv')
    names=set()
    packed={}
    def copy(stream,row):
        name=row['prepared_path']
        if destination is None:verify_stream(stream,row,name)
        else:
            p=destination/name
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as out:verify_stream(stream,row,name,out)
    for row in entries:
        name=checked_name(row['prepared_path'])
        key=os.path.normcase(name).casefold()
        if key in names:raise ValueError(f'Duplicate prepared path: {name}')
        names.add(key)
        source=checked_name(row['repository_file'])
        if row['storage']=='member':packed.setdefault(source,{})[name]=row
        elif row['storage']=='file':
            with (HERE/source).open('rb') as stream:copy(stream,row)
        else:raise ValueError(f'Unknown storage type for {name}')
    for source,expected in packed.items():
        with ZipFile(HERE/source) as archive:
            observed=set()
            for info in archive.infolist():
                name=checked_name(info.filename)
                if name not in expected or name in observed or info.is_dir() or stat.S_ISLNK(info.external_attr>>16):
                    raise ValueError(f'Unexpected archive member: {source}/{name}')
                observed.add(name)
                with archive.open(info) as stream:copy(stream,expected[name])
            if observed!=set(expected):raise ValueError(f'Incomplete file set in {source}')
    with ZipFile(HERE/'archives/primary_predictions.zip') as archive:
        expected=csvrows(HERE/'primary_members.csv')
        names_primary=[checked_name(r['path']) for r in expected]
        if len(names_primary)!=len(set(names_primary)) or set(names_primary)!=set(archive.namelist()) or len(archive.infolist())!=len(expected):
            raise ValueError('Primary archive member set differs from its manifest.')
        for r in expected:
            with archive.open(r['path']) as stream:verify_stream(stream,r,r['path'])
    print(f'Verified {len(entries)} prepared study files and {len(expected)} primary archive members.',flush=True)

def new_directory(path):
    path=path.resolve()
    if path==HERE or HERE in path.parents:
        raise ValueError('Choose an output or study directory outside the repository.')
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f'Choose a new or empty directory: {path}')
    path.mkdir(parents=True,exist_ok=True)
    return path

def prepare(path):
    destination=new_directory(path)
    # Verify in a sibling temporary directory before populating the requested location.
    with TemporaryDirectory(dir=destination.parent,prefix='ocr-stage-') as tmp:
        staging=Path(tmp)/'tree'
        staging.mkdir()
        visit_evidence(staging)
        # The requested empty directory may have been used by another process while staging.
        if any(destination.iterdir()):raise FileExistsError(destination)
        destination.rmdir()
        staging.rename(destination)
    print(f'Prepared study tree at {destination}',flush=True)

def replay(tree,out):
    kit=tree/'validation/CPU_VERIFICATION'
    figures=out/'figures'
    figures.mkdir()
    log=out/'execution.log'
    summaries=[]
    def run(title,*args):
        print(title,flush=True)
        proc=subprocess.run([sys.executable,'-B',*map(str,args)],cwd=tree,text=True,
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        with log.open('a',encoding='utf-8') as f:f.write(f'\n## {title}\n{proc.stdout}')
        print(proc.stdout.rstrip(),flush=True)
        if proc.returncode:raise RuntimeError(f'{title} failed; see {log}')
        summaries.append(title)
    run('CPU kit and benchmark checksums',kit/'cpu_replay.py','verify')
    run('Primary repeat payloads and cells',kit/'cpu_replay.py','rescore','--output',out/'primary.json')
    for module in ('primary','selection','supplement','rules'):
        run(module,tree/'analysis'/f'{module}.py')
    run('Secondary conversions and table S2',tree/'analysis/secondary.py',out/'secondary')
    run('Corrected signed ranks',tree/'CURRENT_INDEPENDENT_STATISTICS/recompute_signed_ranks.py','--output',out/'ranks.json')
    if json.loads((out/'ranks.json').read_bytes())!=json.loads((tree/'CURRENT_INDEPENDENT_STATISTICS/current_rank_results.json').read_bytes()):
        raise ValueError('The 54 rank results differ from the archived corrected values.')
    run('Archived Windows outputs',tree/'verify_saved_study.py','--out',out/'historical_windows.json')
    run('Historical table and fixed-weight experiment',tree/'analysis/history.py')
    historical=tree/'validation/held_out_ocr_replay'
    run('Historical Linux comparisons',tree/'analysis/historical_linux.py','--repo',tree,'--runs',historical/'runs','--out',out/'historical_linux','--required','rapid3,rapid1,easy,hybrid-rapid3,turkish-5.5.0,turkish-5.5.3,docling-tuned')
    if json.loads((out/'historical_linux/REPLAY_AUDIT.json').read_bytes())!=json.loads((historical/'REPLAY_AUDIT.json').read_bytes()):
        raise ValueError('Historical Linux summaries differ from their recorded values.')
    run('Degraded inputs',tree/'prepare_degraded.py','--output',out/'degradations')
    fig=tree/'CURRENT_FIGURES'
    run('Figures 1 and 2',fig/'generate_figures_1_2.py',tree/'data/hybrid_reports/reports',figures)
    run('Figures 3 to 5',fig/'plot_cpu_results.py','--data-dir',fig,'--output-dir',figures)
    from PIL import Image
    fig_results=[]
    for row in csvrows(tree/'tables/manuscript_figure_hashes.csv'):
        path=figures/row['file']
        with Image.open(path) as image:
            rgb=hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
            dimensions=[image.width,image.height]
        fig_results.append({'figure':int(row['figure']),'png_bytes_match':hashlib.sha256(path.read_bytes()).hexdigest()==row['png_sha256'],
                            'dimensions_match':dimensions==[int(row['width']),int(row['height'])],'rgb_pixels_match':rgb==row['rgb_sha256']})
    report={'scope':'Recalculation from archived predictions','completed_checks':summaries,'figure_comparison':fig_results}
    (out/'replay_summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report['figure_comparison']),flush=True)
    if not all(r['rgb_pixels_match'] and r['dimensions_match'] for r in fig_results):
        print('Numerical checks passed. Figure rendering differs from the manuscript in this graphics environment; see replay_summary.json.',flush=True)
    else:print('All numerical checks passed. All five figures match the manuscript pixels.',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='command',required=True)
    sub.add_parser('verify',help='Verify repository, archive contents and record hashes.')
    sub.add_parser('prepare',help='Expand scientific files into a new or empty directory.').add_argument('--destination',type=Path,required=True)
    sub.add_parser('replay',help='Prepare a temporary study tree and verify the results.').add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if sys.flags.optimize:ap.error('Use standard Python execution; the original scoring routines use assertions.')
    verify_repository()
    if args.command=='verify':visit_evidence()
    elif args.command=='prepare':prepare(args.destination)
    else:
        output=new_directory(args.output)
        with TemporaryDirectory(prefix='synthetic-ocr-') as tmp:
            tree=Path(tmp)/'study'
            prepare(tree)
            replay(tree,output)
if __name__=='__main__':main()
