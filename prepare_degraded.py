"""Regenerate verified header-image inputs outside the tracked repository.
Original degraded PDF bytes are retained and copied for Docling.
"""
import argparse,csv,hashlib,shutil,subprocess,sys
from pathlib import Path
from PIL import Image
R=Path(__file__).resolve().parent
D=R/'data/hybrid_reports/degraded'
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
if out==R or R in out.parents: p.error('Use a separate output directory outside the repository')
if out.exists() and any(out.iterdir()): p.error('Output directory must be empty')
out.mkdir(parents=True,exist_ok=True)
subprocess.run([sys.executable,'-B',str(R/'code/hybrid/degrade_headers.py'),str(R/'data/hybrid_reports/reports'),str(out)],check=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
rows=list(csv.DictReader((D/'regeneration_manifest.csv').open()))
counts={'images':0,'byte_identical':0,'pixel_identical_only':0,'original_pdfs':0}
for row in rows:
 f=out/row['path']
 if row['decision']=='retain_original':
  orig=D/row['path']
  if sha(orig.read_bytes())!=row['original_sha256']:raise RuntimeError('Original PDF hash mismatch: '+row['path'])
  shutil.copyfile(orig,f); counts['original_pdfs']+=1; continue
 with Image.open(f) as im:
  if im.size!=(int(row['width']),int(row['height'])) or sha(im.convert('RGB').tobytes())!=row['rgb_sha256'] or sha(im.convert('L').tobytes())!=row['grayscale_sha256']:
   raise RuntimeError('Regenerated pixels differ: '+row['path']+'; use tested environment in requirements-degradation.txt')
 counts['images']+=1
 counts['byte_identical' if sha(f.read_bytes())==row['original_sha256'] else 'pixel_identical_only']+=1
print(counts)
