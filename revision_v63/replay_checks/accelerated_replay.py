import sys,runpy,random
from pathlib import Path
study=Path(sys.argv[1]).resolve()
sys.path[:0]=[str(study/'analysis'),str(study/'code/hybrid')]
import scoring
from rapidfuzz.distance import Levenshtein
import rapidfuzz
rng=random.Random(104)
for _ in range(1000):
 a=''.join(rng.choices('Türkçe 123\n',k=rng.randrange(50)));b=''.join(rng.choices('Türkçe 123\n',k=rng.randrange(50)))
 for x,y in [(a,b),(a.split(),b.split())]:assert scoring._lev(x,y)==Levenshtein.distance(x,y)
print('1000 character and token sequence pairs match original; RapidFuzz',rapidfuzz.__version__,flush=True)
scoring._lev=Levenshtein.distance
assert sys.argv[2] in ('selection','supplement')
runpy.run_path(str(study/'analysis'/ (sys.argv[2]+'.py')),run_name='__main__')
