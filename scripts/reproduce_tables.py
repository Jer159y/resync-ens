"""Reaggregate the paper's archived window/event observations in build/, without new forecasts."""
from pathlib import Path
import csv,subprocess,shutil,sys,math
ROOT=Path(__file__).resolve().parents[1];work=ROOT/'build/evidence'
if work.exists():shutil.rmtree(work)
shutil.copytree(ROOT/'data/evidence',work)
subprocess.run([sys.executable,str(ROOT/'scripts/analyze_completed_random_only_evidence_20261205.py'),str(work)],check=True)
def rows(p):return list(csv.DictReader(p.open()))
checked=0
for p in (ROOT/'data/evidence/tables').glob('*.csv'):
 expected=rows(p);actual=rows(work/'tables'/p.name)
 assert len(expected)==len(actual),(p.name,len(expected),len(actual))
 for a,b in zip(expected,actual):
  assert a.keys()==b.keys(),p.name
  for k in a:
   if a[k]==b[k]:continue
   try:x=float(a[k]);y=float(b[k])
   except ValueError:raise AssertionError((p.name,k,a[k],b[k]))
   assert (math.isnan(x) and math.isnan(y)) or math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-11),(p.name,k,x,y)
 checked+=1
subprocess.run([sys.executable,str(ROOT/'scripts/assemble_tables.py')],check=True)
print('Reaggregated and checked',checked,'paper evidence tables; no model rollout performed')
