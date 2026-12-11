"""Offline integrity, initialization/evidence and manuscript-scope checks; no Julia required."""
from pathlib import Path
import csv,json,hashlib,statistics,math,tomllib,re,subprocess,sys
R=Path(__file__).resolve().parents[1];D=R/'data/evidence'
manifest=json.loads((R/'provenance/files.json').read_text())
for n,h in manifest.items():assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h,n
subprocess.run([sys.executable,str(R/'scripts/verify_refactor.py')],check=True)
def rows(p):return list(csv.DictReader(p.open()))
primary=0;replications=0;lengths=0
for c in ['duffing','cdv','ks200','rp20','thomas16']:
 case=D/'evidence/cases'/c;selected=tomllib.loads((case/'selection.toml').read_text());assert selected['donor_rule']=='random'
 runs=list((case/'test').glob('*/*/complete.toml'));assert len(runs)==4
 hashes=set()
 for marker in runs:
  m=tomllib.loads(marker.read_text());assert m['status']=='complete' and m['donor_rule']=='random' and m['base_intervals']==200
  hashes.add(m['first_own_sha256']);primary+=1
  for scope,prefix in [('own','own'),('returned','effective')]:
   b=rows(marker.parent/(prefix+'_base_windows.csv'));d=rows(marker.parent/(prefix+'_distribution_windows.csv'));s=rows(marker.parent/(scope+'_summary.csv'))[0]
   assert len(b)==200 and len(d)==20
   for metric,rr in [('w1',d),('spread',b),('spread_loss',b),('crps',b)]:assert math.isclose(statistics.mean(float(x[metric]) for x in rr),float(s[metric]),rel_tol=1e-11,abs_tol=1e-11)
 assert len(hashes)==1
 lengths+=len(list((case/'history_length').glob('*/seed*/complete.toml')))
 replications+=len(list((case/'replication').glob('*/complete.toml')))
 for policy in ['no_correction','resync']:assert len(rows(R/'data/snapshots'/c/(policy+'_returned.csv')))==300
assert primary==20 and lengths==125 and replications==30
qualification=rows(R/'data/qualifications/temporal_scope.csv')
assert len(qualification)==30 and any(float(r['paired_change'])>0 for r in qualification if r['scope']=='own')
# Every active panel exists, and no professor-only material or retired experiment is included.
tex='\n'.join(p.read_text() for p in (R/'paper').rglob('*.tex'))
assert 'dynamics-visual-trial' not in tex and 'fig:temporal' not in tex and 'sequence_model' not in tex
assert not re.search(r'Appendix[~\s]+\\ref\{app:',tex)
assert len(list((R/'paper/figures').rglob('*.pdf')))==175
for x in re.findall(r'\\(?:includegraphics(?:\[[^]]*\])?|resyncPanel(?:\[[^]]*\])?\{[^}]*\}\{[^}]*\})\{([^}]+)\}',tex):
 if '#' not in x:assert (R/'paper'/x).is_file(),x
subprocess.run([sys.executable,str(R/'experiments/analytic_example.py')],check=True)
subprocess.run([sys.executable,str(R/'scripts/verify_numerical.py')],check=True)
subprocess.run([sys.executable,str(R/'scripts/reproduce_tables.py')],check=True)
print('VERIFIED',len(manifest),'files;',primary,'primary runs;',lengths,'history settings;',replications,'crossed conditions; 175 active graphics')
