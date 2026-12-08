"""Integrate every completed setting and the crossed3-pool x2-start robustness experiment."""
from pathlib import Path
import csv,json,math,statistics,tomllib,hashlib,sys,runpy
from crossed_replication_stats_20261205 import summarize
P=Path(sys.argv[1]);runpy.run_path(str(Path(__file__).with_name('analyze_random_only_paper_20261204.py')),run_name='__main__')
E=P/'evidence';T=P/'tables';CASES=['duffing','cdv','ks200','rp20','thomas16'];metrics=['w1','spread_loss','crps']
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
audit=read(P/'replication_physical_audit.csv');clim=read(P/'replication_climatology.csv')
assert len(audit)==30 and len(clim)==2000
runs=[];pairs=[];stats=[];flags=[];validity=[]
for c in CASES:
 root=E/'cases'/c;sel=tomllib.loads((root/'selection.toml').read_text());groups=sorted((root/'replication').glob('*/complete.toml'));assert len(groups)==6
 lengths=list((root/'history_length').glob('*/seed*/complete.toml'));assert len(lengths)==25 and all(tomllib.loads(p.read_text())['status']=='complete' for p in lengths)
 banks=set();phys=set();model_fingerprints={};cells={}
 for marker in groups:
  g=marker.parent;meta=tomllib.loads(marker.read_text());assert meta['status']=='complete'
  bank=int(meta['bank_seed']);physical=int(meta['physical_seed']);banks.add(bank);phys.add(physical)
  cohort=tomllib.loads((g/'cohort.toml').read_text());assert len(cohort['member_ids'])==300 and len(set(cohort['member_ids']))==300
  model_fingerprints.setdefault(bank,{})
  for member,digest in zip(cohort['member_ids'],cohort['model_sha256']):
   prior=model_fingerprints[bank].setdefault(member,digest);assert prior==digest
  aa=next(x for x in audit if x['system']==c and int(x['bank_seed'])==bank and int(x['physical_seed'])==physical)
  assert aa['physical_file_sha256']==cohort['physical_sha256']
  mm={pol:tomllib.loads((g/pol/'complete.toml').read_text()) for pol in ['none','full']}
  assert mm['none']['first_own_sha256']==mm['full']['first_own_sha256']
  assert all(x['status']=='complete' and x['base_intervals']==200 and x['donor_rule']=='random' and x['execution_threads']==6 for x in mm.values())
  assert mm['none']['k']==0 and mm['full']['k']==sel['k'] and mm['full']['multiplier']==sel['multiplier']
  for scope,prefix in [('own','own'),('returned','effective')]:
   summary={pol:read(g/pol/(scope+'_summary.csv'))[0] for pol in ['none','full']}
   for pol in ['none','full']:
    b=read(g/pol/(prefix+'_base_windows.csv'));d=read(g/pol/(prefix+'_distribution_windows.csv'));assert len(b)==200 and len(d)==20
    r=summary[pol]
    for metric,source in [('w1',d),('spread',b),('spread_loss',b),('crps',b)]:
     got=statistics.mean(float(x[metric]) for x in source);expected=float(r[metric])
     assert (math.isnan(got) and math.isnan(expected)) or math.isclose(got,expected,abs_tol=1e-11,rel_tol=1e-11)
    cdf=statistics.mean(float(x['calibration_cdf_crps']) for x in clim if x['system']==c and int(x['physical_seed'])==physical)
    minutes=sum(float(x['rollout_seconds']) for x in read(g/pol/'timing.csv'))/60
    runs.append(dict(system=c,bank_seed=bank,physical_seed=physical,scope=scope,policy=pol,numerical_valid=r['valid'],operation_minutes=minutes,calibration_cdf_crps=cdf,crps_excess_cdf_pct=100*(float(r['crps'])/cdf-1),**{k:float(r[k]) for k in ['w1','spread','spread_loss','crps','coverage90','coverage90_absdev','effective_dimension','mean_eligible_members']}))
    nc=[int(x['excluded_constant']) for x in b];nf=[int(x['excluded_nonfinite']) for x in b]
    flags.append(dict(system=c,bank_seed=bank,physical_seed=physical,scope=scope,policy=pol,n_base_windows=200,windows_with_constant=sum(x>0 for x in nc),mean_constant_fraction=statistics.mean(nc)/300,max_constant_members=max(nc),mean_nonfinite_fraction=statistics.mean(nf)/300))
   for metric in metrics:
    before=float(summary['none'][metric]);after=float(summary['full'][metric]);delta=after-before;pct=100*delta/before if before>0 else math.nan
    row=dict(system=c,bank_seed=bank,physical_seed=physical,scope=scope,metric=metric,no_correction=before,resync=after,difference=delta,relative_change_pct=pct)
    pairs.append(row);cells[scope,metric,bank,physical]=row
  validity.append(dict(system=c,bank_seed=bank,physical_seed=physical,paired_initialization=True,full_test_windows=200,cohort_members=300,cohort_sha256=sha(g/'cohort.toml'),truth_sha256=aa['truth_sha256']))
 assert banks=={310000,320000,330000} and len(phys)==2
 assert len({x['truth_sha256'] for x in audit if x['system']==c})==2
 # Model draws are separate; the two physical starts share each model pool.
 sets=[set(v.values()) for v in model_fingerprints.values()]
 assert all(not(sets[i]&sets[j]) for i in range(3) for j in range(i+1,3))
 for scope in ['own','returned']:
  for metric in metrics:
   row=dict(system=c,scope=scope,metric=metric,n_model_pools=3,n_physical_starts=2,bootstrap_ordered_resamples=108)
   for field,prefix in [('difference','absolute'),('relative_change_pct','relative_pct')]:
    matrix=[[cells[scope,metric,b,p][field] for p in sorted(phys)] for b in sorted(banks)]
    row.update({prefix+'_'+k:v for k,v in summarize(matrix).items()})
   stats.append(row)
write(T/'replication_runs.csv',runs);write(T/'replication_pairs.csv',pairs);write(T/'replication_summary.csv',stats);write(T/'replication_verification.csv',validity);write(T/'replication_base_window_flags.csv',flags)
# All base-window flag summaries, using a common denominator even when correction intervals differ.
allflags=[]
for c in CASES:
 root=E/'cases'/c
 for marker in sorted(root.rglob('complete.toml')):
  for scope,prefix in [('own','own'),('returned','effective')]:
   path=marker.parent/(prefix+'_base_windows.csv')
   if not path.is_file():continue
   b=read(path);nc=[int(x['excluded_constant']) for x in b];nf=[int(x['excluded_nonfinite']) for x in b]
   allflags.append(dict(system=c,path=str(marker.parent.relative_to(root)),scope=scope,n_base_windows=len(b),windows_with_constant=sum(x>0 for x in nc),mean_constant_fraction=statistics.mean(nc)/300,max_constant_members=max(nc),mean_nonfinite_fraction=statistics.mean(nf)/300))
write(P/'base_window_flags.csv',allflags)
s=json.loads((P/'analysis_summary.json').read_text());s.update(independent_replication_pending=False,replication_results_integrated=True,all_history_lengths_complete=True,crossed_replication_pairs=30,replication_policy_runs=60,crossed_bootstrap_intervals_available=True,bootstrap_note='Exploratory empirical crossed bootstrap;108 ordered level resamples;3 pools and2 starts do not justify iid-cell or member-level inference',replication_summary=stats)
(P/'analysis_summary.json').write_text(json.dumps(s,indent=2)+'\n')
(P/'completed_analysis_provenance.json').write_text(json.dumps(dict(driver_sha256=sha(Path(__file__)),statistics_source_sha256=sha(Path(__file__).with_name('crossed_replication_stats_20261205.py')),base_analyzer_sha256=sha(Path(__file__).with_name('analyze_random_only_paper_20261204.py')),replication_reference_provenance_sha256=sha(P/'replication_reference_provenance.toml'),table_sha256={f.name:sha(f) for f in sorted(T.glob('*.csv'))}),indent=2)+'\n')
print(json.dumps(dict(replication_pairs=30,policy_runs=60,history_length_settings=125,returned_summary=[x for x in stats if x['scope']=='returned']),indent=2))
