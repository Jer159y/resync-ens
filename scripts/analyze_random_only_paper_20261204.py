"""Validate compact evidence and derive publication tables; no independent-run CI is fabricated."""
from pathlib import Path
import csv,json,math,statistics,tomllib,hashlib,sys
P=Path(sys.argv[1]);E=P/'evidence';T=P/'tables';T.mkdir(exist_ok=True)
CASES=['duffing','cdv','ks200','rp20','thomas16'];seed0='2026121401'
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def number(x):return float(x)
def write(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (T/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def q(v,p):
 v=sorted(v);x=(len(v)-1)*p;i=int(x);return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(x-i)
def stats(v):
 if not all(math.isfinite(x) for x in v):return dict(mean=math.nan,minimum=math.nan,maximum=math.nan,median=math.nan,q25=math.nan,q75=math.nan)
 return dict(mean=statistics.mean(v),minimum=min(v),maximum=max(v),median=statistics.median(v),q25=q(v,.25),q75=q(v,.75))
R=read(P/'run_summaries.csv');primary=[];byseed=[];factorial=[];events=[];contrasts=[];controls=[];dynamics=[];long=[];length=[];checks=[]
metrics=['w1','spread','spread_loss','crps','coverage90','coverage50','coverage90_absdev','effective_dimension','eligible_dimension','mean_eligible_members']
for c in CASES:
 root=E/'cases'/c;sel=tomllib.loads((root/'selection.toml').read_text());ref=tomllib.loads((E/'inputs'/c/'reference.toml').read_text())
 meta=[tomllib.loads(p.read_text()) for p in sorted((root/'test').glob('*/*/complete.toml'))]
 assert len(meta)==4 and all(m['status']=='complete' and m['donor_rule']=='random' and m['base_intervals']==200 for m in meta)
 assert len(set(m['first_own_sha256'] for m in meta))==1
 for scope in ['own','returned']:
  for policy in ['no_correction','resync']:
   rs=[r for r in R if r['system']==c and r['stage']=='test' and r['scope']==scope and r['path'].split('/')[1]==policy]
   assert len(rs)==(1 if policy=='no_correction' else 3) and all(r['valid']=='true' for r in rs)
   for r in rs:byseed.append(r)
   row=dict(system=c,scope=scope,policy=policy,n_assignment_seeds=len(rs),k=sel['k'],multiplier=sel['multiplier'],spread_reference=ref['spread_reference'])
   for m in metrics:
    for key,v in stats([number(r[m]) for r in rs]).items():row[m+'_'+key]=v
   primary.append(row)
 # Same full policy with diagnostic forks: verify scalar scores/assignments were unaltered.
 for scope in ['own','effective']:
  for stem in ['base_windows','distribution_windows']:
   name=scope+'_'+stem+'.csv'
   assert (root/'test/resync'/('seed'+seed0)/name).read_bytes()==(root/'factorial/b1_r1'/('seed'+seed0)/name).read_bytes(),(c,name)
 for condition in ['b0_r0','b1_r0','b0_r1','b1_r1']:
  for scope in ['own','returned']:
   rs=[r for r in R if r['system']==c and r['stage']=='factorial' and r['scope']==scope and condition in r['path']]
   assert len(rs)==1
   factorial.append(dict(system=c,condition=condition,scope=scope,**{m:number(rs[0][m]) for m in metrics}))
 f=read(root/'factorial/b1_r1'/('seed'+seed0)/'conditional_forks.csv');group={}
 for r in f:
  assert r['valid']=='true'
  group.setdefault(int(r['event']),{})[(int(r['boundary_input']),int(r['history_replay']))]=r
 expected=200//sel['multiplier']-1;assert len(group)==expected
 for event,g in group.items():
  assert set(g)=={(0,0),(1,0),(0,1),(1,1)}
  for (b,h),r in g.items():events.append(dict(system=c,event=event,boundary_input=b,history_replay=h,**{m:number(r[m]) for m in ['segment_marginal_w1','spread','crps']}))
 for m in ['segment_marginal_w1','crps']:
  for name,fn in [('full_minus_neither',lambda v:v[1,1]-v[0,0]),('full_minus_boundary',lambda v:v[1,1]-v[1,0]),('full_minus_replay',lambda v:v[1,1]-v[0,1]),('interaction',lambda v:v[1,1]-v[1,0]-v[0,1]+v[0,0])]:
   v=[fn({k:number(r[m]) for k,r in g.items()}) for g in group.values()]
   contrasts.append(dict(system=c,metric=m,contrast=name,n_events=expected,**stats(v)))
 for stage,policies in [('recipient',['random']),('history_source',['recent','training'])]:
  for policy in policies:
   for scope in ['own','returned']:
    rs=[r for r in R if r['system']==c and r['stage']==stage and r['scope']==scope and r['path'].split('/')[1]==policy]
    assert len(rs)==3 and all(r['valid']=='true' for r in rs)
    row=dict(system=c,stage=stage,policy=policy,scope=scope,n_assignment_seeds=3)
    for m in metrics:
     for key,v in stats([number(r[m]) for r in rs]).items():row[m+'_'+key]=v
    controls.append(row)
 reference={int(r['lag']):r for r in read(root/'dynamics_calibration/reference_summary.csv') if int(r['n_members'])==300}
 for run in sorted((root/'test').glob('*/*/segment_dynamics.csv')):
  groups={}
  for r in read(run):groups.setdefault((r['scope'],int(r['lag'])),[]).append(r)
  for (scope,lag),rs in groups.items():
   valid=[r for r in rs if r['status']=='computed' and math.isfinite(number(r['value']))]
   all_valid=len(valid)==len(rs)
   rr=reference[lag]
   dynamics.append(dict(system=c,policy=run.parent.parent.name,seed=run.parent.name,scope=scope,lag_steps=lag,
    n_segments=len(rs),n_computed=len(valid),n_unavailable=len(rs)-len(valid),
    mean=statistics.mean(number(r['value']) for r in rs) if all_valid else math.nan,
    q95_exceedance_fraction=statistics.mean(number(r['value'])>number(rr['q95']) for r in rs) if all_valid else math.nan,
    reference_median=number(rr['median']),reference_q05=number(rr['q05']),reference_q95=number(rr['q95']),
    shuffled_reference_median=number(rr['shuffled_median'])))
 # History length includes complete settings only, all original settings remain required.
 for r in R:
  if r['system']==c and r['stage']=='history_length':
   path=root/r['path'];m=tomllib.loads((path/'complete.toml').read_text());tt=read(path/'timing.csv')
   length.append(dict(system=c,scope=r['scope'],steps=m['history_steps'] if 'history_steps' in m else int(r['path'].split('/')[1][5:]),
    operation_minutes=sum(number(x['rollout_seconds']) for x in tt)/60,execution_threads=m.get('execution_threads',2),**{k:number(r[k]) for k in metrics}))
 checks.append(dict(system=c,paired_initialization=True,full_factorial_primary_score_csv_match=True,n_conditional_events=expected,
  k=sel['k'],multiplier=sel['multiplier'],n_corrected_BO_configurations=12))
# Long series and exact original200-base score prefix (time columns are deliberately excluded).
root=E/'cases/duffing'
for policy,short in [('full','resync'),('none','no_correction')]:
 path=root/'long'/policy/('seed'+seed0)
 for scope in ['own','effective']:
  for stem,n in [('base_windows',200),('distribution_windows',20)]:
   src=root/'test'/short/('seed0' if short=='no_correction' else 'seed'+seed0)/(scope+'_'+stem+'.csv')
   a=read(src);b=read(path/(scope+'_'+stem+'.csv'))
   assert a==b[:n],(policy,scope,stem,'long prefix mismatch')
 for scope in ['own','effective']:
  b=read(path/(scope+'_base_windows.csv'));d=read(path/(scope+'_distribution_windows.csv'));t=read(path/'timing.csv')
  assert len(b)==1000 and len(d)==100
  for lo,hi in [(1,1000)]+[(x,x+199) for x in range(1,1001,200)]:
   bb=[r for r in b if lo<=int(r['base_index'])<=hi];dd=[r for r in d if lo<=int(r['stop_base'])<=hi];tt=[r for r in t if lo<=int(r['stop_base'])<=hi]
   long.append(dict(system='duffing',policy=policy,scope=scope,start_base=lo,stop_base=hi,w1=statistics.mean(number(r['w1']) for r in dd),
    **{m:statistics.mean(number(r[m]) for r in bb) for m in ['spread','spread_loss','crps','coverage90']},
    operation_hours=sum(number(r['rollout_seconds']) for r in tt)/3600))
write('primary.csv',primary);write('primary_seeds.csv',byseed);write('factorial.csv',factorial);write('fork_events.csv',events);write('fork_contrasts.csv',contrasts)
write('controls.csv',controls);write('dynamics.csv',dynamics);write('long_blocks.csv',long);write('history_length.csv',length);write('verification.csv',checks)
(P/'analysis_summary.json').write_text(json.dumps(dict(primary=primary,controls=controls,fork_contrasts=contrasts,
 complete_primary_cases=5,long_exact_200_base_prefix=True,run_level_confidence_intervals_available=False,independent_replication_pending=True),indent=2)+'\n')
print(json.dumps(dict(primary_rows=len(primary),conditional_event_rows=len(events),dynamics_rows=len(dynamics),long_prefix_exact=True)))
