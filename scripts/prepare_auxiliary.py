"""Export existing auxiliary evidence for the appendix; no model/score recomputation."""
from pathlib import Path
import csv,tomllib,hashlib,json,math,statistics
R=Path(__file__).resolve().parents[1];P=R/'data/evidence';O=R/'build/auxiliary';O.mkdir(parents=True,exist_ok=True)
inputs={}
def read(p):
 inputs[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
 with p.open() as f:return list(csv.DictReader(f))
seeds=read(P/'tables/primary_seeds.csv');flags=read(P/'base_window_flags.csv');rows=[];refs=[]
for c in ['duffing','cdv','ks200','rp20','thomas16']:
 p=P/'evidence/inputs'/c/'reference.toml';inputs[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest();m=tomllib.loads(p.read_text())
 if 'effective_dimension' in m.get('summaries',{}):ref=m['summaries']['effective_dimension']['median']
 else:
  p=P/'auxiliary_reference'/c/'dimension_reference.toml';inputs[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest();ref=tomllib.loads(p.read_text())['median']
 refs.append({'system':c,'reference_dimension':ref})
 for r in seeds:
  if r['system']!=c or r['stage']!='test':continue
  is_none='no_correction' in r['path']
  if is_none and r['scope']!='own':continue
  group='none' if is_none else r['scope']
  ff=[v for v in flags if v['system']==c and v['path']==r['path'] and v['scope']==r['scope']];assert len(ff)==1;f=ff[0]
  assert float(f['mean_nonfinite_fraction'])==0
  vals={'coverage50':100*float(r['coverage50']),'coverage90':100*float(r['coverage90']),'coverage90_absdev':100*float(r['coverage90_absdev']),'dimension_ratio':float(r['effective_dimension'])/ref,'constant_fraction':100*float(f['mean_constant_fraction']),'eligible_members':float(r['mean_eligible_members'])}
  assert math.isclose(vals['eligible_members'],300*(1-float(f['mean_constant_fraction'])),abs_tol=1e-10)
  for metric,value in vals.items():rows.append({'system':c,'group':group,'source_path':r['path'],'metric':metric,'value':value})
for name,rr in [('plot_values.csv',rows),('dimension_references.csv',refs)]:
 with (O/name).open('w') as f:w=csv.DictWriter(f,fieldnames=rr[0].keys());w.writeheader();w.writerows(rr)
(O/'evidence_manifest.json').write_text(json.dumps({'source_files':inputs,'n_records':len(rows),'new_rollouts':False,'new_metric_estimates':False,'coverage50_coordinate_MAD_available':False,'undefined_dimension_values_retained':True},indent=2)+'\n')
print('Prepared',len(rows),'existing metric rows and five dimension references')
D=R/'build/generated';D.mkdir(parents=True,exist_ok=True)
titles=[('coverage50','50\\% coverage'),('coverage90','90\\% coverage'),('coverage90_absdev','90\\% coordinate MAD'),('dimension_ratio','Correlation-based dimension'),('constant_fraction','Near-constant members'),('eligible_members','Members eligible for correlation')]
t=r'\begin{resyncAppendixFigure}\centering'+'\n'+r'{\scriptsize\textcolor[HTML]{727C83}{$\times$} No correction\quad\textcolor{resyncBase}{$\bullet$} Member-generated\quad\textcolor{resyncCorrected}{$\blacklozenge$} After donor replacement}\par\vspace{3pt}'+'\n'+r'{\setlength{\resyncFigureWidth}{\linewidth}'+'\n'
for i,(stem,title) in enumerate(titles):
 t+=r'\begin{minipage}{.49\linewidth}\centering{\scriptsize\bfseries '+title+r'}\par\resyncPanel{'+chr(97+i)+r'}{}{figures/auxiliary_20261209/'+stem+r'.pdf}\end{minipage}'+'\n'
 if i%2:t+=r'\par\vspace{4pt}'+'\n'
t+='}\n'+r'\caption{Auxiliary population diagnostics for the primary tests. Points show means over base windows; Resync bars span the three assignment-seed means, while no correction uses the paired autonomous continuation. Dashed lines mark 50\% or 90\% nominal inclusion, zero coordinate MAD, the calibration median for normalized dimension, zero near-constant members, or 300 eligible members. NA denotes an undefined full-population dimension, not zero; prescribed undefined windows are not discarded. Eligible-member counts support interpretation of NA values. Calibration dimension references match window length, 300 members and 64 sampled times, including the separately computed QG and Thomas references. These assignment-seed ranges describe conditional variability, not independent-run confidence intervals.}\label{fig:auxiliary-population}'+'\n'+r'\end{resyncAppendixFigure}'+'\n'
(D/'auxiliary_population_figure.tex').write_text(t)
