"""Generate manuscript tables/panel assemblies from verified random-donor evidence."""
from pathlib import Path
import csv,statistics,math,tomllib,json
R=Path(__file__).resolve().parents[1];P=R/'build/evidence';D=R/'build/generated';D.mkdir(exist_ok=True)
C=['duffing','cdv','ks200','rp20','thomas16']
active=json.loads((R/'configs/paper.json').read_text())
S=R/'data/snapshots'
snapshot_times={tomllib.loads((S/c/'complete.toml').read_text()).get('snapshot_base_time',39.5) for c in C}
assert len(snapshot_times)==1, 'Mixed snapshot times are not permitted'
snapshot_time=next(iter(snapshot_times))
snapshot_phrase='the end of base interval 200' if snapshot_time==200 else 'the midpoint of base interval 40'
assert snapshot_time in [39.5,200]
if snapshot_time==200 and active.get('execution_status')!='snapshot200_complete_results_integrated':
 active['execution_status']='snapshot200_complete_results_integrated'
 (R/'configs/paper.json').write_text(json.dumps(active,indent=2)+'\n')

N={'duffing':'Duffing','cdv':'CDV','ks200':'KS','rp20':'QG','thomas16':'Thomas'}
ROW=N.copy()
def read(name):return list(csv.DictReader((P/'tables'/name).open()))
def only(rows,**kw):return next(r for r in rows if all(r[k]==str(v) for k,v in kw.items()))
def f(x,d=3):
 x=float(x);return f'{x:.{d}f}' if math.isfinite(x) else '--'
def g(x):
 x=float(x);return f'{x:.3g}' if math.isfinite(x) else '--'
def interval(r,m,d=3):return f"{f(r[m+'_mean'],d)} [{f(r[m+'_minimum'],d)}, {f(r[m+'_maximum'],d)}]"
def table(file,caption,label,headers,rows,spec=None,size='small'):
 spec=spec or 'l'+'r'*(len(headers)-1)
 txt='\\begin{table}[!htbp]\n\\caption{'+caption+'}\\label{'+label+'}\n\\centering\\'+size+'\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{'+spec+'}\\toprule\n'
 headers=[r'\shortstack{'+h.rsplit(' ',1)[0]+r'\\'+h.rsplit(' ',1)[1]+'}' if len(h)>12 and ' ' in h and h.rsplit(' ',1)[0].count('$')%2==0 else h for h in headers]
 txt+=' & '.join(headers)+r'\\\midrule'+'\n'+'\n'.join(' & '.join(map(str,row))+r'\\' for row in rows)+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n'
 (D/file).write_text(txt)
def dimension_reference(c):
 ref=tomllib.loads((P/'evidence/inputs'/c/'reference.toml').read_text())
 if 'summaries' in ref:return ref['summaries']['effective_dimension']['median']
 f=P/'auxiliary_reference'/c/'dimension_reference.toml'
 return tomllib.loads(f.read_text())['median'] if f.exists() else math.nan
A=read('primary.csv');F=read('factorial.csv');K=read('controls.csv');V=read('fork_contrasts.csv');DY=read('dynamics.csv');L=read('long_blocks.csv')
rows=[];selected=[]
training=[]
for c in C:
 cfg=tomllib.loads((P/'evidence/inputs'/c/'config.toml').read_text())['esn']
 training.append([N[c],cfg['res_size'],g(cfg['radius']),g(cfg['leak']),g(cfg['input_scaling']),g(cfg['bias_scaling']),g(cfg['ridge']),r'\texttt{'+cfg['readout']+'}'])
table('training_table.tex','Retained ESN presets. Sparse reservoirs use recorded mean degree 6 and a 500-sample training washout. Readout-transform identifiers refer to the exported implementation; the trained models and training-derived scales are reused unchanged. These presets are not a claim of optimal model capacity.','tab:training',['System','Nodes',r'$\rho$','Leak','Input','Bias','Ridge','Readout'],training,spec='lrrrrrrl',size='scriptsize')

for c in C:
 sel=tomllib.loads((P/'evidence/cases'/c/'selection.toml').read_text())
 selected.append([N[c],sel['k'],sel['multiplier'],f(sel['w1']),f(sel['spread_loss']),f(sel['score'])])
 for pol,name in [('no_correction','No correction'),('resync','Resync')]:
  r=only(A,system=c,scope='returned',policy=pol);rows.append([N[c] if pol=='no_correction' else '',name,f(r['w1_mean']),f(r['spread_mean']),f(r['crps_mean'],4)])
table('primary_table.tex','Returned-population test means over $200\\tau_0$. Resync values average the three fixed assignment seeds; no correction is deterministic for the same operating ensemble and initial condition. Figure~\\ref{fig:timeline} shows assignment-seed ranges, which are not independent-run confidence intervals.','tab:primary',['System','Policy','W1','$S$','CRPS'],rows,spec='llrrr')
table('selection_table.tex','Random-donor validation selection. Each corrected configuration is evaluated at two origins and three assignment seeds. Twelve configurations are observed from the 21-point grid; no correction is also a final selection candidate.','tab:selection',['System','$K$','$m$','$L_W$','$L_S$','Minimax'],selected)
rows=[]
for c in C:
 for scope,name in [('own','Own'),('returned','Returned')]:
  r=only(A,system=c,scope=scope,policy='resync');rows.append([N[c] if scope=='own' else '',name,interval(r,'w1'),interval(r,'spread'),interval(r,'crps',4)])
table('own_returned_table.tex','Own and returned outcomes: mean [minimum, maximum] across the three assignment seeds. Own candidates precede current-segment record replacement but include earlier state/input corrections. This variability is conditional on one trained pool and physical start per system.','tab:own-returned',['System','Record','W1','$S$','CRPS'],rows,spec='llrrr',size='scriptsize')
rows=[]
for c in C:
 for pol,name in [('no_correction','No correction'),('resync','Resync')]:
  r=only(A,system=c,scope='returned',policy=pol);clim=list(csv.DictReader((P/'climatology'/c/'climatology.csv').open()))[:200]
  cc=statistics.mean(float(x['calibration_cdf_crps']) for x in clim);iid=statistics.mean(float(x['expected_iid300_crps']) for x in clim)
  rows.append([N[c] if pol=='no_correction' else '',name,f(r['crps_mean'],4),f(cc,4) if pol=='no_correction' else '',f(iid,4) if pol=='no_correction' else '',f(100*(float(r['crps_mean'])/cc-1),2)])
table('climatology_table.tex','Matched-time CRPS against the fixed calibration CDF. The iid-300 column gives the expected score for 300 independent draws from that CDF; it is a reference, not a correction for correlated Resync members. The final column is percentage excess over calibration-CDF CRPS; negative is lower. These comparisons do not establish forecast skill conditional on the initial state.','tab:climatology',['System','Policy','CRPS','CDF','iid-300','Excess (\\%)'],rows,spec='llrrrr',size='scriptsize')
rows=[]
for c in C:
 for cond in ['b0_r0','b1_r0','b0_r1','b1_r1']:
  a=only(F,system=c,scope='own',condition=cond);b=only(F,system=c,scope='returned',condition=cond)
  rows.append([N[c] if cond=='b0_r0' else '',{'b0_r0':'Neither','b1_r0':'Boundary','b0_r1':'Replay','b1_r1':'Resync'}[cond]]+[f(r[k],4 if k=='crps' else 3) for r in [a,b] for k in ['w1','spread','crps']])
table('factorial_table.tex','Full-horizon factorial outcomes for the first assignment seed. Current returned-record replacement is common to all four conditions. Neither applies no state/input correction, so its own output matches no correction; its returned output includes replacement and differs from that baseline.','tab:factorial',['System','Condition','Own W1','Own $S$','Own CRPS','Ret. W1','Ret. $S$','Ret. CRPS'],rows,spec='llrrrrrr',size='scriptsize')
for metric,stem,label in [('segment_marginal_w1','w1','W1'),('crps','crps','CRPS')]:
 rows=[]
 for c in C:
  row=[N[c]]
  for contrast in ['full_minus_neither','full_minus_boundary','full_minus_replay','interaction']:
   r=only(V,system=c,metric=metric,contrast=contrast);row.append(r'\shortstack{'+g(r['mean'])+r'\\{}['+g(r['q25'])+', '+g(r['q75'])+']}')
  rows.append(row)
 table('event_'+stem+'_table.tex','Paired next-own-segment '+label+' contrasts: mean [25th, 75th percentile] across events. Columns subtract the named branch from Resync; interaction is $Y_{11}-Y_{10}-Y_{01}+Y_{00}$. There are 199 dependent events per system, except Thomas with 49. Event quantiles are not run-level uncertainty intervals.','tab:event-'+stem,['System','Full $-$ neither','Full $-$ boundary','Full $-$ replay','Interaction'],rows,spec='lrrrr',size='scriptsize')
rows=[];sources=[]
for c in C:
 b=only(A,system=c,scope='returned',policy='resync');r=only(K,system=c,scope='returned',stage='recipient',policy='random')
 bo=only(A,system=c,scope='own',policy='resync');ro=only(K,system=c,scope='own',stage='recipient',policy='random')
 rows.append([N[c],f(b['w1_mean']),f(r['w1_mean']),f(bo['w1_mean']),f(ro['w1_mean']),f(b['crps_mean'],4),f(r['crps_mean'],4)])
 a=only(K,system=c,scope='own',stage='history_source',policy='recent');b=only(K,system=c,scope='own',stage='history_source',policy='training')
 sources.append([N[c]]+[f(x[k+'_mean'],4 if k=='crps' else 3) for k in ['w1','spread','crps'] for x in [a,b]])
table('recipient_table.tex','Recipient-rule control means over three fixed seeds, at the same selected correction fraction and interval; donors are random in both rules. Targeted denotes the feature-centroid rule. These are complete policy comparisons, without separate retuning of the random-recipient policy.','tab:recipient',['System','Ret. target W1','Ret. random W1','Own target W1','Own random W1','Ret. target CRPS','Ret. random CRPS'],rows,spec='lrrrrrr',size='scriptsize')
table('source_table.tex','History-source control means over three seeds. Both policies use $L=\\tau_0$, source-consistent boundary inputs and no current-record replacement, so own and returned records coincide. Training windows are not phase- or regime-matched to the peer; this compares specified policies rather than intrinsic source quality.','tab:source',['System','Peer W1','Train W1','Peer $S$','Train $S$','Peer CRPS','Train CRPS'],sources,spec='lrrrrrr',size='scriptsize')
rows=[]
for c in C:
 lags=sorted({int(r['lag_steps']) for r in DY if r['system']==c})
 for lag in lags:
  b=only(DY,system=c,policy='no_correction',scope='returned',lag_steps=lag)
  a=[r for r in DY if r['system']==c and r['policy']=='resync' and r['scope']=='own' and int(r['lag_steps'])==lag]
  d=[r for r in DY if r['system']==c and r['policy']=='resync' and r['scope']=='returned' and int(r['lag_steps'])==lag]
  assert all(int(x['n_unavailable'])==0 for x in a+d)
  rows.append([N[c] if lag==0 else '',str(lag),f(b['mean']),f(statistics.mean(float(x['mean']) for x in a)),f(statistics.mean(float(x['mean']) for x in d)),f(b['reference_median']),f(b['reference_q95']),f(statistics.mean(float(x['q95_exceedance_fraction']) for x in d),2)])
table('dynamics_table.tex','Within-segment sliced-W1 means. Lag zero compares joint states; positive lags compare ordered state pairs. Resync averages three assignment seeds. Reference median and 95th percentile describe 32 check ensembles, not effect confidence intervals. The last column is the mean fraction of returned segments exceeding the reference 95th percentile. All prescribed distances were computed; no unavailable segments were omitted.','tab:dynamics',['System','Lag (steps)','No corr.','Own','Returned','Ref. median','Ref. 95\\%','Exceedance'],rows,spec='lrrrrrrr',size='scriptsize')
rows=[]
for c in C:
 for j,(pol,scope,name) in enumerate([('no_correction','returned','No correction'),('resync','own','Resync own'),('resync','returned','Resync returned')]):
  r=only(A,system=c,scope=scope,policy=pol)
  rows.append([N[c] if j==0 else '',name,f(100*float(r['coverage90_mean']),2),f(100*float(r['coverage90_absdev_mean']),2),g(r['effective_dimension_mean']),g(dimension_reference(c)),f(r['mean_eligible_members_mean'],2)])
table('coverage_table.tex','Marginal 90\\% coverage, coordinate-wise absolute deviation from nominal (percentage points), and correlation-based effective dimension. Undefined full-population dimension is shown as --; eligible counts are not independent-member counts. Policy values average the fixed assignment seeds; Ref. gives the matching-base-window calibration median.','tab:coverage',['System','Record','Coverage (\\%)','MAD (pp)','$N_{\\rm eff}$','Ref. $N_{\\rm eff}$','Eligible'],rows,spec='llrrrrr',size='scriptsize')
rows=[]
for b in [(1,1000),(1,200),(201,400),(401,600),(601,800),(801,1000)]:
 for policy in ['none','full']:
  r=only(L,scope='effective',policy=policy,start_base=b[0],stop_base=b[1])
  rows.append([f'{b[0]}--{b[1]}' if policy=='none' else '', 'No correction' if policy=='none' else 'Resync',f(r['w1']),f(r['spread']),f(r['crps'],4),f(r['operation_hours'],3)])
table('long_table.tex','Duffing continuation: returned-population block means and recorded operational time. The first 200-base score CSV rows reproduce the main first-seed test exactly. Logged generation/correction time excludes loading, score evaluation and branch analysis; measurements are not isolated hardware benchmarks.','tab:long',['Base intervals','Policy','W1','$S$','CRPS','Time (h)'],rows,spec='llrrrr',size='scriptsize')
# General vector-panel assemblies. All panel lettering remains in LaTeX.
def grid(file,prefix,columns,stems,caption,label,widths=None,right='.10'):
 n=len(columns);roww=.10;pw=(.98-roww)/n
 txt='\\begin{figure}[!htbp]\n\\centering\n{\\setlength{\\resyncFigureWidth}{\\linewidth}\\setlength{\\tabcolsep}{.2pt}\n\\renewcommand{\\resyncPanelDrop}{.04}\\renewcommand{\\resyncPanelRight}{'+right+'}\n\\begin{tabular}{@{}'+'c'*(n+1)+'@{}}\n'
 txt+=' & '+' & '.join('\\resyncAxisHeader{'+f'{pw:.4f}'+r'\resyncFigureWidth}{'+t+'}' for t in columns)+r'\\[1pt]'+'\n'
 letter=0
 for c in C:
  cells=['\\parbox[c]{.09\\resyncFigureWidth}{\\raggedleft\\scriptsize\\bfseries '+ROW[c]+'}\\hspace{.01\\resyncFigureWidth}']
  for stem in stems:
   cells.append('\\resyncPanel['+f'{pw:.4f}'+r'\resyncFigureWidth]{'+chr(97+letter)+'}{}{versions/physicad/figures/random_only/'+prefix+'_'+c+'_'+stem+'.pdf}');letter+=1
  txt+=' & '.join(cells)+r'\\[1pt]'+'\n'
 txt+='\\end{tabular}}\n'+caption+'\n\\end{figure}\n' if False else '\\end{tabular}}\n\\caption{'+caption+'}\\label{'+label+'}\n\\end{figure}\n'
 (D/file).write_text(txt)
grid('timeline_figure.tex','timeline',['Marginal W1','Spread $S$','CRPS'],['w1','spread','crps'],
 'Returned-ensemble test curves. Rust is no correction; teal is the Resync mean and shading is the observed range of three assignment seeds, conditional on one trained ensemble and initial condition. Gray lines mark the spread reference (dashed) or calibration-CDF CRPS (dotted). W1 uses ten-base windows; spread and CRPS use base windows. Axes are linear and start at zero; no smoothing is applied.','fig:timeline')
def compact(file,stems,titles,caption,label):
 n=len(stems);w=.98/n
 txt=r'\begin{figure}[!htbp]\centering'+'\n'+r'{\setlength{\resyncFigureWidth}{\linewidth}\renewcommand{\resyncPanelRight}{.12}\renewcommand{\resyncPanelDrop}{.04}'+'\n'
 if label=='fig:mechanism':
  txt+=r'{\scriptsize\textcolor[HTML]{8E6B9E}{$\bullet$} Add replay to boundary input only\quad\textcolor[HTML]{D39B3F}{$\blacklozenge$} Add boundary input to replay only}\par\vspace{3pt}'+'\n'
 if label=='fig:recipient-detail':
  txt+=r'{\scriptsize\textcolor{resyncBase}{$\bullet$} Own\quad\textcolor{resyncCorrected}{$\blacklozenge$} Returned}\par\vspace{3pt}'+'\n'
 for i,(stem,title) in enumerate(zip(stems,titles)):
  txt+=r'\begin{minipage}{'+f'{w:.4f}'+r'\linewidth}\centering'+r'{\scriptsize\bfseries '+title+r'}\par'+r'\resyncPanel{'+chr(97+i)+r'}{}{versions/physicad/figures/random_only/'+stem+r'.pdf}\end{minipage}'+'\n'
 txt+='}\n'+r'\caption{'+caption+r'}\label{'+label+'}\n'+r'\end{figure}'+'\n'
 (D/file).write_text(txt)
compact('mechanism_figure.tex',['mechanism_summary_repeated','mechanism_summary_fork'],['Repeated policies','Matched events'],
 'Incremental effects on own W1. Purple circles add replay to boundary input alone; gold diamonds add boundary input to replay alone. Negative changes favor Resync. Left: percentage changes in whole-horizon scores. Right: mean event-wise paired percentage changes, with event interquartile ranges. These are different estimands; event ranges do not quantify independent-run uncertainty. Absolute outcomes are in Figs.~\\ref{fig:factorial-detail} and~\\ref{fig:event-detail}.','fig:mechanism')
# One system per row; state-space snapshots and aligned correction-allocation views.
txt=r'\begin{figure}[!htbp]\centering'+'\n'+r'{\setlength{\resyncFigureWidth}{\linewidth}\setlength{\tabcolsep}{1.8pt}\begin{tabular}{@{}ccccc@{}}'+'\n'
widths=[.28,.28,.1625,.08125]
headers=['No correction','Resync','History',r'\shortstack{Events\\(\%)}']
txt+=r' & \multicolumn{2}{c}{\scriptsize\bfseries Population snapshot} & \multicolumn{2}{c}{\scriptsize\bfseries Correction allocation}\\[2pt]'+'\n'
txt+=' & '+' & '.join(r'\resyncAxisHeader{'+str(w)+r'\resyncFigureWidth}{'+h+'}' for w,h in zip(widths,headers))+r'\\[2pt]'+'\n'
for i,c in enumerate(C):
 cells=[r'\parbox[c]{.15\resyncFigureWidth}{\raggedleft\scriptsize\bfseries '+ROW[c]+r'}\hspace{.01\resyncFigureWidth}']
 for j,(prefix,stem,w,right,drop) in enumerate([('snapshot','no_correction',.28,'.13','.04'),('snapshot','resync',.28,'.13','.04'),('allocation','schedule',.1625,'.18','.08'),('allocation','counts',.08125,'.08','.16')]):
  cells.append(r'{\renewcommand{\resyncPanelRight}{'+right+r'}\renewcommand{\resyncPanelDrop}{'+drop+r'}\resyncPanel['+str(w)+r'\resyncFigureWidth]{'+chr(97+4*i+j)+r'}{}{versions/physicad/figures/random_only/'+prefix+'_'+c+'_'+stem+r'.pdf}}')
 txt+=' & '.join(cells)+r'\\[2pt]'+'\n'
txt+=r'\end{tabular}}'+'\n'+r'\caption{Population snapshots and correction allocation, one system per row. The first two columns show all 300 members at the midpoint of base interval 40, under no correction (rust) and Resync (teal), with shared linear axes within each system. Resync includes current-segment donor replacement. Detail insets enlarge all Resync and calibration points while the main axes remain shared. Gray points are calibration states; a black cross marks matched truth. KS shows spatial RMS amplitude and spatial-derivative RMS. The last columns share fixed model-slot coordinates: the heatmap horizontal axis is base interval, rust marks corrected segments, a dotted guide marks the snapshot time, and horizontal teal bars give each slot\textquotesingle s selection frequency. Slots are not sorted. Each event selects $K$ models; Thomas has 50 events at $4\tau_0$ and the others 200 at $\tau_0$, all over $200\tau_0$. Snapshots are exact verified prefixes of the first-seed completed tests; selection frequency is not a failure label.}\label{fig:allocation}'+'\n'+r'\end{figure}'+'\n'
txt=txt.replace('the midpoint of base interval 40',snapshot_phrase)
(D/'allocation_figure.tex').write_text(txt)
grid('factorial_detail_figure.tex','factorial',['W1','Spread $S$','CRPS'],['w1','spread','crps'],
 'Full-horizon component controls at the first assignment seed. Circles (rust) denote own output; diamonds (teal) denote returned output. Dotted vertical lines mark the uncorrected outcome. Neither, Input, Replay and Resync denote $(b,r)=(0,0),(1,0),(0,1),(1,1)$, respectively. Current-record replacement is common to all four component conditions, including Neither; the uncorrected continuation has no replacement. Neither own therefore matches no correction while its returned record can differ. Dashed spread lines mark one; axes are linear.','fig:factorial-detail')
grid('event_detail_figure.tex','event',['Next-own W1 difference','Next-own CRPS difference'],['w1','crps'],
 'Common-parent event contrasts. Points show mean differences; horizontal bars show the 25th--75th event percentiles. The first three contrasts subtract the named condition from full Resync; interaction is $Y_{11}-Y_{10}-Y_{01}+Y_{00}$. Negative values favor Resync in the first three contrasts. There are 199 dependent events per system, except Thomas with 49. No next-segment record replacement enters these own scores. Event quantiles do not describe independent-run uncertainty.','fig:event-detail')
compact('recipient_detail_figure.tex',['recipient_summary_'+m for m in ['w1','spread_loss','crps']],['W1','Spread loss','CRPS'],
 'Recipient selection at the selected correction budget. Points show mean paired percentage changes from random to feature-targeted recipients; bars span the three assignment-seed changes. Rust circles denote own output and teal diamonds returned output. Negative values favor targeting. Spread loss is $L_S$, not raw spread. Both policies use random donors, and random recipients are not separately retuned. Seed ranges are conditional on one trained ensemble and initial condition.','fig:recipient-detail')
compact('source_detail_figure.tex',['source_summary_'+m for m in ['w1','spread_loss','crps']],['W1','Spread loss','CRPS'],
 'Training versus peer histories at $L=\\tau_0$. Points show mean paired percentage changes from peer to training histories; bars span the three assignment seeds. Negative values favor training. Both use source-consistent boundary inputs without record replacement, so own and returned coincide. Training starts are sampled uniformly, separately for each event and recipient, without state, regime or forcing-phase matching. Spread loss is $L_S$. Seed ranges are not independent-run confidence intervals.','fig:source-detail')
# Long-run8 panels, compact two-column costs beneath quality rows.
txt='\\begin{figure}[!htbp]\\centering\n{\\setlength{\\resyncFigureWidth}{\\linewidth}\\setlength{\\tabcolsep}{.2pt}\\renewcommand{\\resyncPanelRight}{.10}\\renewcommand{\\resyncPanelDrop}{.04}\n\\begin{tabular}{@{}ccc@{}}\n'
for j,title in enumerate(['Marginal W1','Spread $S$','CRPS']):txt+=(' & ' if j else '')+'\\resyncAxisHeader{.325\\resyncFigureWidth}{'+title+'}'
txt+=r'\\[-1pt]'+'\n'
for ri,kind in enumerate(['comparison','detail']):
 txt+=' & '.join('\\resyncPanel[.325\\resyncFigureWidth]{'+chr(97+ri*3+j)+'}{}{versions/physicad/figures/random_only/long_'+kind+'_'+m+'.pdf}' for j,m in enumerate(['w1','spread','crps']))+r'\\[-1pt]'+'\n'
txt+='\\end{tabular}\\par\n\\resyncPanel[.48\\resyncFigureWidth]{g}{}{versions/physicad/figures/random_only/long_cost_cumulative.pdf}\\hfill\\resyncPanel[.48\\resyncFigureWidth]{h}{}{versions/physicad/figures/random_only/long_cost_interval.pdf}}\n'
txt+='\\caption{Duffing over 1,000 base intervals. Top row compares no correction (rust) with Resync (teal); middle row resolves Resync variation on separate linear scales. The dotted vertical line marks the original 200-base horizon and the dashed spread line its calibration reference. Bottom panels give recorded generation/correction time, excluding loading, score calculation and fork analysis. The extension uses the original first assignment seed and reproduces its first 200-base scores exactly.}\\label{fig:long}\n\\end{figure}\n'
(D/'long_figure.tex').write_text(txt)
grid('length_figure.tex','length',['W1','Spread $S$','CRPS',r'\shortstack{Recorded operation\\time (min)}'],['w1','spread','crps','operation_minutes'],
 'Replay-length sensitivity and recorded operation time at the selected correction fraction and interval, using the first assignment seed. Horizontal positions are ordered tested categories, not equal physical increments; finite lengths are nearest saved-step values of the listed $L/\\tau_0$ settings. The diamond is full history. All 25 finite settings per system are complete. Timings use six Julia threads and single-threaded BLAS; full history uses the scalar-identical full factorial parent. Clocks exclude loading, score calculation and fork generation and are not isolated hardware benchmarks. These inspected-test curves do not select a new replay length.','fig:length')
# Cost is the fourth column of the same figure; retire the former separate assembly.
(D/'length_cost_figure.tex').unlink(missing_ok=True)
# Two explicit questions: improvement and remaining discrepancy, with the same scores.
grid('dynamics_figure.tex','dynamics',[r'\shortstack{Relative to\\no correction}',r'\shortstack{Relative to\\truth-check median}'],['baseline','reference'],
 'Joint-state and short-lag distances under Resync. Rust circles denote own output and teal diamonds returned output; bars span three assignment seeds. Left divides by the matched no-correction distance: below one means improvement. Right divides by the calibration-check median: one is an empirical benchmark, not exact agreement or a statistical test. State compares simultaneous variables; lag categories compare ordered state pairs. No pair crosses a correction boundary. Axes are linear; right-column scales vary by system. Absolute scores and check quantiles are in Table~\\ref{tab:dynamics}.','fig:dynamics',right='.12')
compact('replication_figure.tex',['replication_'+m for m in ['w1','spread_loss','crps']],['W1','Spread loss','CRPS'],
 'Trained-ensemble and initial-condition checks. Colored markers show the six paired percentage changes per system; shape distinguishes the three trained ensembles and teal/gold distinguish the two initial conditions. Black diamonds are their means; black lines are exploratory 95\\% crossed-bootstrap intervals from independently resampling the two factor labels. All 108 ordered resamples are enumerated. Negative values favor Resync. Factor levels, not members, time windows or iid cells, are resampled; three ensembles and two starts provide limited uncertainty information.','fig:replication')
# Keep appendix illustrations/tables in reading order; do not center them on float pages.
for name in ['dynamics_figure.tex','long_figure.tex','length_figure.tex','factorial_detail_figure.tex','event_detail_figure.tex','recipient_detail_figure.tex','source_detail_figure.tex','replication_figure.tex']:
 p=D/name;t=p.read_text().replace(r'\begin{figure}[!htbp]',r'\begin{resyncAppendixFigure}').replace(r'\end{figure}',r'\end{resyncAppendixFigure}');p.write_text(t)
for name in ['training_table.tex','selection_table.tex','climatology_table.tex','coverage_table.tex','dynamics_table.tex','long_table.tex']:
 p=D/name;t=p.read_text().replace(r'\begin{table}[!htbp]',r'\begin{resyncAppendixTable}').replace(r'\end{table}',r'\end{resyncAppendixTable}');p.write_text(t)
print('Generated manuscript tables and panel assemblies from',P)
