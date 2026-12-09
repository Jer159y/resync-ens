"""Interpret retained generator checks without treating sampling variation as an error floor."""
from pathlib import Path
import csv, json, hashlib, statistics, math, tomllib
import argparse
R=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=R/'data/numerical_verification/raw');parser.add_argument('--out',type=Path,default=R/'build/numerical_verification/derived');args=parser.parse_args()
S=args.source.resolve();O=args.out.resolve();O.mkdir(parents=True,exist_ok=True)

CASES=['duffing','cdv','ks200','rp20','thomas16'];NAMES=['Duffing','CDV','KS','QG','Thomas']
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (O/name).open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
full=read(S/'full_period_distribution_comparisons.csv');result=[]
source_hash=json.loads((R/'data/numerical_verification/source_manifest.json').read_text())['experiments/numerical_verification/generate.jl']['original_sha256']
portable_hash=hashlib.sha256((R/'experiments/numerical_verification/generate.jl').read_bytes()).hexdigest()
for case,name in zip(CASES,NAMES):
    meta=tomllib.loads((S/case/'complete.toml').read_text());assert meta['status']=='complete' and meta['source_sha256'] in [source_hash,portable_hash] and not meta['new_training']
    short=read(S/case/'short_time.csv');ends=[max((r for r in short if int(r['checkpoint'])==c),key=lambda r:int(r['lead_steps'])) for c in [1,2,3]]
    ratios=[float(r['rms_h_h2'])/float(r['rms_h2_h4']) for r in ends if float(r['rms_h2_h4'])>1e-12]
    ratio=statistics.median(ratios) if len(ratios)==3 else math.nan
    def w(left,right='h4',scope='full_200_base'):
        return float(next(r for r in full if r['case']==case and r['left']==left and r['right']==right and r['scope']==scope)['mean_marginal_w1'])
    q=read(S/case/'coordinate_statistics.csv');q=[r for r in q if r['condition']=='h']
    row=dict(case=case,name=name,short_lead_steps=ends[0]['lead_steps'],short_physical_duration=ends[0]['physical_lead'],
        max_endpoint_RMS_h_h2=max(float(r['rms_h_h2']) for r in ends),max_endpoint_RMS_h2_h4=max(float(r['rms_h2_h4']) for r in ends),
        median_endpoint_refinement_ratio=ratio,median_empirical_log2_ratio=math.log2(ratio) if math.isfinite(ratio) else math.nan,
        full_period_W1_h_h4=w('h'),full_period_W1_h2_h4=w('h2'),h4_half_period_W1=w('h4_first_half','h4_last_half','disjoint_100_base_halves'))
    for key in ['mean','variance','lag_covariance']:
        row['RMS_'+key+'_difference_h_h4']=math.sqrt(statistics.mean(float(r[key+'_difference_from_h4'])**2 for r in q))
    result.append(row)
write('summary.csv',result)
write('full_period_comparisons.csv',full)
ks=read(S/'KS_short_spatial_comparisons.csv');ksrows=[]
for left,right in [('h4','N128'),('h4','N256'),('N128','N256'),('h4','dealiased64')]:
    rr=[r for r in ks if r['left']==left and r['right']==right]
    long=[r for r in full if r['case']=='ks200' and r['left']==left and r['right']==right and r['scope']=='full_200_base']
    if not long:long=[r for r in full if r['case']=='ks200' and r['left']==right and r['right']==left and r['scope']=='full_200_base']
    ksrows.append(dict(left=left,right=right,short_endpoint_RMS=rr[-1]['normalized_RMS'],short_max_RMS=max(float(r['normalized_RMS']) for r in rr),full_period_W1=float(long[0]['mean_marginal_w1'])))
write('KS_spatial_summary.csv',ksrows)
nyquist=read(S/'KS_nyquist_component_check.csv');write('KS_nyquist_check.csv',nyquist)
manifest=dict(physical_starts_per_case=1,short_checkpoints_per_same_trajectory=3,base_intervals=200,training_changed=False,
    main_scores_changed=False,half_period_contrast_is_matched_error_floor=False,finest_run_is_exact_truth=False,
    long_time_statistical_convergence_established=False,short_error_normalization='Frozen training-derived population standard deviations',
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    inputs={str(p.relative_to(S)):hashlib.sha256(p.read_bytes()).hexdigest() for p in S.rglob('*') if p.is_file()})
(O/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(result,indent=2,allow_nan=True))
