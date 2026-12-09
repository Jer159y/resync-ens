"""Regenerate physical sensitivities using archived inputs, without training models."""
from pathlib import Path
import argparse, os, subprocess
R=Path(__file__).resolve().parents[1];CASES=['duffing','cdv','ks200','rp20','thomas16']
p=argparse.ArgumentParser();p.add_argument('--case',choices=['all',*CASES],default='all');p.add_argument('--results',type=Path,default=R/'results/numerical_verification');args=p.parse_args()
env=os.environ.copy();env.setdefault('RESYNC_ENS_INPUTS',str(R/'artifacts/inputs'));env['NUMERICAL_REFINEMENT_RESULTS']=str(args.results.resolve());env.setdefault('JULIA_NUM_THREADS','1');env.setdefault('OPENBLAS_NUM_THREADS','1')
def run(script,*argv):subprocess.run(['julia',f'--project={R}','--startup-file=no',str(R/'experiments/numerical_verification'/script),*argv],cwd=R,env=env,check=True)
for case in CASES if args.case=='all' else [args.case]:run('generate.jl',case)
if all((args.results/case/'complete.toml').exists() for case in CASES):
    run('summarize_full.jl');run('summarize_ks_spatial.jl')
    print('Complete physical checks:',args.results)
else:print('Selected case complete. Full-period cross-case postprocessing runs when all five case receipts exist.')
