"""Reaggregate frozen diagnostics and optionally redraw their standalone report."""
from pathlib import Path
import argparse, csv, math, re, shutil, subprocess, sys
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--redraw',action='store_true');p.add_argument('--tables-only',action='store_true');args=p.parse_args()
def run(cmd,cwd=R):subprocess.run([str(x) for x in cmd],cwd=cwd,check=True)
run([sys.executable,R/'scripts/analysis/analyze_numerical.py'])
derived=R/'build/numerical_verification/derived'
for path in (R/'data/numerical_verification/derived').glob('*.csv'):
    with path.open() as f:expected=list(csv.DictReader(f))
    with (derived/path.name).open() as f:actual=list(csv.DictReader(f))
    assert len(expected)==len(actual),path.name
    for a,b in zip(expected,actual):
        assert a.keys()==b.keys(),path.name
        for key in a:
            if a[key]==b[key]:continue
            x,y=float(a[key]),float(b[key])
            assert (math.isnan(x) and math.isnan(y)) or math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-14),(path.name,key,x,y)
print('All derived numerical-verification CSV values reproduced.')
if args.tables_only:raise SystemExit(0)
work=R/'build/numerical_verification/report';work.mkdir(parents=True,exist_ok=True)
source=R/'docs/numerical_verification';shutil.copy2(source/'analysis.tex',work/'analysis.tex')
if args.redraw:
    run(['julia',f'--project={R}','--startup-file=no',R/'figures/render_numerical.jl',derived,work])
else:
    for name in ['short_ratio','long_distribution','long_means','KS_spatial']:shutil.copy2(source/(name+'.pdf'),work/(name+'.pdf'))
for _ in range(2):run(['pdflatex','-interaction=nonstopmode','-halt-on-error','analysis.tex'],work)
log=(work/'analysis.log').read_text(errors='replace')
assert not re.search(r'Overfull|undefined references|Undefined control sequence|LaTeX Error|Missing character',log)
print('Reproduced numerical report:',work/'analysis.pdf')
