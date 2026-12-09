"""Build the current Physica D manuscript; optionally regenerate every active scientific graphic."""
from pathlib import Path
import argparse,shutil,subprocess,re,sys
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--redraw',action='store_true');args=p.parse_args()
def run(cmd,cwd=R):subprocess.run([str(x) for x in cmd],cwd=cwd,check=True)
run([sys.executable,R/'scripts/reproduce_tables.py'])
run([sys.executable,R/'scripts/prepare_auxiliary.py'])
work=R/'build/paper'
if work.exists():shutil.rmtree(work)
shutil.copytree(R/'paper',work)
# Reaggregation verifies numerical evidence; preserve the current manuscript captions and layouts.
if args.redraw:
 run(['julia','--project='+str(R),'--startup-file=no',R/'figures/render.jl',R/'build/evidence',work/'figures/panels',R/'data/snapshots'])
 run(['julia','--project='+str(R),'--startup-file=no',R/'figures/render_components.jl',R/'data/evidence',work/'figures/component_time_20261208','--policies'])
 run(['julia','--project='+str(R),'--startup-file=no',R/'figures/render_time_summary.jl',R/'data/evidence',work/'figures/appendix_time_summary_20261208'])
 run(['julia','--project='+str(R),'--startup-file=no',R/'figures/render_lstm.jl',R/'data/lstm_example',work/'figures/lstm_random_20261208'])
 run(['julia','--project='+str(R),'--startup-file=no',R/'figures/render_auxiliary.jl',R/'data/auxiliary',work/'figures/auxiliary_20261209'])
 render=R/'build/concept_render';render.mkdir(exist_ok=True)
 shutil.copytree(R/'figures',render/'figures',dirs_exist_ok=True)
 run(['julia','--project='+str(R),'--startup-file=no',render/'figures/concept/draw.jl'],render)
 run(['pdflatex','-interaction=nonstopmode','-halt-on-error','figures/concept.tex'],render)
 shutil.copy2(render/'concept.pdf',work/'figures/concept.pdf')
for cmd in [['pdflatex','-interaction=nonstopmode','-halt-on-error','manuscript.tex'],['bibtex','manuscript'],['pdflatex','-interaction=nonstopmode','-halt-on-error','manuscript.tex'],['pdflatex','-interaction=nonstopmode','-halt-on-error','manuscript.tex']]:run(cmd,work)
log=(work/'manuscript.log').read_text(errors='replace')
assert not re.search(r'Overfull|Undefined control sequence|undefined references|Citation .* undefined|Missing character|LaTeX Error|multiply-defined labels|destination with (?:the )?same identifier',log)
print('Built:',work/'manuscript.pdf')
