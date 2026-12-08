"""Maintainer-only: bind versioned code, paper and compact evidence to content hashes."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parents[1]
files={}
for p in sorted(R.rglob('*')):
 rel=p.relative_to(R)
 if not p.is_file() or any(s in ['.git','build','runs','artifacts','__pycache__'] for s in rel.parts) or str(rel)=='provenance/files.json':continue
 files[str(rel)]=hashlib.sha256(p.read_bytes()).hexdigest()
(R/'provenance/files.json').write_text(json.dumps(files,indent=2)+'\n')
# Runtime receipt identifies the portable implementation, separately from original source hashes.
source={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['experiments','kernels','src'] for p in sorted((R/folder).rglob('*.jl'))}
(R/'configs/source_hashes.json').write_text(json.dumps(source,indent=2)+'\n')
files['configs/source_hashes.json']=hashlib.sha256((R/'configs/source_hashes.json').read_bytes()).hexdigest()
(R/'provenance/files.json').write_text(json.dumps(files,indent=2)+'\n')
print('Frozen',len(files),'curated reproduction files')
