"""Fetch and validate the public v2 input archive; never download forecast trajectories."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,tarfile,tempfile,shutil,urllib.request
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--output',type=Path,default=R/'artifacts');a=p.parse_args()
spec=json.loads((R/'provenance/artifact.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
with tempfile.TemporaryDirectory(prefix='resync-v2-inputs-') as temp:
 temp=Path(temp)
 if a.archive:archive=a.archive.resolve()
 else:
  url=f"https://github.com/{spec['repository']}/releases/download/{spec['release_tag']}/{spec['name']}"
  req=urllib.request.Request(url,headers={'User-Agent':'resync-ens-reproduction'})
  archive=temp/spec['name']
  with urllib.request.urlopen(req) as response,archive.open('wb') as target:shutil.copyfileobj(response,target,length=8*1024*1024)
 assert archive.stat().st_size==spec['bytes'] and sha(archive)==spec['sha256'],'Archive mismatch; nothing installed'
 dest=a.output.resolve();assert not (dest/'inputs').exists(),'Use a fresh output directory; existing inputs are immutable'
 unpack=temp/'unpacked';unpack.mkdir()
 with tarfile.open(archive,'r:gz') as tar:
  for m in tar.getmembers():
   n=PurePosixPath(m.name)
   assert not n.is_absolute() and '..' not in n.parts and n.parts and n.parts[0]=='inputs' and (m.isfile() or m.isdir()),'Unsafe archive entry'
  tar.extractall(unpack,filter='data')
 manifest=json.loads((R/'provenance/inputs_manifest.json').read_text())
 for n,v in manifest.items():
  f=unpack/'inputs'/n;assert f.is_file() and f.stat().st_size==v['bytes'] and sha(f)==v['sha256'],n
 dest.mkdir(parents=True,exist_ok=True);shutil.move(str(unpack/'inputs'),str(dest/'inputs'))
print('Installed',len(manifest),'verified files in',dest/'inputs')
