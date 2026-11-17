#!/usr/bin/env python3
from pathlib import Path
import argparse, hashlib, json
p=argparse.ArgumentParser(description='Create a lightweight inventory for finalized Tidy3D field, pump and Purcell outputs.')
p.add_argument('--roots',nargs='+',required=True);p.add_argument('--output',default='outputs/manifests/tidy3d_final_inventory.json');a=p.parse_args()
records=[]
for root_text in a.roots:
 root=Path(root_text).resolve()
 for f in sorted(root.rglob('*')):
  if f.is_file():
   h=hashlib.sha256();
   with f.open('rb') as stream:
    for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
   records.append({'root':str(root),'relative_path':str(f.relative_to(root)),'bytes':f.stat().st_size,'sha256':h.hexdigest(),'suffix':f.suffix.lower()})
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({'roots':a.roots,'files':records},indent=2));print(out,len(records))
