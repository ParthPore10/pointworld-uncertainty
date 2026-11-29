import hashlib,json,pathlib,h5py
root=pathlib.Path('datasets/libero')
manifest=json.loads((root/'spatial-manifest.json').read_text())
report=[]
for item in manifest:
 path=root/item['path']
 if not path.exists() or path.stat().st_size != item['size']:
  print('Pending:',path.name,flush=True)
  continue
 digest=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
 if digest != item['lfs']['oid']: raise RuntimeError('Checksum mismatch: '+str(path))
 with h5py.File(path,'r') as f:
  demos=list(f['data'])
  sample=f['data'][demos[0]]
  schema={}
  def visit(name,obj):
   if isinstance(obj,h5py.Dataset): schema[name]={'shape':list(obj.shape),'dtype':str(obj.dtype)}
  sample.visititems(visit)
  entry={'file':item['path'],'bytes':item['size'],'sha256':digest,'demonstrations':len(demos),'sample_schema':schema,'data_attributes':list(f['data'].attrs),'demo_attributes':list(sample.attrs)}
  report.append(entry)
  print(path.name, 'verified;',len(demos),'demonstrations',flush=True)
(root/'inspection.json').write_text(json.dumps(report,indent=2)+'\n')
if report: print(json.dumps(report[0],indent=2))
print('Verified files:',len(report),'of',len(manifest))
