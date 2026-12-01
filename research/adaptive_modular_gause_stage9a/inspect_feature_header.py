"""Inspect one released training tensor dictionary without loading tensor values.

A whitelist-only metadata unpickler replaces tensor rebuilds with descriptors;
no PyTorch import, model loading, feature extraction, fitting or evaluation.
"""
import collections,hashlib,io,json,pickle,zipfile
from pathlib import Path
from intake_confirm import member
from intake_availability import LOG
ROOT=Path(__file__).resolve().parent

def descriptor(storage,offset,size,stride,*unused):
 return {'size':list(size),'stride':list(stride),'storage':storage,'offset':offset}
class MetadataOnly(pickle.Unpickler):
 def find_class(self,module,name):
  if module=='torch._utils' and name in ['_rebuild_tensor_v2','_rebuild_tensor']:return descriptor
  if module=='torch' and name=='FloatStorage':return 'float32'
  if module=='collections' and name=='OrderedDict':return collections.OrderedDict
  raise ValueError(f'Unapproved pickle global: {module}.{name}')
 def persistent_load(self,pid):
  assert isinstance(pid,tuple) and len(pid)>=5 and pid[0]=='storage'
  assert pid[1]=='float32'
  return {'dtype':pid[1],'key':pid[2],'location':pid[3],'numel':pid[4]}

def main():
 a=json.loads((ROOT/'intake/archive_availability.json').read_text())[0]
 d=json.loads((ROOT/'intake/clear10-train.zip.directory.json').read_text())
 item=next(r for r in d if r['path']=='train/features/moco_b0/1/BACKGROUND.pth')
 raw=member(a['url'],item)
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  names=z.namelist();pk=next(n for n in names if n.endswith('/data.pkl'))
  metadata=MetadataOnly(io.BytesIO(z.read(pk))).load()
 assert isinstance(metadata,dict)
 assert all(v['size']==[2048] and v['storage']['dtype']=='float32' for v in metadata.values())
 train_ids={Path(r['path']).stem for r in d if r['path'].startswith('train/labeled_images/1/BACKGROUND/') and not r['path'].endswith('/')}
 test_d=json.loads((ROOT/'intake/clear10-test.zip.directory.json').read_text())
 test_ids={Path(r['path']).stem for r in test_d if r['path'].startswith('test/labeled_images/1/BACKGROUND/') and not r['path'].endswith('/')}
 result={'member':item['path'],'sha256':hashlib.sha256(raw).hexdigest(),'records':len(metadata),'observed_dimension':2048,'observed_dtype':'float32','all_tensor_values_unread':True,'ids_match_official_training_class':set(metadata)==train_ids,'official_test_class_records':len(test_ids),'test_ids_in_this_feature_dictionary':len(test_ids&set(metadata)),'scope':'One training bucket/class only; not a full tensor audit or evidence that test features exist elsewhere'}
 assert result['records']==300 and result['ids_match_official_training_class'] and result['test_ids_in_this_feature_dictionary']==0
 (ROOT/'intake/training_feature_header.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__':
 try:main()
 finally:(ROOT/'intake/header_http_requests.json').write_text(json.dumps(LOG,indent=2)+'\n')
