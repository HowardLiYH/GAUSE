"""Confirm missing test features with full SHA-256 and independent ZIP reader.

No models, feature values, predictions or outcomes are evaluated.
"""
import collections,hashlib,json,os,struct,urllib.request,zipfile,zlib
from pathlib import Path
from intake_availability import request,LOG
ROOT=Path(__file__).resolve().parent
CACHE=ROOT.parents[2]/'.gause-stage9a-cache'
CACHE.mkdir(exist_ok=True)

def member(url,entry):
 off=entry['local_header_offset'];h=request(url,off,off+29)
 vals=struct.unpack('<4s5H3L2H',h);assert vals[0]==b'PK\x03\x04'
 start=off+30+vals[-2]+vals[-1]
 raw=request(url,start,start+entry['compressed_bytes']-1)
 data=zlib.decompress(raw,-15) if entry['compression']==8 else raw
 assert len(data)==entry['uncompressed_bytes'] and zlib.crc32(data)==entry['crc32']
 return data

def main():
 available=json.loads((ROOT/'intake/archive_availability.json').read_text())
 train,test=available
 # Download only the smaller test archive to establish an independent full-file hash.
 target=CACHE/'clear10-test.zip';digest=hashlib.sha256();n=0
 with urllib.request.urlopen(test['url']+'?download=true',timeout=60) as response,target.open('wb') as out:
  assert response.status==200,response.status
  while True:
   block=response.read(1024*1024)
   if not block:break
   out.write(block);digest.update(block);n+=len(block)
 assert n==test['archive_bytes']
 assert digest.hexdigest()==test['publisher_lfs_sha256']
 inventory={};ids={};testnames=[]
 with zipfile.ZipFile(target) as z:
  testnames=z.namelist()
  central=json.loads((ROOT/'intake/clear10-test.zip.directory.json').read_text())
  assert testnames==[x['path'] for x in central]
  bad=z.testzip();assert bad is None,bad
  testclasses=z.read('test/class_names.txt').decode().splitlines()
  testindex=json.loads(z.read('test/labeled_metadata.json'))
  test_metadata={};owners=collections.Counter();fields=collections.Counter()
  for name in testnames:
   if name.startswith('test/labeled_metadata/') and name.endswith('.json'):
    obj=json.loads(z.read(name));bucket=name.split('/')[2]
    for key,val in obj.items():
     test_metadata[key]=bucket;fields.update(val.keys())
  test_meta_summary={'records':len(test_metadata),'available_fields':dict(fields),'bucket_keys':list(testindex)}
  # Do not open/decode any image or compute a feature.
 train_directory=json.loads((ROOT/'intake/clear10-train.zip.directory.json').read_text())
 lookup={e['path']:e for e in train_directory}
 trainclasses=member(train['url'],lookup['train/class_names.txt']).decode().splitlines()
 feature_index=json.loads(member(train['url'],lookup['train/features/moco_b0/features.json']))
 assert trainclasses==testclasses and len(trainclasses)==11
 for split,entries in [('train',train_directory),('test',central)]:
  images=[r['path'] for r in entries if '/labeled_images/' in r['path'] and not r['path'].endswith('/')]
  counts=collections.Counter((s.split('/')[2],s.split('/')[3]) for s in images)
  image_ids=[Path(s).stem for s in images]
  ids[split]=set(image_ids)
  inventory[split]={'image_count':len(images),'unique_ids':len(ids[split]),'duplicate_ids':len(image_ids)-len(ids[split]),'bucket_class_counts':{b:{c:counts[b,c] for c in trainclasses} for b in sorted({b for b,c in counts},key=int)}}
 result={
  'status':'STOP_FOR_REVIEW_MISSING_TEST_FEATURES',
  'repository_revision':json.loads((ROOT/'intake/huggingface_inventory.json').read_text())['revision'],
  'class_names':trainclasses,'class_count':len(trainclasses),
  'train_archive_full_sha256_verified':False,'train_feature_dimension':'NOT_READ; expected 2048 from encoder architecture, not certified',
  'train_feature_index_buckets':sorted(feature_index,key=int),'train_feature_tensor_files':sum(1 for r in train_directory if r['path'].endswith('.pth')),
  'test_archive_full_sha256':digest.hexdigest(),'test_archive_bytes':n,'test_zip_members':len(testnames),'test_archive_crc_all_members_pass':True,
  'test_feature_or_tensor_members':[s for s in testnames if '/features/' in s or s.endswith(('.pth','.pt','.npy','.npz'))],
  'splits':inventory,'cross_split_id_overlap_count':len(ids['train']&ids['test']),
  'test_metadata':test_meta_summary,
  'protocol_test_buckets':list(range(1,11)),'protocol_test_images':5500,'excluded_bucket0_test_images':550,
  'raw_data_local_only':True,'images_decoded':0,'feature_values_inspected':0,'training_runs':0,
  'not_completed':['Full training archive hash','Actual tensor dimension/dtype/finiteness validation','Encoder checkpoint hash and serialized training provenance','Complete source-group/near-duplicate audit across splits','Development and recurrence split manifests','Baseline implementation verification','Any fitting or computational preflight'],
 }
 (ROOT/'intake/confirmed_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k not in ['splits','test_metadata']},indent=2))
 print('Confirmed counts:',{s:r['image_count'] for s,r in inventory.items()})

if __name__=='__main__':
 try:main()
 finally:(ROOT/'intake/confirmation_http_requests.json').write_text(json.dumps(LOG,indent=2)+'\n')
