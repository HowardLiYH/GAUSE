"""Verify frozen manifests and copy unchanged released training vectors to an external store."""
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'adaptive_modular_gause_stage9a_continuation'
CACHE=ROOT.parents[2]/'.gause-stage9a-cache'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    for name,digest in json.loads((PREVIOUS/'intake/manifest_lock.json').read_text()).items():
        assert sha(PREVIOUS/name)==digest,(name,'frozen split changed')
    train=json.loads((PREVIOUS/'intake/training_manifest.json').read_text())
    test=json.loads((PREVIOUS/'intake/test_manifest.json').read_text())
    assert len(train)==32983 and len(test)==5500
    assert not {r['image_id'] for r in train}&{r['image_id'] for r in test}
    assert not {r['image_sha256'] for r in train}&{r['image_sha256'] for r in test}
    tm=json.loads((ROOT/'intake/test_feature_manifest.json').read_text())
    tv=np.load(CACHE/'stage9a-resolution'/tm['external_artifact'],mmap_mode='r')
    assert sha(CACHE/'stage9a-resolution'/tm['external_artifact'])==tm['external_artifact_sha256']
    assert tv.shape==(5500,2048) and tv.dtype==np.float32
    test_by_id={r['image_id']:r for r in test}
    for row,vector in zip(tm['records'],tv):
        source=test_by_id[row['image_id']]
        assert source['image_sha256']==row['image_sha256']
        assert hashlib.sha256(vector.tobytes()).hexdigest()==row['vector_sha256']
        assert np.isfinite(vector).all() and source['bucket'] in range(1,11)
    assert [r['row'] for r in tm['records']]==list(range(5500))
    assert len({r['image_id'] for r in tm['records']})==5500
    folder=CACHE/'stage9a-resolution'; path=folder/'train_features.npy'
    if path.exists():raise RuntimeError('Refuse overwriting prior feature store')
    vectors=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(32983,2048))
    groups={}
    for index,row in enumerate(train):groups.setdefault((row['bucket'],row['label']),[]).append((index,row))
    records=[None]*len(train); source_hashes={}
    with zipfile.ZipFile(CACHE/'clear10-train.zip') as archive:
        for (bucket,label),rows in sorted(groups.items()):
            name=f'train/features/moco_b0/{bucket}/{label}.pth'
            raw=archive.read(name);source_hashes[name]=hashlib.sha256(raw).hexdigest()
            features=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            for index,row in rows:
                vector=features[row['image_id']].numpy()
                assert vector.shape==(2048,) and vector.dtype==np.float32 and np.isfinite(vector).all()
                vectors[index]=vector
                records[index]=dict(row=index,image_id=row['image_id'],vector_sha256=hashlib.sha256(vector.tobytes()).hexdigest())
    vectors.flush();del vectors
    saved=np.load(path,mmap_mode='r')
    for row,vector in zip(records,saved):assert hashlib.sha256(vector.tobytes()).hexdigest()==row['vector_sha256']
    prior_features=json.loads((ROOT.parent/'adaptive_modular_gause_stage9a_execution/intake/released_feature_manifest.json').read_text())
    # Source-byte equality is checked independently of torch deserialization.
    prior_records=prior_features if isinstance(prior_features,list) else prior_features['files']
    prior={r.get('path',r.get('member')):r['sha256'] for r in prior_records}
    assert all(prior[name]==digest for name,digest in source_hashes.items())
    training=dict(status='VERIFIED_UNCHANGED_RELEASED_TENSORS',images=len(records),shape=[32983,2048],dtype='float32',
                  external_artifact=path.name,external_artifact_sha256=sha(path),external_artifact_bytes=path.stat().st_size,
                  input_manifest_sha256=sha(PREVIOUS/'intake/training_manifest.json'),source_files=source_hashes,records=records)
    (ROOT/'intake/train_feature_manifest.json').write_text(json.dumps(training,indent=2)+'\n')
    frozen_files=['intake/train_feature_manifest.json','intake/test_feature_manifest.json',
                  'verification/feature_gate.json','verification/historical_recipe_freeze.json']
    lock={name:sha(ROOT/name) for name in frozen_files}
    gate=dict(status='PASS',frozen_unix=time.time(),feature_representation='released training vectors; locally generated test vectors under validated historical crop',
              eligible_train_images=32983,primary_test_images=5500,development_images=1320,reporting_images=31663,
              unchanged_frozen_split_manifest_sha256=sha(PREVIOUS/'intake/manifest_lock.json'),files=lock,
              training_vectors_unchanged=True,test_vectors_correspond_to_approved_images=True,
              all_original32_and_additional64_pass=True,old_failed_parity_preserved=True,
              fallback_used=False,learner_fitting_started=False,baseline_gate='PENDING',learner_resource_gate='PENDING')
    (ROOT/'intake/final_data_gate.json').write_text(json.dumps(gate,indent=2)+'\n')
    print(json.dumps({k:v for k,v in gate.items() if k!='files'}),flush=True)

if __name__=='__main__':main()
