"""One CPU-only, label-independent extraction of exactly 5,500 approved test images."""
import hashlib
import json
from pathlib import Path
import time
import zipfile
import numpy as np
import torch
import frozen_encoder
import historical_recipe

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'adaptive_modular_gause_stage9a_continuation'
ENCODER_RECORD=ROOT.parent/'adaptive_modular_gause_stage9a_execution/intake/encoder.json'
CACHE=ROOT.parents[2]/'.gause-stage9a-cache'


def main():
    gate=json.loads((ROOT/'verification/feature_gate.json').read_text())
    assert gate['authorized_to_extract'] and gate['original32_pass'] and gate['additional64_pass']
    lock=json.loads((ROOT/'verification/historical_recipe_freeze.json').read_text())
    for name,sha in lock['files'].items():assert hashlib.sha256((ROOT.parents[1]/name).read_bytes()).hexdigest()==sha
    input_file=PREVIOUS/'intake/test_extraction_inputs.json'
    manifest_lock=json.loads((PREVIOUS/'intake/manifest_lock.json').read_text())
    assert hashlib.sha256(input_file.read_bytes()).hexdigest()==manifest_lock['intake/test_extraction_inputs.json']
    inputs=json.loads(input_file.read_text())
    assert len(inputs)==len({r['image_id'] for r in inputs})==5500
    assert all(set(r)=={'image_id','member'} for r in inputs)
    assert all(r['member'].split('/')[2] in [str(i) for i in range(1,11)] for r in inputs)
    # Paths are opaque image addresses. Class labels and photographer groups are never read.
    with (CACHE/'clear10-test.zip').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='74c020cd8d59706527a6fa311c2f75727911c7430802cb0efe5ced5743e7e8bd'
    frozen_encoder.configure()
    assert frozen_encoder.environment()==json.loads((PREVIOUS/'intake/parity_environment.json').read_text())
    transform=historical_recipe.transform()
    folder=CACHE/'stage9a-resolution';folder.mkdir(exist_ok=True)
    path=folder/'test_features.npy'
    if path.exists():raise RuntimeError('Refuse repeated extraction or overwriting partial evidence')
    vectors=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(5500,2048))
    records=[];timings=[];started=time.process_time()
    with zipfile.ZipFile(CACHE/'clear10-train.zip') as train:
        model,checkpoint=frozen_encoder.load_encoder(train.read('train/features/moco_b0/state_dict.pth.tar'))
        assert checkpoint==json.loads(ENCODER_RECORD.read_text())
    with zipfile.ZipFile(CACHE/'clear10-test.zip') as archive,torch.no_grad():
        for start in range(0,5500,10):
            batch=inputs[start:start+10];cpu=time.process_time();images=[];raw_hashes=[]
            for r in batch:
                raw=archive.read(r['member']);raw_hashes.append(hashlib.sha256(raw).hexdigest())
                images.append(transform(frozen_encoder.decode(raw)))
            output=model(torch.stack(images)).cpu().numpy()
            assert output.shape==(len(batch),2048) and output.dtype==np.float32 and np.isfinite(output).all()
            vectors[start:start+len(batch)]=output;vectors.flush()
            for offset,(r,vector,digest) in enumerate(zip(batch,output,raw_hashes)):
                records.append(dict(image_id=r['image_id'],row=start+offset,image_sha256=digest,
                                    vector_sha256=hashlib.sha256(vector.tobytes()).hexdigest()))
            timings.append(dict(start=start,size=len(batch),cpu_seconds=time.process_time()-cpu))
            if (start+len(batch))%250==0:
                print(f'Test extraction {start+len(batch)}/5500; process CPU {time.process_time()-started:.1f} s',flush=True)
    assert all(p.grad is None and not p.requires_grad and p.device.type=='cpu' for p in model.parameters())
    del vectors
    with path.open('rb') as f:array_sha=hashlib.file_digest(f,'sha256').hexdigest()
    result=dict(status='COMPLETE',images=5500,shape=[5500,2048],dtype='float32',finite=True,
                encoder_sha256=checkpoint['sha256'],recipe='validated torchvision-0.8.2-center-crop',
                external_artifact=path.name,external_artifact_sha256=array_sha,external_artifact_bytes=path.stat().st_size,
                input_manifest_sha256=hashlib.sha256(input_file.read_bytes()).hexdigest(),
                locally_generated=True,publisher_provided_test_features=False,labels_read=False,
                process_cpu_since_model_setup=time.process_time()-started,records=records,batch_timings=timings)
    (ROOT/'intake/test_feature_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['records','batch_timings']}),flush=True)


if __name__=='__main__':main()
