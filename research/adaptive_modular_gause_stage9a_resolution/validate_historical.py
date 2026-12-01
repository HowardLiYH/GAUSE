"""Validate the one frozen crop correction, first on 32 and then on 64 held-out IDs."""
import argparse
import hashlib
import io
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
OUTPUT=CACHE/'stage9a-resolution'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('sample',choices=['original32','additional64']);args=parser.parse_args()
    recipe=json.loads((ROOT/'verification/historical_recipe_freeze.json').read_text())
    for name,digest in recipe['files'].items():assert hashlib.sha256((ROOT.parents[1]/name).read_bytes()).hexdigest()==digest
    if args.sample=='additional64':
        assert json.loads((ROOT/'results/historical_original32.json').read_text())['all_pass']
        sample=json.loads((ROOT/'intake/additional_64_sample.json').read_text())
        expected=json.loads((ROOT/'verification/additional_sample_freeze.json').read_text())['sample_sha256']
        assert hashlib.sha256((ROOT/'intake/additional_64_sample.json').read_bytes()).hexdigest()==expected
    else:sample=json.loads((PREVIOUS/'intake/parity_sample.json').read_text())
    assert len(sample)==(32 if args.sample=='original32' else 64)
    assert all(r['bucket'] in [1,2] and r['partition'].startswith('development') for r in sample)
    frozen_encoder.configure()
    assert frozen_encoder.environment()==json.loads((PREVIOUS/'intake/parity_environment.json').read_text())
    transform=historical_recipe.transform();OUTPUT.mkdir(exist_ok=True)
    target=OUTPUT/f'historical_{args.sample}.npy'
    if target.exists():raise RuntimeError('Refuse to overwrite a completed/partial validation attempt')
    vectors=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=(len(sample),2048))
    rows=[];profiles=[]
    with zipfile.ZipFile(CACHE/'clear10-train.zip') as z:
        model,record=frozen_encoder.load_encoder(z.read('train/features/moco_b0/state_dict.pth.tar'))
        assert record==json.loads(ENCODER_RECORD.read_text())
        references={}
        for r in sample:
            key=(r['bucket'],r['label'])
            if key not in references:references[key]=torch.load(io.BytesIO(z.read(f'train/features/moco_b0/{key[0]}/{key[1]}.pth')),weights_only=True,map_location='cpu')
        with torch.no_grad():
            for start in range(0,len(sample),10):
                batch=sample[start:start+10];cpu=time.process_time();wall=time.perf_counter()
                images=[]
                for r in batch:
                    raw=z.read(r['path']);assert hashlib.sha256(raw).hexdigest()==r['image_sha256']
                    images.append(transform(frozen_encoder.decode(raw)))
                output=model(torch.stack(images)).cpu().numpy()
                vectors[start:start+len(batch)]=output;vectors.flush()
                elapsed=time.process_time()-cpu
                profiles.append(dict(batch_start=start,batch_size=len(batch),cpu_seconds=elapsed,cpu_per_image=elapsed/len(batch),
                                     wall_seconds=time.perf_counter()-wall,includes_artifact_write_and_flush=True))
                assert output.dtype==np.float32 and output.shape==(len(batch),2048) and np.isfinite(output).all()
                for r,vector in zip(batch,output):
                    ref=references[(r['bucket'],r['label'])][r['image_id']].numpy()
                    difference=vector.astype(np.float64)-ref.astype(np.float64)
                    rel=float(np.linalg.norm(difference)/max(float(np.linalg.norm(ref.astype(np.float64))),1e-12))
                    coordinate=float(np.max(np.abs(difference)))
                    rows.append(dict(image_id=r['image_id'],bucket=r['bucket'],label=r['label'],relative_l2=rel,max_coordinate_error=coordinate,
                                     passed=rel<=1e-4 and coordinate<=5e-4,reference_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
                                     extracted_sha256=hashlib.sha256(vector.tobytes()).hexdigest()))
                print(f'{args.sample}: {len(rows)}/{len(sample)} checked, {sum(r["passed"] for r in rows)} passing',flush=True)
        assert all(p.grad is None and not p.requires_grad and p.device.type=='cpu' for p in model.parameters())
    del vectors
    with target.open('rb') as f:artifact_hash=hashlib.file_digest(f,'sha256').hexdigest()
    result=dict(sample=args.sample,images=rows,profiles=profiles,all_pass=all(r['passed'] for r in rows),
                max_relative_l2=max(r['relative_l2'] for r in rows),max_coordinate_error=max(r['max_coordinate_error'] for r in rows),
                relative_l2_tolerance=1e-4,max_coordinate_tolerance=5e-4,recipe='torchvision-0.8.2-center-crop',
                external_artifact=target.name,external_artifact_sha256=artifact_hash,external_artifact_bytes=target.stat().st_size,
                official_test_images_accessed=0)
    (ROOT/f'results/historical_{args.sample}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['images','profiles']}),flush=True)
    raise SystemExit(0 if result['all_pass'] else 2)


if __name__=='__main__':main()
