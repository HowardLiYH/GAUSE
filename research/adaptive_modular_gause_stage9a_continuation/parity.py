"""One frozen 32-development-image CPU parity/profile run. No test image access."""
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
import frozen_encoder

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'adaptive_modular_gause_stage9a_execution'
CACHE=ROOT.parents[2]/'.gause-stage9a-cache'


def main():
    assert json.loads((ROOT/'verification/amended_intake.json').read_text())['passed']
    sample=json.loads((ROOT/'intake/parity_sample.json').read_text())
    assert len(sample)==32 and all(r['partition'].startswith('development') and r['bucket'] in (1,2) for r in sample)
    lock=json.loads((ROOT/'intake/manifest_lock.json').read_text())
    for name,digest in lock.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    frozen_encoder.configure()
    environment=frozen_encoder.environment()
    previous=json.loads((OLD/'intake/numerical_environment.json').read_text())
    assert environment==previous, 'Pinned numerical environment changed'
    (ROOT/'intake/parity_environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    transform=frozen_encoder.transform()
    rows=[]; profiles=[]
    with zipfile.ZipFile(CACHE/'clear10-train.zip') as archive:
        model,checkpoint=frozen_encoder.load_encoder(archive.read('train/features/moco_b0/state_dict.pth.tar'))
        assert checkpoint==json.loads((OLD/'intake/encoder.json').read_text())
        references={}
        for r in sample:
            key=(r['bucket'],r['label'])
            if key not in references:
                raw=archive.read(f'train/features/moco_b0/{key[0]}/{key[1]}.pth')
                references[key]=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        with torch.no_grad():
            for start in range(0,32,10):
                batch=sample[start:start+10]
                cpu=time.process_time(); wall=time.perf_counter()
                tensors=[]
                for r in batch:
                    raw=archive.read(r['path'])
                    assert hashlib.sha256(raw).hexdigest()==r['image_sha256']
                    tensors.append(transform(frozen_encoder.decode(raw)))
                inputs=torch.stack(tensors).to('cpu')
                outputs=model(inputs).cpu().numpy().copy()
                elapsed=time.process_time()-cpu
                profiles.append(dict(start_index=start,batch_size=len(batch),cpu_seconds=elapsed,
                                     cpu_seconds_per_image=elapsed/len(batch),wall_seconds=time.perf_counter()-wall,
                                     includes='ZIP read, image hash, RGB decode, transform, stack, CPU inference, output copy'))
                assert outputs.shape==(len(batch),2048) and outputs.dtype==np.float32 and np.isfinite(outputs).all()
                for r,vector in zip(batch,outputs):
                    reference=references[(r['bucket'],r['label'])][r['image_id']].numpy()
                    difference=vector.astype(np.float64)-reference.astype(np.float64)
                    reference_norm=float(np.linalg.norm(reference.astype(np.float64)))
                    rel=float(np.linalg.norm(difference)/max(reference_norm,1e-12))
                    maximum=float(np.max(np.abs(difference)))
                    rows.append(dict(image_id=r['image_id'],bucket=r['bucket'],label=r['label'],
                                     relative_l2=rel,max_coordinate_error=maximum,reference_norm=reference_norm,
                                     relative_l2_pass=rel<=1e-4,max_coordinate_pass=maximum<=5e-4,
                                     passed=rel<=1e-4 and maximum<=5e-4,
                                     reference_vector_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                                     extracted_vector_sha256=hashlib.sha256(vector.tobytes()).hexdigest()))
                print(f'Parity images {len(rows)}/32 checked; {sum(r["passed"] for r in rows)} pass both thresholds',flush=True)
        assert all(not m.training for m in model.modules())
        assert all(not p.requires_grad and p.grad is None and p.device.type=='cpu' for p in model.parameters())
    passed=all(r['passed'] for r in rows)
    result=dict(status='NUMERICAL_PARITY_PASS' if passed else 'STOP_FOR_REVIEW_PARITY_FAILURE',
                images=rows,profiles=profiles,all_32_pass=passed,relative_l2_tolerance=1e-4,
                max_coordinate_tolerance=5e-4,worst_measured_cpu_per_image=max(p['cpu_seconds_per_image'] for p in profiles),
                cpu_only=True,gradients_enabled=False,test_images_accessed=0,
                resource_projection='Computed only after this command CPU is charged; not authorized by numerical parity alone.')
    (ROOT/'results/parity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['images','profiles']}),flush=True)
    raise SystemExit(0 if passed else 2)


if __name__=='__main__':main()
