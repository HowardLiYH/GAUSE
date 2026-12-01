"""Independent saved-vector parity verification and conservative test-extraction gate."""
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'adaptive_modular_gause_stage9a_continuation'
CACHE=ROOT.parents[2]/'.gause-stage9a-cache'
FEATURE_CATEGORIES=['diagnosis','feature_validation','parity','extraction']


def main():
    reports=[json.loads((ROOT/f'results/historical_{sample}.json').read_text()) for sample in ['original32','additional64']]
    original_ids={r['image_id'] for r in reports[0]['images']}
    heldout_ids={r['image_id'] for r in reports[1]['images']}
    assert len(original_ids)==32 and len(heldout_ids)==64 and not original_ids&heldout_ids
    old_parity=json.loads((PREVIOUS/'results/parity.json').read_text())
    assert sum(r['passed'] for r in old_parity['images'])==27
    checked=[]
    with zipfile.ZipFile(CACHE/'clear10-train.zip') as z:
        refs={}
        for report in reports:
            path=CACHE/'stage9a-resolution'/report['external_artifact']
            with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==report['external_artifact_sha256']
            vectors=np.load(path,mmap_mode='r')
            assert vectors.shape==(len(report['images']),2048) and vectors.dtype==np.float32 and np.isfinite(vectors).all()
            for row,vector in zip(report['images'],vectors):
                key=(row['bucket'],row['label'])
                if key not in refs:refs[key]=torch.load(io.BytesIO(z.read(f'train/features/moco_b0/{key[0]}/{key[1]}.pth')),map_location='cpu',weights_only=True)
                reference=refs[key][row['image_id']].numpy()
                assert hashlib.sha256(vector.tobytes()).hexdigest()==row['extracted_sha256']
                assert hashlib.sha256(reference.tobytes()).hexdigest()==row['reference_sha256']
                differences=[float(a)-float(b) for a,b in zip(vector,reference)]
                rel=math.sqrt(math.fsum(x*x for x in differences))/max(math.sqrt(math.fsum(float(x)**2 for x in reference)),1e-12)
                coordinate=max(abs(x) for x in differences)
                assert math.isclose(rel,row['relative_l2'],rel_tol=1e-10,abs_tol=1e-15)
                assert coordinate==row['max_coordinate_error'] and rel<=1e-4 and coordinate<=5e-4
                checked.append(row['image_id'])
    ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    recipe=json.loads((ROOT/'verification/historical_recipe_freeze.json').read_text())
    additional=json.loads((ROOT/'verification/additional_sample_freeze.json').read_text())
    diag=[r for r in ledger if r['category']=='diagnosis']
    first_diag=min(r['started_unix'] for r in diag)
    heldout=[r for r in ledger if any(str(x)=='additional64' for x in r['command'])][0]
    assert additional['frozen_unix']<first_diag<recipe['frozen_unix']<heldout['started_unix']
    assert sum(r['charged_cpu_seconds'] for r in diag)<=300
    for name,sha in recipe['files'].items():assert hashlib.sha256((ROOT.parents[1]/name).read_bytes()).hexdigest()==sha
    worst=max(p['cpu_per_image'] for r in reports for p in r['profiles'])
    used=sum(r['charged_cpu_seconds'] for r in ledger)
    feature_used=sum(r['charged_cpu_seconds'] for r in ledger if r['category'] in FEATURE_CATEGORIES)
    # Include fixed process startup, output metadata and this verifier conservatively.
    extra=10.0
    projection=feature_used+extra+2*worst*5500
    passed=projection<=2400 and used+extra+2*worst*5500+3600<=28800
    result=dict(status='HISTORICAL_FEATURE_GATE_PASS' if passed else 'STOP_FOR_REVIEW_RESOURCE_GATE',
                original32_pass=True,additional64_pass=True,independently_recomputed_vectors=len(checked),
                original_failed_gate_preserved=True,additional_ids_frozen_before_diagnosis=True,
                recipe_frozen_before_additional_discrepancies=True,diagnosis_cpu=sum(r['charged_cpu_seconds'] for r in diag),
                feature_cpu_before_this_verifier=feature_used,cumulative_cpu_before_this_verifier=used,
                worst_cpu_per_image_including_storage=worst,conservative_variable_extraction_cpu=2*worst*5500,
                fixed_startup_and_verification_allowance_cpu=extra,projected_combined_feature_cpu=projection,
                combined_feature_subcap_cpu=2400,resource_gate_pass=passed,test_features_to_generate=5500,
                fallback_required=False,train_features='retain released tensors unchanged',
                test_features='locally generated with released encoder and validated historical center-crop convention',
                authorized_to_extract=passed)
    (ROOT/'verification/feature_gate.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    raise SystemExit(0 if passed else 2)


if __name__=='__main__':main()
