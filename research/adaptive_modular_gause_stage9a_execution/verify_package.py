"""Verify publication consistency, source locks and preservation; no experiments."""
import ast
import collections
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    old = json.loads((ROOT/'verification/prior_files_sha256.json').read_text())
    changed = [name for name, digest in old.items() if not (REPO/name).is_file() or sha(REPO/name) != digest]
    assert changed == ['README.md'], changed
    assert sha(ROOT/'archive/README-at-cc59e19.md') == old['README.md']
    lock = json.loads((ROOT/'verification/source_lock.json').read_text())
    for name, digest in lock.items():
        assert sha(REPO/name) == digest, name
    for path in ROOT.glob('*.py'):
        ast.parse(path.read_text(),filename=str(path))
    broken = []
    for path in [REPO/'README.md',*ROOT.glob('*.md')]:
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' in target or target.startswith('#'):
                continue
            target = target.split('#')[0]
            resolved = (path.parent/target).resolve()
            if not resolved.exists() and resolved != ROOT/'verification/final_checks.json':
                broken.append([str(path.relative_to(REPO)),target])
    assert not broken, broken
    audit = json.loads((ROOT/'intake/data_audit.json').read_text())
    independent = json.loads((ROOT/'verification/independent_stop_checks.json').read_text())
    assert independent['passed'] and not audit['split_gate_pass']
    assert independent['independent_source_group_overlap'] == audit['cross_split']['source_group']
    assert all(r['direct_byte_equality'] for r in independent['exact_duplicate_direct_byte_checks'])
    manifest = json.loads((ROOT/'intake/image_manifest.json').read_text())
    assert len(manifest) == 39050
    allowed = {'image_id','bucket','label','path','image_sha256','bytes','split'}
    assert all(set(row) == allowed for row in manifest)
    assert sum(r['split']=='train' for r in manifest) == 33000
    assert sum(r['split']=='test' and r['bucket']!=0 for r in manifest) == 5500
    assert sum(r['split']=='test' and r['bucket']==0 for r in manifest) == 550
    assert len({(r['split'],r['image_id']) for r in manifest}) == 39050
    features = json.loads((ROOT/'intake/released_feature_manifest.json').read_text())
    assert len(features) == 110 and sum(r['examples'] for r in features) == 33000
    assert all(r['shape']==[2048] and r['dtype']=='float32' and r['finite'] and r['ids_match_metadata'] for r in features)
    checkpoint = json.loads((ROOT/'intake/encoder.json').read_text())
    assert checkpoint['strict_loading'] and checkpoint['evaluation_mode']
    assert checkpoint['device']=='cpu' and checkpoint['trainable_parameters']==0
    assert checkpoint['parameters']==23508032
    gate = json.loads((ROOT/'intake/gate_status.json').read_text())
    assert gate['status']=='STOP_FOR_REVIEW'
    assert all(gate[k]=='not run' for k in ['parity','full_extraction','model_fitting'])
    rows = [json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    used = sum(r['charged_cpu_seconds'] for r in rows)
    assert used + 3600 < 28800
    assert not any(r['category'] in ['parity','extraction','development','preflight','reporting'] for r in rows)
    assert max(r.get('child_peak_rss_bytes',0) for r in rows) < 2*1024**3
    # Publication has no images, arrays, weights, archives, or raw private metadata.
    forbidden = {'.jpg','.jpeg','.png','.zip','.pth','.npy','.npz','.pt','.tar'}
    assert not any(p.suffix.lower() in forbidden for p in ROOT.rglob('*') if p.is_file())
    result = dict(passed=True, meaning='Stopped-intake package is consistent; scientific data gate remains failed.',
                  prior_tracked_files=len(old),prior_files_unchanged_except_archived_root_readme=True,
                  source_lock_files=len(lock),local_markdown_links_pass=True,
                  numerical_results_consistent_with_independent_verification=True,
                  public_manifest_rows=len(manifest),approved_test_images=5500,
                  published_raw_images_features_weights=False,
                  charged_cpu_before_this_verifier=used,
                  scientific_status='STOP_FOR_REVIEW; no parity, extraction or fitting')
    (ROOT/'verification/final_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
