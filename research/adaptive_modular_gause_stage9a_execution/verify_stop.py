"""Independent read-only verification of the split stop, without importing audit_data."""
import collections
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parents[2] / '.gause-stage9a-cache'


def main():
    expected_hashes = {
        'train':'125c35d3a4f5aa5bb9b7f63b3f61a137aec3e0f66b6768465c4eed110603fb4f',
        'test':'74c020cd8d59706527a6fa311c2f75727911c7430802cb0efe5ced5743e7e8bd',
    }
    hashes = {}
    sources = {}
    identities = {}
    images = {}
    for split in ('train','test'):
        path = CACHE/f'clear10-{split}.zip'
        with path.open('rb') as f:
            digest = hashlib.file_digest(f,'sha256').hexdigest()
        assert digest == expected_hashes[split]
        hashes[split] = digest
        sources[split] = collections.defaultdict(set)
        identities[split] = set()
        images[split] = collections.defaultdict(list)
        with zipfile.ZipFile(path) as z:
            # Discover members from the archive, independently of the primary metadata index.
            for name in sorted(z.namelist()):
                parts = name.split('/')
                if len(parts) == 4 and parts[1] == 'labeled_metadata' and parts[2] != '0' and parts[3].endswith('.json'):
                    metadata = json.loads(z.read(name))
                    for image_id, item in metadata.items():
                        assert image_id not in identities[split]
                        identities[split].add(image_id)
                        assert item['USER_ID']
                        sources[split][item['USER_ID']].add(image_id)
                if len(parts) == 5 and parts[1] == 'labeled_images' and parts[2] != '0' and parts[4]:
                    digest = hashlib.sha256(z.read(name)).hexdigest()
                    images[split][digest].append(name)
    assert len(identities['train']) == 33000 and len(identities['test']) == 5500
    assert not identities['train'].intersection(identities['test'])
    common_users = sources['train'].keys() & sources['test'].keys()
    group_counts = dict(shared_groups=len(common_users),
                        train_images=sum(len(sources['train'][u]) for u in common_users),
                        test_images=sum(len(sources['test'][u]) for u in common_users))
    common_bytes = sorted(images['train'].keys() & images['test'].keys())
    raw_checks = []
    with zipfile.ZipFile(CACHE/'clear10-train.zip') as a, zipfile.ZipFile(CACHE/'clear10-test.zip') as b:
        for digest in common_bytes:
            for left in images['train'][digest]:
                for right in images['test'][digest]:
                    raw_a, raw_b = a.read(left), b.read(right)
                    assert raw_a == raw_b  # direct byte equality, not merely agreeing hashes
                    raw_checks.append(dict(train_path=left,test_path=right,sha256=digest,
                                           bytes=len(raw_a),direct_byte_equality=True))
    audit = json.loads((ROOT/'intake/data_audit.json').read_text())
    assert group_counts == audit['cross_split']['source_group']
    assert len(common_bytes) == audit['cross_split']['image_sha256']['shared_groups'] == 1
    assert group_counts['shared_groups'] == 1713
    assert not audit['split_gate_pass']
    record = dict(passed=True, meaning='The stated gate failure is independently verified; the data gate has NOT passed.',
                  archive_sha256=hashes,independent_id_counts={k:len(v) for k,v in identities.items()},
                  independent_id_overlap=0,independent_source_group_overlap=group_counts,
                  exact_duplicate_direct_byte_checks=raw_checks,
                  implementation='Independent ZIP-name traversal, raw USER_ID sets and direct byte comparison; does not import audit_data.py.',
                  fitting=False,forward_inference=False,feature_extraction=False)
    (ROOT/'verification/independent_stop_checks.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)


if __name__ == '__main__':
    main()
