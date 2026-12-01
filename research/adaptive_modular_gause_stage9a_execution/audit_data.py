"""Full archive, feature, exact-duplicate and available source-group intake audit.

Reads metadata for split certification only. No model fitting or forward inference.
Images and publisher tensors stay outside Git. Photographer identifiers are never
written to the public report; only aggregate source-group overlap is published.
"""
import collections
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parents[2] / '.gause-stage9a-cache'
OLD = ROOT.parent / 'adaptive_modular_gause_stage9a'
CLASSES = ['BACKGROUND','baseball','bus','camera','cosplay','dress','hockey','laptop','racing','soccer','sweater']


def save(name, value):
    (ROOT/'intake'/name).write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')


def source_key(value):
    if value is None or str(value).strip() == '':
        return None
    return hashlib.sha256(('stage9a-source-group/'+str(value)).encode()).hexdigest()


def collect(z, split):
    index = json.loads(z.read(f'{split}/labeled_metadata.json'))
    classes = z.read(f'{split}/class_names.txt').decode().splitlines()
    assert classes == CLASSES
    expected_buckets = range(1,11) if split == 'train' else range(11)
    assert set(map(int,index)) == set(expected_buckets)
    rows = []
    licenses = collections.Counter()
    for b in expected_buckets:
        assert set(index[str(b)]) == set(CLASSES)
        for c in CLASSES:
            metadata = json.loads(z.read(split+'/'+index[str(b)][c]))
            assert len(metadata) == (300 if split == 'train' else 50)
            for image_id, info in sorted(metadata.items()):
                path = split+'/'+info['IMG_PATH']
                assert str(Path(path).parent) == f'{split}/labeled_images/{b}/{c}'
                assert Path(path).stem == image_id
                raw = z.read(path)  # also verifies this member's CRC
                licenses[str(info.get('LICENSE_NAME'))+' | '+str(info.get('LICENSE_URL'))] += 1
                rows.append(dict(image_id=image_id, bucket=b, label=c, path=path,
                                 image_sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                                 source_group=source_key(info.get('USER_ID')),
                                 publisher_hash=info.get('HASH_VALUE')))
    ids = [r['image_id'] for r in rows]
    assert len(ids) == len(set(ids))
    image_members = {i.filename for i in z.infolist() if '/labeled_images/' in i.filename and not i.is_dir()}
    assert image_members == {r['path'] for r in rows}
    return rows, dict(licenses)


def duplicate_groups(rows, key):
    groups = collections.defaultdict(list)
    for r in rows:
        if r[key] is not None and r[key] != '':
            groups[str(r[key])].append(r)
    return groups


def overlap(left, right, key):
    a, b = duplicate_groups(left,key), duplicate_groups(right,key)
    shared = sorted(a.keys() & b.keys())
    return dict(shared_groups=len(shared), train_images=sum(len(a[k]) for k in shared),
                test_images=sum(len(b[k]) for k in shared)), shared, a, b


def audit_features(train):
    import torch
    import frozen_encoder
    frozen_encoder.configure()
    save('numerical_environment.json', frozen_encoder.environment())
    groups = collections.defaultdict(set)
    for r in train:
        groups[(r['bucket'],r['label'])].add(r['image_id'])
    records = []
    with zipfile.ZipFile(CACHE/'clear10-train.zip') as z:
        encoder_raw = z.read('train/features/moco_b0/state_dict.pth.tar')
        model, checkpoint = frozen_encoder.load_encoder(encoder_raw)
        save('encoder.json',checkpoint)
        del encoder_raw, model
        index = json.loads(z.read('train/features/moco_b0/features.json'))
        assert set(map(int,index)) == set(range(1,11))
        for (b,c), ids in sorted(groups.items()):
            path = 'train/'+index[str(b)][c]
            assert path == f'train/features/moco_b0/{b}/{c}.pth'
            raw = z.read(path)
            features = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            assert set(features) == ids
            assert all(v.shape == (2048,) and v.dtype == torch.float32 and torch.isfinite(v).all().item() for v in features.values())
            records.append(dict(path=path,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),
                                examples=len(features),shape=[2048],dtype='float32',finite=True,ids_match_metadata=True))
    save('released_feature_manifest.json',records)
    print('Strict CPU checkpoint loading and all 33,000 released feature tensors verified; no forward inference',flush=True)


def main():
    archives = {}
    all_rows = {}
    for split in ('train','test'):
        with zipfile.ZipFile(CACHE/f'clear10-{split}.zip') as z:
            prior = json.loads((OLD/'intake'/f'clear10-{split}.zip.directory.json').read_text())
            actual = [dict(path=i.filename, compressed_bytes=i.compress_size, uncompressed_bytes=i.file_size,
                           crc32=i.CRC,local_header_offset=i.header_offset,compression=i.compress_type) for i in z.infolist()]
            assert actual == prior
            # Stream the large unlabeled metadata; never deserialize its 9 GiB payload.
            bad = z.testzip()
            assert bad is None
            rows, licenses = collect(z,split)
            all_rows[split] = rows
            archives[split] = dict(directory_matches_previous=True, all_member_crc_pass=True,
                                   entries=len(actual), image_count=len(rows), licenses=licenses,
                                   missing_source_group=sum(r['source_group'] is None for r in rows))
            print(f'{split}: verified {len(actual)} ZIP members and {len(rows)} labeled images',flush=True)
    train = all_rows['train']
    test = [r for r in all_rows['test'] if r['bucket'] != 0]
    assert len(train) == 33000 and len(test) == 5500
    audit_features(train)
    checks = {}
    exact_pairs = []
    for key in ('image_id','image_sha256','source_group','publisher_hash'):
        summary, shared, a, b = overlap(train,test,key)
        checks[key] = summary
        if key == 'image_sha256':
            for k in shared:
                exact_pairs.append(dict(sha256=k, train=[dict(image_id=r['image_id'],bucket=r['bucket'],label=r['label']) for r in a[k]],
                                        test=[dict(image_id=r['image_id'],bucket=r['bucket'],label=r['label']) for r in b[k]]))
    internal = {}
    for split, rows in [('train',train),('test_approved',test)]:
        internal[split] = {}
        for key in ('image_sha256','source_group','publisher_hash'):
            groups = duplicate_groups(rows,key)
            internal[split][key] = dict(groups=len(groups),nontrivial_groups=sum(len(g)>1 for g in groups.values()),
                                       largest_group=max(map(len,groups.values())))
    # Private local index permits reproducible group splits without publishing personal metadata.
    (CACHE/'intake_image_index.json').write_text(json.dumps(all_rows,sort_keys=True))
    save('exact_cross_split_duplicates.json',exact_pairs)
    # Public provenance intentionally excludes raw photographer identifiers and descriptive metadata.
    manifest = [{k:r[k] for k in ('image_id','bucket','label','path','image_sha256','bytes')} | {'split':split}
                for split, rows in all_rows.items() for r in rows]
    save('image_manifest.json',manifest)
    record = dict(archives=archives, approved_test_images=5500, excluded_bucket0_images=550,
                  cross_split=checks, within_split=internal,
                  near_duplicate_certification='Not claimed: byte hashes and released HASH_VALUE only; no perceptual threshold chosen.')
    record['official_id_gate_pass'] = checks['image_id']['shared_groups'] == 0
    record['exact_content_gate_pass'] = checks['image_sha256']['shared_groups'] == 0
    record['source_group_gate_pass'] = checks['source_group']['shared_groups'] == 0
    record['split_gate_pass'] = all(record[k] for k in ('official_id_gate_pass','exact_content_gate_pass','source_group_gate_pass'))
    save('data_audit.json',record)
    print(json.dumps(record),flush=True)
    if not record['split_gate_pass']:
        save('gate_status.json',dict(status='STOP_FOR_REVIEW',stage='official split intake',
             reasons=[k for k in ('official_id_gate_pass','exact_content_gate_pass','source_group_gate_pass') if not record[k]],
             development_split='not assigned after material intake failure',
             parity='not run',full_extraction='not run',model_fitting='not run'))
        raise SystemExit(2)
    save('gate_status.json',dict(status='STRUCTURAL_SPLITS_PASS',checkpoint='pending',parity='pending'))


if __name__ == '__main__':
    main()
