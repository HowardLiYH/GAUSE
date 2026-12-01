"""Apply only the approved image exclusions/splits; freeze parity and sensitivities."""
import collections
import hashlib
import itertools
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/'adaptive_modular_gause_stage9a_execution'
CACHE = ROOT.parents[2]/'.gause-stage9a-cache'
CONTRACT = json.loads((ROOT/'configs/data_contract.json').read_text())
CLASSES = ['BACKGROUND','baseball','bus','camera','cosplay','dress','hockey','laptop','racing','soccer','sweater']
SCHEDULE = ['1a','2a','3a','4a','1b','5a','2b','6a','3b','7a','4b','8a','5b','9a','6b','10a','7b','8b','9b','10b']


def dump(name, obj):
    (ROOT/'intake'/name).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')


def hashed(row, salt):
    return hashlib.sha256((salt+'/'+row['image_id']).encode()).hexdigest(),int(row['image_id'])


def take(rows, fraction, salt):
    ordered = sorted(rows,key=lambda r:hashed(r,salt))
    count = int(len(rows)*fraction+.5)
    return ordered[:count],ordered[count:]


def groups(rows, key):
    out = collections.defaultdict(list)
    for row in rows:
        out[row[key]].append(row)
    return out


def source_overlap(left, right):
    a,b=groups(left,'source_group'),groups(right,'source_group')
    shared=a.keys()&b.keys()
    return dict(shared_source_groups=len(shared),left_images=sum(len(a[k]) for k in shared),
                right_images=sum(len(b[k]) for k in shared))


def public(row):
    return {k:v for k,v in row.items() if k!='source_group'}


def ordered_stream(rows,seed,bucket,half):
    salt=f"{CONTRACT['stream_order_salt']}/{seed}/{bucket}/{half}"
    return sorted(rows,key=lambda r:hashed(r,salt))


def main():
    reference=json.loads((OLD/'verification/independent_stop_checks.json').read_text())
    manifest=json.loads((OLD/'intake/image_manifest.json').read_text())
    by_id={(r['split'],r['image_id']):r for r in manifest}
    archives={}
    for split in ['train','test']:
        path=CACHE/f'clear10-{split}.zip'
        with path.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        assert digest==reference['archive_sha256'][split]
        archives[split]=digest
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                parts=name.split('/')
                if len(parts)==4 and parts[1]=='labeled_metadata' and parts[3].endswith('.json'):
                    for image_id,info in json.loads(z.read(name)).items():
                        row=by_id[(split,image_id)]
                        assert row['path']==split+'/'+info['IMG_PATH']
                        assert info['USER_ID']
                        row['source_group']=hashlib.sha256(('stage9a-source-group/'+info['USER_ID']).encode()).hexdigest()
    assert all('source_group' in r for r in manifest)
    train=[r for r in manifest if r['split']=='train']
    test=[r for r in manifest if r['split']=='test' and r['bucket']!=0]
    assert len(train)==33000 and len(test)==5500
    original_roster={r['source_group'] for r in train}
    test_hashes={r['image_sha256'] for r in test}
    excluded=[]
    eligible=[]
    train_duplicates=[]
    for digest,content in sorted(groups(train,'image_sha256').items()):
        ordered=sorted(content,key=lambda r:(r['bucket'],int(r['image_id'])))
        if len(content)>1:
            train_duplicates.append(dict(sha256=digest,members=[public(r) for r in ordered],
                                         conflicting_labels=len({r['label'] for r in content})>1))
        if digest in test_hashes:
            drop=ordered; reason='content_matches_approved_test'
        elif len({r['label'] for r in content})>1:
            drop=ordered; reason='conflicting_training_labels'
        else:
            eligible.append(ordered[0]); drop=ordered[1:]; reason='noncanonical_training_duplicate'
        for row in drop:
            excluded.append(public(row)|{'exclusion_reason':reason})
    assert len(train_duplicates)==16
    assert any(r['image_id']=='5593352501' and r['exclusion_reason']=='content_matches_approved_test' for r in excluded)
    assert len(eligible)+len(excluded)==33000
    assert len({r['image_sha256'] for r in eligible})==len(eligible)
    assert not {r['image_sha256'] for r in eligible}&test_hashes
    assert not {r['image_id'] for r in eligible}&{r['image_id'] for r in test}
    for b in range(1,11):
        for c in CLASSES:
            cell=[r for r in eligible if r['bucket']==b and r['label']==c]
            assert cell
            if b in CONTRACT['development_buckets']:
                development,reporting=take(cell,.2,CONTRACT['development_salt'])
                fitting,evaluation=take(development,.8,CONTRACT['development_fit_salt'])
                assert fitting and evaluation
                for r in evaluation:r.update(partition='development_evaluation',half=None)
                first,second=take(fitting,.5,CONTRACT['half_salt'])
                for half,part in [('a',first),('b',second)]:
                    for r in part:r.update(partition='development_fit',half=half)
            else:
                reporting=cell
            first,second=take(reporting,.5,CONTRACT['half_salt'])
            assert first and second
            for half,part in [('a',first),('b',second)]:
                for r in part:r.update(partition='reporting',half=half)
    assert all('partition' in r for r in eligible)
    development=[r for r in eligible if r['partition'].startswith('development')]
    parity=[]
    for b in (1,2):
        for c in CLASSES:
            cell=[r for r in development if r['bucket']==b and r['label']==c]
            parity.append(min(cell,key=lambda r:hashed(r,CONTRACT['parity_salt'])))
    selected={r['image_id'] for r in parity}
    parity+=sorted([r for r in development if r['image_id'] not in selected],key=lambda r:hashed(r,CONTRACT['parity_salt']))[:10]
    assert len(parity)==len({r['image_id'] for r in parity})==32
    for r in test:
        r['source_presence']='represented' if r['source_group'] in original_roster else 'absent'
        r['deduplicated_within_cell']=False
    test_duplicates=[]
    for digest,content in sorted(groups(test,'image_sha256').items()):
        cells=collections.defaultdict(list)
        for r in content:cells[(r['bucket'],r['label'])].append(r)
        for cell in cells.values():min(cell,key=lambda r:int(r['image_id']))['deduplicated_within_cell']=True
        if len(content)>1:
            test_duplicates.append(dict(sha256=digest,members=[public(r) for r in sorted(content,key=lambda r:int(r['image_id']))],
                                        spans_cells=len(cells)>1,spans_buckets=len({r['bucket'] for r in content})>1,
                                        spans_classes=len({r['label'] for r in content})>1))
    assert len(test_duplicates)==3
    assert sum(r['source_presence']=='represented' for r in test)==3602
    partitions={}
    for name,half in [('development_fit','a'),('development_fit','b'),('development_evaluation',None),('reporting','a'),('reporting','b')]:
        key=name+('_'+half if half else '')
        partitions[key]=[r for r in eligible if r['partition']==name and r['half']==half]
    partitions['test_primary']=test
    overlaps=[]
    for (a,left),(b,right) in itertools.combinations(partitions.items(),2):
        assert not {r['image_id'] for r in left}&{r['image_id'] for r in right}
        assert not {r['image_sha256'] for r in left}&{r['image_sha256'] for r in right}
        overlaps.append(dict(left=a,right=b,**source_overlap(left,right)))
    for b in range(1,11):
        a=[r for r in partitions['reporting_a'] if r['bucket']==b]
        other=[r for r in partitions['reporting_b'] if r['bucket']==b]
        overlaps.append(dict(left=f'reporting_{b}a',right=f'reporting_{b}b',**source_overlap(a,other)))
    overlaps.append(dict(left='all_development',right='all_reporting',**source_overlap(development,partitions['reporting_a']+partitions['reporting_b'])))
    counts=[]
    subgroup_counts=[]
    partition_ids={name:{r['image_id'] for r in part} for name,part in partitions.items()}
    for b in range(1,11):
        for c in CLASSES:
            cell=[r for r in eligible if r['bucket']==b and r['label']==c]
            counts.append(dict(bucket=b,label=c,original=300,eligible=len(cell),excluded=300-len(cell),
                               **{name:sum(r['image_id'] in ids for r in cell) for name,ids in partition_ids.items() if name!='test_primary'}))
            t=[r for r in test if r['bucket']==b and r['label']==c]
            subgroup_counts.append(dict(bucket=b,label=c,primary=len(t),represented=sum(r['source_presence']=='represented' for r in t),
                                        absent=sum(r['source_presence']=='absent' for r in t),deduplicated=sum(r['deduplicated_within_cell'] for r in t)))
    metric_validity=[]
    for b in range(1,11):
        for group in ['represented','absent','deduplicated']:
            missing=[r['label'] for r in subgroup_counts if r['bucket']==b and r[group]==0]
            metric_validity.append(dict(bucket=b,subgroup=group,eleven_class_macro_defined=not missing,missing_classes=missing))
    episodes=[]
    for ep in SCHEDULE:
        b,half=int(ep[:-1]),ep[-1]
        rows=[r for r in eligible if r['partition']=='reporting' and r['bucket']==b and r['half']==half]
        episodes.append(dict(episode=ep,images=len(rows),batches=(len(rows)+15)//16,last_batch_size=(len(rows)-1)%16+1))
    assert episodes[0]['images']>=32*16
    order_checks=[]
    for seed in CONTRACT['reporting_order_seeds']:
        stream_digest=hashlib.sha256()
        minimum=100000
        for ep in SCHEDULE:
            b,h=int(ep[:-1]),ep[-1]
            rows=[r for r in eligible if r['partition']=='reporting' and r['bucket']==b and r['half']==h]
            ordered=ordered_stream(rows,seed,b,h)
            for r in ordered:stream_digest.update((r['image_id']+'\n').encode())
            primary=ordered[512:] if ep=='1a' else ordered
            sizes=collections.Counter(r['label'] for r in primary)
            assert set(sizes)==set(CLASSES)
            minimum=min(minimum,min(sizes.values()))
        order_checks.append(dict(seed=seed,stream_id_sha256=stream_digest.hexdigest(),minimum_primary_cell=minimum))
    # No raw source identifiers enter the public manifests or future learner records.
    dump('training_manifest.json',[public(r) for r in sorted(eligible,key=lambda r:int(r['image_id']))])
    dump('training_exclusions.json',sorted(excluded,key=lambda r:int(r['image_id'])))
    dump('training_duplicate_groups.json',train_duplicates)
    dump('counts_by_bucket_class.json',counts)
    dump('test_manifest.json',[public(r) for r in sorted(test,key=lambda r:int(r['image_id']))])
    dump('test_duplicate_groups.json',test_duplicates)
    dump('test_subgroup_counts.json',subgroup_counts)
    dump('test_subgroup_metric_validity.json',metric_validity)
    dump('source_group_overlap.json',overlaps)
    dump('parity_sample.json',[public(r)|{'selection_sha256':hashed(r,CONTRACT['parity_salt'])[0]} for r in parity])
    dump('test_extraction_inputs.json',[dict(image_id=r['image_id'],member=r['path']) for r in sorted(test,key=lambda r:int(r['image_id']))])
    dump('reporting_packet_counts.json',dict(episodes=episodes,total_images=sum(x['images'] for x in episodes),
                                            batches_per_trajectory=sum(x['batches'] for x in episodes),order_checks=order_checks))
    status=dict(status='AMENDED_IMAGE_LEVEL_INTAKE_PASS',archive_sha256=archives,original_training=33000,
                eligible_training=len(eligible),excluded_training=len(excluded),
                exclusion_reasons=dict(collections.Counter(r['exclusion_reason'] for r in excluded)),
                partition_counts={k:len(v) for k,v in partitions.items()},primary_test=5500,
                secondary_test_deduplicated=sum(r['deduplicated_within_cell'] for r in test),
                source_represented_test=3602,source_absent_test=1898,parity_sample_frozen=32,
                image_ids_and_bytes_disjoint_across_partitions=True,photographer_overlap_disclosed=True,
                perceptual_near_duplicate_certification=False,parity='not yet run',feature_availability='pending parity and extraction gates')
    dump('amended_intake.json',status)
    outputs=[p for p in (ROOT/'intake').glob('*.json') if p.name!='manifest_lock.json']
    lock={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(outputs)}
    lock['configs/data_contract.json']=hashlib.sha256((ROOT/'configs/data_contract.json').read_bytes()).hexdigest()
    dump('manifest_lock.json',lock)
    print(json.dumps(status),flush=True)


if __name__=='__main__':
    main()
