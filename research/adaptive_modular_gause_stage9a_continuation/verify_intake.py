"""Independently verify amended exclusions, splits, source flags and parity sample."""
import collections
import hashlib
import itertools
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'adaptive_modular_gause_stage9a_execution'
CACHE=ROOT.parents[2]/'.gause-stage9a-cache'


def read(name):
    return json.loads((ROOT/'intake'/name).read_text())


def main():
    contract=json.loads((ROOT/'configs/data_contract.json').read_text())
    original=json.loads((OLD/'intake/image_manifest.json').read_text())
    training=read('training_manifest.json'); test=read('test_manifest.json'); excluded=read('training_exclusions.json')
    by_id={r['image_id']:r for r in original if r['split']=='train'}
    assert {r['image_id'] for r in training}|{r['image_id'] for r in excluded}==set(by_id)
    assert not {r['image_id'] for r in training}&{r['image_id'] for r in excluded}
    original_test={r['image_id'] for r in original if r['split']=='test' and r['bucket']!=0}
    assert {r['image_id'] for r in test}==original_test
    byte_hashes={}; original_sources={}; source_roster=set()
    for split in ['train','test']:
        with zipfile.ZipFile(CACHE/f'clear10-{split}.zip') as z:
            for r in original:
                if r['split']!=split or (split=='test' and r['bucket']==0):continue
                digest=hashlib.sha256(z.read(r['path'])).hexdigest()
                assert digest==r['image_sha256']
                byte_hashes[(split,r['image_id'])]=digest
            for name in z.namelist():
                parts=name.split('/')
                if len(parts)!=4 or parts[1]!='labeled_metadata' or not parts[-1].endswith('.json'):continue
                for image_id,info in json.loads(z.read(name)).items():
                    if split=='train':source_roster.add(info['USER_ID'])
                    else:original_sources[image_id]=info['USER_ID']
    content=collections.defaultdict(list)
    for r in by_id.values():content[r['image_sha256']].append(r)
    test_hashes={byte_hashes[('test',r['image_id'])] for r in test}
    expected=set()
    for digest,rows in content.items():
        if digest in test_hashes or len({r['label'] for r in rows})>1:continue
        expected.add(min(rows,key=lambda r:(r['bucket'],int(r['image_id'])))['image_id'])
    assert expected=={r['image_id'] for r in training}
    assert len(training)==32983 and len(excluded)==17
    assert len({r['image_sha256'] for r in training})==32983
    assert not {r['image_sha256'] for r in training}&test_hashes
    for r in test:
        actual='represented' if original_sources[r['image_id']] in source_roster else 'absent'
        assert r['source_presence']==actual
        peers=[q for q in test if (q['bucket'],q['label'],q['image_sha256'])==(r['bucket'],r['label'],r['image_sha256'])]
        assert r['deduplicated_within_cell']==(int(r['image_id'])==min(int(q['image_id']) for q in peers))
    def order(rows,salt):
        return sorted(rows,key=lambda r:(hashlib.sha256(f"{salt}/{r['image_id']}".encode()).hexdigest(),int(r['image_id'])))
    for bucket in range(1,11):
        for label in sorted({r['label'] for r in training}):
            cell=[r for r in training if r['bucket']==bucket and r['label']==label]
            if bucket<=2:
                dev=order(cell,contract['development_salt'])[:int(len(cell)*.2+.5)]
                assert {r['image_id'] for r in dev}=={r['image_id'] for r in cell if r['partition'].startswith('development')}
                fit=order(dev,contract['development_fit_salt'])[:int(len(dev)*.8+.5)]
                assert {r['image_id'] for r in fit}=={r['image_id'] for r in cell if r['partition']=='development_fit'}
            for partition in ['development_fit','reporting']:
                sub=[r for r in cell if r['partition']==partition]
                a=order(sub,contract['half_salt'])[:int(len(sub)*.5+.5)]
                assert {r['image_id'] for r in a}=={r['image_id'] for r in sub if r['half']=='a'}
    development=[r for r in training if r['partition'].startswith('development')]
    selected=[]
    for bucket in (1,2):
        for label in sorted({r['label'] for r in training}):
            cell=[r for r in development if r['bucket']==bucket and r['label']==label]
            selected.append(order(cell,contract['parity_salt'])[0]['image_id'])
    remainder=order([r for r in development if r['image_id'] not in selected],contract['parity_salt'])[:10]
    selected+=[r['image_id'] for r in remainder]
    assert selected==[r['image_id'] for r in read('parity_sample.json')]
    for name,digest in read('manifest_lock.json').items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    for r in read('test_extraction_inputs.json'):
        assert set(r)=={'image_id','member'} and r['image_id'] in original_test
    result=dict(passed=True,eligible_training=32983,exclusions=17,primary_test=5500,
                secondary_deduplicated_test=sum(r['deduplicated_within_cell'] for r in test),
                all_source_image_hashes_recomputed=True,exclusion_and_split_rules_independently_verified=True,
                source_flags_checked_against_original_training_roster=True,parity_sample_rule_verified=True,
                parity_images=32,manifest_hashes_verified=True,
                limitation='Image-level intake passed; numerical parity and extraction resource gates remain pending.')
    (ROOT/'verification/amended_intake.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
