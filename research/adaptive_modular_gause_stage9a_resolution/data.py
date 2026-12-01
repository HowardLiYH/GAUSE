"""External read-only feature stores; learners receive only current packets."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'adaptive_modular_gause_stage9a_continuation'
CACHE=ROOT.parents[2]/'.gause-stage9a-cache/stage9a-resolution'
CLASSES=['BACKGROUND','baseball','bus','camera','cosplay','dress','hockey','laptop','racing','soccer','sweater']
SCHEDULE=['1a','2a','3a','4a','1b','5a','2b','6a','3b','7a','4b','8a','5b','9a','6b','10a','7b','8b','9b','10b']
MATRIX=json.loads((ROOT.parent/'adaptive_modular_gause_stage9a/configs/matrix.json').read_text())['configurations']

def order_key(seed,bucket,half,image_id):
    return hashlib.sha256(f'stage9a-stream-order-v1/{seed}/{bucket}/{half}/{image_id}'.encode()).digest(),int(image_id)

class Data:
    def __init__(self,mode):
        self.mode=mode
        gate=json.loads((ROOT/'intake/final_data_gate.json').read_text());assert gate['status']=='PASS'
        for name,digest in gate['files'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
        self.rows=json.loads((OLD/'intake/training_manifest.json').read_text())
        self.features=np.load(CACHE/'train_features.npy',mmap_mode='r')
        self.labels=np.array([CLASSES.index(r['label']) for r in self.rows],np.int64)
        self.contexts=np.array([r['bucket']-1 for r in self.rows],np.int64)
        self.ids=np.array([int(r['image_id']) for r in self.rows],np.uint64)
        self.evals={};self.schedule=['1a','2a','1b','2b'] if mode=='development' else SCHEDULE
        if mode=='reporting':
            test=json.loads((OLD/'intake/test_manifest.json').read_text());by_id={r['image_id']:r for r in test}
            fm=json.loads((ROOT/'intake/test_feature_manifest.json').read_text())
            self.test_rows=[by_id[r['image_id']] for r in fm['records']]
            self.test_features=np.load(CACHE/'test_features.npy',mmap_mode='r')
            for b in range(10):
                ix=np.array([i for i,r in enumerate(self.test_rows) if r['bucket']==b+1])
                rs=[self.test_rows[i] for i in ix]
                self.evals[b]=(ix,np.array([CLASSES.index(r['label']) for r in rs]),
                               {'primary':np.ones(len(ix),bool),'source_represented':np.array([r['source_presence']=='represented' for r in rs]),
                                'source_absent':np.array([r['source_presence']=='absent' for r in rs]),
                                'deduplicated':np.array([r['deduplicated_within_cell'] for r in rs])})
        else:
            ev=np.array([i for i,r in enumerate(self.rows) if r['partition']=='development_evaluation'])
            if mode=='development':
                for b in range(2):
                    ix=ev[self.contexts[ev]==b];self.evals[b]=(ix,self.labels[ix],{'primary':np.ones(len(ix),bool)})
            else:
                # Engineering probes repeat development images, never test feature vectors.
                counts=json.loads((OLD/'intake/test_subgroup_counts.json').read_text())
                for b in range(10):
                    ix=np.concatenate([np.resize(ev[self.labels[ev]==c],50) for c in range(11)])
                    represented=np.zeros(550,bool);dedup=np.zeros(550,bool)
                    for c,label in enumerate(CLASSES):
                        cell=next(r for r in counts if r['bucket']==b+1 and r['label']==label)
                        represented[c*50:c*50+cell['represented']]=True
                        dedup[c*50:c*50+cell['deduplicated']]=True
                    self.evals[b]=(ix,self.labels[ix],{'primary':np.ones(550,bool),'source_represented':represented,'source_absent':~represented,'deduplicated':dedup})
        self.packet_counts=json.loads((OLD/'intake/reporting_packet_counts.json').read_text())
    def episodes(self,seed):
        clock=0
        for episode in self.schedule:
            b=int(episode[:-1]);half=episode[-1]
            if self.mode=='preflight':
                eligible=[i for i,r in enumerate(self.rows) if r['partition']=='development_fit' and r['half']==half]
                eligible.sort(key=lambda i:order_key(seed,b,half,self.rows[i]['image_id']))
                count=next(r['images'] for r in self.packet_counts['episodes'] if r['episode']==episode)
                ix=np.resize(np.array(eligible),count)
                ids=np.arange(clock,clock+count,dtype=np.uint64)+1000000000000;clock+=count
            else:
                partition='development_fit' if self.mode=='development' else 'reporting'
                eligible=[i for i,r in enumerate(self.rows) if r['partition']==partition and r['bucket']==b and r['half']==half]
                eligible.sort(key=lambda i:order_key(seed,b,half,self.rows[i]['image_id']))
                ix=np.array(eligible);ids=self.ids[ix]
            yield episode,b-1,ix,ids
    def eval_features(self,ix):return self.test_features[ix] if self.mode=='reporting' else self.features[ix]
