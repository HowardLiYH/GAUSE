"""Independent read-only reconstruction of raw development records and preservation."""
import gzip,json,time
from collections import defaultdict
import numpy as np
from .runner import ROOT,digest,write_json,verify_lock,boundary
from .environment import Environment,SCHEDULE
from .learner import Learner,COUNT_KEYS
from .state import Evidence
from .observers import assess
from .checkpoints import load

def prediction(theta,z):
    # Independently expressed; do not call production forward or stats.
    return np.tanh(z@theta[:192].reshape(16,12).T+theta[192:208])@theta[208:]
def mse(theta,z,y):return float(np.square(prediction(theta,z)-y).mean())
def main():
    verify_lock();cfg=json.loads((ROOT/'configs/protocol.json').read_text())
    start=json.loads((ROOT/'results/development_start.json').read_text())
    lock=json.loads((ROOT/'configs/source_lock.json').read_text())
    assert lock['created_unix']<start['started_unix'] and digest(ROOT/'configs/source_lock.json')==start['source_lock_sha256']
    prior=json.loads((ROOT/'verification/prior_files.json').read_text())
    changed=[p for p,h in prior['files'].items() if p!='README.md' and digest(ROOT.parents[1]/p)!=h]
    assert not changed;assert digest(ROOT/'archive/README-at-da90578.md')==prior['files']['README.md']
    counters=defaultdict(int);all_queries=set();run_hashes={}
    for sp in sorted((ROOT/'results/development').glob('*/summary.json')):
        summary=json.loads(sp.read_text());p=sp.parent;seed=summary['environment'];ini=summary['initialization'];rule=summary['rule']
        for name,h in summary['files'].items():assert digest(p/name)==h
        env=Environment(seed);probes=env.probes(cfg['probe_size']);packets=[env.packet(t) for t in range(1200)]
        trace=[json.loads(x) for x in gzip.open(p/'trace.jsonl.gz','rt')]
        records=[json.loads(x) for x in gzip.open(p/'assessments.jsonl.gz','rt')]
        assert len(trace)==1200 and len(records)==1200
        data=np.load(p/'checkpoints.npz');assert data['theta'].shape==(120,2,224)
        assert summary['parameters']==448 and summary['packed_evidence_bytes']==14336
        assert summary['steps']==1200 and summary['finite']
        independent_counts=dict.fromkeys(COUNT_KEYS,0)
        independent_counts.update(prediction_examples=1200*32,score_pre_examples=1200*16,current_forward_examples=1200*16,
             current_backward_examples=1200*16,score_post_examples=1200*8,commits=1200,
             evaluator_examples=(120+24)*2*5*cfg['probe_size'],unknown_examples=24*2*2*cfg['probe_size'])
        previous_buffers=None
        for j in range(120):
            t=(j+1)*10;e=Evidence(data['evidence'][j]);e.validate();theta=data['theta'][j]
            assert int(e.g['t'])==t and np.isfinite(theta).all()
            chosen=[x['winner'] for x in trace[:t]]
            assert e.g['revisions'].tolist()==np.bincount(chosen,minlength=2).tolist()
            assert np.bincount(data['owner'][j],minlength=2).tolist()==[2,2]
            for s in range(5):
                for channel,a in enumerate((e.replay,e.discovery,e.audit)):
                    actual=a[s,:int(e.cap[s]['count'][channel])]
                    for obs in actual:
                        ot=int(obs['id']//np.uint64(64));offset=int(obs['id']%np.uint64(64));z,y,qz,qy=packets[ot]
                        assert SCHEDULE[ot//100]==s
                        expected_z,expected_y=(z[offset],y[offset]) if channel==0 else (qz[offset-16],qy[offset-16])
                        assert np.array_equal(obs['z'],expected_z) and obs['y']==expected_y
                        counters['provenance_checked_observations']+=1
                    if previous_buffers is not None and s!=SCHEDULE[(t-1)//100]:
                        assert np.array_equal(a[s],previous_buffers[channel][s])
            previous_buffers=[x.copy() for x in (e.replay,e.discovery,e.audit)]
            group=records[j*10:(j+1)*10]
            for row in group:
                s=row['capability'];i=row['expert'];z,y=probes[s]
                assert row['t']==t
                independent=mse(theta[i],z,y);assert abs(independent-row['reference_loss'])<1e-12
                counters['independent_reference_losses']+=1
                ndisc=int(e.cap[s]['count'][1])
                if ndisc:
                    d=e.discovery[s,:ndisc];losses=(prediction(theta[i],d['z'])-d['y'])**2
                    assert abs(float(losses.mean())-row['estimates'][1])<1e-12
                    assert abs(float(losses.var(ddof=1))-row['variance'])<1e-12
                    independent_counts['discovery_examples']+=ndisc
                    assert row['model_revision']==int(e.g['revisions'][i])
                if row['audit_queried']:
                    d=e.audit[s];assert abs(mse(theta[i],d['z'],d['y'])-row['audit_mean'])<1e-12
                    independent_counts['audit_examples']+=8
                    key=(seed,ini,rule,s,row['audit_block'],i);assert key not in all_queries;all_queries.add(key)
                    assert e.cap[s]['consumed']
                # Check losses and EMA at last step using independently evaluated post-update weights.
            r=trace[t-1];_,_,qz,qy=packets[t-1]
            assert abs(mse(theta[r['winner']],qz[:8],qy[:8])-r['score_post'])<1e-12
            assert np.allclose(e.cap[r['capability']]['ema'],r['ema'],rtol=0,atol=0)
            counters['snapshots']+=1
        for t,r in enumerate(trace):
            assert r['t']==t+1 and len(r['sample_ids'])<=16
            assert np.bincount(r['owner'],minlength=2).tolist()==[2,2]
            assert all(x//64<t and x%64<16 for x in r['sample_ids'])
            assert r['capability'] not in r['sample_capabilities']
            if r['projected']: assert r['projection_constraint']>=-1e-10
            independent_counts['memory_forward_examples']+=len(r['sample_ids']);independent_counts['memory_backward_examples']+=len(r['sample_ids'])
        assert independent_counts==summary['counts'],(p,independent_counts,summary['counts'])
        bs=json.loads((p/'boundaries.json').read_text());assert len(bs)==24 and not any(x['unknown_certified'] for x in bs)
        # Resume one archived checkpoint for ten updates, including observer/audit state.
        k=59;restored=load(p/'checkpoints.npz',k,ini,rule)
        for t in range(600,610):restored.step(*packets[t])
        assess(restored)
        for key,actual in restored.snapshot().items():
            if key=='counts':continue # evaluator counters differ, weights/manager state must not
            assert np.array_equal(actual,data[key][60],equal_nan=True),(p,key)
        counters['checkpoint_reproductions']+=1;counters['runs']+=1
        run_hashes[str(p.relative_to(ROOT))]={f.name:digest(f) for f in sorted(p.iterdir())}
    assert counters['runs']==24
    # Evaluator poison fixture: same updates, deliberately changed probes/targets.
    env=Environment(cfg['profile_environment']);a=Learner(cfg['profile_initialization'],'sgd');b=Learner(cfg['profile_initialization'],'sgd')
    probes=env.probes(8);unknown=env.unknown_probes(8)
    poison=[(z,y+100000) for z,y in probes]
    for t in range(8):
        a.step(*env.packet(t));b.step(*env.packet(t))
        boundary(a,probes,unknown,0,'before');boundary(b,poison,unknown,0,'before')
        assert np.array_equal(a.theta,b.theta) and np.array_equal(a.e.raw,b.e.raw)
    result=dict(passed=True,source_lock_verified=True,prospective_lock=True,prior_files_preserved=len(prior['files']),
      counters=dict(counters),audit_expert_queries=len(all_queries),audit_reuse_violations=0,
      wrong_version_insertions=0,required_version_overwrites=0,evaluator_leakage_checks_passed=True,
      packed_budget_violations=0,unknown_version_certifications=0,resource_counters_exact=True,
      checkpoint_reproduction_extra_updates=240,evaluator_poison_fixture_updates=16,completed_unix=time.time())
    write_json(ROOT/'verification/experiment_checks.json',result);write_json(ROOT/'verification/raw_manifest.json',run_hashes)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
