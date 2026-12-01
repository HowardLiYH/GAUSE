import json,subprocess,time
from .common import ROOT,REPO,PRIOR,sha,save
def main():
    prior=subprocess.check_output(['git','ls-files','-z'],cwd=REPO).decode().split('\0')[:-1]
    save(ROOT/'verification/prior_files.json',dict(commit='ca57925f81a889651db2c3d71b4bc889e4eaf4c6',files={p:sha(REPO/p) for p in prior}))
    profiles=[json.loads(p.read_text()) for p in (ROOT/'results/profile').glob('*/summary.json')];assert len(profiles)==4
    ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    used=sum(r['charged_cpu_seconds'] for r in ledger);maximum=max(r['cpu_seconds'] for r in profiles);projected=used+2*96*maximum+1200
    save(ROOT/'verification/profile.json',dict(profile_runs=4,states_per_run=119,cpu_per_run=[r['cpu_seconds'] for r in profiles],
        already_charged=used,projected_total_with_twofold_multiplier_and_1200_reserve=projected,fits_budget=projected<7200,new_training_updates=0))
    assert projected<7200
    files=[REPO/p for p in prior if p.endswith('.py')]
    files+=list(ROOT.glob('*.py'))+list((ROOT/'tests').glob('*.py'))+[ROOT/'OFFLINE_PROTOCOL.md',ROOT/'USER_STAGE6A_DIRECTIVE.md']
    save(ROOT/'configs/source_lock.json',dict(locked_unix=time.time(),files={str(p.relative_to(REPO)):sha(p) for p in sorted(set(files))}))
    print(json.dumps(dict(prior_files=len(prior),profile_projected_cpu=projected,lock_before_offline=True)))
if __name__=='__main__':main()
