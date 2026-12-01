"""Future seed identifiers only: no environment construction or training."""
import json,re,subprocess
from .common import ROOT,REPO,sha,save
def main():
    used=set();sources={}
    for name in subprocess.check_output(['git','ls-files','-z'],cwd=REPO).decode().split('\0')[:-1]:
        p=REPO/name
        if p.suffix not in ('.py','.md','.json','.jsonl','.csv','.yaml','.yml'):continue
        text=p.read_text(errors='replace');used.update(map(int,re.findall(r'(?<![\w.])\d{1,10}(?![\w.])',text)))
        if any(x in text.lower() for x in ('seed','environment','initialization')):sources[name]=sha(p)
    def select(start,n):
        out=[]
        while len(out)<n:
            if start not in used:out.append(start);used.add(start)
            start+=1
        return out
    env=select(91001,12);init=select(92001,2)
    save(ROOT/'configs/stage6b_seed_proposal.json',dict(status='Proposed only; no generation, model initialization or training authorized',
        based_on_commit='ca57925f81a889651db2c3d71b4bc889e4eaf4c6',procedure='First unused identifiers >=91001 (12 environments) and >=92001 (2 initializations), excluding conservative numeric literals in all pre-Stage6A tracked text artifacts.',
        environments=env,initializations=init,source_file_hashes=sources,excluded_value_count=len(used)-14,reporting_trajectories=144))
    save(ROOT/'configs/stage6b_proposal_lock.json',dict(status='Version 1 proposed contract; requires separate approval',
        files={str(p.relative_to(REPO)):sha(p) for p in (ROOT/'STAGE6B_PROPOSED_PROTOCOL.md',ROOT/'configs/stage6b_seed_proposal.json',ROOT/'MATHEMATICS.md')}))
    print(json.dumps(dict(proposed_environments=env,proposed_initializations=init,no_data_generated=True)))
if __name__=='__main__':main()
