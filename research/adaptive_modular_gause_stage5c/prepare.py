"""Outcome-free seed audit, metadata balancing, preservation and configuration."""
import ast,hashlib,json,re,subprocess,time
from dataclasses import asdict
from pathlib import Path
from research.assignment_followup.core import family_metadata
from research.adaptive_modular_gause.core.engine import CFG
from .common import ROOT,REPO,sha,save

def main():
    names=subprocess.check_output(['git','ls-files','-z'],cwd=REPO).decode().split('\0')[:-1]
    prior={p:sha(REPO/p) for p in names};save(ROOT/'verification/prior_files.json',dict(commit='5aa2a583a80f5acac8368a1bb28a730c837ad257',files=prior))
    used=set();sources={};structured=set()
    def walk(v,key=''):
        if isinstance(v,dict):
            for k,x in v.items():walk(x,key+'/'+str(k))
        elif isinstance(v,list):
            for x in v:walk(x,key)
        elif type(v) is int and any(s in key.lower() for s in ('seed','environment','init')):structured.add(v)
    for name in names:
        p=REPO/name
        if p.suffix not in ('.json','.jsonl','.py','.md','.csv','.yaml','.yml'):continue
        txt=p.read_text(errors='replace');used.update(map(int,re.findall(r'(?<![\w.])\d{1,10}(?![\w.])',txt)))
        if 'seed' not in txt.lower():continue
        sources[name]=prior[name]
        try:
            if p.suffix=='.json':walk(json.loads(txt))
            elif p.suffix=='.jsonl':
                for line in txt.splitlines():walk(json.loads(line))
        except ValueError:pass
    used|=structured
    groups={g:[] for g in ('0011','0101','0110')};inspected=[];seed=61001
    while any(len(v)<4 for v in groups.values()):
        if seed not in used:
            fam,group=family_metadata(seed);selected=len(groups[group])<4
            row=dict(seed=seed,group=group,family=fam,selected=selected);inspected.append(row)
            if selected:groups[group].append(row)
        seed+=1
        if seed>71000:raise RuntimeError('Metadata candidate bound exhausted')
    reserved=used|{r['seed'] for r in inspected}
    def fresh(start,count):
        out=[]
        while len(out)<count:
            if start not in reserved:out.append(start);reserved.add(start)
            start+=1
        return out
    cal=fresh(71001,12);init=fresh(81001,2)
    envs=sorted(sum(groups.values(),[]),key=lambda r:r['seed'])
    audit=dict(procedure='Conservative numeric-literal exclusion plus structured seed audit; first4 metadata pairing members >=61001, first12 unused >=71001, first2 init >=81001',
        prior_seed_bearing_files=sources,prior_structured_values=sorted(structured),excluded_numeric_values=sorted(used),
        original_inspected=inspected,original_selected=envs,calibration_selected=cal,initializations=init,
        overlap=sorted((set(cal+init+[x['seed'] for x in envs]))&used))
    assert not audit['overlap'];save(ROOT/'configs/seed_audit.json',audit)
    old=json.loads((ROOT.parent/'adaptive_modular_gause_stage5a/configs/protocol.json').read_text())
    cfg=dict(probe_size=2048,policies=['balanced','nonempty','unrestricted'],rules=['sgd','agem'],original=asdict(CFG),calibration=old,
        original_environments=envs,calibration_environments=cal,initializations=init,reporting_trajectories=432,
        preflight_original_environment=26005,preflight_original_initialization=6402,preflight_calibration_environment=51001,preflight_calibration_initialization=51008,
        primary_family=12,secondary_family=6,benefit_margin=.1,minimum_improving=8,retention_abs=.01,retention_relative=.1,
        retention_calibration='20 served/best endpoints in PROTOCOL.md',workers=1,numerical_threads=1,cpu_ceiling=7200)
    save(ROOT/'configs/protocol.json',cfg)
    print(json.dumps(dict(prior_files=len(prior),original=[r['seed'] for r in envs],calibration=cal,initializations=init,overlap=audit['overlap'])))
if __name__=='__main__':main()
