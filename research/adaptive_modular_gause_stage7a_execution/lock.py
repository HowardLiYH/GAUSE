"""Freeze approved scientific source and dependencies before fresh reporting."""
import json,sys
from pathlib import Path
from . import runner,analyze,verify,figures,preflight
from .common import ROOT,REPO,PROPOSAL,save,sha

def main():
    assert not (ROOT/'results/reporting_start.json').exists()
    gate=json.loads((ROOT/'verification/preflight.json').read_text());assert gate['reporting_authorized_by_checks']
    paths=set(ROOT.glob('*.py'))|set((ROOT/'tests').glob('*.py'))|set((ROOT/'configs').glob('*.json'))
    paths.discard(ROOT/'configs/source_lock.json')
    paths.update(PROPOSAL.glob('*.md'));paths.update((PROPOSAL/'configs').glob('*.json'))
    paths.add(ROOT/'USER_APPROVAL.md');paths.add(ROOT/'verification/preflight.json')
    paths.add(ROOT/'verification/preflight_checks.json');paths.add(ROOT/'verification/preflight_extras.json')
    for module in list(sys.modules.values()):
        name=getattr(module,'__file__',None)
        if not name:continue
        p=Path(name).resolve()
        if p.is_relative_to(REPO) and p.suffix=='.py' and '.venv' not in p.parts:paths.add(p)
    files={str(p.resolve().relative_to(REPO)):sha(p) for p in sorted(paths)}
    save(ROOT/'configs/source_lock.json',dict(approved_protocol_commit='3bb01d7213c6fdaaccdc3f91099bac3a12989a5f',
        scope='All implementation, analysis, verification, plotting, tests, imported repository dependencies, approved protocol and completed gate artifacts',files=files))
    print(json.dumps(dict(locked_files=len(files),reporting_environments_opened=False)),flush=True)
if __name__=='__main__':main()
