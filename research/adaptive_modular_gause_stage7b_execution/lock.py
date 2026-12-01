"""Freeze approved source, dependencies, methods and passed checks before reporting."""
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
    paths.add(ROOT/'USER_APPROVAL.md')
    paths.update(ROOT/'verification'/n for n in ('preflight.json','preflight_checks.json','preflight_extras.json','tests_final.log'))
    for module in list(sys.modules.values()):
        name=getattr(module,'__file__',None)
        if not name:continue
        p=Path(name).resolve()
        if p.is_relative_to(REPO) and p.suffix=='.py' and '.venv' not in p.parts:paths.add(p)
    save(ROOT/'configs/source_lock.json',dict(approved_protocol_commit='ff0f28c7c6dc3fa9aec15d9e04a06182a902af79',
        scope='Implementation, analysis, independent verification, figures, tests, imported repository dependencies, approved methods and passed gate',
        files={str(p.resolve().relative_to(REPO)):sha(p) for p in sorted(paths)}))
    print(json.dumps(dict(locked_files=len(paths),reporting_environments_opened=False)),flush=True)
if __name__=='__main__':main()
