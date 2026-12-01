"""Preserve pre-stage files and lock the approved contract before fresh reporting."""
import json
import platform
import subprocess
import sys
import time
import numpy
import scipy
import pytest
from .common import ROOT,REPO,save,sha


def main():
    assert not (ROOT/'results/reporting_start.json').exists()
    assert json.loads((ROOT/'verification/preflight.json').read_text())['reporting_authorized_by_checks']
    old=ROOT.parent/'adaptive_modular_gause_stage6a'
    for name,expected in json.loads((old/'configs/stage6b_proposal_lock.json').read_text())['files'].items():assert sha(REPO/name)==expected
    assert sha(ROOT/'archive/APPROVED_PROTOCOL_V1.md')==sha(old/'STAGE6B_PROPOSED_PROTOCOL.md')
    cfg=json.loads((ROOT/'configs/protocol.json').read_text());seeds=json.loads((old/'configs/stage6b_seed_proposal.json').read_text())
    assert cfg['environments']==seeds['environments'] and cfg['initializations']==seeds['initializations']
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=REPO).decode().strip('\0').split('\0')
    assert not any(p.startswith('research/adaptive_modular_gause_stage6b/') for p in tracked)
    prior={p:sha(REPO/p) for p in tracked}
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO).decode().strip()
    assert head=='4b174dc853b9eda87db2cd35962ee6fc85e6df62'
    save(ROOT/'verification/prior_files.json',dict(commit=head,files=prior))
    save(ROOT/'verification/runtime.json',dict(python=sys.version,platform=platform.platform(),machine=platform.machine(),
        numpy=numpy.__version__,scipy=scipy.__version__,pytest=pytest.__version__,workers=1,numerical_threads=1))
    selected=[REPO/p for p in tracked if p.endswith('.py')]
    selected.extend(p for p in ROOT.rglob('*.py') if 'archive' not in p.parts)
    selected.extend([ROOT/'PROTOCOL.md',ROOT/'USER_APPROVAL.md',ROOT/'configs/protocol.json',ROOT/'verification/preflight.json',
        old/'MATHEMATICS.md',old/'STAGE6B_PROPOSED_PROTOCOL.md',old/'configs/stage6b_seed_proposal.json',old/'configs/stage6b_proposal_lock.json'])
    save(ROOT/'configs/source_lock.json',dict(base_commit=head,locked_unix=time.time(),reporting_not_started=True,
        files={p.relative_to(REPO).as_posix():sha(p) for p in sorted(set(selected))}))
    print(json.dumps(dict(prior_files=len(prior),locked_files=len(set(selected)),fresh_environments=cfg['environments'],reporting_not_started=True)),flush=True)


if __name__=='__main__':main()
