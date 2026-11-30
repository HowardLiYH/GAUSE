"""Freeze protocol, seeds, implementation, analysis and inherited source."""
import json,platform,subprocess,time
import numpy,scipy,matplotlib,pytest
from .common import ROOT,REPO,sha,save
def main():
    assert not (ROOT/'results/reporting').exists(),'Reporting must not precede source locking'
    assert json.loads((ROOT/'verification/preflight.json').read_text())['reporting_authorized_by_checks']
    prior=json.loads((ROOT/'verification/prior_files.json').read_text())['files']
    paths=[REPO/p for p in prior if p.endswith('.py')]
    paths+=list(ROOT.rglob('*.py'))
    paths+=[ROOT/p for p in ('PROTOCOL.md','MATHEMATICS.md','DESIGN_REVIEW.md','USER_STAGE5C_DIRECTIVE.md','configs/protocol.json','configs/seed_audit.json','verification/preflight.json')]
    files={str(p.relative_to(REPO)):sha(p) for p in sorted(set(paths))}
    save(ROOT/'configs/source_lock.json',dict(locked_unix=time.time(),base_commit='5aa2a583a80f5acac8368a1bb28a730c837ad257',files=files))
    save(ROOT/'configs/software.json',dict(python=platform.python_version(),platform=platform.platform(),machine=platform.machine(),numpy=numpy.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,pytest=pytest.__version__,workers=1,numerical_threads=1,
        reporting_seed_source='Top-level original_environments/calibration_environments/initializations in protocol.json. Nested calibration is an exact historical configuration copy; its old seeds are provenance only.'))
    print(json.dumps(dict(locked_files=len(files))))
if __name__=='__main__':main()
