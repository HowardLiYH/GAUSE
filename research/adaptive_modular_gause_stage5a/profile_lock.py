"""Profile bounded fixture, inspect actual layout, then freeze pre-development sources."""
import hashlib,json,platform,sys,time,tracemalloc
from pathlib import Path
import numpy as np
from .runner import ROOT,simulate,write_json,digest
from .learner import Learner
from .state import OBS,CAP,GLOBAL

def main():
    cfg=json.loads((ROOT/'configs/protocol.json').read_text())
    tracemalloc.start()
    summary=simulate(cfg['profile_environment'],cfg['profile_initialization'],'agem',ROOT/'results/profile',steps=100)
    current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    learner=Learner(cfg['profile_initialization'],'agem')
    profile=dict(tracemalloc_current_bytes=current,tracemalloc_peak_bytes=peak,
       shallow_python_object_bytes={k:sys.getsizeof(v) for k,v in vars(learner).items()},
       peak_process_rss_bytes=summary['peak_process_rss_bytes'],fixed_state_bytes=summary['fixed_state_bytes'],
       cpu_seconds_for_100_profile_steps=summary['cpu_seconds'],
       conservative_24_full_trajectory_cpu_projection=summary['cpu_seconds']*12*24*3,
       note='3x profile scaling allowance; tracing inflates cost; full-run CPU ledger is authoritative')
    write_json(ROOT/'results/profile/memory_profile.json',profile)
    def layout(dt): return {name:dict(offset=int(dt.fields[name][1]),bytes=int(dt.fields[name][0].itemsize),dtype=str(dt.fields[name][0])) for name in dt.names}
    write_json(ROOT/'verification/layout.json',dict(observation=layout(OBS),capability=layout(CAP),global_manager=layout(GLOBAL),
      evidence_bytes=learner.e.raw.nbytes,shared_views=all(np.shares_memory(v,learner.e.raw) for v in (learner.e.replay,learner.e.discovery,learner.e.audit,learner.e.cap,learner.e.g))))
    repo=ROOT.parents[1]
    prior=json.loads((ROOT/'verification/prior_files.json').read_text())['files']
    paths=[repo/p for p in prior if p.endswith('.py')]
    paths+=list(ROOT.rglob('*.py'))+[ROOT/'SPECIFICATION.md',ROOT/'MEMORY.md',ROOT/'MATHEMATICS.md',ROOT/'configs/protocol.json',ROOT/'configs/seed_audit.json',ROOT/'USER_STAGE5A_DIRECTIVE.md']
    lock=dict(created_unix=time.time(),python=sys.version,numpy=np.__version__,platform=platform.platform(),
      files={str(p.relative_to(repo)):digest(p) for p in sorted(set(paths))},
      profile=digest(ROOT/'results/profile/memory_profile.json'),prior_commit='da90578774a774f6261acf16596d4c6a8527b9e3')
    write_json(ROOT/'configs/source_lock.json',lock)
    print(json.dumps(dict(locked_files=len(lock['files']),profile=profile)))
if __name__=='__main__': main()
