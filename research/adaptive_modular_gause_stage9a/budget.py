"""Charge every scientific command, including failures, to the shared CPU ceiling."""
import json, os, resource, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
LEDGER = ROOT / 'results/resource_ledger.jsonl'

def main():
    rows = [json.loads(x) for x in LEDGER.read_text().splitlines()] if LEDGER.exists() else []
    used = sum(x['charged_cpu_seconds'] for x in rows)
    remaining = 28800 - used
    if remaining < 10:
        raise SystemExit('CPU ceiling exhausted')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONHASHSEED='0')
    before = resource.getrusage(resource.RUSAGE_CHILDREN); start = time.time()
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU, (max(1, int(remaining)-2), max(2, int(remaining)-1)))
    result = subprocess.run(sys.argv[1:], env=env, preexec_fn=limits)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    row = dict(command=sys.argv[1:], started_unix=start, wall_seconds=time.time()-start,
               charged_cpu_seconds=cpu, returncode=result.returncode,
               child_peak_rss_bytes=after.ru_maxrss, numerical_threads=1, workers=1)
    with LEDGER.open('a') as f: f.write(json.dumps(row, sort_keys=True)+'\n')
    print(json.dumps(row, sort_keys=True), flush=True)
    raise SystemExit(result.returncode)

if __name__ == '__main__': main()
