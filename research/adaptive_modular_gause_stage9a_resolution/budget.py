"""Serial scientific command launcher; enforce the approved Stage 9A limits."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import time

import psutil

ROOT = Path(__file__).resolve().parent
LEDGER = ROOT / 'results/resource_ledger.jsonl'
TOTAL = 28800
RESERVE = 3600
RSS_LIMIT = 2 * 1024**3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('category', choices=['intake', 'diagnosis', 'feature_validation', 'parity', 'extraction', 'verification', 'development', 'preflight', 'reporting', 'analysis'])
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error('command required')
    rows = [json.loads(x) for x in LEDGER.read_text().splitlines()]
    used = sum(x['charged_cpu_seconds'] for x in rows)
    allowance = TOTAL - used - (0 if args.category == 'analysis' else RESERVE)
    feature_categories=('diagnosis','feature_validation','parity','extraction')
    feature_mode=json.loads((ROOT/'configs/feature_mode.json').read_text())
    feature_cap=6000 if feature_mode['mode']=='consistent_regeneration' else 2400
    if args.category in feature_categories:
        allowance = min(allowance, feature_cap - sum(x['charged_cpu_seconds'] for x in rows if x['category'] in feature_categories))
    if args.category=='diagnosis':
        allowance=min(allowance,300-sum(x['charged_cpu_seconds'] for x in rows if x['category']=='diagnosis'))
    if args.category == 'development':
        allowance = min(allowance, 4800 - sum(x['charged_cpu_seconds'] for x in rows if x['category'] == 'development'))
    if allowance < 5:
        raise SystemExit('Resource gate: insufficient approved CPU allowance')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONHASHSEED='0', CUDA_VISIBLE_DEVICES='')
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    parent_start = time.process_time()
    start = time.time()

    def limits():
        soft = max(1, math.floor(allowance) - 2)
        resource.setrlimit(resource.RLIMIT_CPU, (soft, soft + 1))

    proc = subprocess.Popen(args.command, env=env, preexec_fn=limits)
    child = psutil.Process(proc.pid)
    peak = 0
    failure = None
    while proc.poll() is None:
        try:
            family = [child] + child.children(recursive=True)
            rss = sum(p.memory_info().rss for p in family if p.is_running())
            cpu = sum(p.cpu_times().user + p.cpu_times().system for p in family if p.is_running())
            peak = max(peak, rss)
            if rss > RSS_LIMIT or cpu > allowance - 1:
                failure = 'RSS limit exceeded' if rss > RSS_LIMIT else 'CPU allowance exceeded'
                for p in reversed(family):
                    try:
                        p.kill()
                    except psutil.NoSuchProcess:
                        pass
        except psutil.NoSuchProcess:
            pass
        except Exception as error:
            # A missing monitor must never leave an unmonitored scientific child.
            failure = 'Resource monitor unavailable: '+type(error).__name__+': '+str(error)
            proc.kill()
            proc.wait()
        time.sleep(.1)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    parent_cpu = time.process_time() - parent_start
    # macOS reports ru_maxrss in bytes. Launcher supports this pinned platform.
    peak = max(peak, after.ru_maxrss)
    if peak > RSS_LIMIT:
        failure = 'RSS limit exceeded'
    row = dict(category=args.category, command=args.command, started_unix=start,
               wall_seconds=time.time()-start, child_cpu_seconds=cpu,
               launcher_cpu_seconds=parent_cpu, charged_cpu_seconds=cpu+parent_cpu,
               returncode=proc.returncode, resource_failure=failure,
               child_peak_rss_bytes=peak, cpu_allowance_seconds=allowance,
               numerical_threads=1)
    row['source_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))}
    with LEDGER.open('a') as f:
        f.write(json.dumps(row, sort_keys=True)+'\n')
    print(json.dumps(row, sort_keys=True), flush=True)
    raise SystemExit(1 if failure else proc.returncode)


if __name__ == '__main__':
    main()
