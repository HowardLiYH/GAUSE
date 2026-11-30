"""Charge tests, artifact verification and analysis to the same CPU ledger."""
import argparse
import resource
import subprocess
import sys
import time
from .study import BASE, HERE, CEILING, charged, add_attempt, finish_attempt, save, sha


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['test','verify','analyze','offline'])
    args=parser.parse_args();action=args.action
    reservation=180.
    assert charged()+reservation<CEILING
    if action=='test':
        command=[sys.executable,'-m','pytest','research/adaptive_modular_gause_stage3/tests','research/adaptive_modular_gause/tests',
                 'research/neural_pilot/tests','research/quality_gate/tests','research/assignment_followup/tests',
                 '-q','-o','addopts=']
    else:
        command=[sys.executable,'-m',f'research.adaptive_modular_gause_stage3.{action}']
    index=add_attempt(dict(phase=action,reserved_cpu_seconds=reservation,status='dispatched'))
    before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.perf_counter()
    log=BASE/'verification'/f'{action}_attempt_{index+1:03d}.txt';log.parent.mkdir(parents=True,exist_ok=True)
    try:
        result=subprocess.run(command,capture_output=True,text=True,timeout=reservation)
    except subprocess.TimeoutExpired as error:
        log.write_text(str(error.stdout or '')+'\n'+str(error.stderr or ''))
        finish_attempt(index,status='failed_reserved',error='Validation wall timeout; full reservation retained')
        raise
    after=resource.getrusage(resource.RUSAGE_CHILDREN)
    elapsed=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
    log.write_text(result.stdout+'\n'+result.stderr)
    finish_attempt(index,status='complete' if result.returncode==0 else 'failed_measured',
                   measured_cpu_seconds=elapsed,wall_seconds=time.perf_counter()-start,exit_code=result.returncode)
    if action=='test':
        filename='final_test_status.json' if (HERE/'configs/protocol_lock.json').exists() else 'test_status.json'
        save(BASE/'verification'/filename,dict(passed=result.returncode==0,command=command,
             log=str(log.relative_to(HERE)),log_sha256=sha(log),cpu_seconds=elapsed))
    print(log.read_text());print(f'CPU charged: {charged():.3f} / {CEILING:.0f} seconds')
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
