"""Preserve locked analysis; fix only the one-dimensional recovery-legend index."""
import os
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import contextlib
import inspect
import io
import time
from .. import analyze
from ..study import BASE, charged, add_attempt, finish_attempt, save


def main():
    source=inspect.getsource(analyze.figures)
    before="axes[0,0].legend(ncol=2,fontsize=7);savefig(fig,'06_recovery')"
    after="axes[0].legend(ncol=2,fontsize=7);savefig(fig,'06_recovery')"
    assert source.count(before)==1
    corrected=source.replace(before,after)
    namespace=dict(analyze.__dict__)
    exec(compile(corrected,__file__,'exec'),namespace)
    analyze.figures=namespace['figures']
    assert charged()+180<7200
    index=add_attempt(dict(phase='analyze_figures_only_fix',reserved_cpu_seconds=180.,status='dispatched',
        change='Recovery subplot legend axes[0,0] -> axes[0]; no numerical analysis changes'))
    buffer=io.StringIO();started=time.process_time();wall=time.perf_counter()
    log=BASE/'verification'/f'analysis_plot_fix_attempt_{index+1:03d}.txt'
    try:
        with contextlib.redirect_stdout(buffer),contextlib.redirect_stderr(buffer):analyze.main()
        finish_attempt(index,status='complete',measured_cpu_seconds=time.process_time()-started,wall_seconds=time.perf_counter()-wall)
        save(BASE/'verification/analysis_plot_fix.json',dict(passed=True,locked_source_edited=False,
            numerical_analysis_changed=False,correction=dict(before=before,after=after),
            failed_attempt_preserved='results/analysis_attempt_001_partial',log=str(log.relative_to(BASE))))
    except Exception as error:
        finish_attempt(index,status='failed_measured',measured_cpu_seconds=time.process_time()-started,error=repr(error))
        raise
    finally:
        log.write_text(buffer.getvalue());print(buffer.getvalue())


if __name__=='__main__':main()
