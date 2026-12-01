"""Document-only build. Never imports or launches an experimental learner."""
import json,os,resource,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[1]
start=time.perf_counter();before=resource.getrusage(resource.RUSAGE_CHILDREN)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
for script in ['literature_register.py','prepare.py']:
 subprocess.run(['/opt/anaconda3/bin/python3',str(R/'scripts'/script)],cwd=R,env=env,check=True)
args=['pandoc','MANUSCRIPT.md','--standalone','--citeproc','--number-sections','--metadata-file=pdf_metadata.yaml','-o','MANUSCRIPT.tex']
subprocess.run(args,cwd=R,env=env,check=True)
# Keep TeX aux files outside the publication package. Source remains editable.
build=R.parents[2]/'.gause-stage9b-cache/tex';build.mkdir(parents=True,exist_ok=True)
command=['xelatex','-interaction=nonstopmode','-halt-on-error',f'-output-directory={build}','MANUSCRIPT.tex']
for i in range(2):
 out=subprocess.run(command,cwd=R,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (build/f'pass{i+1}.stdout').write_bytes(out.stdout)
 if out.returncode:print(out.stdout.decode(errors='replace')[-7000:]);raise SystemExit(out.returncode)
import shutil
shutil.copyfile(build/'MANUSCRIPT.pdf',R/'output/pdf/modular_continual_learning_manuscript.pdf')
shutil.copyfile(build/'MANUSCRIPT.log',R/'verification/typesetting.log')
after=resource.getrusage(resource.RUSAGE_CHILDREN)
record=dict(task='Stage9B document/figure build only',new_training_runs=0,new_hypothesis_tests=0,wall_seconds=time.perf_counter()-start,child_cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,experiment_ledgers_modified=False,pandoc=subprocess.check_output(['pandoc','--version']).decode().splitlines()[0],tex=subprocess.check_output(['xelatex','--version']).decode().splitlines()[0])
with (R/'verification/preparation_commands.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
print(json.dumps(record))
