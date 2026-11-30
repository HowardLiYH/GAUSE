"""Read-only delivery, evidence, document-link and key-result verification."""
import csv,hashlib,json,re,subprocess
from pathlib import Path
import numpy as np
from research.privileged_rollout.study import ROOT,HERE as DIAG,BASE,PREVIOUS,lock_design
HERE=Path(__file__).resolve().parent

def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    lock=lock_design();counts={}
    for folder in (DIAG,HERE):
        manifest=read(folder/'DELIVERY_MANIFEST.json');assert manifest['previous_commit']==PREVIOUS
        for path,h in manifest['files'].items():assert sha(ROOT/path)==h,path
        counts[folder.name]=len(manifest['files'])
    preserved=0
    for entry in subprocess.check_output(['git','ls-tree','-rz',PREVIOUS],cwd=ROOT).split(b'\0'):
        if not entry:continue
        header,path=entry.split(b'\t',1);_,kind,oid=header.split();assert kind==b'blob';data=(ROOT/path.decode()).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==oid.decode(),path;preserved+=1
    assert preserved==4316
    evidence=read(HERE/'EVIDENCE_MANIFEST.json')
    for path,h in evidence['source_files'].items():assert sha(ROOT/path)==h,path
    for path in (BASE/'verification_final.json',BASE/'statistics_verification.json',HERE/'results/offline_verification.json'):assert read(path)['passed']
    offline=read(HERE/'results/offline_verification.json');assert offline['new_training_runs']==0 and offline['runs']==120 and offline['script_hash']==sha(HERE/'offline_analysis.py')
    for path,h in offline['source_summary_hashes'].items():assert sha(ROOT/path)==h
    pairs=list(csv.DictReader((BASE/'reporting/paired_comparisons.csv').open()));assert len(pairs)==256
    expected={('unchanged','matching'):(.08431046015551043,0),('changed','matching'):(.11765964701446635,0),('unchanged','utility'):(-.031060026696868855,5),('changed','utility'):(-.0442341298999546,5)}
    for (cond,baseline),(harm,improved) in expected.items():
        r=next(r for r in pairs if (r['condition'],r['candidate'],r['baseline'],r['metric'])==(cond,'privileged',baseline,'mse_primary'))
        assert abs(float(r['relative_harm'])-harm)<1e-14 and int(r['environments_improved'])==improved
    decisions=read(BASE/'reporting/decisions.json')
    assert decisions['privileged_vs_gain']['joint_benefit_both']
    assert not any(decisions['privileged_vs_'+b]['joint_benefit_both'] for b in ['matching','memory_matching','utility'])
    for name,count in [('switching_by_run_phase',300),('same_state_estimators_by_run',120),('objective_diagnostics_by_run',60),('switching_paired_environment',90)]:
        with (HERE/'results'/(name+'.csv')).open() as f:assert sum(1 for _ in csv.DictReader(f))==count,name
    analytic=read(HERE/'results/analytic_checks.json');np.testing.assert_allclose([analytic['greedy_four_round_preupdate_sum'],analytic['investing_four_round_preupdate_sum']],[3.439,3.152],rtol=0,atol=1e-14)
    links=0
    for folder in (HERE,DIAG):
        for p in folder.glob('*.md'):
            for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
                if target.startswith(('http://','https://','#')):continue
                target=target.split('#')[0]
                assert (p.parent/target).exists(),(str(p),target);links+=1
    manifest=read(BASE/'reporting/manifest.json');assert manifest['new_trajectories']==24 and manifest['controls_rerun']==0 and manifest['cumulative_charge']<7200
    print(json.dumps(dict(passed=True,delivery_files=counts,previous_files_preserved=preserved,evidence_files=len(evidence['source_files']),local_document_links=links,experiment_source_hash=lock['source_hash'],new_training_runs_by_offline_analysis=0,reporting_runs=24,reused_controls=96,stopped_at_authorized_boundary=True),indent=2))

if __name__=='__main__':main()
