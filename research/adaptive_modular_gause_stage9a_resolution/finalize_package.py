"""Final preservation, source-lock, completeness and resource audit; no model execution."""
import hashlib,importlib.metadata,json
from pathlib import Path
import audit_package
from data import ROOT,MATRIX

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    # Reserve the generated audit destinations so documentation can link them.
    # They are explicitly pending until every check below succeeds.
    for name in ['results/resource_summary.json','verification/artifact_manifest.json','verification/final_checks.json']:
        target=ROOT/name
        if not target.exists():target.write_text(json.dumps({'passed':False,'status':'pending final audit'})+'\n')
    audit_package.main()
    for name in ['development','preflight_trajectories','reporting_trajectories','statistics']:
        assert json.loads((ROOT/f'verification/{name}.json').read_text())['passed'],name
    lock=json.loads((ROOT/'verification/reporting_source_lock.json').read_text())
    for name,digest in lock['source_sha256'].items():assert sha(ROOT/name)==digest,name
    for name,digest in lock['files_sha256'].items():assert sha(ROOT/name)==digest,name
    runs=[json.loads(p.read_text()) for p in (ROOT/'results/reporting').glob('*.json')]
    assert len(runs)==408
    ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    categories={}
    for row in ledger:categories[row['category']]=categories.get(row['category'],0)+row['charged_cpu_seconds']
    total=sum(categories.values());assert total<=28800
    assert categories['development']<=4800
    feature=sum(categories.get(k,0) for k in ['diagnosis','feature_validation','parity','extraction'])
    assert feature<=2400 and categories.get('diagnosis',0)<=300
    reporting=[r for r in ledger if r['category']=='reporting'];assert len(reporting)==1 and reporting[0]['returncode']==0 and reporting[0]['resource_failure'] is None
    assert reporting[0]['charged_cpu_seconds']>=sum(r['process_cpu_seconds'] for r in runs),'descendant CPU under-accounted'
    assert lock['frozen_unix']<reporting[0]['started_unix']
    limits=dict(total_cpu_seconds=total,ceiling_cpu_seconds=28800,by_category=categories,
                combined_feature_cpu_seconds=feature,feature_subcap_cpu_seconds=2400,
                analysis_reserve_cpu_seconds=3600,development_subcap_cpu_seconds=4800,
                maximum_monitored_family_rss_bytes=max(r.get('child_peak_rss_bytes',0) for r in ledger),rss_limit_bytes=2147483648,
                maximum_reporting_scratch_bytes=max(r['scratch_peak_bytes'] for r in runs),scratch_limit_bytes=8388608,
                maximum_manager_bytes=max(r['persistent_bytes']['manager'] for r in runs),manager_limit_bytes=2097152,
                reporting_complete_cpu_seconds=reporting[0]['charged_cpu_seconds'],reporting_wall_seconds=reporting[0]['wall_seconds'],
                sum_reporting_trajectory_cpu_seconds=sum(r['process_cpu_seconds'] for r in runs),
                routine_allowances_included=True,ledger_includes_all_prior_stage9a_charges=True,
                note='Snapshot before this audit command is appended by the launcher; refresh summary after final metered commands.')
    (ROOT/'results/resource_summary.json').write_text(json.dumps(limits,indent=2)+'\n')
    files={str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ['artifact_manifest.json','resource_ledger.jsonl','resource_summary.json','final_checks.json']}
    assert not any(Path(name).suffix in ['.pkl','.pth','.pt','.npy','.zip'] for name in files),'raw feature/checkpoint artifact entered package'
    (ROOT/'verification/artifact_manifest.json').write_text(json.dumps(files,indent=2)+'\n')
    result=dict(passed=True,development_trajectories=204,preflight_trajectories=17,reporting_trajectories=408,
                tests=16,retention_guards=3840,source_freeze_unchanged=True,prior_evidence_preserved=True,
                reporting_after_freeze=True,reporting_child_CPU_covered=True,raw_images_features_weights_outside_git=True,
                scientific_artifacts_hashed=len(files),matplotlib_version=importlib.metadata.version('matplotlib'),
                stop='Stage 9A complete; stop for manuscript review. No further experiment authorized.')
    (ROOT/'verification/final_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
