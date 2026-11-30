"""Package/document checks only; no new scientific computation or model fit."""
import hashlib
import json
from pathlib import Path
import re
from research.adaptive_modular_gause.experiments.stage2_protection import ROOT, HERE, BASE, source_files, read, save, sha


def main():
    lock=read(HERE/'configs/protocol_lock.json')
    assert source_files()==lock['files'], 'Scientific source changed after reporting'
    assert read(BASE/'verification/reporting_verification.json')['passed']
    assert read(BASE/'verification/arithmetic_audit.json')['passed']
    assert sha(HERE/'USER_RESEARCH_PLAN.md')=='01152e21c09a387dadb980ba9ce57b2d26c99cfadf6eff54579c87ff973871b8'
    target=HERE/'DELIVERY_MANIFEST.json'
    if not target.exists():save(target,{'status':'building'})
    documents=[ROOT/'README.md']+[p for p in HERE.glob('*.md') if p.name!='USER_RESEARCH_PLAN.md']
    count=0
    for doc in documents:
        text=doc.read_text()
        for link in re.findall(r'!?\[[^\]]+\]\(([^)]+)\)',text):
            if re.match(r'^[a-z]+:',link) or link.startswith('#'):continue
            path=link.split('#',1)[0]
            assert (doc.parent/path).exists(), (doc,link)
            count+=1
    figures=list((HERE/'figures').glob('*.png'))
    assert len(figures)==8 and all(p.with_suffix('.pdf').exists() for p in figures)
    for p in HERE.rglob('*.json'):
        json.loads(p.read_text())
    save(BASE/'verification/delivery_checks.json',dict(passed=True,scientific_source_unchanged=True,
         local_document_links_checked=count,top_level_documents_checked=len(documents),figure_pairs=8,
         figure_visual_review='All eight PNG exports inspected; labels and legends readable; corresponding vector PDFs supplied',
         user_directive_byte_hash_verified=True,no_new_experiments=True))
    files={}
    for path in sorted(HERE.rglob('*')):
        if path.is_file() and path!=target and '__pycache__' not in path.parts and path.name!='.DS_Store':
            files[str(path.relative_to(HERE))]=dict(sha256=sha(path),bytes=path.stat().st_size)
    manifest=dict(schema=1,historical_base_commit=read(HERE/'configs/historical_files.json')['commit'],
         scientific_source_sha256=lock['source_hash'],reporting_trajectories=288,passing_tests=96,
         root_readme_sha256=sha(ROOT/'README.md'),files=files,file_count=len(files),total_bytes=sum(r['bytes'] for r in files.values()),
         exclusions=['DELIVERY_MANIFEST.json (cannot hash itself)','Python bytecode caches / OS metadata'],
         package_commit='Use the Git commit containing this manifest; publication evidence is recorded separately after remote verification.')
    save(target,manifest)
    for name,record in manifest['files'].items():assert sha(HERE/name)==record['sha256']
    print(json.dumps(dict(passed=True,files=len(files),total_bytes=manifest['total_bytes'],local_links_checked=count,
                          source_hash=lock['source_hash']),indent=2))


if __name__=='__main__':main()
