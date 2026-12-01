#!/usr/bin/env python3
"""Assemble static content and a small inspection ZIP; no scientific execution."""
import csv
import hashlib
import html
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SITE=ROOT/'site'
SMALL=ROOT/'lightweight'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for name in ('learning-allocation-paper.pdf','learning-allocation-brief.pdf','learning-allocation-slides.pdf'):
        source=ROOT/'paper/learning-allocation/output/pdf'/name
        shutil.copy2(source,SITE/'downloads'/name)
        shutil.copy2(source,SMALL/name)
    for name in ('clear-selected.svg','clear-contrasts.svg'):
        shutil.copy2(SMALL/'figures'/name,SITE/'static/images'/name)
    shutil.copy2(SMALL/'data/clear_tests.csv',SITE/'downloads/clear-tests.csv')
    shutil.copy2(SMALL/'data/clear_configuration_summary.csv',SITE/'downloads/clear-configurations.csv')
    page=(SITE/'index.html').read_text()
    slides=json.loads((ROOT/'docs/project-page/video-script.json').read_text())
    transcript='\n'.join('<h3>'+html.escape(s['title'])+'</h3><p>'+html.escape(s['speech'])+'</p>' for s in slides)
    page=re.sub(r'(<!-- TRANSCRIPT -->).*?(<!-- /TRANSCRIPT -->)',lambda m:m[1]+transcript+m[2],page,flags=re.S) if '<!-- /TRANSCRIPT -->' in page else page.replace('<!-- TRANSCRIPT -->','<!-- TRANSCRIPT -->'+transcript+'<!-- /TRANSCRIPT -->')
    with (SMALL/'data/clear_configuration_summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    table='\n'.join('<tr><th scope="row">'+html.escape(r['config'].replace('_',' + ').replace('agem','A-GEM').replace('sgd','SGD'))+'</th><td>'+f"{float(r['primary_error_percent']):.3f}"+'</td><td>'+f"{float(r['mean_20_endpoint_error_percent']):.3f}"+'</td></tr>' for r in rows)
    page=re.sub(r'(<!-- CONFIG_ROWS -->).*?(<!-- /CONFIG_ROWS -->)',lambda m:m[1]+table+m[2],page,flags=re.S) if '<!-- /CONFIG_ROWS -->' in page else page.replace('<!-- CONFIG_ROWS -->','<!-- CONFIG_ROWS -->'+table+'<!-- /CONFIG_ROWS -->')
    (SITE/'index.html').write_text(page)
    files=sorted(p for p in SMALL.rglob('*') if p.is_file() and p.name!='MANIFEST.json' and not any(x.startswith('.') or x=='__pycache__' for x in p.relative_to(SMALL).parts))
    manifest={'version':'editorial-2','date':'2026-12-01','scope':'Saved-summary inspection, no new experiments',
        'sha256':{str(p.relative_to(SMALL)):digest(p) for p in files}}
    (SMALL/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    subprocess.run(['python3',str(SMALL/'verify.py')],check=True)
    bundle=SITE/'downloads/learning-allocation-lightweight.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files+[SMALL/'MANIFEST.json']:
            info=zipfile.ZipInfo('learning-allocation/'+str(p.relative_to(SMALL)),date_time=(2026,12,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            z.writestr(info,p.read_bytes())
    sums=''.join(digest(p)+'  '+p.name+'\n' for p in sorted((SITE/'downloads').iterdir()) if p.is_file() and p.name!='SHA256SUMS.txt')
    (SITE/'downloads/SHA256SUMS.txt').write_text(sums)
    print(f'Inspection ZIP: {bundle.stat().st_size:,} bytes. Site total: {sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file()):,} bytes.')


if __name__=='__main__':main()
