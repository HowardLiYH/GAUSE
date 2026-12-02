#!/usr/bin/env python3
"""Verify the bounded visual update without invoking scientific code."""
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote,urlsplit

ROOT=Path(__file__).resolve().parents[2]
BASE='ab7d58fcb181c9a945bfd5410b10b752d3a1043f'
ALLOWED={'README.md','site/index.html','site/static/css/project.css'}
NAMES={'architectures.svg','learning-round.svg','batch-union.svg','clear-updates.svg'}


def require(condition,message):
    if not condition:raise SystemExit('FAIL: '+message)


class Page(HTMLParser):
    def __init__(self):super().__init__();self.refs=[];self.ids=[];self.images=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.append(a['id'])
        for key in ('src','href','poster'):
            if key in a:self.refs.append(a[key])
        if tag=='img':self.images.append(a)


def main():
    original=set(subprocess.check_output(['git','ls-tree','-r','--name-only',BASE],cwd=ROOT,text=True).splitlines())
    changed=set(subprocess.check_output(['git','diff','--name-only',BASE,'--'],cwd=ROOT,text=True).splitlines())
    require(not ((changed & original)-ALLOWED),'unapproved original-file changes')
    for name in ALLOWED:
        before=subprocess.check_output(['git','show',BASE+':'+name],cwd=ROOT)
        require((ROOT/'docs/visual-explainer/archive-ab7d58fc'/name).read_bytes()==before,'archive mismatch '+name)
    hashes={}
    for name in NAMES:
        a=ROOT/'assets/learning-allocation/explainers'/name;b=ROOT/'site/static/images/explainers'/name
        ET.fromstring(a.read_bytes());require(a.read_bytes()==b.read_bytes(),'site/source mismatch '+name)
        hashes[name]=hashlib.sha256(a.read_bytes()).hexdigest()
    counts=json.loads((ROOT/'assets/learning-allocation/explainers/clear-update-counts.json').read_text())
    require(len(counts['source_files'])==48,'48 source trajectories')
    for source in counts['source_files']:
        for field in ('result','trace'):
            require(hashlib.sha256((ROOT/source[field]).read_bytes()).hexdigest()==source[field+'_sha256'],'changed scientific source')
    for row in counts['summaries']:
        require(sum(row['updates_by_episode'])==47832,'update count per rule')
        require(row['fraction']==[[1.0]*20,[1.0]*20,[0.0]*20,[0.0]*20],'heatmap values')
    page=Page();page.feed((ROOT/'site/index.html').read_text())
    require(len(page.ids)==len(set(page.ids)),'duplicate IDs')
    require(all('alt' in a for a in page.images),'missing alt text')
    links=0
    for ref in page.refs:
        u=urlsplit(ref)
        if u.scheme or u.netloc:continue
        if u.path:require((ROOT/'site'/unquote(u.path)).is_file(),'missing page asset '+ref);links+=1
        elif u.fragment:require(u.fragment in page.ids,'missing page anchor '+ref)
    md=[ROOT/'README.md',ROOT/'assets/learning-allocation/explainers/README.md',ROOT/'docs/visual-explainer/README.md']
    for p in md:
        for ref in re.findall(r'\[[^\]]+\]\(([^)]+)\)',p.read_text()):
            u=urlsplit(ref)
            if u.scheme or u.netloc or not u.path:continue
            require((p.parent/unquote(u.path)).exists(),'missing Markdown target '+ref);links+=1
    readme=(ROOT/'README.md').read_text();html=(ROOT/'site/index.html').read_text()
    require(all(n in readme and n in html for n in NAMES),'four visuals in both surfaces')
    report={'base':BASE,'preserved_original_files':len(original)-len(changed & original),'archived_modified_files':sorted(ALLOWED),
        'figures_sha256':dict(sorted(hashes.items())),'local_links_checked':links,'source_trajectories':48,
        'saved_update_records':95664,'heatmap_rules':['sgd','agem'],'original_scientific_files_unchanged':True,
        'new_experiments':0,'manuscript_video_release_unchanged':True}
    (ROOT/'docs/visual-explainer/verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
