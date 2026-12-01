#!/usr/bin/env python3
"""Presentation checks only. Does not import learners or write scientific results."""
import csv
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT=Path(__file__).resolve().parents[2]
BASE='8896559d23775da319b65a696d29b44327c3a20f'
ALLOWED={'README.md','REPRODUCIBILITY.md','CITATION.cff','paper/README.md','docs/README.md','research/README.md'}


def check(condition,message):
    if not condition: raise SystemExit('FAIL: '+message)


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True)


class Page(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[];self.ids=[];self.images=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.append(a['id'])
        for key in ('src','href','poster'):
            if key in a:self.links.append(a[key])
        if tag=='img':self.images.append(a)


def main():
    changed=set(git('diff','--name-only',BASE,'--').splitlines())
    original=set(git('ls-tree','-r','--name-only',BASE).splitlines())
    check(not (changed & original)-ALLOWED,'pre-existing files changed outside six navigation documents')
    archived=json.loads((ROOT/'docs/project-page/preservation.json').read_text())
    records=archived['files'] if isinstance(archived,dict) and 'files' in archived else archived
    if isinstance(records,dict):records=records.get('documents',records)
    # Explicitly compare Git bytes; no historical expected-hash files are rewritten.
    for name in ALLOWED:
        old=subprocess.check_output(['git','show',BASE+':'+name],cwd=ROOT)
        copy=ROOT/'docs/project-page/archive-8896559'/name
        check(copy.read_bytes()==old,'archived original '+name)
    site=ROOT/'site';page=Page();page.feed((site/'index.html').read_text())
    check(len(page.ids)==len(set(page.ids)),'duplicate HTML IDs')
    check(all('alt' in i for i in page.images),'image alt text')
    local=[]
    for target in page.links:
        u=urlsplit(target)
        if u.scheme or u.netloc:continue
        if u.path:
            resolved=(site/unquote(u.path)).resolve()
            check(resolved.is_relative_to(site),'site link outside site')
            check(resolved.is_file(),'missing local asset '+target)
            local.append(u.path)
        elif u.fragment:check(u.fragment in page.ids,'missing anchor '+target)
    doc_paths=[ROOT/x for x in ALLOWED if x.endswith('.md')]
    doc_paths += [ROOT/'paper/learning-allocation/README.md',ROOT/'lightweight/README.md',ROOT/'docs/project-page/README.md']
    md_count=0
    for path in doc_paths:
        for target in re.findall(r'(?<!!)\[[^\]]+\]\(([^)]+)\)',path.read_text()):
            u=urlsplit(target)
            if u.scheme or u.netloc or not u.path:continue
            resolved=(path.parent/unquote(u.path)).resolve()
            if resolved != ROOT/'docs/project-page/verification/checks.json':
                check(resolved.exists(),f'missing Markdown link {path.name}: {target}')
            md_count+=1
    new=(ROOT/'paper/learning-allocation/MANUSCRIPT.md').read_text()
    old=(ROOT/'research/adaptive_modular_gause_stage9b/MANUSCRIPT.md').read_text()
    check("author: 'Yuhao Li'" in new,'author metadata')
    check(not re.search(r'\[[EL]\d{2}',new.split('# Reproducibility appendix')[0]),'audit tags in narrative')
    for start in ('| Configuration |','| C rule / reference |'):
        def table(s):return s[s.index(start):].split('\n\n',1)[0]
        check(table(new)==table(old),'original CLEAR table changed')
    with tempfile.TemporaryDirectory(prefix='learning-allocation-verify-') as temp:
        with zipfile.ZipFile(site/'downloads/learning-allocation-lightweight.zip') as z:z.extractall(temp)
        out=subprocess.check_output(['python3',str(Path(temp)/'learning-allocation/verify.py')],text=True)
        check('PASS:' in out,'unpacked inspection package')
    video=site/'static/media/learning-allocation-overview.mp4'
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration,size:stream=codec_name,width,height','-of','json',str(video)],text=True))
    check(120<float(probe['format']['duration'])<180,'video duration')
    check({s['codec_name'] for s in probe['streams']}=={'h264','aac'},'video codecs')
    subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True,capture_output=True)
    pdfs={}
    for label,expected in [('paper',13),('brief',1),('slides',7)]:
        path=ROOT/f'paper/learning-allocation/output/pdf/learning-allocation-{label}.pdf'
        info=subprocess.check_output(['pdfinfo',str(path)],text=True)
        pages=int(re.search(r'^Pages:\s+(\d+)',info,re.M)[1]);check(pages==expected,'PDF page count '+label)
        pdfs[label]={'pages':pages,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    report={'base':BASE,'preexisting_files':len(original),'allowed_navigation_edits':sorted(ALLOWED),
        'unmodified_preexisting_files':len(original)-len(changed & original),'exact_original_archives':6,
        'local_site_targets':len(local),'local_markdown_targets':md_count,'clear_tables_identical':True,
        'unpacked_bundle_verifier':'passed','full_video_decode':'passed','video':probe,'pdfs':pdfs,
        'scientific_execution':'none; saved-summary arithmetic and presentation checks only'}
    (ROOT/'docs/project-page/verification/checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
