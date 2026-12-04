#!/usr/bin/env python3
"""Check the new presentation assets and preservation; never run experiments."""
import hashlib
import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / 'docs/animated-overview'
MEDIA = ROOT / 'site/static/media'
BASE = '715770a5028d3692b2598f9def7c4a1a89720c8b'
ALLOWED = {'README.md', 'site/index.html'}


def require(ok, message):
    if not ok: raise SystemExit('FAIL: ' + message)


def command(args):
    return subprocess.check_output(args, cwd=ROOT)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Page(HTMLParser):
    def __init__(self):
        super().__init__(); self.ids=[]; self.refs=[]; self.images=[]; self.tracks=[]

    def handle_starttag(self, tag, attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.append(a['id'])
        for key in ('src','href','poster'):
            if key in a:self.refs.append(a[key])
        if tag=='img':self.images.append(a)
        if tag=='track':self.tracks.append(a)


def main():
    original=set(command(['git','ls-tree','-r','--name-only',BASE]).decode().splitlines())
    changed=set(command(['git','diff','--name-only',BASE,'--']).decode().splitlines())
    require(not ((original & changed)-ALLOWED),'unexpected existing-file change')
    archives=[]
    for name in sorted(ALLOWED):
        old=command(['git','show',BASE+':'+name])
        path=DOC/'archive-715770a5'/name
        require(path.read_bytes()==old,'archive mismatch: '+name)
        archives.append({'path':name,'archive':str(path.relative_to(ROOT)),'sha256':sha(path)})
    data=json.loads((DOC/'timeline.json').read_text())
    spec=json.loads((DOC/'script.json').read_text())
    require(45<=data['duration_seconds']<=60,'duration approval')
    require(len(data['scenes'])==6,'six scenes')
    require(data['scenes'][0]['start']==0 and data['scenes'][-1]['end']==58,'complete scene coverage')
    for a,b in zip(data['scenes'],data['scenes'][1:]):
        require(abs(a['end']-b['start'])<1e-5,'scene discontinuity')
    cues=data['cues']
    require([q['text'] for q in cues]==[text for s in spec['scenes'] for text in s['sentences']],'caption/script mismatch')
    vtt=(MEDIA/'animation-en.vtt').read_text()
    require(vtt.startswith('WEBVTT') and vtt.count(' --> ')==len(cues),'VTT cue count')
    previous=0
    for cue in cues:
        require(previous<=cue['start']<cue['end']<=58,'caption overlap or bounds')
        require(cue['text'] in vtt,'missing caption text')
        previous=cue['end']
    page=Page(); html=(ROOT/'site/index.html').read_text(); page.feed(html)
    require(len(page.ids)==len(set(page.ids)),'duplicate HTML IDs')
    require(all('alt' in a for a in page.images),'missing image alt text')
    require(len(page.tracks)==1 and urlsplit(page.tracks[0]['src']).path=='static/media/animation-en.vtt'
            and 'default' in page.tracks[0],'default English captions')
    links=0
    for ref in page.refs:
        u=urlsplit(ref)
        if u.scheme or u.netloc:continue
        if u.path:
            require((ROOT/'site'/unquote(u.path)).is_file(),'missing page asset: '+ref);links+=1
        elif u.fragment:require(u.fragment in page.ids,'missing anchor: '+ref)
    for path in (ROOT/'README.md',DOC/'README.md'):
        for ref in re.findall(r'\[[^\]]+\]\(([^)]+)\)',path.read_text()):
            u=urlsplit(ref)
            if u.scheme or u.netloc or not u.path:continue
            require((path.parent/unquote(u.path)).exists(),'missing Markdown target: '+ref);links+=1
    # Read published summaries; no new model fitting, inference or statistical test.
    synth=ROOT/'lightweight/data/synthetic_descriptives.json'
    x=json.loads(synth.read_text())
    metric=next(r for r in x['g_diagnostics'] if r['rule']=='agem')['mean_batch_union_opportunity_fraction']
    require(round(metric*100,1)==96.1,'synthetic display value')
    counts=ROOT/'assets/learning-allocation/explainers/clear-update-counts.json'
    x=json.loads(counts.read_text())
    require(sum(s['trajectories'] for s in x['summaries'])==48,'48 CLEAR trajectories')
    require(sum(sum(s['updates_by_episode']) for s in x['summaries'])==95664,'saved update count')
    require(all(s['fraction']==[[1.0]*20,[1.0]*20,[0.0]*20,[0.0]*20] for s in x['summaries']),'CLEAR displayed pattern')
    media=[]
    audio_hash=[]
    for suffix in ('','-captioned'):
        path=MEDIA/f'learning-allocation-animation{suffix}.mp4'
        probe=json.loads(command(['ffprobe','-v','error','-show_format','-show_streams','-of','json',str(path)]))
        video=next(s for s in probe['streams'] if s['codec_type']=='video')
        audio=next(s for s in probe['streams'] if s['codec_type']=='audio')
        require(video['codec_name']=='h264' and video['pix_fmt']=='yuv420p','compatible H.264 video')
        require((video['width'],video['height'])==(1920,1080),'1080p output')
        require(video['avg_frame_rate']=='30/1' and int(video['nb_frames'])==1740,'30 fps / 1740 frames')
        require(audio['codec_name']=='aac' and int(audio['sample_rate'])==48000,'AAC audio')
        require(abs(float(probe['format']['duration'])-58)<.1,'58-second encoded duration')
        # Full decode catches truncated/corrupt packets, not just valid headers.
        subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','null','-'],check=True,cwd=ROOT)
        ah=command(['ffmpeg','-v','error','-i',str(path),'-map','0:a','-f','hash','-hash','sha256','-']).decode().strip()
        audio_hash.append(ah)
        atoms=path.read_bytes()
        require(atoms.index(b'moov')<atoms.index(b'mdat'),'faststart metadata before media')
        media.append({'path':str(path.relative_to(ROOT)),'sha256':sha(path),'bytes':path.stat().st_size,
                      'seconds':float(probe['format']['duration']),'frames':int(video['nb_frames']),
                      'video_codec':video['codec_name'],'audio_codec':audio['codec_name'],'full_decode':'passed'})
    require(len(set(audio_hash))==1,'identical audio in both video versions')
    report={'base':BASE,'preserved_original_files':len(original)-len(changed & original),
            'archived_modified_files':archives,'local_links_checked':links,'caption_cues':len(cues),
            'caption_timing':'measured sentence boundaries','media':media,'identical_decoded_audio':True,
            'sources':[{'path':str(p.relative_to(ROOT)),'sha256':sha(p)} for p in (synth,counts)],
            'original_video_scientific_evidence_pdfs_release_preserved':True,'new_experiments':0}
    (DOC/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
