#!/usr/bin/env python3
"""Render a 58-second, deterministic vector-style research animation.

Presentation only: Pillow drawing, Kokoro CPU speech and FFmpeg encoding. No learner,
dataset or experimental evaluation is invoked. Existing slide video is untouched.
All scene/caption timings derive from individually measured spoken sentences.
"""
import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import wave
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, __version__ as PIL_VERSION

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / 'docs/animated-overview'
MEDIA = ROOT / 'site/static/media'
WORK = Path('/private/tmp/learning-allocation-animation')
SPEC = json.loads((DOC / 'script.json').read_text())
FPS, WIDTH, HEIGHT, SCALE = 30, 1920, 1080, 1.5
BG = '#f8f7f3'
INK = '#233443'
MUTED = '#5c6b76'
BLUE = '#377caf'
BLUE_LIGHT = '#e4eff8'
ORANGE = '#ba6c24'
ORANGE_LIGHT = '#faead8'
LINE = '#d8dfe2'
WHITE = '#ffffff'
FONT = Path('/System/Library/Fonts/Avenir Next.ttc')


def run(args):
    return subprocess.run([str(a) for a in args], check=True, capture_output=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp(seconds):
    n = round(seconds * 1000)
    h, n = divmod(n, 3600000)
    m, n = divmod(n, 60000)
    s, ms = divmod(n, 1000)
    return f'{h:02}:{m:02}:{s:02}.{ms:03}'


def prepare():
    """Synthesize once and fit scene holds to 58 seconds, without speeding audio."""
    WORK.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    speech = []
    rate = 48000
    for i, scene in enumerate(SPEC['scenes']):
        items = []
        for j, sentence in enumerate(scene['sentences']):
            stem = WORK / f'speech-{i}-{j}'
            textfile = stem.with_suffix('.txt')
            wav = stem.with_suffix('.wav')
            key = json.dumps({'text': sentence, 'engine': SPEC['engine'],
                              'revision': SPEC['model_revision'], 'voice': SPEC['voice'], 'speed': SPEC['speed']}, sort_keys=True)
            cache = stem.with_suffix('.key')
            if not wav.exists() or not cache.exists() or cache.read_text() != key:
                from kokoro_narration import synthesize
                textfile.write_text(sentence)
                source = stem.with_suffix('.kokoro.wav')
                synthesize(sentence, source, SPEC['speed'])
                run(['ffmpeg', '-v', 'error', '-y', '-i', source, '-ar', rate, '-ac', 1, '-c:a', 'pcm_s16le', wav])
                cache.write_text(key)
            with wave.open(str(wav)) as w:
                frames = w.readframes(w.getnframes())
            # Trim only long digital-silence tails; retain 120 ms after speech.
            import array
            samples = array.array('h', frames)
            occupied = [k for k, value in enumerate(samples) if abs(value) > 45]
            end = min(len(samples), occupied[-1] + int(.12 * rate)) if occupied else len(samples)
            frames = samples[:end].tobytes()
            items.append((sentence, frames, len(frames) / 2 / rate))
        speech.append(items)
    duration = SPEC['duration_seconds']
    base = sum(item[2] for scene in speech for item in scene)
    # A brief breathing gap between sentences and room for visual scene transitions.
    mandatory = base + .18 * (sum(map(len, speech)) - len(speech)) + .45 * len(speech)
    if mandatory > duration - .6:
        raise RuntimeError(f'Speech needs {mandatory:.2f}s; revise the script, do not silently speed it up.')
    hold = (duration - mandatory) / len(speech)
    track = bytearray()
    cues, timeline = [], []

    def silence(seconds):
        track.extend(b'\x00\x00' * round(seconds * rate))

    for i, (scene, items) in enumerate(zip(SPEC['scenes'], speech)):
        start = len(track) / 2 / rate
        silence(.3)
        for j, (sentence, frames, length) in enumerate(items):
            begin = len(track) / 2 / rate
            track.extend(frames)
            finish = len(track) / 2 / rate
            # Each full-sentence cue matches its separately measured audio.
            # Layout wraps long captions without guessing word-level timestamps.
            cues.append({'start': begin, 'end': finish, 'text': sentence, 'scene': scene['id']})
            if j + 1 < len(items):
                silence(.18)
        silence(.15 + hold)
        timeline.append({'id': scene['id'], 'title': scene['title'], 'start': start,
                         'end': len(track) / 2 / rate,
                         'sentences': [s for s, _, _ in items]})
    target_frames = duration * rate
    track = track[:target_frames * 2]
    track.extend(b'\x00' * (target_frames * 2 - len(track)))
    timeline[-1]['end'] = duration
    with wave.open(str(WORK / 'narration-raw.wav'), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(track)
    run(['ffmpeg', '-v', 'error', '-y', '-i', WORK / 'narration-raw.wav',
         '-af', 'loudnorm=I=-16:TP=-1.5:LRA=7', '-ar', rate, WORK / 'narration.wav'])
    data = {'duration_seconds': duration, 'fps': FPS, 'speech_seconds': base,
            'caption_timing': 'Exact measured sentence-audio boundaries; full-sentence cues.',
            'scenes': timeline, 'cues': cues}
    (DOC / 'timeline.json').write_text(json.dumps(data, indent=2) + '\n')
    vtt = ['WEBVTT', '']
    for i, cue in enumerate(cues, 1):
        vtt += [str(i), f"{timestamp(cue['start'])} --> {timestamp(cue['end'])}", cue['text'], '']
    (MEDIA / 'animation-en.vtt').write_text('\n'.join(vtt))
    md = ['# Learning Allocation — animated overview', '', '**Yuhao Li · 58 seconds · 4 December 2026**', '',
          'Synthetic narration (Kokoro Michael), not a recording of the author’s voice.', '',
          'The batch animation is illustrative. Synthetic G + A-GEM and CLEAR C are different architectures and settings, not a matched causal comparison.', '']
    for s in timeline:
        md += [f"## {timestamp(s['start'])[:8]} — {s['title']}", '', ' '.join(s['sentences']), '']
    md += ['## Evidence and interpretation', '',
           '- **Synthetic G + A-GEM:** 96.1% is mean expert eligibility per minibatch, not actual damage or forgetting.',
           '- **CLEAR C:** all 48 trajectories changed modules 0/1 only; 12 orders × 2 initializations × 2 update rules on one fixed dataset. The cause is unresolved.',
           '- **Overall benefit:** none of the prospectively specified complete criteria passed in the completed architecture, learned-routing and CLEAR studies. Conditional useful contributions remain documented.', '',
           '[Paper and complete findings](https://howardliyh.github.io/learning-allocation/) · [Animation sources and claim traceability](https://github.com/HowardLiYH/learning-allocation/tree/main/docs/animated-overview)', '']
    (MEDIA / 'animation-transcript.md').write_text('\n'.join(md))
    print(json.dumps({'speech_seconds': base, 'duration_seconds': duration,
                      'scene_lengths': {s['id']: round(s['end']-s['start'], 2) for s in timeline}}, indent=2))
    return data


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(str(FONT), round(size * SCALE), index=2 if bold else 7)


def ease(value):
    x = max(0, min(1, value))
    return x * x * (3 - 2 * x)


def mix(a, b, t):
    return a + (b - a) * t


def rgb(c):
    return tuple(int(c[k:k+2], 16) for k in (1, 3, 5))


def blend(a, b, p):
    return tuple(round(mix(x, y, p)) for x, y in zip(rgb(a), rgb(b)))


class Canvas:
    def __init__(self):
        self.image = Image.new('RGB', (round(1280*SCALE), round(720*SCALE)), BG)
        self.d = ImageDraw.Draw(self.image)

    def text(self, x, y, text, size=24, color=INK, bold=False, anchor='lt'):
        self.d.text((round(x*SCALE), round(y*SCALE)), text, font=font(size, bold), fill=color, anchor=anchor)

    def line(self, points, fill=LINE, width=2):
        self.d.line([(round(x*SCALE), round(y*SCALE)) for x,y in points], fill=fill, width=max(1,round(width*SCALE)), joint='curve')

    def rect(self, x,y,w,h, fill=WHITE, outline=None, radius=14, width=1):
        self.d.rounded_rectangle((round(x*SCALE),round(y*SCALE),round((x+w)*SCALE),round((y+h)*SCALE)),
                                radius=round(radius*SCALE), fill=fill, outline=outline, width=max(1,round(width*SCALE)))

    def circle(self,x,y,r,fill=WHITE,outline=None,width=1):
        self.d.ellipse(((x-r)*SCALE,(y-r)*SCALE,(x+r)*SCALE,(y+r)*SCALE),fill=fill,outline=outline,width=round(width*SCALE))

    def card(self,x,y,w,h,fill=WHITE,outline=LINE):
        self.rect(x+2,y+5,w,h,fill='#ebece8',radius=16)
        self.rect(x,y,w,h,fill=fill,outline=outline,radius=16)

    def arrow(self,a,b,color=BLUE,progress=1,dot=None,width=2):
        p = ease(progress)
        end = (mix(a[0],b[0],p),mix(a[1],b[1],p))
        self.line([a,end],color,width)
        theta = math.atan2(b[1]-a[1],b[0]-a[0])
        if p > .08:
            for sign in (-1,1):
                self.line([end,(end[0]-9*math.cos(theta+sign*.45),end[1]-9*math.sin(theta+sign*.45))],color,width)
        if dot is not None and p > .95:
            q = dot % 1
            self.circle(mix(a[0],b[0],q),mix(a[1],b[1],q),5,color)

    def network(self,x,y,w=98,h=48,active=0,color=BLUE,phase=0,radius=4.5):
        xs=[x,x+w/2,x+w]
        ys=[y,y+h/2,y+h]
        for k in range(2):
            for a in ys:
                for b in ys:
                    self.line([(xs[k],a),(xs[k+1],b)],blend(LINE,color,.3*active),.8)
        for k,xx in enumerate(xs):
            for j,yy in enumerate(ys):
                pulse=.7+.3*math.sin(phase*4-k*.7+j*.2)
                self.circle(xx,yy,radius,blend(WHITE,color,active*pulse),color if active>.1 else '#9faeb8',1)

    def module(self,x,y,n,active=0,color=BLUE,w=160,h=112,phase=0):
        light=BLUE_LIGHT if color==BLUE else ORANGE_LIGHT
        self.card(x,y,w,h,blend(WHITE,light,active),blend(LINE,color,active*.65))
        if h < 100:
            self.text(x+15,y+27,f'Expert {n}',17,INK,True)
            self.network(x+106,y+21,w-122,h-42,active,color,phase,radius=3)
        else:
            self.text(x+16,y+12,f'Expert {n}',18,INK,True)
            self.network(x+32,y+47,w-64,h-63,active,color,phase)

    def pill(self,x,y,text,color=BLUE,fill=BLUE_LIGHT,size=17):
        width=self.d.textlength(text,font=font(size,True))/SCALE+30
        self.rect(x,y,width,32,fill,radius=16)
        self.text(x+15,y+7,text,size,color,True)
        return width


def header(c,number,title,tag):
    c.circle(69,55,15,INK)
    c.text(69,54,str(number),15,WHITE,True,'mm')
    c.text(94,43,tag,16,MUTED,True)
    c.text(64,91,title,41,INK,True)


def question(c,u,p,t):
    c.text(640,85,'LEARNING ALLOCATION',18,MUTED,True,'mt')
    c.text(640,135,'When do experts',48,INK,True,'mt')
    c.text(640,194,'actually learn?',48,INK,True,'mt')
    for i in range(4):
        q=ease((u-i*.2)/.8)
        x=310+i*176
        y=mix(386,316,q)
        c.module(x,y,i, .8 if i<2 else .05, BLUE, w=146,h=130,phase=t)
    c.text(640,478,'An empirical study of modular continual learning',23,MUTED,False,'mt')
    c.text(640,522,'Yuhao Li',22,INK,True,'mt')


def prediction(c,u,p,t):
    header(c,1,'Predict first. Then learn.','ONE INPUT · ILLUSTRATIVE ROUTING')
    feedback=ease((p-.65)/.10)
    c.card(65,304,130,92)
    c.text(130,323,'Input',23,INK,True,'mt')
    c.text(130,357,'x',25,BLUE,True,'mt')
    c.arrow((198,350),(315,350),BLUE,(u-.2)/.8,dot=t*.5)
    c.circle(360,350,43,BLUE_LIGHT,BLUE,2)
    c.text(360,345,'router',19,BLUE,True,'mm')
    positions=[(550,182),(550,278),(550,374),(550,470)]
    for i,(x,y) in enumerate(positions):
        active=ease((u-.65)/.7) if i<2 else 0
        # Draw edges before cards so the packet never covers a parameter block.
        c.arrow((404,350),(x-8,y+37),BLUE if i<2 else LINE,(u-.5)/1, dot=t*.5+i*.35 if i<2 else None,width=2 if i<2 else 1)
        c.module(x,y,i,active,ORANGE if feedback>.8 and i<2 else BLUE,w=170,h=76,phase=t)
        if i<2:
            c.arrow((727,y+37),(883,318),BLUE,(u-1.2)/1,dot=t*.55+i*.3)
    c.circle(916,333,31,BLUE_LIGHT,BLUE,2)
    c.text(916,328,'Σ',28,BLUE,True,'mm')
    c.arrow((952,333),(1011,333),BLUE,(u-1.8)/.7,dot=t*.4)
    c.card(1020,287,195,92)
    c.text(1118,305,'Prediction',21,INK,True,'mt')
    c.text(1118,340,'weighted output',16,MUTED,False,'mt')
    c.pill(826,209,'2 of 4 active')
    if feedback>.01:
        y=mix(580,458,feedback)
        c.card(904,y,260,77,ORANGE_LIGHT,ORANGE)
        c.text(1034,y+13,'Feedback + update',21,ORANGE,True,'mt')
        c.text(1034,y+44,'after prediction is fixed',16,MUTED,False,'mt')
        c.arrow((902,y+38),(745,350),ORANGE,feedback,dot=t*.35)
    else:
        c.text(1018,438,'No current feedback yet',17,MUTED,False,'mt')


def union(c,u,p,t):
    header(c,2,'A batch can reach every expert.','TOY EXAMPLE · NOT AN EXPERIMENTAL TRACE')
    cols=[470,610,750,890]
    for i,x in enumerate(cols):
        c.text(x+43,197,f'E{i}',22,INK,True,'mt')
    for row,(label,yy,color,selected) in enumerate([
        ('Input A',242,BLUE,{0,1}),('Input B',352,ORANGE,{2,3})]):
        c.card(110,yy,210,70)
        c.text(215,yy+22,label,24,color,True,'mt')
        reveal=ease((p-row*.25-.05)/.17)
        c.arrow((331,yy+35),(435,yy+35),color,reveal,dot=t*.5)
        for i,x in enumerate(cols):
            eligible=i in selected
            fill=blend(WHITE,BLUE_LIGHT if color==BLUE else ORANGE_LIGHT,reveal) if eligible else WHITE
            c.rect(x,yy,86,70,fill, color if eligible and reveal>.8 else LINE,12,2)
            if eligible and reveal>.1:
                c.circle(x+43,yy+35,12*reveal,color)
        c.text(1050,yy+22,'2 / 4',24,color,True,'mt')
    reveal=ease((p-.52)/.19)
    c.text(110,486,'Batch union',25,INK,True)
    for i,x in enumerate(cols):
        c.arrow((x+43,430),(x+43,474),INK,reveal,width=1.5)
        c.rect(x,485,86,59,blend(WHITE,ORANGE_LIGHT,reveal),LINE,12)
        if reveal>.01:c.circle(x+43,514,12*reveal,ORANGE)
    if reveal>.8:
        c.text(1050,486,'4 / 4',26,ORANGE,True,'mt')
        c.text(1050,523,'eligible',17,MUTED,False,'mt')


def synthetic(c,u,p,t):
    header(c,3,'Sparse inputs. Broad eligibility.','OBSERVED · SYNTHETIC G + A-GEM')
    for i in range(4):
        active=.85 if i in ({0,1} if int(u/1.5)%2==0 else {2,3}) else .05
        c.module(610+i*145,210,i,active,BLUE,w=125,h=128,phase=t)
    c.text(884,368,'2 of 4 active for each input',24,BLUE,True,'mt')
    c.text(77,202,'96.1%',94,ORANGE,True)
    c.text(83,325,'mean expert eligibility',25,INK,True)
    c.text(83,361,'per minibatch',25,INK,True)
    q=ease((p-.1)/.32)
    c.rect(82,436,1100,26,'#e5e9e7',radius=13)
    c.rect(82,436,1100*.9606912878787878*q,26,ORANGE,radius=13)
    c.text(82,480,'Eligibility ≠ actual change ≠ forgetting',28,INK,True)
    c.text(82,528,'Selection animation illustrates the mechanism; 96.1% is the measured mean.',18,MUTED)


def clear(c,u,p,t):
    header(c,4,'Only one pair changed.','OBSERVED · CLEAR C · FROZEN IMAGE FEATURES')
    left,top,cw,ch=204,225,30,52
    # Each column is one of the 20 recorded episodes. Values are the measured
    # per-episode nonzero-update fractions, identical for all 48 C trajectories.
    reveal=20*ease((p-.07)/.45)
    for row in range(4):
        c.text(179,top+row*ch+14,f'E{row}',22,INK,True,'rt')
        for col in range(20):
            visible=max(0,min(1,reveal-col))
            c.rect(left+col*cw,top+row*ch,cw-5,ch-9,
                   blend('#eef0ed',ORANGE_LIGHT if row<2 else '#eef0ed',visible),LINE,5)
            if row<2 and visible>.05:
                c.rect(left+col*cw+5,top+row*ch+6,cw-15,ch-21,
                       blend(ORANGE_LIGHT,ORANGE,visible),radius=3)
    c.text(left,top+4*ch+12,'1',17,MUTED)
    c.text(left+19*cw,top+4*ch+12,'20',17,MUTED)
    c.text(left+300,top+4*ch+12,'Training episodes',18,MUTED,False,'mt')
    c.text(1014,226,'48 / 48',63,ORANGE,True,'mt')
    c.text(1014,313,'C trajectories',23,INK,True,'mt')
    c.text(1014,358,'E0 / E1 changed',20,ORANGE,True,'mt')
    c.text(1014,392,'E2 / E3 unchanged',20,MUTED,False,'mt')
    c.text(640,500,'12 orders × 2 initializations × 2 update rules · one dataset',21,MUTED,False,'mt')
    c.text(640,543,'Different architecture and setting; not a matched causal comparison.',19,INK,True,'mt')


def lesson(c,u,p,t):
    header(c,5,'Measure what actually learns.','THE TAKEAWAY · COMPLETED EMPIRICAL STUDY')
    labels=[('Predict',BLUE,BLUE_LIGHT,'Which experts serve?'),('Change',ORANGE,ORANGE_LIGHT,'Which weights move?'),('Retain',INK,'#e8edee','What survives?')]
    for i,(label,color,light,sub) in enumerate(labels):
        x=100+i*380
        y=mix(290,243,ease((u-i*.22)/.8))
        c.card(x,y,320,198,light,color)
        c.text(x+160,y+35,label,33,color,True,'mt')
        if i==0:
            for k in range(4):c.circle(x+100+k*40,y+108,10,color if k<2 else WHITE,color,1)
        elif i==1:
            for k in range(4):
                h=14+23*(.5+.5*math.sin(t*2+k))
                c.rect(x+97+k*35,y+119-h,15,h,color,radius=3)
        else:
            c.arrow((x+113,y+116),(x+199,y+116),color,dot=t*.4)
            c.circle(x+102,y+116,9,color)
            c.circle(x+210,y+116,9,WHITE,color,2)
            c.text(x+160,y+82,'old task returns',15,color,False,'mt')
        c.text(x+160,y+150,sub,19,MUTED,False,'mt')
        if i<2:c.arrow((x+330,y+94),(x+365,y+94),INK,ease((p-.15)/.3))
    c.text(640,485,'Useful contributions occurred; no overall benefit criterion passed.',23,INK,True,'mt')
    c.text(640,533,'Yuhao Li  ·  howardliyh.github.io/learning-allocation',19,MUTED,False,'mt')


DRAW={'question':question,'prediction':prediction,'union':union,'synthetic':synthetic,'clear':clear,'lesson':lesson}


def render_frame(t,data,captions=False):
    s=next((s for s in data['scenes'] if s['start']<=t<s['end']),data['scenes'][-1])
    u=t-s['start']; length=s['end']-s['start']; p=u/length
    c=Canvas()
    DRAW[s['id']](c,u,p,t)
    # Soft transitions apply to the illustration, while the footer stays stable.
    fade=min(1 if s['id']=='question' else ease(u/.24),ease((length-u)/.24))
    if fade<1:c.image=Image.blend(Image.new('RGB',c.image.size,BG),c.image,fade);c.d=ImageDraw.Draw(c.image)
    if captions:
        cue=next((q for q in data['cues'] if q['start']<=t<q['end']),None)
        if cue:
            text=cue['text']
            words=text.split(); lines=['']
            for word in words:
                candidate=(lines[-1]+' '+word).strip()
                if c.d.textlength(candidate,font=font(24))/SCALE>1090:
                    lines.append(word)
                else:lines[-1]=candidate
            if len(lines)>2:raise ValueError('Caption exceeds two lines: '+text)
            width=max(c.d.textlength(line,font=font(24))/SCALE for line in lines)
            y=590 if len(lines)==2 else 607
            c.rect((1280-width-44)/2,y,width+44,76 if len(lines)==2 else 50,INK,radius=10)
            for k,line in enumerate(lines):c.text(640,y+11+31*k,line,24,WHITE,False,'mt')
    c.line([(64,677),(1216,677)],LINE,1)
    c.line([(64,677),(64+1152*t/data['duration_seconds'],677)],BLUE,2)
    c.text(64,692,'LEARNING ALLOCATION  /  YUHAO LI',12,MUTED,True)
    c.text(1216,692,'58s  ·  SYNTHETIC NARRATION',12,MUTED,False,'rt')
    return c.image.resize((WIDTH,HEIGHT),Image.Resampling.LANCZOS)


def preview(data):
    frames=[]
    for s in data['scenes']:
        for fraction in (.3,.75):
            t=s['start']+(s['end']-s['start'])*fraction
            path=WORK/f"preview-{s['id']}-{int(fraction*100)}.png"
            im=render_frame(t,data,True); im.save(path)
            thumb=im.resize((640,360),Image.Resampling.LANCZOS)
            frames.append(thumb)
    sheet=Image.new('RGB',(1280,360*6),BG)
    for i,im in enumerate(frames):sheet.paste(im,((i%2)*640,(i//2)*360))
    sheet.save(WORK/'contact-sheet.png')
    # Poster is a designed still from the opening, with an explicit play affordance.
    c=Canvas(); question(c,3,.7,3)
    c.pill(477,582,'WATCH THE 58-SECOND EXPLAINER',BLUE,BLUE_LIGHT,16)
    c.image.resize((WIDTH,HEIGHT),Image.Resampling.LANCZOS).save(MEDIA/'animation-poster.png')
    print('Previews:',WORK/'contact-sheet.png')


def encode(data,captions=False):
    suffix='-captioned' if captions else ''
    path=MEDIA/f'learning-allocation-animation{suffix}.mp4'
    args=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24',
          '-s',f'{WIDTH}x{HEIGHT}','-r',str(FPS),'-i','-','-i',str(WORK/'narration.wav'),'-map','0:v','-map','1:a',
          '-c:v','libx264','-preset','medium','-crf','20','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k',
          '-t',str(data['duration_seconds']),'-movflags','+faststart','-metadata','title=Learning Allocation — what actually learns?',
          '-metadata','artist=Yuhao Li',str(path)]
    log=WORK/f'encode{suffix}.log'
    with log.open('wb') as stderr:
        process=subprocess.Popen(args,stdin=subprocess.PIPE,stderr=stderr)
        try:
            for frame in range(round(data['duration_seconds']*FPS)):
                process.stdin.write(render_frame(frame/FPS,data,captions).tobytes())
                if frame%(FPS*10)==0:print(f'{path.name}: {frame/FPS:.0f}s',flush=True)
        finally:
            process.stdin.close()
        if process.wait():raise RuntimeError(log.read_text())
    print('Rendered',path.name,path.stat().st_size,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--render',choices=['clean','captioned','both'])
    args=parser.parse_args()
    data=prepare() if args.prepare else json.loads((DOC/'timeline.json').read_text())
    if args.preview:preview(data)
    if args.render:
        for captions in ([False,True] if args.render=='both' else [args.render=='captioned']):encode(data,captions)
        provenance={'python':sys.version,'platform':platform.platform(),'pillow':PIL_VERSION,
                    'ffmpeg':run(['ffmpeg','-version']).stdout.decode().splitlines()[0],
                    'font_path':str(FONT),'font_sha256':sha(FONT),'voice':SPEC['voice'],
                    'voice_speed':SPEC['speed'], 'engine':SPEC['engine'], 'model_revision':SPEC['model_revision'],'narration_sha256':sha(WORK/'narration.wav'),
                    'script_sha256':sha(DOC/'script.json'),'narration_helper_sha256':sha(ROOT/'tools/publication/kokoro_narration.py'),'builder_sha256':sha(Path(__file__)),
                    'render':{'width':WIDTH,'height':HEIGHT,'fps':FPS,'seconds':data['duration_seconds']},
                    'note':'Visual rendering is deterministic; system voice/encoder versions may affect byte-for-byte rebuilds.'}
        (DOC/'build.json').write_text(json.dumps(provenance,indent=2)+'\n')


if __name__=='__main__':main()
