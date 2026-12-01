#!/usr/bin/env python3
"""Build the one-page brief and a narrated slide video from existing findings.

Requires reportlab, Poppler, ffmpeg/ffprobe and macOS say (Samantha).
No learner, dataset, encoder or scientific experiment is invoked.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / 'paper/learning-allocation/output/pdf'
MEDIA = ROOT / 'site/static/media'
WORK = Path('/private/tmp/learning-allocation-academic/media')
NAVY, TEAL, AMBER, INK, MUTED = '#132b3d', '#68dcc9', '#f2bd73', '#132b3d', '#4c6474'
SLIDES = [
    {'tag': '01 / THE QUESTION', 'title': 'Learning Allocation',
     'subtitle': 'When does modular computation become useful learning?',
     'lines': ['Yuhao Li', 'An empirical study of modular continual learning', 'Technical report · December 2026'],
     'speech': 'Learning Allocation asks a simple question. When does modular computation become useful learning that survives future adaptation? This research project by Yuhao Li follows that question through controlled synthetic experiments and an independent real-image study. The outcome is an empirical reassessment, not a claim of a superior new algorithm.'},
    {'tag': '02 / THE DISTINCTION', 'title': 'An active expert is not necessarily a learning expert.',
     'subtitle': 'Measure the steps separately.',
     'lines': ['Stored capacity · prediction activation · update eligibility', 'Actual parameter change · acquired competence', 'Functional reuse · retained capability'],
     'speech': 'A network may contain four experts and use only two for a prediction. But prediction does not tell us which parameters are allowed to learn, which actually change, or whether the changes help an old task. The study separates seven objects: stored capacity, prediction activation, update eligibility, actual change, acquired competence, functional reuse, and retained capability.'},
    {'tag': '03 / SYNTHETIC LEARNED ROUTING', 'title': 'Sparse prediction. Broad learning exposure.',
     'metric': '96.1%', 'subtitle': 'Mean expert eligibility per minibatch · G + A-GEM',
     'lines': ['2 of 4 experts active for each input', 'Different examples can select different pairs.', 'The batch update can involve their union.'],
     'speech': 'In the synthetic learned-routing experiment, each input activates two of four experts. Yet, with A-GEM, an average of ninety-six point one percent of experts become eligible for each minibatch update. Different examples can select different pairs, so their union can include most experts. This measures learning exposure. It does not prove that those updates caused interference or forgetting.'},
    {'tag': '04 / INDEPENDENT CLEAR VALIDATION', 'title': 'Available capacity. Unused learning paths.',
     'metric': '48 / 48', 'subtitle': 'Fine-grained C trajectories trained only one pair',
     'lines': ['Modules 0 and 1 changed; modules 2 and 3 did not.', '12 orders × 2 initializations × 2 update rules', 'One fixed dataset, not 48 independent datasets.'],
     'speech': 'The CLEAR real-image experiment showed a different pattern. All forty-eight fine-grained C trajectories trained exclusively through modules zero and one. Modules two and three never changed. These are twelve orders, two initializations, and two update rules on one fixed dataset. This is not a matched causal comparison with the synthetic learned router, and the cause of single-path training remains unresolved.'},
    {'tag': '05 / THE PERFORMANCE CHECK', 'title': 'Small internal gains did not establish superiority.',
     'subtitle': 'Independent CLEAR validation · lower prediction error is better',
     'chart': True,
     'speech': 'CLEAR included seventeen configurations and four hundred and eight reporting trajectories. Fine-grained C improved over its selector-matched whole-expert control by only zero point zero four three percentage points with SGD, and zero point zero five six with A-GEM. Both fell below the prospective two-point target and failed retention guards. C predicted worse than the monolith and all five external baselines in every order under both update rules.'},
    {'tag': '06 / WHAT THE EVIDENCE SUPPORTS', 'title': 'Useful contributions. Bounded conclusions.',
     'subtitle': 'Positive observations and negative outcomes both matter.',
     'lines': ['Modest synthetic gains and useful shared contributions occurred.', 'No complete overall-benefit criterion passed.', 'No new theorem, universal ranking or isolated cause is claimed.'],
     'speech': 'There were positive findings: modest synthetic gains, useful shared-module contributions, and input-dependent predictions that could outperform a fixed path within the same model. But none established the required overall benefit. The study covers one synthetic calibration family and one frozen-feature image benchmark. It does not establish a new theorem, a universal method ranking, or a causal explanation of allocation collapse.'},
    {'tag': '07 / READ AND INSPECT', 'title': 'Measure what actually learns.',
     'subtitle': 'Then test what remains useful when tasks return.',
     'lines': ['Paper · one-page brief · lightweight analysis package', 'howardliyh.github.io/learning-allocation', 'Research by Yuhao Li · Technical report'],
     'speech': 'The central lesson is to measure what actually learns, then test what remains useful when old tasks return. The project page links the paper, a one-page brief, a small inspection package, and the complete preserved evidence. This presentation uses synthetic narration. Connections to world models and control are future motivation, not results of this study.'}
]


def paragraph(c, text, x, top, width, size=20, color=INK, bold=False, leading=None):
    style = ParagraphStyle('p', fontName='Helvetica-Bold' if bold else 'Helvetica',
        fontSize=size, leading=leading or size*1.3, textColor=HexColor(color))
    p = Paragraph(text, style)
    _, height = p.wrap(width, 1000)
    p.drawOn(c, x, top-height)
    return top-height


def brief():
    c = canvas.Canvas(str(PDF / 'learning-allocation-brief.pdf'), pagesize=(612,792))
    c.setTitle('Learning Allocation — one-page research brief')
    c.setAuthor('Yuhao Li')
    c.setFillColor(HexColor(NAVY)); c.rect(0,638,612,154,fill=1,stroke=0)
    paragraph(c, 'RESEARCH BRIEF / DECEMBER 2026', 42,758,528,10,TEAL,True)
    paragraph(c, 'Learning Allocation',42,730,528,29,'#ffffff',True)
    paragraph(c, 'An empirical study of modular continual learning',42,688,528,12,'#ffffff')
    paragraph(c, 'Yuhao Li · Technical report / author-review draft',42,666,528,10,'#c4d5df')
    y=613
    for title,body in [
        ('THE QUESTION','When does modular computation translate into useful learning and retained capability?'),
        ('THE APPROACH','Separate stored capacity, prediction activation, update eligibility, actual parameter change, acquired competence, functional reuse and retention. Compare composed and shared experts with matched controls and strong replay baselines.')]:
        y=paragraph(c,title,42,y,528,9,MUTED,True)-7
        y=paragraph(c,body,42,y,528,11)-19
    c.setFillColor(HexColor('#eef6f4')); c.roundRect(42,323,528,139,8,fill=1,stroke=0)
    paragraph(c,'96.1%',57,445,234,31,'#006f62',True)
    paragraph(c,'Synthetic learned router + A-GEM',57,401,234,10,INK,True)
    paragraph(c,'Mean expert minibatch eligibility, despite 2/4 experts active per input. Eligibility does not measure damage.',57,380,232,10)
    paragraph(c,'48 / 48',321,445,234,31,'#006f62',True)
    paragraph(c,'Fine-grained CLEAR trajectories',321,401,234,10,INK,True)
    paragraph(c,'Only modules 0/1 trained; 2/3 unchanged. Twelve orders × two initializations × two update rules.',321,380,230,10)
    y=paragraph(c,'Different architectures and settings; these are not a matched causal comparison.',42,309,528,9,MUTED)-16
    for title,body in [
        ('INDEPENDENT VALIDATION','CLEAR: 17 configurations, 408 reporting trajectories, 16 primary tests and 3,840 retention guards. Small gains over internal controls failed practical and retention requirements. Fine-grained C lost prediction to the monolith and five external baselines in every order under both update rules.'),
        ('CONTRIBUTION AND LIMITS','A reproducible empirical reassessment with conditional positive findings and explicit negative results. No validated superior algorithm or new theorem. One synthetic family and one frozen-feature image benchmark; allocation-collapse causes are not isolated.'),
        ('PHD RESEARCH CONNECTION','Motivates asking what learned dynamical systems should preserve during adaptation. This project does not establish a world-model or control result. The experimental investigation is complete; future directions require separate study.')]:
        y=paragraph(c,title,42,y,528,9,MUTED,True)-6
        y=paragraph(c,body,42,y,528,10.2,leading=13.1)-13
    c.setStrokeColor(HexColor('#d5e0e6')); c.line(42,48,570,48)
    paragraph(c,'Paper, video and evidence: howardliyh.github.io/learning-allocation',42,36,528,9,'#006f62')
    c.linkURL('https://HowardLiYH.github.io/learning-allocation/',(42,20,570,42),relative=0)
    c.save()


def slides():
    c=canvas.Canvas(str(PDF/'learning-allocation-slides.pdf'),pagesize=(1280,720))
    c.setTitle('Learning Allocation — research overview'); c.setAuthor('Yuhao Li')
    for i,s in enumerate(SLIDES):
        c.setFillColor(HexColor(NAVY)); c.rect(0,0,1280,720,fill=1,stroke=0)
        c.setFillColor(HexColor(TEAL));c.rect(64,652,44,5,fill=1,stroke=0)
        paragraph(c,s['tag'],125,666,1030,17,TEAL,True)
        paragraph(c,s['title'],64,610,1152,43,'#ffffff',True,leading=50)
        if s.get('chart'):
            c.drawImage(str(ROOT/'lightweight/figures/clear-selected.png'),64,124,720,332,mask='auto')
            paragraph(c,'0 / 16',837,434,360,62,AMBER,True)
            paragraph(c,'prospective joint criteria passed',837,354,350,26,'#ffffff')
            paragraph(c,'Selected descriptive levels. All configurations and contrasts are in the paper.',837,254,345,20,'#c4d5df')
        elif 'metric' in s:
            paragraph(c,s['metric'],64,472,530,100,TEAL,True)
            paragraph(c,s['subtitle'],64,340,540,28,'#ffffff',True)
            yy=448
            for line in s['lines']:
                yy=paragraph(c,line,680,yy,526,26,'#d6e4ed')-32
        else:
            paragraph(c,s['subtitle'],64,455,1152,29,TEAL)
            yy=360
            for line in s['lines']:
                yy=paragraph(c,line,64,yy,1152,26,'#d6e4ed')-27
        c.setStrokeColor(HexColor('#365163')); c.line(64,79,1216,79)
        paragraph(c,'YUHAO LI  /  LEARNING ALLOCATION',64,54,850,14,'#bdced8')
        paragraph(c,f'{i+1:02d} / 07',1127,54,100,14,'#bdced8')
        c.showPage()
    c.save()
    subprocess.run([os.environ.get('PDFTOPPM', 'pdftoppm'),'-r','72','-png',str(PDF/'learning-allocation-slides.pdf'),str(WORK/'slide')],check=True)
    shutil.copy2(WORK/'slide-1.png',MEDIA/'overview-poster.png')


def run(args):
    subprocess.run(args,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)


def stamp(seconds):
    ms=round(seconds*1000); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); s,ms=divmod(ms,1000)
    return f'{h:02d}:{m:02d}:{s:02d}.{ms:03d}'


def video():
    timeline=[]; cues=['WEBVTT','']; offset=0; segments=[]
    # Each sentence has independently measured audio duration for accurate caption timing.
    for i,slide in enumerate(SLIDES,1):
        files=[]; duration=0
        sentences=re.split(r'(?<=[.!?])\s+',slide['speech'])
        for j,sentence in enumerate(sentences,1):
            textfile=WORK/f'speech-{i}-{j}.txt'; textfile.write_text(sentence)
            aiff=WORK/f'speech-{i}-{j}.aiff'; wav=WORK/f'speech-{i}-{j}.wav'
            run(['say','-v','Samantha','-r','165','-f',str(textfile),'-o',str(aiff)])
            run(['ffmpeg','-y','-i',str(aiff),'-af','apad=pad_dur=0.18','-ar','48000','-ac','1',str(wav)])
            length=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','default=nw=1:nk=1',str(wav)],text=True))
            cues.extend([f'{stamp(offset+duration)} --> {stamp(offset+duration+length-0.08)}',sentence,''])
            duration+=length;files.append(wav)
        listing=WORK/f'audio-{i}.txt'; listing.write_text(''.join(f"file '{f}'\n" for f in files))
        audiofile=WORK/f'slide-{i}.wav'
        run(['ffmpeg','-y','-f','concat','-safe','0','-i',str(listing),'-c:a','pcm_s16le',str(audiofile)])
        part=WORK/f'part-{i}.mp4'
        run(['ffmpeg','-y','-loop','1','-framerate','12','-i',str(WORK/f'slide-{i}.png'),'-i',str(audiofile),
            '-c:v','libx264','-preset','medium','-tune','stillimage','-crf','22','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k',
            '-t',str(duration),'-movflags','+faststart',str(part)])
        timeline.append({'slide':i,'start':offset,'duration':duration,'title':slide['title']})
        segments.append(part); offset+=duration
        print(f'Slide {i}/7 narrated and encoded ({duration:.1f}s).',flush=True)
    listing=WORK/'video.txt';listing.write_text(''.join(f"file '{f}'\n" for f in segments))
    run(['ffmpeg','-y','-f','concat','-safe','0','-i',str(listing),'-c','copy','-movflags','+faststart',str(MEDIA/'learning-allocation-overview.mp4')])
    (MEDIA/'overview-en.vtt').write_text('\n'.join(cues))
    (ROOT/'docs/project-page/video-timeline.json').write_text(json.dumps(timeline,indent=2)+'\n')
    transcript=['# Learning Allocation — video transcript','','Research by Yuhao Li. Synthetic narration: macOS Samantha. Not the author\'s voice.','']
    for s in SLIDES:
        transcript.extend(['## '+s['title'],'',s['speech'],''])
    (MEDIA/'overview-transcript.md').write_text('\n'.join(transcript))
    print(f'Video ready: {offset:.1f}s. Synthetic voice, exact sentence-level timing, no model experiments.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--video',action='store_true');args=parser.parse_args()
    for p in (PDF,MEDIA,WORK):p.mkdir(parents=True,exist_ok=True)
    brief();slides()
    for name in ('learning-allocation-brief.pdf','learning-allocation-slides.pdf'):
        shutil.copy2(PDF/name,ROOT/'site/downloads'/name)
    (ROOT/'docs/project-page/video-script.json').write_text(json.dumps(SLIDES,indent=2)+'\n')
    if args.video:video()


if __name__=='__main__':main()
