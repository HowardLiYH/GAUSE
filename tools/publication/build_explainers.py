#!/usr/bin/env python3
"""Draw conceptual SVGs and a heatmap of saved changes. Never execute learners."""
import gzip
import hashlib
import html
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'assets/learning-allocation/explainers'
SITE=ROOT/'site/static/images/explainers'
INK='#132b3d'; MUTED='#506777'; TEAL='#007f70'; LIGHT='#def2ed'
AMBER='#8d5318'; GOLD='#fff0d9'; BORDER='#cedde2'; PALE='#f4f7f8'


class SVG:
    def __init__(self,w,h,title,desc):
        self.items=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{html.escape(title)}</title><desc id="desc">{html.escape(desc)}</desc>',
            '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#67808d"/></marker></defs>',
            f'<rect width="{w}" height="{h}" rx="18" fill="white"/>']
    def rect(self,x,y,w,h,fill=PALE,stroke=BORDER,r=12):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}"/>')
    def text(self,x,y,s,size=20,color=INK,weight=400,anchor='start'):
        self.items.append(f'<text x="{x}" y="{y}" font-family="Arial,Helvetica,sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{html.escape(s)}</text>')
    def lines(self,x,y,lines,size=20,color=MUTED,gap=27):
        for i,line in enumerate(lines):self.text(x,y+i*gap,line,size,color)
    def line(self,x1,y1,x2,y2,color='#67808d',arrow=False,dash=False):
        self.items.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2"'+(' marker-end="url(#arrow)"' if arrow else '')+(' stroke-dasharray="7 5"' if dash else '')+'/>')
    def circle(self,x,y,r,label,fill='white'):
        self.items.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{BORDER}"/>')
        self.text(x,y+7,label,22,anchor='middle')
    def save(self,name):
        (OUT/name).write_text('\n'.join(self.items+['</svg>'])+'\n')


def architectures():
    s=SVG(1200,780,'Four ways to spend the same expert budget',
        'Conceptual synthetic-study architecture comparison. A: one width-32 monolith. F: two width-16 whole experts, select one. C: four width-8 modules, compose a selected pair. D: one width-8 shared module and three routed width-8 modules, select one routed module. Each stores 448 expert parameters; active counts differ. Teal marks an illustrative selected path, amber a mandatory shared module.')
    s.text(32,45,'FOUR WAYS TO SPEND THE SAME EXPERT BUDGET',16,TEAL,700)
    s.text(32,88,'Same stored budget. Different complete functions.',32,weight=700)
    s.text(32,123,'Synthetic architectures · 448 expert parameters each · one illustrative prediction path',20,MUTED)
    panels=[(32,155,'A','Monolith'),(620,155,'F','Independent whole experts'),(32,430,'C','Fine-grained composition'),(620,430,'D','Shared + routed modules')]
    for x,y,key,title in panels:
        s.rect(x,y,548,250,fill='white')
        s.rect(x+18,y+17,36,34,fill=INK,stroke=INK,r=6);s.text(x+36,y+41,key,21,'white',700,'middle')
        s.text(x+68,y+42,title,23,weight=700)
        s.circle(x+48,y+127,22,'x');s.circle(x+500,y+127,23,'ŷ')
        if key=='A':
            s.rect(x+155,y+84,204,83,fill=LIGHT,stroke=TEAL)
            s.text(x+257,y+121,'Width 32',24,TEAL,700,'middle')
            s.text(x+257,y+151,'f₀ / √2',21,TEAL,anchor='middle')
            s.line(x+71,y+127,x+150,y+127,arrow=True);s.line(x+362,y+127,x+473,y+127,arrow=True)
            detail='448 active parameters · one function'
        elif key=='F':
            for i,yy in enumerate([y+74,y+134]):
                s.rect(x+170,yy,174,48,fill=LIGHT if i==0 else PALE,stroke=TEAL if i==0 else BORDER)
                s.text(x+257,yy+31,f'E{i} · width 16',20,TEAL if i==0 else MUTED,600,'middle')
            s.line(x+71,y+127,x+165,y+98,arrow=True);s.line(x+348,y+98,x+475,y+127,arrow=True)
            detail='224 active parameters · select fᵢ'
        else:
            for i in range(4):
                xx=x+170; yy=y+64+i*36
                active=i in (0,2);shared=key=='D' and i==0
                s.rect(xx,yy,174,30,fill=GOLD if shared else LIGHT if active else PALE,stroke=AMBER if shared else TEAL if active else BORDER)
                s.text(xx+87,yy+21,('S0' if shared else f'E{i}')+' · width 8',18,AMBER if shared else TEAL if active else MUTED,600,'middle')
            s.circle(x+444,y+127,19,'+')
            s.line(x+71,y+127,x+165,y+79,arrow=True);s.line(x+71,y+127,x+165,y+151,arrow=True)
            s.line(x+348,y+79,x+423,y+127,arrow=True);s.line(x+348,y+151,x+423,y+127,arrow=True)
            s.line(x+465,y+127,x+474,y+127,arrow=True)
            detail='224 active parameters · fᵢ + fⱼ · 6 pairs' if key=='C' else '224 active parameters · f₀ + fⱼ · 3 pairs'
        s.text(x+22,y+222,detail,19,MUTED)
    s.text(32,723,'Teal = selected contribution  ·  Amber = mandatory shared module  ·  Gray = not selected in this example',17,MUTED)
    s.text(32,754,'F and C share an EMA path selector. B/E use the same widths as F with different matching rules. CLEAR uses larger heads.',17,MUTED)
    s.save('architectures.svg')


def learning_round():
    s=SVG(1200,720,'Prediction and learning are separate decisions',
        'Conceptual causal learning cycle. Observe the input and public context, select the serving path and fix the prediction before current feedback. After permitted feedback, choose or retain eligible update blocks and commit SGD or an A-GEM-projected update. Replay is used only by A-GEM. Later old-version evaluation does not feed into learning. Architecture-specific eligibility and replay rules remain distinct.')
    s.text(32,44,'ONE LEARNING ROUND',16,TEAL,700)
    s.text(32,86,'Serve first. Learn only after permitted feedback.',32,weight=700)
    s.text(32,135,'BEFORE CURRENT FEEDBACK',17,TEAL,700)
    boxes=[(32,160,'Observe',['Input x and public context','No current target yet']),
           (428,160,'Select serving path',['Use the pre-feedback state','Activate prediction modules']),
           (824,160,'Fix the prediction',['The served prediction is set','before the target is revealed']),
           (32,345,'Receive feedback',['Only the permitted targets','and scoring observations']),
           (428,345,'Choose / retain blocks',['Define which parameters','are eligible for this update']),
           (824,345,'Commit one update',['SGD, or A-GEM projection','within the eligible blocks'])]
    for x,y,title,lines in boxes:
        s.rect(x,y,344,118,fill=LIGHT if y==160 else '#fff8ec',stroke=BORDER)
        s.text(x+20,y+36,title,23,weight=700);s.lines(x+20,y+69,lines,19,gap=26)
    for yy in (219,404):
        for xx in (380,776):s.line(xx,yy,xx+42,yy,arrow=True)
    s.line(32,307,1168,307,dash=True,color=BORDER)
    s.text(32,331,'AFTER CURRENT FEEDBACK',17,AMBER,700)
    s.rect(428,495,344,74,fill=PALE)
    s.text(448,524,'Historical replay · A-GEM only',20,weight=600)
    s.text(448,551,'Use the study’s replay contract',18,MUTED)
    s.line(600,491,600,480);s.line(600,480,900,480);s.line(900,480,900,468,arrow=True)
    s.rect(824,495,344,74,fill=PALE)
    s.text(844,524,'Later: evaluate old versions',20,weight=600)
    s.text(844,551,'Evaluation does not train the model',17,MUTED)
    s.line(998,465,998,489,arrow=True)
    s.text(32,608,'Serving and learning paths may differ. Activated blocks do not automatically receive unrestricted updates.',20,INK,600)
    s.lines(32,644,[
        'C/F select learning paths from permitted EMA feedback; G retains the pre-feedback top-2 sets and uses their batch union.',
        'A-GEM constrains a sampled aggregate gradient. It does not guarantee distribution-level or finite-step retention.'
    ],18,gap=28)
    s.save('learning-round.svg')


def batch_union():
    s=SVG(1200,560,'Two sparse predictions can expose all four experts to learning',
        'Illustrative two-example batch, not observed data. Example A selects experts 0 and 1; example B selects experts 2 and 3. Each prediction uses two experts, while the union eligible for the batch update contains all four. This illustrates the mechanism behind broad eligibility without predicting the measured 96.1 percent or implying damage.')
    s.text(32,44,'ILLUSTRATIVE EXAMPLE · NOT AN EXPERIMENTAL TRACE',16,TEAL,700)
    s.text(32,88,'Two experts per input. Four eligible across the batch.',30,weight=700)
    s.text(32,126,'The learned-router G update uses the union of selected experts across its current minibatch.',20,MUTED)
    for i in range(4):s.text(329+i*137,178,f'Expert {i}',20,INK,600,'middle')
    rows=[(205,'Input A',(0,1),'2 / 4 active'),(293,'Input B',(2,3),'2 / 4 active'),(404,'Batch union',(0,1,2,3),'4 / 4 eligible')]
    for y,label,active,right in rows:
        s.text(48,y+34,label,23,INK,700)
        for i in range(4):
            x=278+i*137
            s.rect(x,y,102,56,fill=LIGHT if i in active else PALE,stroke=TEAL if i in active else BORDER,r=8)
            s.text(x+51,y+36,str(i),24,TEAL if i in active else MUTED,700,'middle')
        s.text(915,y+34,right,24,TEAL,700)
    s.line(265,379,832,379,dash=True,color=BORDER)
    s.text(32,509,'Measured separately: G + A-GEM averaged 96.1% expert eligibility on the synthetic study.',20,INK,600)
    s.text(32,540,'This toy batch is an explanation, not a fit to that statistic. Eligibility ≠ actual parameter change ≠ harm.',18,MUTED)
    s.save('batch-union.svg')


def clear_heatmap():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    root=ROOT/'research/adaptive_modular_gause_stage9a_resolution/results/reporting'
    source_records=[]; summaries=[]; labels=None
    for rule in ('sgd','agem'):
        counts=np.zeros((20,4),dtype=int);denominators=np.zeros(20,dtype=int)
        files=sorted(root.glob(f'C_{rule}_o*.json'))
        if len(files)!=24:raise ValueError('Expected 24 existing C trajectories per rule')
        for f in files:
            r=json.loads(f.read_text());trace=f.with_suffix('.jsonl.gz')
            raw=trace.read_bytes();sha=hashlib.sha256(raw).hexdigest()
            if sha!=r['trace_sha256']:raise ValueError('Saved trace hash mismatch')
            bounds=[v['step'] for v in r['snapshots']];run_labels=[v['episode'] for v in r['snapshots']]
            if labels is None:labels=run_labels
            if run_labels!=labels or len(bounds)!=20:raise ValueError('Episode schedule mismatch')
            episode=0;run_counts=np.zeros(4,dtype=int);n=0
            with gzip.open(trace,'rt') as stream:
                for n,line in enumerate(stream,1):
                    row=json.loads(line)
                    while n>bounds[episode]:episode+=1
                    changed=np.asarray(row['changes'])>0
                    if list(changed)!=[True,True,False,False]:raise ValueError('Headline does not match a saved update')
                    counts[episode]+=changed;denominators[episode]+=1;run_counts+=changed
            if n!=1993 or list(run_counts)!=r['actual_changed_batches']:raise ValueError('Trajectory summary mismatch')
            source_records.append({'result':str(f.relative_to(ROOT)),'result_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
                'trace':str(trace.relative_to(ROOT)),'trace_sha256':sha})
        summaries.append({'rule':rule,'trajectories':24,'episodes':labels,'updates_by_episode':denominators.tolist(),
            'changed_updates_by_episode_and_module':counts.tolist(),'fraction':(counts/denominators[:,None]).T.tolist()})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':INK,'axes.labelcolor':MUTED,'svg.fonttype':'path','svg.hashsalt':'learning-allocation-explainers-v1'})
    fig,axes=plt.subplots(2,1,figsize=(12,6.6))
    fig.patch.set_facecolor('white')
    for ax,entry in zip(axes,summaries):
        a=np.asarray(entry['fraction']);ax.imshow(a,cmap=ListedColormap(['#edf1f4',TEAL]),vmin=0,vmax=1,aspect='auto')
        ax.set_yticks(range(4),['Module 0','Module 1','Module 2','Module 3'])
        ax.set_xticks(range(20),labels,fontsize=10)
        ax.set_xticks(np.arange(-.5,20,1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='both',length=0)
        ax.set_title(('SGD' if entry['rule']=='sgd' else 'A-GEM')+' · 24 trajectories · 47,832 recorded updates',loc='left',fontsize=13,fontweight='bold',pad=14)
        for i in range(4):ax.text(20.1,i,'100%' if i<2 else '0%',va='center',fontsize=12,color=TEAL if i<2 else MUTED)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('CLEAR C: the same two modules changed throughout training',x=.03,y=.98,ha='left',fontsize=18,fontweight='bold')
    axes[-1].set_xlabel('Training episode in the recorded stream · a = first visit; b = return',labelpad=12)
    fig.text(.03,.065,'Cell = fraction of recorded updates with a nonzero parameter change in that module.',fontsize=11,color=MUTED)
    fig.text(.03,.025,'All 48 trajectories agree. This measures actual changes, not competence or the cause of single-path training.',fontsize=11,color=MUTED)
    fig.subplots_adjust(left=.115,right=.90,top=.86,bottom=.20,hspace=.65)
    fig.savefig(OUT/'clear-updates.svg',metadata={'Date':None,'Description':'Saved-trace descriptive heatmap. Modules 0 and 1 change on 100% of updates in all 20 episodes; modules 2 and 3 on 0%, under both SGD and A-GEM. No learner runs.'})
    plt.close(fig)
    (OUT/'clear-update-counts.json').write_text(json.dumps({'scope':'Read-only rendering of existing traces; no model execution or new statistical tests',
        'scientific_commit':'c030fd1febe69e87e31d3a85cf92a84981189884','summaries':summaries,'source_files':source_records},indent=2)+'\n')
    print('Verified and summarized 95,664 existing updates from 48 C trajectories.')


def main():
    OUT.mkdir(exist_ok=True);SITE.mkdir(exist_ok=True)
    architectures();learning_round();batch_union();clear_heatmap()
    for p in OUT.glob('*.svg'):shutil.copy2(p,SITE/p.name)
    print('Built four explanatory SVGs; original research files unchanged.')


if __name__=='__main__':main()
