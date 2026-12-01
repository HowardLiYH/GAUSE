"""Static scientific figures from the locked analysis, without outcome selection."""
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .common import ROOT,ARCHS,RULES,CFG

def emit(fig,name):
    fig.savefig(ROOT/f'figures/{name}.png',dpi=180,bbox_inches='tight')
    fig.savefig(ROOT/f'figures/{name}.pdf',bbox_inches='tight');plt.close(fig)

def main():
    results=json.loads((ROOT/'analysis/statistics.json').read_text());env=json.loads((ROOT/'analysis/environments.json').read_text())
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    labels=[f'{a} / {b}' for a,b in CFG['contrasts']]
    for ax,rule in zip(axes,RULES):
        rows=[next(t for t in results['tests'] if t['comparison']==f'{a}_vs_{b}_{rule}' and t['kind']=='reduction' and t['endpoint']=='mse_primary') for a,b in CFG['contrasts']]
        for j,r in enumerate(rows):
            c=next(c for c in results['comparisons'] if c['comparison']==r['comparison'])
            ax.errorbar(100*r['mean'],j,xerr=[[100*(r['mean']-r['lower'])],[100*(r['upper']-r['mean'])]],fmt='o',color='#147d64' if c['prediction_led_success'] else '#a64b32',capsize=3)
            ax.text(1.02,j,f"{c['retention_failed_environments']}/12",transform=ax.get_yaxis_transform(),va='center',fontsize=9)
        ax.axvline(0,color='gray',lw=1);ax.axvline(-10,color='gray',ls=':',lw=1)
        ax.set_title(rule.upper()+'; guard-failed environments at right');ax.set_xlabel('Prediction MSE change (%) versus reference\nNegative favors candidate; ordinary paired 95% intervals')
        ax.set_yticks(range(6),labels);ax.grid(axis='x',alpha=.15)
    axes[0].invert_yaxis();fig.suptitle('Stage 7A: six prespecified comparisons under each update rule',y=1.03)
    fig.tight_layout();emit(fig,'prediction_comparisons')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,rule in zip(axes,RULES):
        x=np.arange(6);width=.25
        for j,(key,label,color) in enumerate([('A1_first_acquired_best','First acquisition','#498b9e'),('A1_before_return_best','Before recurrence','#b56a44'),('final_A1_best','Final','#65815b')]):
            vals=[np.mean([r[key] for r in env if r['architecture']==a and r['rule']==rule]) for a in ARCHS]
            ax.bar(x+(j-1)*width,vals,width,label=label,color=color)
        ax.set_xticks(x,ARCHS);ax.set_ylabel('A1 population-best complete-path MSE');ax.set_title(rule.upper());ax.grid(axis='y',alpha=.15)
    axes[0].legend(frameon=False,fontsize=8);fig.tight_layout();emit(fig,'a1_acquisition_retention')
    with (ROOT/'analysis/resources.csv').open() as f:resources=list(csv.DictReader(f))
    with (ROOT/'analysis/reuse.csv').open() as f:reuse=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for rule,color,shift in [('sgd','#498b9e',-.18),('agem','#b56a44',.18)]:
        for panel,key,scale in [(0,'cpu_seconds',1.),(1,'current_backward_units',1e-3)]:
            vals=[]
            for a in ARCHS:
                rr=[r for r in resources if r['architecture']==a and r['rule']==rule]
                vals.append(np.mean([float(r[key])+(float(r['history_backward_units']) if panel==1 else 0) for r in rr])*scale)
            axes[panel].bar(np.arange(6)+shift,vals,.36,label=rule.upper(),color=color)
        vals=[]
        for a in ('C','D'):
            rr=[r for r in reuse if r['architecture']==a and r['rule']==rule and r['visit']=='11' and r['kind']=='served']
            vals.append(np.mean([r['multi_parent']=='True' for r in rr]))
        axes[2].bar(np.arange(2)+shift,vals,.36,label=rule.upper(),color=color)
    axes[0].set_ylabel('Measured CPU seconds / trajectory\nIncludes diagnostics and artifacts')
    axes[1].set_ylabel('Learner backward unit-examples (thousands)\nCurrent plus replay; excludes observer gradients')
    axes[2].set_ylabel('Fraction of modules useful for ≥2 parents\nAt final served routes; removal diagnostic')
    for ax in axes:ax.grid(axis='y',alpha=.15)
    for ax in axes[:2]:ax.set_xticks(np.arange(6),ARCHS)
    axes[2].set_xticks(np.arange(2),['C','D']);axes[0].legend(frameon=False)
    fig.tight_layout();emit(fig,'resources_and_contribution')
if __name__=='__main__':main()
