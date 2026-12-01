"""Figures from locked reporting summaries, with environment-level averaging."""
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,check_lock,save,sha

def main():
    check_lock();out=ROOT/'figures';out.mkdir(exist_ok=True)
    stats=json.loads((ROOT/'analysis/statistics.json').read_text());env=json.loads((ROOT/'analysis/environments.json').read_text())
    plt.rcParams.update({'font.size':10,'figure.dpi':150,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(8,5));tests=stats['tests']
    for j,t in enumerate(tests):
        color='#286eaa' if t['comparison'].endswith('agem') else '#b36124'
        ax.errorbar(100*t['mean'],j,xerr=[[100*(t['mean']-t['lower'])],[100*(t['upper']-t['mean'])]],fmt='o',color=color,capsize=3)
    ax.set_yticks(range(8),[t['comparison'].replace('_vs_',' / ').replace('_agem',' · A-GEM').replace('_sgd',' · SGD') for t in tests])
    ax.axvline(0,color='gray',lw=1);ax.axvline(-10,color='gray',ls='--',lw=1);ax.set_xlabel('Prediction change (%) — negative favors G')
    ax.set_title('Stage 7B: 12 independent environments\nOrdinary paired 95% intervals; full Holm results in tables');ax.invert_yaxis();fig.tight_layout();fig.savefig(out/'prediction_effects.png');plt.close(fig)
    names=list(dict.fromkeys(g['endpoint'] for g in stats['guards']));comparisons=[t['comparison'] for t in tests]
    counts=np.array([[sum(not r['passed'] for r in stats['guards'] if r['comparison']==c and r['endpoint']==k) for k in names] for c in comparisons])
    fig,ax=plt.subplots(figsize=(13,5));im=ax.imshow(counts,vmin=0,vmax=12,cmap='YlOrRd',aspect='auto')
    ax.set_xticks(range(20),names,rotation=65,ha='right',fontsize=8);ax.set_yticks(range(8),comparisons)
    for i in range(8):
        for j in range(20):ax.text(j,i,str(counts[i,j]),ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax,label='Environments failing guard (of 12)');ax.set_title('All 1,920 retention guards');fig.tight_layout();fig.savefig(out/'retention_guards.png');plt.close(fig)
    probe=list(csv.DictReader((ROOT/'analysis/routing_probes.csv').open()))
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,rule in zip(axes,['sgd','agem']):
        for key,label in [('served_loss','Causal dynamic G'),('best_weighted_fixed_loss','Best weighted fixed pair'),('best_unweighted_fixed_loss','Best unweighted fixed pair')]:
            means=[]
            for s in range(5):
                x=[float(r[key]) for r in probe if r['rule']==rule and int(r['visit'])==11 and int(r['updates'])==100 and int(r['capability'])==s];assert len(x)==24;means.append(np.mean(x))
            ax.plot(range(5),means,'o-',label=label)
        ax.set_xticks(range(5),['A0','B','C','D','A1']);ax.set_title(rule.upper());ax.set_ylabel('Final independent-probe MSE')
    axes[1].legend(fontsize=8);fig.suptitle('Dynamic serving and fixed-pair diagnostics are different function classes');fig.tight_layout();fig.savefig(out/'weighted_and_unweighted_paths.png');plt.close(fig)
    resources=list(csv.DictReader((ROOT/'analysis/resources.csv').open()));fig,ax=plt.subplots(figsize=(8,4))
    for rule,offset,color in [('sgd',-.18,'#b36124'),('agem',.18,'#286eaa')]:
        values=[np.mean([float(r['cpu_seconds']) for r in resources if r['architecture']==a and r['rule']==rule]) for a in 'ABCDEFHG']
        ax.bar(np.arange(8)+offset,values,width=.36,label=rule.upper(),color=color)
    ax.set_xticks(range(8),list('ABCDEFHG'));ax.set_ylabel('Mean full-pipeline CPU seconds / trajectory');ax.set_title('Includes required evaluation, diagnostics and serialization');ax.legend();fig.tight_layout();fig.savefig(out/'measured_resources.png');plt.close(fig)
    save(out/'manifest.json',{p.name:sha(p) for p in sorted(out.glob('*.png'))})
if __name__=='__main__':main()
