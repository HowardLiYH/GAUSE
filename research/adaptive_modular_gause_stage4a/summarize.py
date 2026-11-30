"""Descriptive aggregation of saved-state diagnostics; no training or policy use."""
from .common import *
from collections import defaultdict, Counter


def rows(stage,name):
    with gzip.open(BASE/stage/(name+'.csv.gz'),'rt') as f:
        yield from csv.DictReader(f)


def yes(r,k):return r[k]=='True'
def key(r,fields):return tuple(r[k] for k in fields)
def output(name,fields,groups):
    w=Writer(BASE/'tables'/(name+'.csv'))
    columns=sorted(set().union(*(set(v) for v in groups.values())))
    for k,v in sorted(groups.items()):w.add(dict(zip(fields,k),**{c:v.get(c,0) for c in columns}))
    w.close()


def main():
    base=('stage','rule','condition','threshold')
    cap=defaultdict(Counter);env=defaultdict(Counter);oldcap=defaultdict(Counter)
    verification=defaultdict(Counter);oldverify=defaultdict(Counter);ageverify=defaultdict(Counter)
    opp=defaultdict(Counter);oenv=defaultdict(Counter);ophase=defaultdict(Counter)
    episodes=[];allcontext=defaultdict(Counter);geometry=defaultdict(list)
    for stage in STAGES:
        for r in rows(stage,'capabilities'):
            if yes(r,'inactive') and yes(r,'current_version'):
                g=allcontext[key(r,('stage','system','rule','condition','threshold'))]
                g['records']+=1;g[r['category']]+=1
            if r['system']!='matching' or r['rule'] not in ('sgd','agem'):continue
            if yes(r,'old_A_after_drift'):targets=[oldcap[key(r,base)]]
            elif yes(r,'inactive') and yes(r,'current_version'):targets=[cap[key(r,base)],env[key(r,base+('environment',))]]
            else:continue
            for g in targets:
                g['records']+=1;g[r['category']]+=1
                g['both_adequate']+=int(r['adequate_count'])==2
                g['any_adequate']+=int(r['adequate_count'])>0
                g['none_adequate']+=int(r['adequate_count'])==0
                g['owner_known']+=int(r['owner'])>=0
                for k in ('owner_adequate','alternate_adequate','relative_substitute','joint_substitute','retained_unretrieved','alternate_retrievable','incumbent_needed_next100','served_adequate'):
                    g[k]+=yes(r,k)
                g['both_and_relative']+=int(r['adequate_count'])==2 and yes(r,'relative_substitute')
        for r in rows(stage,'verification'):
            fields=base+('assessment_capacity',)
            if yes(r,'old_A_after_drift'):targets=[oldverify[key(r,fields)]]
            elif yes(r,'inactive') and yes(r,'current_version'):
                age=int(r['data_age']);agebin='0-9' if age<10 else ('10-99' if age<100 else '100+')
                targets=[verification[key(r,fields)],ageverify[key(r,fields)+(agebin,)]]
            else:continue
            for g in targets:
                g['records']+=1
                for k in ('both_estimated','both_independent','both_independent_same_epsilon','alternate_estimated','alternate_independent','false_substitute','missed_substitute','joint_estimated','joint_independent'):
                    g[k]+=yes(r,k)
                g['false_redundancy']+=yes(r,'both_estimated') and not yes(r,'both_independent')
                g['missed_redundancy']+=yes(r,'both_independent') and not yes(r,'both_estimated')
                g['false_redundancy_same_epsilon']+=yes(r,'both_estimated') and not yes(r,'both_independent_same_epsilon')
                g['missed_redundancy_same_epsilon']+=yes(r,'both_independent_same_epsilon') and not yes(r,'both_estimated')
                g['false_joint_substitute']+=yes(r,'joint_estimated') and not yes(r,'joint_independent')
                g['sum_absolute_loss_ratio_error']+=float(r['loss_ratio_error'])
                g['sum_data_age']+=int(r['data_age']);g['max_data_age']=max(g['max_data_age'],int(r['data_age']))
                g['max_repeated_buffer_queries']=max(g['max_repeated_buffer_queries'],int(r['repeated_buffer_queries']))
                g['max_actual_examples']=max(g['max_actual_examples'],int(r['actual_examples']))
                g['min_actual_examples']=min(g.get('min_actual_examples',999),int(r['actual_examples']))
        for r in rows(stage,'opportunities'):
            fields=base+('capacity',)
            targets=[opp[key(r,fields)],oenv[key(r,fields+('environment',))],ophase[key(r,fields+('phase',))]]
            both=yes(r,'incumbent_adequate') and yes(r,'alternate_adequate')
            absolute_release=both and yes(r,'meaningful_release')
            for g in targets:
                g['obligations']+=1;g['both_adequate']+=both
                g['both_and_relative']+=both and yes(r,'relative_acceptable')
                g['absolute_with_relief']+=absolute_release
                g['absolute_with_relief_retrievable']+=absolute_release and yes(r,'receiver_retrievable')
                for k in ('meaningful_release','individual_gradient_conflict','evaluator_qualified','evaluator_actionable','causal_joint_verified','causal_candidate','causal_false_candidate','receiving_expert_bottleneck'):
                    g[k]+=yes(r,k)
                g['receiver_bottleneck_given_actionable']+=yes(r,'receiving_expert_bottleneck') and yes(r,'evaluator_actionable')
                g['causally_verified_actionable']+=yes(r,'evaluator_actionable') and yes(r,'causal_candidate')
                g['negative_release_gain']+=float(r['release_descent_gain']) < -1e-10
                g['meaningful_taskmean_release']+=float(r['fixed_taskmean_release_gain'])>=.01
                g['remaining_conflicts_after_removal']+=int(r['remaining_task_conflicts'])>0
                g['multiple_obligations']+=int(r['obligations_before'])>1
            if r['threshold']=='0.5':geometry[key(r,('stage','rule','condition','capacity'))].append(r)
        for r in rows(stage,'episodes'):
            if r['system']=='matching' and r['rule'] in ('sgd','agem'):episodes.append(r)
    output('capability_summary',base,cap);output('capability_by_environment',base+('environment',),env)
    output('all_arm_context',('stage','system','rule','condition','threshold'),allcontext)
    output('old_A_summary',base,oldcap)
    output('verification_summary',base+('assessment_capacity',),verification)
    output('old_A_verification',base+('assessment_capacity',),oldverify)
    output('verification_age',base+('assessment_capacity','data_age_bin'),ageverify)
    output('opportunity_summary',base+('capacity',),opp)
    output('opportunity_by_environment',base+('capacity','environment'),oenv)
    output('opportunity_by_phase',base+('capacity','phase'),ophase)
    ep=defaultdict(list)
    for r in episodes:ep[key(r,base)].append(r)
    eps={}
    for k,rs in ep.items():
        spans=[int(r['observed_span']) for r in rs]
        eps[k]=dict(episodes=len(rs),environments=len(set(r['environment'] for r in rs)),
            runs=len(set(r['run_id'] for r in rs)),isolated=sum(r['sampled_positive_points']=='1' for r in rs),
            median_span=float(np.median(spans)),maximum_span=max(spans),
            maximum_sampling_gap=max(int(r['maximum_sampling_gap']) for r in rs),
            left_censored=sum(yes(r,'left_censored') for r in rs),right_censored=sum(yes(r,'right_censored') for r in rs))
    output('episode_summary',base,eps)
    geo={}
    for k,rs in geometry.items():
        g=dict(obligations=len(rs))
        for field in ('aggregate_projection_cost','release_descent_gain','fixed_taskmean_release_gain','receiving_expert_added_cost'):
            vals=[float(r[field]) for r in rs]
            for label,value in zip(('min','p10','median','p90','max'),np.quantile(vals,[0,.1,.5,.9,1])):g[field+'_'+label]=float(value)
        geo[k]=g
    output('geometry_summary',('stage','rule','condition','capacity'),geo)
    # Every environment is retained, including zero-opportunity environments.
    for k,v in opp.items():
        eligible=[v2 for k2,v2 in oenv.items() if k2[:5]==k]
        v['environments']=len(eligible)
        for metric in ('both_adequate','absolute_with_relief','evaluator_actionable','causal_candidate'):
            v['environments_with_'+metric]=sum(x[metric]>0 for x in eligible)
    output('opportunity_summary',base+('capacity',),opp)
    summary={name:[dict(zip(fields,k),**v) for k,v in sorted(table.items())] for name,fields,table in (
        ('capability',base,cap),('opportunities',base+('capacity',),opp),('verification',base+('assessment_capacity',),verification),('episodes',base,eps),('old_A',base,oldcap))}
    save(BASE/'aggregate.json',summary)
    figures(cap,env,opp,verification)
    print('Aggregated descriptive tables and four figures; no parameter updates.',flush=True)


def figures(cap,env,opp,ver):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=HERE/'figures';dest.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def finish(fig,name):
        fig.tight_layout();fig.savefig(dest/(name+'.png'),dpi=170);fig.savefig(dest/(name+'.pdf'));plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    cats=('similar_adequate','unequal_adequate','unique','similar_inadequate','unequal_inadequate')
    colors=('#174b34','#62a979','#4a85bb','#d78248','#dedede')
    ymax=max(100*e['both_adequate']/e['records'] for k,e in env.items() if k[1]=='agem' and k[3]=='0.75')
    for ax,stage in zip(axes,STAGES):
        keys=[(stage,'agem',cond,'0.5') for cond in ('unchanged','changed')]
        bottom=np.zeros(2)
        for c,color in zip(cats,colors):
            values=np.array([100*cap[k][c]/cap[k]['records'] for k in keys]);ax.bar(['Unchanged','Changed'],values,bottom=bottom,label=c.replace('_',' '),color=color);bottom+=values
        ax.set_title(stage.title()+' • matching + A-GEM');ax.set_ylabel('Inactive current-version records (%)');ax.set_ylim(0,100)
    axes[1].legend(loc='upper left',bbox_to_anchor=(1.01,1),fontsize=8)
    fig.suptitle('Adequacy at 50% of zero-predictor MSE; snapshots are descriptive')
    finish(fig,'capability_coverage')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,stage in zip(axes,STAGES):
        keys=sorted(k for k in env if k[0]==stage and k[1]=='agem' and k[3]=='0.75')
        for cond,marker in [('unchanged','o'),('changed','x')]:
            ks=[k for k in keys if k[2]==cond]
            ax.scatter(range(len(ks)),[100*env[k]['both_adequate']/env[k]['records'] for k in ks],label=cond,marker=marker)
        ax.set_title(stage.title());ax.set_xlabel('Independent environment index');ax.set_ylabel('Both adequate (%)');ax.set_ylim(-.5,max(1,1.2*ymax));ax.legend()
    fig.suptitle('Even the 75% threshold yields little matching + A-GEM redundancy')
    finish(fig,'redundancy_by_environment')
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    metrics=('obligations','meaningful_release','both_adequate','absolute_with_relief','evaluator_actionable','causal_candidate')
    labels=('Owner updating another task','Removal gives ≥1% descent relief','Both adequate','Adequate + relief','Also relative + retrievable','Causal candidate')
    for ax,stage in zip(axes,STAGES):
        counts=[sum(opp[(stage,'agem',c,'0.75','16')][m] for c in ('unchanged','changed')) for m in metrics]
        ax.barh(range(len(counts)),counts,color=['#527ca5','#74a3bd','#d3a64f','#809b67','#809b67','#809b67']);ax.invert_yaxis();ax.set_yticks(range(6),labels);ax.set_title(stage.title());ax.set_xlabel('Sampled obligation checks')
        for j,v in enumerate(counts):ax.text(v+max(counts)*.015,j,str(v),va='center')
        ax.set_xlim(0,max(counts)*1.2)
    fig.suptitle('Opportunity filters, 75% threshold • matching + A-GEM • 16 replay slots/task')
    finish(fig,'opportunity_filters')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,stage in zip(axes,STAGES):
        for rule,style in [('agem','-o'),('sgd','--s')]:
            rates=[];den=[]
            for size in (8,16,24):
                gs=[ver[(stage,rule,c,'0.5',str(size))] for c in ('unchanged','changed')]
                n=sum(g['alternate_estimated'] for g in gs);bad=sum(g['false_substitute'] for g in gs)
                rates.append(100*bad/n if n else np.nan);den.append(n)
            ax.plot([8,16,24],rates,style,label=rule.upper())
            for x,y,n in zip([8,16,24],rates,den):
                if np.isfinite(y):ax.annotate('declared='+str(n),(x,y),xytext=(0,8 if rule=='agem' else -16),textcoords='offset points',ha='center',fontsize=7)
        if stage=='stage3':ax.text(.65,.42,'No declarations with 16 or 24 examples\n(false fraction undefined)',transform=ax.transAxes,ha='center',fontsize=9)
        ax.set_title(stage.title());ax.set_xlabel('Past quality examples per task');ax.set_ylabel('False / declared substitutes (%)');ax.set_xticks([8,16,24]);ax.set_ylim(-5,105);ax.legend()
    fig.suptitle('Causal substitute declarations vs independent probes • 50% threshold')
    finish(fig,'causal_false_substitutes')


if __name__=='__main__':
    with budget('descriptive_aggregation_and_figures',600):main()
