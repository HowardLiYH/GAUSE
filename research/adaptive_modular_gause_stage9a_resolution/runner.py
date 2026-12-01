"""Full trajectories with fixed observations, exact cell numerators and complete diagnostics."""
import argparse,gzip,hashlib,json,pickle,time,tracemalloc
from pathlib import Path
import numpy as np
from data import Data,ROOT,CACHE,MATRIX
from learner import Learner
from observer import Observer
from model import ce

def run(config,data,order,initialization,lr,destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    stem=f"{config['id'].replace('+','p')}_o{order}_i{initialization}_lr{lr:g}"
    resultfile=destination/(stem+'.json')
    if resultfile.exists():raise RuntimeError('Refuse rerun/overwrite of completed trajectory '+stem)
    tracefile=destination/(stem+'.jsonl.gz')
    if tracefile.exists():raise RuntimeError('Preserve incomplete trajectory; review before rerun '+stem)
    started=time.process_time();wall=time.monotonic();learner=Learner(config,initialization,order,lr);observer=Observer()
    counts=np.zeros((10,2,11),np.int64);errors=counts.copy();loss_sums=np.zeros_like(counts,dtype=np.float64)
    snapshots=[];boundaries=[];learner_cpu=0.;eval_cpu=0.;scratch=0;steps=0;activation=np.zeros(4,np.int64)
    changed=np.zeros(4,np.int64);opportunities=np.zeros(4,np.int64);replay_counts=np.zeros(10,np.int64)
    # tracemalloc measures Python/NumPy temporary allocations; native-library process RSS is separately enforced.
    tracemalloc.start()
    with gzip.open(tracefile,'wt',compresslevel=6) as trace:
        for episode,context,indices,ids in data.episodes(order):
            half=0 if episode[-1]=='a' else 1
            for start in range(0,len(indices),16):
                ix=indices[start:start+16];features=data.features[ix];labels=data.labels[ix];image_ids=ids[start:start+16]
                base=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak();tic=time.process_time()
                prediction,route=learner.predict(features,context)
                # Evaluator records prediction before revealing this packet's labels to learning.
                served_error=np.argmax(prediction,axis=1)!=labels;loss,_=ce(prediction,labels)
                record=learner.learn(features,labels,image_ids);learner_cpu+=time.process_time()-tic
                scratch=max(scratch,tracemalloc.get_traced_memory()[1]-base+features.nbytes+labels.nbytes+image_ids.nbytes)
                assert scratch<=8388608,('scratch limit',scratch)
                if steps>=32:
                    counts[context,half]+=np.bincount(labels,minlength=11)
                    errors[context,half]+=np.bincount(labels,weights=served_error,minlength=11).astype(int)
                    loss_sums[context,half]+=np.bincount(labels,weights=loss,minlength=11)
                for j in learner.paths[route]:activation[j]+=len(labels)
                for j in record['active']:opportunities[j]+=1
                for j,v in enumerate(record['changes']):changed[j]+=int(v>0)
                if record['boundary'] is not None:boundaries.append(dict(before_episode=episode,**record['boundary']))
                record.update(ids=image_ids.astype(int).tolist(),labels=labels.tolist(),predicted_classes=np.argmax(prediction,axis=1).tolist(),
                              served_ce=loss.tolist(),prefix_excluded=steps<32)
                trace.write(json.dumps(record,separators=(',',':'))+'\n');steps+=1
            tic=time.process_time();snapshot=observer.snapshot(learner,data);eval_cpu+=time.process_time()-tic
            snapshots.append(dict(episode=episode,step=steps,buckets=snapshot))
    tracemalloc.stop()
    if data.mode!='development':assert steps==1993 and np.all(counts>0)
    else:assert steps==68
    macro=float(np.mean(errors/counts)) if np.all(counts>0) else None
    current=[]
    if data.mode=='development':
        for snap in snapshots:
            b=int(snap['episode'][:-1])-1;entry=next(r for r in snap['buckets'] if r['context']==b)
            current.append(entry['groups']['primary']['macro_error'][entry['served_route']])
        first_before=snapshots[1]['buckets'][0];ret=first_before['groups']['primary']['macro_error'][first_before['served_route']]
        score=.5*float(np.mean(current))+.5*float(ret)
    else:score=None
    raw_predictions=None
    if data.mode!='development':
        rawfile=destination/(stem+'.predictions.npz')
        np.savez_compressed(rawfile,**observer.raw_predictions,**{'ce_'+k:v for k,v in observer.raw_ce.items()})
        raw_predictions=dict(file=rawfile.name,sha256=hashlib.sha256(rawfile.read_bytes()).hexdigest(),bytes=rawfile.stat().st_size)
    state=pickle.dumps(learner,protocol=5)
    checkpoints=CACHE/'checkpoints'/data.mode;checkpoints.mkdir(parents=True,exist_ok=True)
    checkpoint=checkpoints/(stem+'.pkl');checkpoint.write_bytes(state)
    result=dict(config=config['id'],architecture=config['architecture'],rule=config['rule'],mode=data.mode,order=order,initialization=initialization,lr=lr,
                steps=steps,examples=learner.seen,primary_error=macro,cell_counts=counts.tolist(),cell_errors=errors.tolist(),cell_ce_sums=loss_sums.tolist(),
                example_error=float(errors.sum()/counts.sum()),mean_ce=float(loss_sums.sum()/counts.sum()),development_score=score,
                snapshots=snapshots,raw_predictions=raw_predictions,work=learner.work,evaluator_work=observer.work,activation_examples=activation.tolist(),
                batch_opportunities=opportunities.tolist(),actual_changed_batches=changed.tolist(),pvbf_boundary_denominators=boundaries,
                scratch_peak_bytes=scratch,persistent_bytes=learner.bytes(),learner_cpu_seconds=learner_cpu,evaluator_cpu_seconds=eval_cpu,
                external_checkpoint_sha256=hashlib.sha256(state).hexdigest(),external_checkpoint_bytes=len(state),
                trace_sha256=hashlib.sha256(tracefile.read_bytes()).hexdigest(),process_cpu_seconds=time.process_time()-started,wall_seconds=time.monotonic()-wall)
    resultfile.write_text(json.dumps(result,separators=(',',':'))+'\n')
    # Include final result serialization in the cost projected by preflight.
    result['process_cpu_seconds']=time.process_time()-started;result['wall_seconds']=time.monotonic()-wall
    resultfile.write_text(json.dumps(result,separators=(',',':'))+'\n')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['development','preflight','reporting']);p.add_argument('--config',required=True);p.add_argument('--order',type=int,required=True);p.add_argument('--initialization',type=int,required=True);p.add_argument('--lr',type=float,required=True)
    args=p.parse_args();config=next(x for x in MATRIX if x['id']==args.config)
    data=Data(args.mode);r=run(config,data,args.order,args.initialization,args.lr,ROOT/'results'/args.mode)
    print(json.dumps({k:r[k] for k in ['config','mode','steps','development_score','primary_error','process_cpu_seconds','scratch_peak_bytes']}),flush=True)

if __name__=='__main__':main()
