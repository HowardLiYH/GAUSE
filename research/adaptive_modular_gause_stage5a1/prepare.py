"""Preserve prior content, record settings provenance, and lock offline analysis."""
import ast,hashlib,json,platform,subprocess,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
    names=subprocess.check_output(['git','ls-files','-z'],cwd=REPO).decode().split('\0')[:-1]
    prior={p:sha(REPO/p) for p in names}
    save(ROOT/'verification/prior_files.json',dict(base_commit='27d5380b067f036f4e759c730bca10be646ce294',files=prior))
    files=['research/neural_pilot/core.py','research/quality_gate/core.py','research/adaptive_modular_gause/core/allocation.py',
           'research/adaptive_modular_gause/core/engine.py','research/adaptive_modular_gause_stage3/core.py',
           'research/adaptive_modular_gause_stage5a/learner.py','research/adaptive_modular_gause_stage5a/configs/protocol.json']
    snippets={}
    for f in files:
        lines=(REPO/f).read_text().splitlines()
        # Explicit literal matches; no execution of historical engines.
        snippets[f]=dict(sha256=sha(REPO/f),lines={str(i):x for i,x in enumerate(lines,1) if any(k in x for k in ('lr:', 'switch_cost:', 'CFG=', 'CFG =', 'import choices, CFG', 'CFG.lr', 'CFG.switch_cost', '.03*update', 'matching_assignment(compat', '"lr"', '"switch_cost"'))})
    tree=ast.parse((REPO/files[0]).read_text());defaults={}
    config=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='Config')
    for node in config.body:
        if isinstance(node,ast.AnnAssign) and isinstance(node.target,ast.Name) and node.target.id in ('lr','switch_cost'):defaults[node.target.id]=ast.literal_eval(node.value)
    qtree=ast.parse((REPO/files[1]).read_text());override={}
    for node in qtree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CFG' for t in node.targets):
            for k in node.value.keywords:
                if k.arg in ('lr','switch_cost'):override[k.arg]=ast.literal_eval(k.value)
    current=json.loads((REPO/files[-1]).read_text());actual={k:current[k] for k in ('lr','switch_cost')}
    assert defaults==actual==dict(lr=.03,switch_cost=.1) and override==dict(lr=.1,switch_cost=.03)
    save(ROOT/'verification/settings_audit.json',dict(defaults=defaults,stage2_stage3_effective=override,stage5a_actual=actual,
        stage2_stage3_scoring='pre-update training batch, 16',stage5a_scoring='pre-update separate scoring batch, 8',sources=snippets))
    cfg=dict(candidates=['A_EMA','B_discovery','C_phase','D_blend'],dormant_blend_weight=.5,
       reference_gap_bins=[.05,.15,.4],age_bins=[0,10,50,100,300],switch_cost=.1,
       min_relative_regret_gain=.1,min_improved_environments=4,max_mean_gap_MAE_harm=.05,max_environment_regret_harm=.2,
       max_assessment_forward_fraction=.1,extra_persistent_bytes=0,new_updates_authorized=0,new_samples_authorized=0,
       primary_matching='all four pointer capabilities observed/full discovery; t>100 and t%100!=0',
       parent_stage5a_commit='27d5380b067f036f4e759c730bca10be646ce294')
    save(ROOT/'configs/protocol.json',cfg)
    sources=list(ROOT.glob('*.py'))+list((ROOT/'tests').glob('*.py'))+[ROOT/'SPECIFICATION.md',ROOT/'PROVENANCE.md',ROOT/'USER_STAGE5A1_DIRECTIVE.md',ROOT/'configs/protocol.json']
    # All Stage 5A tracked artifacts plus effective historical config dependencies.
    inputs={name:h for name,h in prior.items() if name.startswith('research/adaptive_modular_gause_stage5a/')}
    inputs.update({name:prior[name] for name in files})
    sources_hash={str(p.relative_to(REPO)):sha(p) for p in sources}
    save(ROOT/'configs/analysis_lock.json',dict(created_unix=time.time(),python=sys.version,platform=platform.platform(),
       files={**inputs,**sources_hash},inputs_count=len(inputs),new_source_count=len(sources_hash)))
    print(json.dumps(dict(prior_files=len(prior),locked_inputs=len(inputs),locked_sources=len(sources_hash),settings_actual=actual,settings_historical=override)))
if __name__=='__main__':main()
