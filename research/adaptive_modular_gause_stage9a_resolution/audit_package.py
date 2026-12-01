"""Check preserved evidence and local documentation links without executing learners."""
import hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 old=json.loads((ROOT/'verification/prior_files_sha256.json').read_text())
 for name,digest in old.items():
  p=REPO/name if name!='README.md' else ROOT/'archive/README-at-5d12300.md'
  assert sha(p)==digest,name
 broken=[]
 for p in [REPO/'README.md',*ROOT.glob('*.md')]:
  for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
   if '://' in link or link.startswith('#'):continue
   target=link.split('#')[0]
   if not (p.parent/target).exists():broken.append([str(p.relative_to(REPO)),target])
 assert not broken,broken
 ledger=(ROOT/'results/resource_ledger.jsonl').read_bytes()
 prior=(ROOT.parent/'adaptive_modular_gause_stage9a_continuation/results/resource_ledger.jsonl').read_bytes()
 assert ledger.startswith(prior)
 gate=json.loads((ROOT/'intake/final_data_gate.json').read_text())
 for name,digest in gate['files'].items():assert sha(ROOT/name)==digest,name
 result=dict(passed=True,prior_files_preserved=len(old),previous_readme_archived_exactly=True,local_links_valid=True,prior_ledger_verbatim=True,frozen_data_files_unchanged=True)
 (ROOT/'verification/package_checks.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result))
if __name__=='__main__':main()
