"""Apply the frozen numerical/resource gate after charging the complete parity run."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def main():
    parity=json.loads((ROOT/'results/parity.json').read_text())
    ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    charged=sum(r['charged_cpu_seconds'] for r in ledger)
    extraction_charged=sum(r['charged_cpu_seconds'] for r in ledger if r['category'] in ['parity','extraction'])
    worst=parity['worst_measured_cpu_per_image']
    projection=extraction_charged+1+2*worst*5500
    numerical=parity['all_32_pass'] and len(parity['images'])==32 and all(r['passed'] for r in parity['images'])
    resource=projection<=2400 and charged+1+2*worst*5500+3600<=28800
    if not numerical:status='STOP_FOR_REVIEW_PARITY_FAILURE'
    elif not resource:status='STOP_FOR_REVIEW_EXTRACTION_RESOURCE_GATE'
    else:status='PARITY_AND_EXTRACTION_RESOURCE_GATE_PASS'
    result=dict(status=status,numerical_parity_pass=numerical,extraction_resource_gate_pass=resource,
                charged_cumulative_cpu_before_gate=charged,charged_extraction_parity_cpu_before_gate=extraction_charged,
                gate_bookkeeping_allowance_seconds=1,worst_batch_cpu_per_image=worst,approved_test_images=5500,
                conservative_extraction_cpu=2*worst*5500,subcap_projection_seconds=projection,subcap_seconds=2400,
                analysis_reserve_seconds=3600,cumulative_ceiling_seconds=28800,
                full_extraction_authorized_by_gates=numerical and resource,
                parity_result_sha256=hashlib.sha256((ROOT/'results/parity.json').read_bytes()).hexdigest())
    (ROOT/'verification/parity_gate.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    raise SystemExit(0 if numerical and resource else 2)


if __name__=='__main__':main()
