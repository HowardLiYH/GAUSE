"""Semantic digest compares every preserved learning-state field across repacked layouts."""
import hashlib
import numpy as np
FIELDS=('parent','version','capability','schema','count','pos','consumed','last_observed','evidence_revision',
        'zero_sum','zero_count','ema_count','ema_time','audit_block','consumed_time','ready_time','audit_queries','discovery_queries','refresh_wait_total')
def digest(obj,old=False):
    h=hashlib.sha256();e=obj.e
    def add(a):h.update(np.ascontiguousarray(a).tobytes())
    add(obj.theta);add(e.replay);add(e.discovery);add(e.audit)
    for name in FIELDS:add(e.cap[name])
    add(e.cap['ema'] if old else e.cap['ema'][:,:2]);add(e.cap['protection'] if old else e.cap['historical_route'])
    add(e.g['pointers']);add(e.g['t']);add(e.g['previous'] if old else e.g['previous_cap'])
    add(obj.owner if old else e.g['ownership']);add(obj.history if old else e.g['history'])
    add(obj.history_count if old else e.g['history_count'])
    add(e.g['revisions'] if old else e.g['module_commits'][:2])
    return h.hexdigest()
