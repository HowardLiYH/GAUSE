"""Every preserved Stage 7A state byte, excluding the declared metadata extension."""
import hashlib
import numpy as np

def digest(obj):
    raw=obj.e.raw.copy()
    for s in range(5):raw[12880+s*192+177:12880+(s+1)*192]=0
    raw[13840+386:]=0
    # The location/type is derived from the packed dtype, never hardcoded silently.
    field=obj.e.g.dtype.fields['schema_version'];offset=field[1]
    view=raw[13840+offset:13840+offset+field[0].itemsize].view(field[0]);view[...] = 1
    h=hashlib.sha256();h.update(obj.theta.tobytes());h.update(raw.tobytes());return h.hexdigest()
