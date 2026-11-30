"""Decode disk snapshots, restoring zero-dimensional arrays as mutable arrays."""
import numpy as np
from .learner import Learner

def load(path,index,initialization,rule):
    with np.load(path,allow_pickle=False) as saved:
        arrays={key:np.array(saved[key][index],copy=True) for key in saved.files}
    return Learner.restore(initialization,rule,arrays)
