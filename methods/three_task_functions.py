import numpy as np

def votes_top(winners,k=25):
    w=np.asarray(winners);assert w.shape==(512,) and np.issubdtype(w.dtype,np.integer) and w.min()>=0 and w.max()<512
    votes=np.bincount(w,minlength=512);order=np.lexsort((np.arange(512),-votes))
    return sorted(order[votes[order]>0][:k].tolist()),votes.tolist()

def strict_intersection(rows):
    assert len(rows)==5
    for row in rows:votes_top(row)
    return sorted(set.intersection(*(set(row) for row in rows)))
