"""Nested intersections and a reproducible uniform random trim."""
import numpy as np

def choose(evidence,order,k,seed_material,fallback):
    assert len(order)==len(set(order))==100 and set(order)==set(evidence)
    sets={name:set(evidence[name]['ids']) for name in order}
    suffix=[None]*101; suffix[100]=set(range(512))
    for i in range(99,-1,-1):suffix[i]=suffix[i+1]&sets[order[i]]
    crossing=next((i for i in range(100) if len(suffix[i])>k),None)
    terminal=crossing is None
    if terminal:
        assert fallback=='keep_under_budget'
        crossing=99
    candidates=sorted(suffix[crossing])
    rng=np.random.Generator(np.random.PCG64(seed_material))
    trim=[]; padded=[]
    if len(candidates)>k:
        trim=sorted(rng.choice(candidates,len(candidates)-k,replace=False).tolist())
    elif len(candidates)<k:
        assert terminal
        # Preserve the undersized final natural set; explicitly no padding.
    retained=sorted((set(candidates)-set(trim))|set(padded)); assert len(retained)==min(k,len(candidates)) and not padded
    return retained,dict(remaining_tables=100-crossing,removed_tables=order[:crossing],
        remaining_table_names=order[crossing:],candidate_ids=candidates,candidate_k=len(candidates),
        trimmed_ids=trim,padded_ids=padded,random_seed_material=seed_material,terminal_single_table=terminal,
        visited_curve=[dict(remaining=100-i,k=len(suffix[i])) for i in range(crossing+1)])
