import numpy as np

def validate_tables(t):
    groups=t['groups'];order=t['removal_order']
    assert set(groups)=={f'B{i}' for i in range(1,101)}
    assert len(order)==100 and set(order)==set(groups) and order[-1]=='B9'
    assert all(len(v)==300 and all(type(i)is int and i>=0 for i in v) for v in groups.values())
    assert len(set(i for v in groups.values() for i in v))==30000

def selected_names(t,n):
    assert n in LEVELS
    return t['removal_order'][-n:]

def intersection(winners):
    assert winners
    sets=[]
    for row in winners:
        assert len(row)==512 and all(type(i)is int and 0<=i<512 for i in row)
        sets.append(set(row))
    return sorted(set.intersection(*sets))

def hard_vote_probe(consensus_ids,row_winners):
    assert consensus_ids==sorted(set(consensus_ids)) and all(0<=i<512 for i in consensus_ids)
    assert len(row_winners)==512 and all(type(i)is int and 0<=i<512 for i in row_winners)
    votes=[0]*512
    for i in row_winners:votes[i]+=1
    ranked=sorted((i for i in range(512) if votes[i]>0),key=lambda i:(-votes[i],i))
    k=len(consensus_ids);ids=sorted(ranked[:k]);m=len(ids)
    shared=sorted(set(consensus_ids)&set(ids));union=len(set(consensus_ids)|set(ids))
    return dict(requested_k=k,actual_k=m,positive_candidates=len(ranked),shortfall=k-m,
        row_winners=row_winners,votes=votes,ids=ids,shared_ids=shared,overlap_count=len(shared),
        consensus_coverage=len(shared)/k if k else None,
        overlap_rate=len(shared)/m if m else None,
        probe_precision=len(shared)/m if m else None,jaccard=len(shared)/union if union else None,
        tie_break='votes descending, visual token index ascending',pruning_input='native OFT proprio P + original task instruction T',
        used_for_action=False)
