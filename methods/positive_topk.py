import numpy as np

def select(winners,k):
    assert 1<=k<=512 and len(winners)==512
    votes=[0]*512
    for i in winners:
        assert type(i) is int and 0<=i<512
        votes[i]+=1
    positive=[i for i,n in enumerate(votes) if n>0]
    return sorted(sorted(positive,key=lambda i:(-votes[i],i))[:k]),votes,len(positive)
