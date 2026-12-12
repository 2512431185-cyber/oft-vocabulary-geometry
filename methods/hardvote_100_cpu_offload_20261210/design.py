import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'libero40_hardvote_k45_k60_20261203'
REFERENCE=HERE.parent/'libero40_hardvote_300_1000_k25_k35_20261210'
SUITES=('spatial','object','goal','10')
SEED=20261210100
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def select(winners,k):
    assert 1<=k<=512 and len(winners)==512
    votes=[0]*512
    for i in winners:
        assert type(i) is int and 0<=i<512
        votes[i]+=1
    positive=[i for i,n in enumerate(votes) if n>0]
    return sorted(sorted(positive,key=lambda i:(-votes[i],i))[:k]),votes,len(positive)
def sources():
    own=('design.py','offload.py','runtime.py','run.py','entry.py','worker.sh','prepare.py','audit.py','queue.sh','table.json')
    parent=('evaluate.py','native_oft_core.py','native_oft_entry.py','native_oft_manifest.json','task_tokens.json','token_bank.json')
    return {**{n:sha(HERE/n) for n in own},**{'../'+n:sha(BASE/n) for n in parent}}
def checked_sources():
    d=json.loads((HERE/'sources.json').read_text());assert sources()==d,'Source drift';return d
def validate(row,stamps):
    import native_oft_core as core
    assert row['sources']==stamps and row['model']=='oft' and row['state']==0
    assert row['suite'] in SUITES and type(row['success']) is bool
    assert row['split']=='cpu100_formal'
    assert row['initial']==json.loads((BASE/'native_oft_manifest.json').read_text())['initial'][f"{row['suite']}/{row['task_id']}_0"]
    assert row['implementation_sha256']==stamps['../evaluate.py']
    assert row['official_forward_sha256']=='3aac24cec583a6ef5f60b6ec634a8bd3c8377784c5c63c8cc14cb6790554c52e'
    limit=dict(spatial=220,object=280,goal=300,**{'10':520})[row['suite']]
    assert 0<row['steps']==len(row['actions'])<=limit
    assert row['success'] or row['steps']==limit
    assert len(row['calls'])==(row['steps']+7)//8
    assert row['offload']['dtype']=='bfloat16' and not row['offload']['quantized']
    assert row['offload']['compute']=='cuda:0'
    protocol=json.loads((HERE/'protocol.json').read_text())
    assert row['arm']==f"L100_K{protocol['k']}" and row['protocol_sha256']==sha(HERE/'protocol.json')
    for c in row['calls']:
        core.validate_call(c,row['suite'])
        r=c['hardvote'];v=c['native_oft'];k=protocol['k']
        ids,votes,n=select(r['row_winners'],k)
        assert ids==c['ids']==r['ids'] and votes==r['votes'] and n==r['natural_k']
        assert r['target_k']==k and r['actual_k']==len(ids)==min(k,n)
        assert r['table_sha256']==stamps['table.json']
        assert v['gather_sha256']==v['decoder_before_intervention_sha256']==v['post_intervention_sha256']
        assert v['prompt_sha256']==row['action_prompt_hash']
        assert len(v['scoring'])==1 and v['scoring'][0]['text_length']==100
        assert v['scoring'][0]['text_sha256']==row['table_embedding_sha256']
    return True
