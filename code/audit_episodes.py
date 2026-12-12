"""Recompute success and episode-equal retention from the shareable episode evidence."""
from pathlib import Path
import json,gzip,hashlib,statistics,math
ROOT=Path(__file__).resolve().parents[1]
def main():
    data=ROOT/'data'; manifest=json.loads((data/'episode_manifest.json').read_text(encoding='utf-8'))
    expected={r['id']:r for r in json.loads((data/'expected_conditions.json').read_text(encoding='utf-8'))}
    result=[]
    for f in manifest['files']:
        p=data/'episodes'/f['path']; assert hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256']
        with gzip.open(p,'rt',encoding='utf-8') as z:rows=[json.loads(line) for line in z]
        identities=[];means=[];calls=0
        for e in rows:
            assert e['condition_id']==f['condition_id'] and type(e['success']) is bool
            identities.append((e['suite'],e['task_id'],e['initial_state']))
            sizes=[]
            assert len(e['selected_ids'])==len(e['verified_layers'])>0
            for ids,layers in zip(e['selected_ids'],e['verified_layers']):
                assert ids==sorted(set(ids)) and all(type(i) is int and 0<=i<512 for i in ids)
                assert layers==32
                sizes.append(len(ids))
            means.append(statistics.mean(sizes));calls+=len(sizes)
        assert len(set(identities))==len(rows)
        if len(rows)==40:
            assert set(identities)=={(s,t,0) for s in ['spatial','object','goal','10'] for t in range(10)}
        else:
            assert len(rows)==10 and len({(s,t)for s,t,k in identities})==1 and {k for s,t,k in identities}==set(range(10))
        n=len(rows);success=sum(e['success']for e in rows);k=statistics.mean(means);ex=expected[f['condition_id']]
        assert n==ex['episodes'] and success==ex['successes'] and math.isclose(k,ex['mean_k'],abs_tol=1e-9)
        if ex.get('calls') is not None:assert calls==ex['calls']
        result.append(dict(id=f['condition_id'],episodes=n,successes=success,success_rate=success/n,mean_k=k,calls=calls))
    report=dict(status='PASS',conditions=len(result),episodes=sum(r['episodes']for r in result),unit='Within-episode mean, then equal weight episodes; no pooled success claim',results=result)
    out=ROOT/'results';out.mkdir(exist_ok=True)
    (out/'episode_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k]for k in ['status','conditions','episodes']}))
if __name__=='__main__':main()
