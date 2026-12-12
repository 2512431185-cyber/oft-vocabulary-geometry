"""Recompute archived selector diagnostics; this script never runs a policy."""
from pathlib import Path
import json, hashlib
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
M = ROOT / 'mechanism'
OUT = ROOT / 'results'

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def main():
    manifest=read(M/'manifest.json')
    for f in manifest['files']:
        assert hashlib.sha256((M/f['path']).read_bytes()).hexdigest()==f['sha256'],f['path']
    records=read(M/'main_probe/records.json')
    checks=[]
    for r in records:
        w=np.asarray(r['row_winners'],dtype=int)
        assert w.shape==(512,) and np.all((0<=w)&(w<512))
        votes=np.bincount(w,minlength=512)
        assert int(votes.sum())==512
        assert int(np.count_nonzero(votes))==r['k']
        assert int(np.sum(w==np.arange(512)))==r['self_votes']
        positive=np.flatnonzero(votes)
        order=sorted(positive,key=lambda i:(-votes[i],i))
        for k in [20,35]: assert sorted(order[:k])==r[f'top{k}']
        checks.append(r['name'])
    pairs=[]
    for i in range(12):
        a=next(r for r in records if r['name']==f'real_300_r{i}')
        b=next(r for r in records if r['name']==f'real_noP_r{i}')
        pairs.append(len(set(a['top20']) & set(b['top20'])))
    raw=np.load(M/'frame_archive/frozen_inputs.npz')['patches_bf16_u16']
    v=(raw.astype(np.uint32)<<16).view(np.float32)[0].astype(np.float64)
    assert v.shape==(512,4096)
    x=v/np.linalg.norm(v,axis=1,keepdims=True)
    cosine=x@x.T
    groups=read(M/'frame_archive/groups_results.json')
    rng=np.random.default_rng(2026121103)
    coverage={}
    for budget in [20,35,'natural']:
        rows=[]
        for g in groups:
            votes=np.asarray(g['votes'])
            positive=np.flatnonzero(votes)
            ids=positive if budget=='natural' else np.array(sorted(positive,key=lambda i:(-votes[i],i))[:budget])
            counts=[int((ids//256==c).sum()) for c in range(2)]
            selected=float(cosine[:,ids].max(1).mean())
            random=[]
            for _ in range(20):
                ri=np.concatenate([rng.choice(np.arange(c*256,(c+1)*256),size=counts[c],replace=False) for c in range(2)])
                random.append(float(cosine[:,ri].max(1).mean()))
            rows.append(dict(table=g['name'],actual_k=len(ids),camera_counts=counts,selected_mean_max_cosine=selected,random_mean_max_cosine=float(np.mean(random))))
        old=read(M/f'controls/geometry_control_{budget}_rows.json')
        assert len(rows)==len(old)==100
        for a,b in zip(rows,old):
            assert a['table']==b['table']
            for k in ['selected_mean_max_cosine','random_mean_max_cosine']:
                assert abs(a[k]-b[k])<1e-9,(budget,a['table'],k)
        coverage[str(budget)]={'n_tables':len(rows),'random_masks_per_table':20,'selected_mean':float(np.mean([r['selected_mean_max_cosine'] for r in rows])),'camera_matched_random_mean':float(np.mean([r['random_mean_max_cosine'] for r in rows]))}
    report={'status':'PASS','level':'reaggregation of saved winners and independent CPU geometric coverage recomputation','frame_count':1,'policy_runs':0,'checked_records':len(checks),'votes_per_record':512,'no_proprio_top20_overlap':{'values':pairs,'mean':float(np.mean(pairs))},'coverage':coverage,'not_reexecuted':'BF16 model-embedding interventions; saved row winners verified, no GPU policy run'}
    OUT.mkdir(exist_ok=True)
    (OUT/'mechanism_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
