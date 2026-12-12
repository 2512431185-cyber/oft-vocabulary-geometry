"""CPU-only same-frame geometry controls, no model/simulator execution."""
import hashlib,json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/'intersection100_orthogonal300_20261204/download'
SEED=2026121103
REPEATS=20

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ranks(a):
    order=np.argsort(a,kind='stable');out=np.zeros(len(a),float)
    start=0
    while start<len(a):
        end=start+1
        while end<len(a) and a[order[end]]==a[order[start]]:end+=1
        out[order[start:end]]=(start+end-1)/2
        start=end
    return out
def corr(a,b):return float(np.corrcoef(a,b)[0,1])
def stats(a):
    a=np.asarray(a,float)
    return dict(mean=float(a.mean()),std=float(a.std()),min=float(a.min()),max=float(a.max()))

def main():
    audit=json.loads((ROOT/'intersection100_orthogonal300_20261204/analysis/audit_receipt.json').read_text())
    for f in ('frozen_inputs.npz','groups_results.json','coordinate_result.json','visual_support.json'):
        assert sha(DATA/f)==audit['artifacts'][f]
    frozen=np.load(DATA/'frozen_inputs.npz')
    raw=(frozen['patches_bf16_u16'].astype(np.uint32)<<16).view(np.float32)[0].astype(np.float64)
    assert raw.shape==(512,4096)
    norm=np.linalg.norm(raw,axis=1);x=raw/norm[:,None]
    cosine=x@x.T;assert np.allclose(np.diag(cosine),1)
    groups=json.loads((DATA/'groups_results.json').read_text())
    coordinate=json.loads((DATA/'coordinate_result.json').read_text())
    support=json.loads((DATA/'visual_support.json').read_text())
    freq=np.array(support['table_support']);mean_votes=np.array(support['mean_votes'])
    centrality=(cosine.sum(1)-1)/511
    near=cosine.copy();np.fill_diagonal(near,-np.inf)
    visual_hubs=np.bincount(near.argmax(1),minlength=512)
    summary=dict(status='PASS',scope='one fixed spatial task0/state0 first observation; geometry diagnostic only',
        model_forwards=0,simulator_steps=0,random_seed=SEED,random_masks_per_table_per_budget=REPEATS,
        source_sha256={f:sha(DATA/f) for f in ('frozen_inputs.npz','groups_results.json','coordinate_result.json','visual_support.json')})
    summary['correlations']={}
    for name,feature in [('raw_visual_l2',norm),('visual_mean_cosine',centrality),('visual_nearest_neighbor_indegree',visual_hubs)]:
        summary['correlations'][name]=dict(support_spearman=corr(ranks(feature),ranks(freq)),mean_vote_spearman=corr(ranks(feature),ranks(mean_votes)))
    natural=[];ranks_nonself=[];same_camera=[];own=[]
    for g in groups:
        win=np.array(g['row_winners']);ids=np.array(g['ids']);selfwin=win==np.arange(512)
        natural.append(len(ids));own.append(dict(self_winning=int(selfwin.sum()),retained=len(ids),retained_self_fraction=float(selfwin.sum()/len(ids))))
        chosen_sim=cosine[np.arange(512),win]
        rank=1+(cosine>chosen_sim[:,None]+1e-12).sum(1)
        ranks_nonself.extend(rank[~selfwin].tolist())
        same_camera.append(float(np.mean(win//256==np.arange(512)//256)))
    summary['self_retention']=dict(natural_k=stats(natural),self_winning=stats([a['self_winning'] for a in own]),
        fraction_of_retained_that_win_own_query=stats([a['retained_self_fraction'] for a in own]),
        winner_same_camera_fraction=stats(same_camera),nonself_winner_visual_cosine_rank=stats(ranks_nonself),
        coordinate_self_winning=sum(j==w for j,w in enumerate(coordinate['row_winners'])),coordinate_retained=coordinate['k'])
    rng=np.random.default_rng(SEED)
    results={}
    for budget in (20,35,'natural'):
        rows=[]
        for g in groups:
            votes=np.array(g['votes']);positive=np.flatnonzero(votes)
            ids=positive if budget=='natural' else np.array(sorted(positive,key=lambda i:(-votes[i],i))[:budget])
            counts=[int((ids//256==c).sum()) for c in range(2)]
            actual=float(cosine[:,ids].max(1).mean())
            random=[]
            for _ in range(REPEATS):
                rids=np.concatenate([rng.choice(np.arange(c*256,(c+1)*256),size=counts[c],replace=False) for c in range(2)])
                random.append(float(cosine[:,rids].max(1).mean()))
            rows.append(dict(table=g['name'],actual_k=len(ids),camera_counts=counts,selected_mean_max_cosine=actual,
                random_mean_max_cosine=float(np.mean(random)),difference=actual-float(np.mean(random))))
        results[str(budget)]=dict(actual_coverage=stats([r['selected_mean_max_cosine'] for r in rows]),
            matched_random_coverage=stats([r['random_mean_max_cosine'] for r in rows]),
            paired_difference=stats([r['difference'] for r in rows]),tables_selected_above_random_mean=sum(r['difference']>0 for r in rows))
        (HERE/f'geometry_control_{budget}_rows.json').write_text(json.dumps(rows,indent=2))
    summary['coverage_controls']=results
    summary['limitations']=['Only one observed frame; not generalization across tasks/frames.',
        'Random controls exactly match total and per-camera retained counts on this frozen frame, not trajectories.',
        'Mean-max cosine measures geometric representation in this feature space, not task success or action contribution.',
        'Raw norms are correlations only; actual selector normalizes each vector before matching.',
        '100 tables are disjoint subsets of one30000-ID sample; neither table statistics nor 512 tokens justify independent clinical-style significance claims.']
    (HERE/'geometry_control_results.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('source_sha256','limitations')},indent=2))

if __name__=='__main__':main()
