import json,hashlib
from pathlib import Path
import numpy as np
OUT=Path(__file__).parent;RUN=OUT.parent/'main_probe'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
s=read(RUN/'summary.json');rows=read(RUN/'records.json')
assert sha(RUN/'probe.py')==s['script_sha256']
assert s['status']=='COMPLETE' and s['archived100_row_winners_exact']==100 and s['decoder_calls']==s['action_calls']==0
for r in rows:
    w=np.asarray(r['row_winners']);assert len(w)==512 and np.all((w>=0)&(w<512))
    assert r['k']==len(np.unique(w)) and r['self_votes']==sum(w==np.arange(512))
    c=np.bincount(w,minlength=512);p=np.flatnonzero(c);order=sorted(p,key=lambda i:(-c[i],i))
    for k in (20,35):assert r['top'+str(k)]==sorted(order[:k])
for family,g in s['groups'].items():
    if family.startswith('real_length_'):
        n=int(family.split('_')[-1]);rr=[r for r in rows if r.get('family')=='real_length' and r['length']==n]
    else:rr=[r for r in rows if r.get('family')==family]
    assert len(rr)==g['n']==12
    for key in ('k','self_votes','linear_approx_fp32_winner_agreement'):
        assert abs(np.mean([r[key] for r in rr])-g[key]['mean'])<1e-12
for family,g in s['paired_vs_real300'].items():
    overlaps=[];agreements=[]
    for i in range(12):
        a=next(r for r in rows if r['name']==f'real_300_r{i}');b=next(r for r in rows if r['name']==f'{family}_r{i}')
        overlaps.append(len(set(a['top20'])&set(b['top20'])))
        agreements.append(np.mean(np.array(a['row_winners'])==b['row_winners']))
    assert abs(np.mean(overlaps)-g['top20_overlap'])<1e-12
    assert abs(np.mean(agreements)-g['row_agreement'])<1e-12
receipt=dict(status='PASS',reviewer='mechanism_math',records=len(rows),sources={f:sha(RUN/f) for f in ('probe.py','summary.json','records.json')},
 checks=['final script source SHA','all row-winner naturalK/selfvotes and stable top20/35','12 repeats per group','group means independently recomputed','paired overlaps/agreement recomputed','no decoder/action calls declared'],
 consensus='Model vocabulary common direction and orientation relative to visual space shape nonlinear retrieval-and-vote attractors. Random vocabulary preserves this learned structure; arbitrary random directions are not equivalent.',
 boundaries=['one frozen scene only','centering plus renormalization is the intervention, not pure subtraction alone','rotation changes cross-modal orientation while preserving text Gram in exact arithmetic','no closed-loop centering/rotation success test','cannot attribute learned geometry specifically to pretraining versus OFT finetuning','attractor is not raw-visual coverage or established action influence','zero-padding invariance is ideal arithmetic; BF16 can flip near-tied winners'])
(OUT/'main_probe_review.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(dict(status='PASS',records=len(rows),receipt=str(OUT/'main_probe_review.json'))))
