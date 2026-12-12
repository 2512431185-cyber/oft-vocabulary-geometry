"""Frozen Spatial0 selector diagnostics; no VLA decoder, simulation or training."""
import ast,hashlib,json,math,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
HERE=Path(__file__).resolve().parent
PROJECT=Path('/root/autodl-tmp/lightvla-project')
OLD=PROJECT/'experiments/libero40_intersection100_orthogonal300_20261204'
MODEL=PROJECT/'models/oft-spatial'
RULE=PROJECT/'models/lightvla-spatial/modeling_prismatic.py'
def read(p):return json.loads(p.read_text())
def digest(t):return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
def save(name,x):(HERE/name).write_text(json.dumps(x,indent=2))
torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(.04)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
raw=RULE.read_bytes();assert hashlib.sha256(raw).hexdigest()=='12235c1f3514d386835972c6a321a110f3e89ae7857e6dd1f609fe049189c525'
cl=next(n for n in ast.parse(raw).body if getattr(n,'name','')=='TokenPruner')
names=('rms_norm','get_score','score_to_mask');space=dict(torch=torch,F=F)
exec(compile(ast.Module([n for n in cl.body if getattr(n,'name','') in names],[]),str(RULE),'exec'),space)
rule=SimpleNamespace(num_patches=512,noise_scale=None,scale_factor=1/64)
for name in names:setattr(rule,name,space[name].__get__(rule))
frozen=np.load(OLD/'frozen_inputs.npz')
V=torch.from_numpy(frozen['patches_bf16_u16']).view(torch.bfloat16).cuda()
P=torch.from_numpy(frozen['proprio_bf16_u16']).view(torch.bfloat16).cuda()
archive=read(OLD/'summary.json');assert digest(V)==archive['inputs']['projected'] and digest(P)==archive['inputs']['proprio']
index=read(MODEL/'model.safetensors.index.json');key='language_model.model.embed_tokens.weight'
with safe_open(MODEL/index['weight_map'][key],framework='pt',device='cpu') as handle:E=handle.get_tensor(key)
assert E.dtype==torch.bfloat16 and E.shape[1]==4096
manifest=read(OLD/'groups_manifest.json');groups=list(manifest['groups'].values());pool=sorted(set(sum(groups,[])));assert len(pool)==30000
tokenizer=AutoTokenizer.from_pretrained(str(MODEL),trust_remote_code=True,local_files_only=True)
ids=tokenizer(f"In: What action should the robot take to {archive['task'].lower()}?\nOut:",return_tensors='pt',truncation=False).input_ids
assert digest(ids)==archive['inputs']['task_ids']
if ids[0,-1]!=29871:ids=torch.cat((ids,ids.new_full((1,1),29871)),dim=1)
# Native56 action embeddings are zeroed; stop token2 remains visible.
# Multiplication preserves signed zero bits, exactly as native action masking.
T=torch.cat((E[ids[:,1:]],E[torch.ones((1,56),dtype=torch.long)]*0,E[torch.tensor([[2]])]),dim=1).cuda()
assert digest(T)==archive['inputs']['task_text'],('task reconstruction mismatch',T.shape,digest(T))
Tnonzero=T[:,torch.linalg.vector_norm(T[0].float(),dim=-1)>0]
vn=rule.rms_norm(V)[0].float()
g=torch.Generator(device='cuda').manual_seed(2026121101)
rng=np.random.default_rng(2026121101)
def emb(ids):return E[torch.tensor(ids)][None].cuda()
def selected(w,k):
    count=torch.bincount(w,minlength=512);order=torch.argsort(count,descending=True,stable=True)
    return sorted(order[count[order]>0][:k].tolist())
def measure(text,name,with_p=True):
    U=torch.cat((P,text),dim=1) if with_p else text
    score=rule.get_score(V,U);w=score[0].argmax(-1)
    un=rule.rms_norm(U)[0].float();logits=vn@un.T/64
    a=logits.softmax(-1);q=a@un
    fp_score=F.normalize(q,dim=-1)@F.normalize(vn,dim=-1).T
    wf=fp_score.argmax(-1)
    no_diag=score[0].clone();no_diag.fill_diagonal_(-float('inf'));wd=no_diag.argmax(-1)
    n=un.shape[0];mu=un.mean(0);center=un-mu
    linear=mu+(vn@center.T)@center/(64*n)
    lin_w=(linear@vn.T).argmax(-1)
    record=dict(name=name,text_count=text.shape[1],with_p=with_p,k=int(w.unique().numel()),
        self_votes=int((w==torch.arange(512,device='cuda')).sum()),top20=selected(w,20),top35=selected(w,35),
        native_fp32_winner_agreement=float((w==wf).float().mean()),
        mean_query_visual_cosine=float(F.cosine_similarity(q,vn,dim=-1).mean()),
        p_attention_mean=float(a[:,0].mean()) if with_p else None,
        p_attention_max=float(a[:,0].max()) if with_p else None,
        attention_effective_count=float(a.square().sum(-1).reciprocal().mean()),
        attention_entropy_mean=float(-(a*a.clamp_min(1e-30).log()).sum(-1).mean()),
        normalized_attention_entropy=float((-(a*a.clamp_min(1e-30).log()).sum(-1)/math.log(n)).mean()) if n>1 else None,
        centered_logit_std=float(logits.std(-1).mean()) if n>1 else 0,
        linear_approx_winner_agreement=float((w==lin_w).float().mean()),
        linear_approx_fp32_winner_agreement=float((wf==lin_w).float().mean()),
        no_diagonal_k=int(wd.unique().numel()),no_diagonal_top20=selected(wd,20),
        row_winners=w.tolist())
    return record
records=[]
with torch.inference_mode():
    # Verify hardware/numerics reproduce all100 old sets before interpreting interventions.
    old=read(OLD/'groups_results.json');verify=[]
    for i,ids in enumerate(groups):
        score=rule.get_score(V,torch.cat((P,emb(ids)),1));w=score[0].argmax(-1).tolist()
        assert w==old[i]['row_winners'],('archived mismatch',i)
        verify.append(True)
    records.append(measure(T,'original_task'))
    records.append(measure(Tnonzero,'original_task_without_zero_padding'))
    records.append(measure(T,'original_task_noP',False))
    records.append(measure(T[:,:0],'P_only'))
    # Nested lengths per seed; vocabulary contents fixed independently of outcomes.
    lengths=sorted(set([int(Tnonzero.shape[1]),100,300,500,1000]))
    for repeat in range(12):
        draw=rng.choice(pool,max(lengths),replace=False).tolist()
        for length in lengths:
            rec=measure(emb(draw[:length]),f'real_{length}_r{repeat}')
            rec.update(family='real_length',repeat=repeat,length=length);records.append(rec)
        real=emb(draw[:300]);normal=rule.rms_norm(real)
        # Global empirical mean of the archived vocabulary, computed on CPU once.
        if repeat==0:
            alln=rule.rms_norm(E[pool]).float();global_mean=alln.mean(0).cuda();del alln
        centered=(normal.float()-global_mean[None,None]).to(torch.bfloat16)
        perm=torch.randperm(4096,generator=g,device='cuda');sign=(torch.randint(0,2,(4096,),generator=g,device='cuda')*2-1).to(torch.bfloat16)
        rotated=real[:,:,perm]*sign
        gaussian=torch.randn((1,300,4096),generator=g,device='cuda').to(torch.bfloat16)
        coord=torch.zeros((1,300,4096),dtype=torch.bfloat16,device='cuda');axes=torch.randperm(4096,generator=g,device='cuda')[:300];coord[0,torch.arange(300,device='cuda'),axes]=1
        for family,text,wp in [('real_noP',real,False),('centered',centered,True),('centered_noP',centered,False),('rotated',rotated,True),('rotated_noP',rotated,False),('gaussian',gaussian,True),('gaussian_noP',gaussian,False),('coordinate',coord,True)]:
            rec=measure(text,f'{family}_r{repeat}',wp);rec.update(family=family,repeat=repeat,length=300);records.append(rec)
        save('progress.json',dict(completed_repeats=repeat+1,total_repeats=12))
        print('REPEAT',repeat,flush=True)
    def aggregate(rs):
        fields=['k','self_votes','p_attention_mean','p_attention_max','attention_effective_count','normalized_attention_entropy','centered_logit_std','linear_approx_winner_agreement','linear_approx_fp32_winner_agreement','native_fp32_winner_agreement','mean_query_visual_cosine','no_diagonal_k']
        out={f:dict(mean=float(np.mean([r[f] for r in rs if r[f] is not None])),min=float(min(r[f] for r in rs if r[f] is not None)),max=float(max(r[f] for r in rs if r[f] is not None))) for f in fields if any(r[f] is not None for r in rs)}
        return dict(n=len(rs),**out)
    summary={}
    for family in sorted({r.get('family') for r in records if r.get('family')}):
        subset=[r for r in records if r.get('family')==family]
        if family=='real_length':
            for length in lengths:summary[f'{family}_{length}']=aggregate([r for r in subset if r['length']==length])
        else:summary[family]=aggregate(subset)
    compare={}
    for family in ('real_noP','centered','centered_noP','rotated','rotated_noP','gaussian','gaussian_noP','coordinate'):
        vals=[]
        for repeat in range(12):
            base=next(r for r in records if r['name']==f'real_300_r{repeat}')
            alt=next(r for r in records if r['name']==f'{family}_r{repeat}')
            vals.append(dict(top20_overlap=len(set(base['top20'])&set(alt['top20'])),row_agreement=float(np.mean(np.array(base['row_winners'])==alt['row_winners']))))
        compare[family]={k:float(np.mean([v[k] for v in vals])) for k in vals[0]}
    save('records.json',records)
    save('summary.json',dict(status='COMPLETE',frozen_scene=archive['task'],frozen_inputs_sha256=hashlib.sha256((OLD/'frozen_inputs.npz').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),archived100_row_winners_exact=sum(verify),task_text_total=T.shape[1],task_nonzero=Tnonzero.shape[1],
        task_and_P_conditions=records[:4],groups=summary,paired_vs_real300=compare,
        peak_gpu_allocated=torch.cuda.max_memory_allocated(),decoder_calls=0,action_calls=0,limitations='one frozen Spatial0 frame;selector geometry only,not new success rates;12 nested draws from archived30000 IDs;canonical BF16 rule and diagnostic FP32 formulas'))
    print('COMPLETE',flush=True)
