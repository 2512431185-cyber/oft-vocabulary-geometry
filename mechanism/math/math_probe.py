"""Float64 analytical toy checks, NOT OFT rollout evidence. No model/GPU required."""
import hashlib,json
from pathlib import Path
import numpy as np
OUT=Path(__file__).parent
ROOT=OUT.parents[1]
SOURCE=ROOT.parent/'drawer_research_20261117/experiment_b/attention_fork/source_audit/models/lightvla-spatial/modeling_prismatic.py'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='12235c1f3514d386835972c6a321a110f3e89ae7857e6dd1f609fe049189c525'
rng=np.random.default_rng(20261211)
def rms(x):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)
def score(v,u):
    v,u=rms(v),rms(u);z=v@u.T/np.sqrt(v.shape[1]);a=np.exp(z-z.max(1,keepdims=True));a/=a.sum(1,keepdims=True)
    q=a@u;s=rms(q)@v.T/np.sqrt(v.shape[1]);return s,q,a,v
def stats(v,u):
    s,q,a,vn=score(v,u);w=s.argmax(1);counts=np.bincount(w,minlength=len(v))
    return dict(natural_k=len(np.unique(w)),self_votes=int((w==np.arange(len(v))).sum()),
       max_votes=int(counts.max()),mean_q_self_cos=float(np.mean(np.sum(q*vn,1)/np.linalg.norm(q,axis=1)/np.linalg.norm(vn,axis=1))))
v=rng.normal(size=(64,128));u=rng.normal(size=(32,128));s,q,a,vn=score(v,u)
orth=np.linalg.qr(rng.normal(size=(128,128)))[0]
permutation=rng.permutation(len(u))
checks={
 'prompt_permutation_max_error':float(np.max(np.abs(score(v,u[permutation])[0]-s))),
 'joint_orthogonal_rotation_max_error':float(np.max(np.abs(score(v@orth,u@orth)[0]-s))),
 'uniform_all_prompt_duplication_max_error':float(np.max(np.abs(score(v,np.repeat(u,4,axis=0))[0]-s))),
 'query_rms_argmax_equal':bool(np.array_equal(s.argmax(1),(q@vn.T).argmax(1))),
 'zero_prompt_padding_argmax_equal':bool(np.array_equal(s.argmax(1),score(v,np.r_[u,np.zeros((56,128))])[0].argmax(1))),
 'positive_input_rescale_max_error_epsilon_limited':float(np.max(np.abs(score(v*7,u*3)[0]-s))),
}
assert all(checks[k]<1e-12 for k in ('prompt_permutation_max_error','joint_orthogonal_rotation_max_error','uniform_all_prompt_duplication_max_error'))
assert checks['query_rms_argmax_equal']
assert checks['zero_prompt_padding_argmax_equal']
# Two prompt directions can produce THREE different receiving visual positions.
toy_v=np.array([[1.,0.],[1/np.sqrt(2),1/np.sqrt(2)],[0.,1.]])
toy_u=np.eye(2);toy=stats(toy_v,toy_u);assert toy['natural_k']==3
# Same prompt set plus one new direction can DECREASE the natural receiving count.
decrease=None
for trial in range(10000):
    x=rng.normal(size=(12,8));t=rng.normal(size=(3,8));add=rng.normal(size=(1,8))
    old=stats(x,t);new=stats(x,np.r_[t,add])
    if new['natural_k']<old['natural_k']:
        decrease=dict(trial=trial,before=old,after=new,visual=x.tolist(),prompts=t.tolist(),added=add.tolist());break
assert decrease is not None
# Isotropic text-direction limit: expectation q is parallel to v by rotational symmetry.
# Finite samples approximate that limit; this is an illustrative toy, not a monotonicity theorem.
isotropic=[];biased=[]
for m in (8,32,128,512,2048):
    ir=[];br=[]
    for rep in range(10):
        x=rng.normal(size=(64,128));t=rng.normal(size=(m,128));bias=rng.normal(size=128);bias/=np.linalg.norm(bias)
        ir.append(stats(x,t));br.append(stats(x,t+4*np.sqrt(128)*bias))
    avg=lambda rr:{key:float(np.mean([r[key] for r in rr])) for key in rr[0]}
    isotropic.append(dict(m=m,**avg(ir)));biased.append(dict(m=m,**avg(br)))
# Replicate only text with P fixed == adding log(r) to text logits (not invariant).
u=rng.normal(size=(9,128));s,q,a,vn=score(v,u);repeat=5
_,qdup,adup,_=score(v,np.r_[u[:1],np.repeat(u[1:],repeat,axis=0)])
un=rms(u);z=vn@un.T/np.sqrt(128);z[:,1:]+=np.log(repeat);an=np.exp(z-z.max(1,keepdims=True));an/=an.sum(1,keepdims=True)
checks['text_duplication_equals_log_r_bias_max_error']=float(np.max(np.abs(qdup-an@un)))
assert checks['text_duplication_equals_log_r_bias_max_error']<1e-12
result=dict(status='PASS',scope='synthetic float64 mathematical checks; no OFT inference or success claims',seed=20261211,
 source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),checks=checks,two_prompt_three_receiver_example=toy,
 added_prompt_decrease_counterexample=decrease,isotropic_dictionary=isotropic,strong_shared_mean_dictionary=biased,
 interpretation='Isotropy limit tends toward self-voting. Shared mean produces hubs. Neither proves task usefulness in real OFT.')
(OUT/'math_probe_results.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='added_prompt_decrease_counterexample'},indent=2))
