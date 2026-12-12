import json
import torch
import evaluate as base
from design import HERE,REFERENCE,select,sha

class HardvotePolicy(base.Policy):
    def __init__(self,model,suite):
        super().__init__(model,suite)
        self.table=json.loads((HERE/'table.json').read_text())
        self.table_sha=sha(HERE/'table.json')
        self.embeddings={int(n):self.embed(ids) for n,ids in self.table['tables'].items()}
        assert all(v.shape[1]==n for n,v in self.embeddings.items())
        reference=json.loads((REFERENCE/'table.json').read_text())
        self.embeddings[300]=self.embed(reference['tables']['300'])

    def score(self,patches,original):
        assert patches.dtype==original.dtype==torch.bfloat16
        length=int(self.arm.split('_')[0][1:]); self.fresh=self.embeddings[length]
        scores=self.native_score(patches,torch.cat((original[:,:1],self.fresh),dim=1))
        assert scores.shape==(1,512,512) and torch.isfinite(scores).all()
        winners=scores[0].argmax(-1).tolist()
        k=int(self.arm.split('_')[1][1:]); ids,votes,n=select(winners,k)
        # Independent torch reconstruction of stable hard-vote ordering.
        tv=torch.bincount(scores[0].argmax(-1),minlength=512)
        order=torch.argsort(tv,descending=True,stable=True)
        independent=sorted(order[tv[order]>0][:k].tolist())
        assert ids==independent and votes==tv.tolist()
        self.chosen=ids
        self.hardvote=dict(target_k=k,actual_k=len(ids),natural_k=n,row_winners=winners,votes=votes,ids=ids,table_sha256=self.table_sha)
        return scores

    def mask_from_scores(self,scores):
        self.indices=torch.tensor(self.chosen,device=scores.device,dtype=torch.long)
        mask=torch.zeros((1,512),dtype=torch.bool,device=scores.device)
        mask[0,self.indices]=True
        self.mask_calls+=1
        return mask

    def act(self,obs):
        actions,row=super().act(obs)
        row['hardvote']=self.hardvote
        return actions,row
