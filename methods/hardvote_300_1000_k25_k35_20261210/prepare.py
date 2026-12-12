import json,re,sys
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from design import HERE,BASE,SEED,select,sources
project=HERE.parents[1]
t=AutoTokenizer.from_pretrained(str(project/'models/oft-spatial'),trust_remote_code=True,local_files_only=True)
pool=[i for i in range(t.vocab_size-257) if i not in t.all_special_ids and t.convert_ids_to_tokens(i).strip('▁ ') and not re.fullmatch(r'<0x[0-9A-Fa-f]{2}>',t.convert_ids_to_tokens(i))]
ids=np.random.Generator(np.random.PCG64(SEED)).choice(pool,1000,replace=False).tolist()
table=dict(seed=SEED,pool_size=len(pool),tables={'300':ids[:300],'1000':ids},sampling='one shuffled no-replacement draw; first300 nested in1000; independent of outcomes')
p=HERE/'table.json'
if p.exists():assert json.loads(p.read_text())==table
else:p.write_text(json.dumps(table,indent=2))
for n,a in table['tables'].items():assert len(a)==len(set(a))==int(n)
for k in [25,35]:
 assert select([0]*512,k)[0]==[0]
 assert select(list(range(512)),k)[0]==list(range(k))
(HERE/'sources.json').write_text(json.dumps(sources(),indent=2))
print('PREPARED',SEED)
