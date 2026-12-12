import json,re
import numpy as np
from transformers import AutoTokenizer
from design import HERE,SEED,select,sources
project=HERE.parents[1]
t=AutoTokenizer.from_pretrained(str(project/'models/oft-spatial'),trust_remote_code=True,local_files_only=True)
pool=[i for i in range(t.vocab_size-257) if i not in t.all_special_ids and t.convert_ids_to_tokens(i).strip('▁ ') and not re.fullmatch(r'<0x[0-9A-Fa-f]{2}>',t.convert_ids_to_tokens(i))]
ids=np.random.Generator(np.random.PCG64(SEED)).choice(pool,100,replace=False).tolist()
table=dict(seed=SEED,pool_size=len(pool),tables={'100':ids},sampling='100 distinct IDs; fixed before outcomes; excludes special/action/byte/blank tokens')
p=HERE/'table.json'
if p.exists():assert json.loads(p.read_text())==table
else:p.write_text(json.dumps(table,indent=2))
assert len(ids)==len(set(ids))==100
for k in (25,35,512):
    assert select([0]*512,k)[0]==[0]
    assert select(list(range(512)),k)[0]==list(range(k))
(HERE/'sources.json').write_text(json.dumps(sources(),indent=2))
print('PREPARED',SEED,flush=True)
