import json,re
import numpy as np
from transformers import AutoTokenizer
from design import HERE,PREVIOUS,SEED,select,sources,sha,ARMS
project=HERE.parents[1]
t=AutoTokenizer.from_pretrained(str(project/'models/oft-spatial'),trust_remote_code=True,local_files_only=True)
pool=[i for i in range(t.vocab_size-257) if i not in t.all_special_ids and t.convert_ids_to_tokens(i).strip('▁ ') and not re.fullmatch(r'<0x[0-9A-Fa-f]{2}>',t.convert_ids_to_tokens(i))]
prior=json.loads((PREVIOUS/'table.json').read_text())
ids100=prior['tables']['100'];assert len(ids100)==len(set(ids100))==100 and set(ids100)<=set(pool)
remaining=[i for i in pool if i not in set(ids100)]
extra=np.random.Generator(np.random.PCG64(SEED)).choice(remaining,400,replace=False).tolist()
table=dict(seed=SEED,pool_size=len(pool),tables={'100':ids100,'500':ids100+extra},
    parent100_sha256=sha(PREVIOUS/'table.json'),sampling='reuse prior100; sample400 additional eligible IDs without replacement; fixed across all arms and suites')
for n,ids in table['tables'].items():assert len(ids)==len(set(ids))==int(n)
p=HERE/'table.json'
if p.exists():assert json.loads(p.read_text())==table
else:p.write_text(json.dumps(table,indent=2))
protocol=json.loads((HERE/'protocol.json').read_text());assert tuple(protocol['arms'])==ARMS
for k in (20,25,30,35):
    assert select([0]*512,k)[0]==[0]
    assert select(list(range(512)),k)[0]==list(range(k))
    assert select([511]*300+[9]*212,k)[0]==[9,511]
stamps=sources();path=HERE/'sources.json'
if path.exists():assert json.loads(path.read_text())==stamps,'Frozen source drift; review changes before launch'
else:path.write_text(json.dumps(stamps,indent=2))
print('PREPARED',SEED,'320 episodes',flush=True)
