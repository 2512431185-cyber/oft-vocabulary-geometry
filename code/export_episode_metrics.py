"""Export selected-ID evidence from copied source episodes, without policy execution."""
from pathlib import Path
import json,gzip,hashlib,statistics
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'episode_evidence'
OUT=ROOT/'data'/'episodes'
def main():
    index=json.loads((SRC/'episode_index.json').read_text(encoding='utf-8'))
    expected=json.loads((SRC/'expected_conditions.json').read_text(encoding='utf-8'))
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for cond in expected:
        path=OUT/f"condition_{cond['id']:03d}.jsonl.gz"
        rows=[]
        for item in [r for r in index if r['id']==cond['id']]:
            raw=(SRC/item['path']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==item['sha256']
            e=json.loads(raw)
            rows.append(dict(condition_id=cond['id'],suite=e['suite'],task_id=e['task_id'],initial_state=e['state'],success=e['success'],selected_ids=[c['ids'] for c in e['calls']],verified_layers=[c['verified_layers'] for c in e['calls']],source_sha256=item['sha256'],source_file=Path(item['path']).name))
        rows.sort(key=lambda e:(e['suite'],e['task_id'],e['initial_state']))
        content=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows).encode()
        with path.open('wb') as f:
            with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:z.write(content)
        manifest.append(dict(condition_id=cond['id'],path=path.name,episodes=len(rows),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size))
    (OUT.parent/'episode_manifest.json').write_text(json.dumps({'scope':'Derived lossless projection of success, identity, layer markers and selected position IDs; original episode JSON contains additional fields','files':manifest},indent=2),encoding='utf-8')
    (OUT.parent/'expected_conditions.json').write_text(json.dumps(expected,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'conditions':len(manifest),'episodes':sum(r['episodes'] for r in manifest),'compressed_bytes':sum(r['bytes'] for r in manifest)}))
if __name__=='__main__':main()
