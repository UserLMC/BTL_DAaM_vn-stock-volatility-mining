"""Small fixtures for the code extracted from the release notebook. No model weights."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile
import sys,torch,json,build

class Tokenizer:
    def apply_chat_template(self,chat,**kwargs):
        assert chat[0]['role']=='system' and '[A]' in chat[1]['content']
        return [1]*(556 if 'tăng 30%' in chat[1]['content'] else 546)
    def encode(self,text,**kwargs):
        return [1]*4 if text=='EARNINGS:' else list(map(ord,text))
    def pad(self,b,**kw):
        width=max(len(x['input_ids']) for x in b)
        mask=torch.zeros(len(b),width,dtype=torch.long)
        for i,x in enumerate(b):mask[i,-len(x['input_ids']):]=1
        return SimpleNamespace(to=lambda device:SimpleNamespace(input_ids=mask,attention_mask=mask))

class Scores:
    def __init__(self):
        self.lm_head=SimpleNamespace(weight=torch.eye(128))
        self.calls=[]
    def eval(self):return self
    def model(self,input_ids,attention_mask,position_ids,past_key_values,**kw):
        prev=past_key_values or 0
        b,width=input_ids.shape
        self.calls.append((b,width,prev))
        assert attention_mask.shape==(b,prev+width) and position_ids.shape==(b,width)
        assert torch.equal(position_ids[:,-1],attention_mask.sum(1)-1)
        x=torch.zeros(b,1,128)
        x[:,:,ord('4')]=9
        x[:,:,ord('A')]=9
        return SimpleNamespace(past_key_values=prev+width,last_hidden_state=x)

def exercise_workers(work,core,finish,quality):
    import label,prepare_final
    assert Path(label.__file__).resolve().parent==work.resolve()
    checks=work/'tiny'
    checks.mkdir()
    artifacts=checks/'output'
    artifacts.mkdir()
    # Include first, mixed-split and short final shards.
    items=core.load(work/'items.json')
    shards=[0,13,172]
    test_items=[r for j in shards for r in items[j*96:(j+1)*96]]
    core.dump(checks/'items.json',test_items)
    with ZipFile(checks/'passages.pack','w') as z:
        for j,source in enumerate(shards):
            name=f'passages-{j:04}.json.gz'
            raw=(finish.WORK/f'passages-{source:04}.json.gz').read_bytes()
            (checks/name).write_bytes(raw)
            z.writestr(name,raw)
    scores=Scores()
    fake=SimpleNamespace(AutoModel=None,AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**kw:Tokenizer()),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a,**kw:scores))
    # Replace both external factories and the environment check in this isolated
    # test. No Hugging Face class, CUDA device or training loop is used.
    with patch.dict(sys.modules,transformers=fake),patch.multiple(label,BASE=checks,OUT=artifacts,WORK=checks,
          Path=lambda path:work),patch.object(torch.cuda,'is_available',return_value=True):
        for rank in range(2):
            start=len(scores.calls)
            label.run('judge',rank,2)
            assert scores.calls[start]==(3,560,0)
            demo=core.load(artifacts/f'diagnostic_gpu_{rank}.json')
            assert len(demo)==3 and all(len(d['answers'])==8 for d in demo)
            assert all(v[:2]==[4,1] for d in demo for v in d['answers'])
        already=len(scores.calls)
        label.run('judge',0,1)
        assert len(scores.calls)==already
    assert len(scores.calls)%16==0
    with patch.multiple(quality,WORK=checks,DATA=checks,OUT=artifacts):
        (checks/'reference').symlink_to(core.DATA/'reference',target_is_directory=True)
        for filename in ('retrieval_audit.csv','unverified_page_keys.csv'):
            (checks/filename).write_bytes((core.DATA/filename).read_bytes())
        quality.main(expected=len(test_items))
        with ZipFile(work/'VieVolatility-PhoBERT-Final-Dataset.zip') as z:
            assert not z.testzip()
            summary=json.loads(z.read('quality.json'))
            assert summary['support']==8*len(test_items) and summary['alerts'] and summary['kept_train']>0
            assert 'train_balance.csv' in z.namelist() and 'evidence.parquet' in z.namelist()
    with patch.multiple(prepare_final,BASE=checks,OUT=artifacts):
        tok=SimpleNamespace(encode=lambda s,**kw:[5]*len(s.split()),num_special_tokens_to_add=lambda **kw:2,
                            build_inputs_with_special_tokens=lambda x:[0]+x+[2])
        use={r['id'] for r in test_items if r['split'] in ('train','validation','test')}
        prepare_final.prepare_windows(tok,lambda s,**kw:s,expected=len(use))
        index=core.load(checks/'index.json')
        tokens=core.load(checks/'tokens.json')
        assert set(index)==use and all(len(w)==3 and w[0]>=0 for w in index.values())
        assert all(2<len(seq)<=224 for seq in tokens)
        assert any(w[1]>=0 for w in index.values()) and any(w[2]>=0 for w in index.values())
    # Exercise restore using a renamed checkpoint in input, then validate it against E5.
    state=finish.WORK/'resume_final.json'
    saved=checks/'labels-0000.json.gz'
    (finish.WORK/saved.name).write_bytes(saved.read_bytes())
    finish.ARCHIVE=finish.ROOT/'renamed-resume.zip'
    finish.snapshot()
    finish.WORK=work/'restore'
    finish.WORK.mkdir()
    conf=finish.resume(build.stamp)
    assert state.read_bytes()==(finish.WORK/state.name).read_bytes()
    assert (finish.WORK/saved.name).read_bytes()==saved.read_bytes()
    finish.preflight(conf)
    print('Embedded Qwen diagnostics, first/last shards, masks, QA export and restore passed')
