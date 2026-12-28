"""Use exactly the title representation and pre-2025 temperatures of U."""
from core import DATA,BASE,OUT,ASPECTS,LEVELS
from common import MODEL,REVISION,MAX_LEN
from forecast import gpu,load
import json,sys,unicodedata
import numpy as np
import pandas as pd
import torch

def items():
    refs=pd.read_parquet(DATA/'reference.parquet')
    events=pd.read_parquet(DATA/'articles.parquet')
    keys=['id','ticker','title']
    rows=pd.concat([refs[keys],events.loc[events.status=='used',keys]],ignore_index=True)
    assert rows.id.is_unique
    return refs,events,rows

@torch.no_grad()
def run(rank):
    gpu()
    from backbone_impl import inputs,freeze_prefix,Classifier
    from transformers import PhobertTokenizer
    from underthesea import word_tokenize
    assert rank in (0,1)
    rows=items()[2].iloc[rank::2]
    tok=PhobertTokenizer.from_pretrained(BASE/'backbone',local_files_only=True)
    tokens=[]
    for r in rows.itertuples():
        text=' '.join(unicodedata.normalize('NFC',r.title).split())
        ids=tok.encode(word_tokenize(text,format='text'),add_special_tokens=False)[:96]
        tokens.append(tok.build_inputs_with_special_tokens(tok.encode(r.ticker+' .',add_special_tokens=False)+ids))
    assert max(map(len,tokens))<=MAX_LEN
    net,tail,hidden=inputs()
    cache,mask=freeze_prefix(net,tokens)
    del net
    model=Classifier(tail,hidden,'8x6').cuda().eval().requires_grad_(False)
    frame=rows[['id']].copy()
    temperature=json.loads((DATA/'temperature.json').read_text())
    probs=[]
    for tag in json.loads((DATA/'protocol.json').read_text())['nlp']:
        ck=load(DATA/tag/'best.pt')
        assert ck['seed']==int(tag[1:]) and ck['experiment']=='context_uniform'
        assert (ck['backbone'],ck['revision'],ck['aspects'],ck['levels'],ck['max_len'])==(MODEL,REVISION,ASPECTS,LEVELS,MAX_LEN)
        model.load_state_dict(ck['state'],strict=True)
        with torch.autocast('cuda',dtype=torch.float16):
            z=torch.cat([model(cache[i:i+16],mask[i:i+16])[:,:,0] for i in range(0,len(rows),16)])
        assert torch.isfinite(z).all() and temperature[tag]>0
        probs.append((z.double()/temperature[tag]).sigmoid().cpu().numpy())
        print('GPU',rank,tag,len(rows),flush=True)
    frame[[f'p{i}' for i in range(8)]]=np.mean(probs,axis=0).astype('float32')
    frame.to_parquet(BASE/f'part{rank}.parquet',index=False)

def merge():
    refs,events,rows=items()
    results=pd.concat([pd.read_parquet(BASE/f'part{i}.parquet') for i in [0,1]])
    assert results.id.is_unique and set(results.id)==set(rows.id)
    cols=[f'p{i}' for i in range(8)]
    diff=np.abs(results.set_index('id').loc[refs.id,cols].values-refs[['U_title_'+k for k in cols]].values)
    assert diff.mean()<.002 and diff.max()<.03,('PhoBERT replay',diff.mean(),diff.max())
    print('PhoBERT replay MAE',diff.mean(),flush=True)
    (OUT/'title_replay.json').write_text(json.dumps(dict(n=len(refs),mae=float(diff.mean()),maximum=float(diff.max()))))
    a=events[events.status=='used'].merge(results,on='id',validate='one_to_one')
    a.to_parquet(OUT/'event_probabilities.parquet',index=False)

if __name__=='__main__':
    if sys.argv[1]=='merge':merge()
    else:run(int(sys.argv[1]))
