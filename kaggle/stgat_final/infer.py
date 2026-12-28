"""Freeze all NLP weights. Each GPU owns disjoint articles, including calibration rows."""
import hashlib, sys, unicodedata
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from core import BASE, DATA, OUT, NLP, ASPECTS, LEVELS, Path
from common import MODEL, REVISION, MODEL_HASH, MAX_LEN
from window_helpers import allocate, logits

def guard():
    if not Path('/kaggle/input').is_dir() or not torch.cuda.is_available():
        raise RuntimeError('Cần GPU CUDA trên Kaggle')

def download():
    guard()
    from huggingface_hub import snapshot_download
    import backbone_impl, underthesea
    model=BASE/'backbone'
    snapshot_download(MODEL,revision=REVISION,local_dir=model,max_workers=2,
                      allow_patterns=['*.json','pytorch_model.bin','bpe.codes','vocab.txt'])
    with (model/'pytorch_model.bin').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==MODEL_HASH
    print('Backbone OK',REVISION)

def windows(data, passages, tok, word_tokenize):
    def segment(text):
        text=' '.join(unicodedata.normalize('NFC',text).split())
        return word_tokenize(text,format='text') if text else ''
    def encode(text):
        return tok.encode(text,add_special_tokens=False) if text else []
    sep=encode('.')
    by=defaultdict(lambda:[[],[]])
    for p in passages[passages.id.isin(data.id)&passages.src.ne(0)].sort_values(['id','src','start']).itertuples():
        by[p.id][int(p.source in ('pdf','ocr'))].append(p.quote)
    seq,indices,legacy=[],[],[]
    limit=MAX_LEN-tok.num_special_tokens_to_add(pair=False)
    for i,r in enumerate(data.itertuples()):
        title=segment(r.title)
        prefix=encode(r.ticker+' .')+encode(title)[:96]
        assert len(prefix)<limit
        row=[len(seq)]
        seq.append(tok.build_inputs_with_special_tokens(prefix))
        old=tok.encode(r.ticker+' . '+title,max_length=MAX_LEN,truncation=True)
        if old==seq[-1]:
            legacy.append(row[0])
        else:
            legacy.append(len(seq))
            seq.append(old)
        for group in by[r.id]:
            extra=allocate([encode(segment(t)) for t in group],limit-len(prefix)-len(sep),sep)
            row.append(len(seq) if extra else -1)
            if extra:seq.append(tok.build_inputs_with_special_tokens(prefix+sep+extra))
        indices.append(row)
        if i%400==0:print('Tokenize',i,'/',len(data),flush=True)
    assert max(map(len,seq))<=MAX_LEN
    return seq,np.asarray(indices),np.asarray(legacy)[:,None]

@torch.no_grad()
def worker(rank):
    guard()
    from backbone_impl import Classifier, inputs, freeze_prefix
    from transformers import PhobertTokenizer
    from underthesea import word_tokenize
    assert torch.cuda.device_count()==1 and rank in (0,1)
    rows=pd.read_parquet(DATA/'articles.parquet').iloc[rank::2]
    tok=PhobertTokenizer.from_pretrained(BASE/'backbone',local_files_only=True)
    seq,idx,old=windows(rows,pd.read_parquet(DATA/'passages.parquet'),tok,word_tokenize)
    net,tail,hidden=inputs()
    cache,mask=freeze_prefix(net,seq)
    del net
    model=Classifier(tail,hidden,'8x6').cuda().eval().requires_grad_(False)
    result=dict(id=rows.id.to_numpy(str),windows=idx>=0)
    for tag in ['C',*NLP]:
        ck=torch.load(DATA/tag/'best.pt',map_location='cpu',weights_only=True)
        assert (ck['revision'],ck['backbone'],ck['schema'],ck['aspects'],ck['levels'])==(REVISION,MODEL,'8x6',ASPECTS,LEVELS)
        if tag=='C':
            assert ck['config']=='C'
        else:
            assert (ck['experiment'],ck['seed'])==NLP[tag] and ck['pool']=='mean_logits' and ck['max_len']==MAX_LEN
        model.load_state_dict(ck['state'],strict=True)
        result[tag+'_threshold']=ck['threshold']
        # Evaluate each valid window once, retaining separate title and pooled logits.
        w=torch.as_tensor(old if tag=='C' else idx,device='cuda')
        with torch.autocast('cuda',dtype=torch.float16):
            if tag=='C':
                z=torch.cat([logits(model,cache,mask,x) for x in w.split(64)])
                result['C_title']=z.cpu().numpy()
            else:
                parts=[]
                for x in w.split(16):
                    valid=x>=0
                    z=model(cache[x[valid]],mask[x[valid]])
                    pooled=z.new_zeros((len(x),3,8,6))
                    pooled[valid]=z
                    parts.append(torch.stack([pooled[:,0],pooled.sum(1)/valid.sum(1)[:,None,None]],1))
                both=torch.cat(parts).cpu().numpy()
                result[tag+'_title'],result[tag+'_context']=both[:,0],both[:,1]
        print('GPU',rank,tag,len(rows),'articles',flush=True)
    np.savez_compressed(OUT/f'raw_{rank}.npz',**result)

if __name__=='__main__':
    if sys.argv[1]=='download':download()
    else:worker(int(sys.argv[1]))
