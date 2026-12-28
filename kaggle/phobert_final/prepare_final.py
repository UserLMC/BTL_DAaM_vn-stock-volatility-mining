from core import *
from common import MODEL,REVISION,MODEL_HASH,MAX_LEN
import unicodedata,hashlib,sys

def allocate(parts,budget,sep):
    # Round robin budget, preserving natural order and without looking at answers.
    parts=[p for p in parts if p]
    if not parts:return []
    left=budget-len(sep)*(len(parts)-1)
    sizes=[0]*len(parts)
    while left>0:
        changed=False
        for i,p in enumerate(parts):
            if sizes[i]<len(p) and left:
                sizes[i]+=1;left-=1;changed=True
        if not changed:break
    return [t for i,(p,n) in enumerate(zip(parts,sizes)) for t in ((sep if i else [])+p[:n])]

def main():
    from huggingface_hub import snapshot_download
    from transformers import PhobertTokenizer
    from underthesea import word_tokenize
    model=BASE/'backbone'
    snapshot_download(MODEL,revision=REVISION,local_dir=model,allow_patterns=['*.json','pytorch_model.bin','bpe.codes','vocab.txt'],max_workers=2)
    with (model/'pytorch_model.bin').open('rb') as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==MODEL_HASH
    tok=PhobertTokenizer.from_pretrained(model,local_files_only=True)
    prepare_windows(tok,word_tokenize)

def prepare_windows(tok,word_tokenize,expected=10295):
    def ids(text):
        text=' '.join(unicodedata.normalize('NFC',text).split())
        if not text:return []
        return tok.encode(word_tokenize(text,format='text'),add_special_tokens=False)
    sep=tok.encode('.',add_special_tokens=False)
    data=pd.concat([pd.read_csv(OUT/(split+'.csv'),dtype=str,keep_default_na=False) for split in ['train','validation','test']],ignore_index=True)
    passages=pd.read_parquet(OUT/'passages.parquet')
    by=defaultdict(lambda:[[],[]])
    for p in passages[passages.id.isin(data.id)&passages.src.ne(0)].sort_values(['id','src','start']).itertuples():
        by[p.id][int(p.source in ('pdf','ocr'))].append(p.quote)
    tokens=[];index={}
    limit=MAX_LEN-tok.num_special_tokens_to_add(pair=False)
    for i,r in enumerate(data.itertuples()):
        prefix=tok.encode(r.ticker+' .',add_special_tokens=False)+ids(r.title)[:96]
        assert len(prefix)<limit
        index[r.id]=[len(tokens)]
        tokens.append(tok.build_inputs_with_special_tokens(prefix))
        for group in by[r.id]:
            extra=allocate([ids(t) for t in group],limit-len(prefix)-len(sep),sep)
            if extra:
                index[r.id].append(len(tokens))
                tokens.append(tok.build_inputs_with_special_tokens(prefix+sep+extra))
            else:index[r.id].append(-1)
        if i%500==0:print('Tokenize',i,'/',len(data),flush=True)
    assert max(map(len,tokens))<=MAX_LEN and len(index)==len(data)==expected
    dump(BASE/'index.json',index)
    dump(BASE/'tokens.json',tokens)
    print(len(tokens),'windows',flush=True)
if __name__=='__main__':main()
