from core import *
from common import MODEL,REVISION,MAX_LEN
from backbone_impl import inputs,Classifier,objective
from finish import workers
import torch,sys,os,random,shutil
from zipfile import ZipFile,ZIP_DEFLATED

RESULT=WORK.parent/'final_runs'
EXPERIMENTS=['title_weighted','context_uniform','context_weighted']
SEEDS=[42,123,2026]
JOBS=[(name,seed) for seed in SEEDS for name in EXPERIMENTS]

def examples(split):
    return pd.read_csv(OUT/(split+'.csv'),dtype=str,keep_default_na=False).to_dict('records')

def training(rows,dist):
    by={(r.aspect,str(r.label)):r for r in dist.itertuples()}
    y=np.full((len(rows),8),-100,dtype=np.int64)
    pw=np.zeros_like(y,dtype=np.float32)
    sw=np.zeros_like(pw)
    for i,r in enumerate(rows):
        assert r['split']=='train'
        for j,a in enumerate(ASPECTS):
            if int(r['mask_'+a]):
                k=LEVELS.index(r[a])
                assert k<6
                stat=by[a,r[a]]
                y[i,j]=k;pw[i,j]=stat.presence_weight;sw[i,j]=stat.sentiment_weight
    return y,pw,sw

def metrics(y,p):
    # Unknown references are ignored, while predictions of absent still count as misses.
    y,p=y[y>=0],p[y>=0]
    assert len(y)>0
    cm=np.bincount(6*y+p,minlength=36).reshape(6,6)
    support=cm.sum(1)
    f=2*np.diag(cm)/np.maximum(1,support+cm.sum(0))
    active=support[1:]>0
    return dict(macro=float(f[1:][active].mean()) if active.any() else 0.,
                macro_fixed=float(f[1:].mean()),presence=float(2*cm[1:,1:].sum()/max(1,(y>0).sum()+(p>0).sum())),
                n=int(len(y)),support=support.tolist(),f1=f.tolist(),confusion=cm.tolist())

def windows(index,rows,view):
    w=np.array([index[r['id']] for r in rows])
    if view=='title':w[:,1:]=-1
    elif view=='article':w[:,2]=-1
    elif view=='document':w[:,1]=-1
    else:assert view=='context'
    return w

def logits(model,cache,mask,w):
    # Pool the per-window logits of the same article, never replicate its target.
    b,k=w.shape
    valid=w>=0
    idx=w[valid]
    z=model(cache[idx],mask[idx])
    pooled=z.new_zeros((b,k,8,6))
    pooled[valid]=z
    return pooled.sum(1)/valid.sum(1)[:,None,None]

@torch.no_grad()
def predict(model,cache,mask,w):
    model.eval()
    with torch.autocast('cuda',dtype=torch.float16):
        z=torch.cat([logits(model,cache,mask,b) for b in w.split(16)])
    assert torch.isfinite(z).all()
    return z[:,:,0].sigmoid().cpu().numpy(),1+z[:,:,1:].argmax(2).cpu().numpy()

def fit(model,cache,mask,tr,va,tensors,truth,seed,name,dest):
    y,pw,sw=tensors
    if name=='context_uniform':pw=torch.ones_like(pw);sw=torch.ones_like(sw)
    opt=torch.optim.AdamW([dict(params=model.layers.parameters(),lr=2e-5),dict(params=model.head.parameters(),lr=4e-4)])
    scaler=torch.amp.GradScaler('cuda')
    best=None;history=[]
    for epoch in range(1,6):
        model.train()
        loss_sum=torch.zeros((),device='cuda')
        perm=torch.as_tensor(np.random.default_rng(seed+epoch).permutation(len(tr)),device='cuda')
        for ix in perm.split(16):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                loss=objective(logits(model,cache,mask,tr[ix]),y[ix],pw[ix],sw[ix])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt);scaler.update()
            loss_sum+=loss.detach()*len(ix)
        avg=float(loss_sum/len(tr))
        if not np.isfinite(avg):raise ValueError('Nonfinite loss')
        prob,pol=predict(model,cache,mask,va)
        for t in [.5,.4,.6,.3,.7,.2,.8]:
            score=metrics(truth,pol*(prob>=t))
            history.append(dict(epoch=epoch,loss=avg,threshold=t,macro=score['macro'],presence=score['presence']))
            key=(score['macro'],score['presence'])
            if best is None or key>best:
                best=key
                config=dict(epoch=epoch,threshold=t,seed=seed,experiment=name,revision=REVISION,backbone=MODEL,
                        schema='8x6',aspects=ASPECTS,levels=LEVELS[:6],pool='mean_logits',max_len=MAX_LEN,
                        validation_macro=score['macro'],validation_presence=score['presence'])
                torch.save(dict(**config,state={k:v.detach().cpu() for k,v in model.state_dict().items()}),dest/'candidate.pt')
        print(name,seed,epoch,avg,best,flush=True)
    (dest/'candidate.pt').replace(dest/'best.pt')
    pd.DataFrame(history).to_csv(dest/'history.csv',index=False)
    dump(dest/'validation.json',config)

def worker(phase,rank,n):
    if not Path('/kaggle/input').is_dir() or not torch.cuda.is_available():raise RuntimeError('Chỉ train trên GPU Kaggle')
    assert phase in ['fit','test']
    if phase=='test':assert (RESULT/'selection.json').is_file()
    jobs=JOBS[rank::n]
    if not jobs:return
    net,tail,hidden=inputs()
    index=load(BASE/'index.json')
    tokens=load(BASE/'tokens.json')
    if phase=='fit':
        tr=[r for r in examples('train') if any(int(r['mask_'+a]) for a in ASPECTS)]
        va=read('reference/validation.csv').to_dict('records')
        assert len(va)==121 and not set(r['id'] for r in tr)&set(r['id'] for r in va)
        truth=np.array([[LEVELS.index(r[a]) for a in ASPECTS] for r in va])
        tensors=tuple(torch.as_tensor(x,device='cuda') for x in training(tr,pd.read_csv(OUT/'train_balance.csv',dtype={'label':str})))
        needed=tr+va
    else:needed=examples('test')+examples('validation')
    used=sorted({i for r in needed for i in index[r['id']] if i>=0})
    remap={old:i for i,old in enumerate(used)}
    small={r['id']:[remap.get(i,-1) for i in index[r['id']]] for r in needed}
    # Cache only frozen layers for the active split. No test texts forwarded during fit.
    from backbone_impl import freeze_prefix
    cache,mask=freeze_prefix(net,[tokens[i] for i in used])
    del net,tokens
    torch.cuda.empty_cache()
    def win(rows,view):return torch.as_tensor(windows(small,rows,view),device='cuda')
    for name,seed in jobs:
        dest=RESULT/f'{name}_{seed}'
        dest.mkdir(exist_ok=True)
        torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
        model=Classifier(tail,hidden,'8x6').cuda()
        view='title' if name.startswith('title') else 'context'
        if phase=='fit':
            fit(model,cache,mask,win(tr,view),win(va,view),tensors,truth,seed,name,dest)
        else:
            config=torch.load(dest/'best.pt',weights_only=True,map_location='cpu')
            model.load_state_dict(config['state'],strict=True)
            assert config['experiment']==name and config['seed']==seed
            result={}
            views=['title'] if view=='title' else ['title','article','document','context']
            for v in views:
                prob,pol=predict(model,cache,mask,win(needed,v))
                result[v]=pol*(prob>=config['threshold'])
                result[v+'_presence']=prob
            np.savez_compressed(dest/'predictions.npz',id=np.array([r['id'] for r in needed]),**result)
        del model

def run(phase,n):
    RESULT.mkdir(exist_ok=True)
    if phase=='fit':
        workers(['train.py','fit'],n)
        rows=[load(RESULT/f'{name}_{s}'/'validation.json') for name,s in JOBS]
        table=pd.DataFrame(rows).groupby('experiment')[['validation_macro','validation_presence']].mean().sort_values(
            ['validation_macro','validation_presence'],ascending=False)
        table.to_csv(RESULT/'validation.csv')
        dump(RESULT/'selection.json',dict(chosen=table.index[0],source='legacy_validation_121_provisional',runs=rows))
        print(table)
    else:
        assert phase=='test'
        workers(['train.py','test'],n)
        from evaluate import report
        report(RESULT,JOBS,metrics)
        target=WORK.parent/'VieVolatility-PhoBERT-Final-Results.zip'
        with ZipFile(target.with_suffix('.part'),'w',ZIP_DEFLATED,compresslevel=1) as z:
            for p in RESULT.rglob('*'):
                if p.is_file():z.write(p,p.relative_to(RESULT))
            for k in ['README.md','common.py','backbone_impl.py','train.py','prepare_final.py','core.py','evaluate.py','finish.py']:
                z.write(BASE/k,k)
            if (BASE/'release.json').is_file():
                z.write(BASE/'release.json','release.json')
                z.write(BASE/'stage_train.py','stage_train.py')
                z.write(OUT/'train_balance.csv','train_balance.csv')
        target.with_suffix('.part').replace(target)
        print(target)
if __name__=='__main__':
    if len(sys.argv)==4:worker(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    else:run(sys.argv[1],int(sys.argv[2]))
