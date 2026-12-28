"""Data only. Keep prior labels outside of all model prompts."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json
root=Path(__file__).resolve().parents[2]
dist=root/'dist'
target=dist/'VieVolatility-Context-Inputs.zip'
with ZipFile(dist/'VieVolatility-Research-Inputs.zip') as d, ZipFile(Path.home()/'Downloads/VieVolatility-Full-Text-Recovered.zip') as e, ZipFile(dist/'VieVolatility-PhoBERT-ABSA-Dataset.zip') as old, ZipFile(target.with_suffix('.tmp'),'w') as z:
    hashes={}
    def add(k,b):
        hashes[k]=hashlib.sha256(b).hexdigest()
        z.writestr(k,b,compress_type=ZIP_DEFLATED if k.endswith('.csv') else 0,compresslevel=1 if k.endswith('.csv') else None)
    for k in ['sources/articles.parquet','sources/pages.parquet','sources/documents.csv','sources/inventory.csv',
              'study/news_aligned.parquet','preperiod/news_aligned.parquet','train/train_8x6.csv','validation/validation_8x6.csv','test/test_8x6.csv']:
        add(k,d.read(k))
    for k in ['reference_only/unpaired_train_excerpts_8x6.csv','train/auxiliary/train_extra_aspect_labels_8x6.csv']:
        add(k,old.read(k))
    for k in ['index.csv','pdf_pages.parquet','unverified_pages.parquet','recovery.json','attachments.csv']:
        add('recovered/'+k,e.read(k))
    z.writestr('context_manifest.json',json.dumps(hashes,sort_keys=True))
target.with_suffix('.tmp').replace(target)
print(target,target.stat().st_size)
