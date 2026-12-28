"""Package the model definitions from the project for Kaggle GPU workers."""
from pathlib import Path

root=Path(__file__).resolve().parents[2]

def architecture():
    p=(root/'src/evaluation/portfolio_backtest.py').read_text()
    m=(root/'src/models/multimodal_st_gat.py').read_text()
    return ('import torch\nfrom torch import nn\nimport torch.nn.functional as F\nEPS_VOL=1e-6\nNEWS_DIM=58\n'
            +p[p.index('class CrossSectorGATLayer'):p.index('def fit_spillover_st_gat')]
            +m[m.index('class FullMultimodalSTGAT'):])
