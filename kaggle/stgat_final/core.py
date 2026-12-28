from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE/'data'
OUT = BASE/'output'
ASPECTS = ['EARNINGS','FINANCIAL_HEALTH','CORPORATE_ACTIONS','GOVERNANCE',
           'MACRO_POLICY','INDUSTRY','MARKET_SENTIMENT','BUSINESS_OUTLOOK']
LEVELS = ['Absent','-2','-1','0','1','2']
NLP = {f'{tag}{seed}':(experiment,seed)
       for tag,experiment in [('U','context_uniform'),('W','context_weighted')]
       for seed in [42,123,2026]}
START = '2024-04-25'
COHORTS = ['study','preperiod']
