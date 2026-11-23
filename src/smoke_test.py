"""Smoke test: build every D3 encoder and score one random clip."""
import sys
import torch
from d3 import D3, ENCODERS

names = sys.argv[1:] or ENCODERS
for enc in names:
    m = D3(enc).cuda()
    out = m(torch.randn(1, 16, 3, 224, 224).cuda())
    print(enc, round(float(out['score2']), 4), flush=True)
