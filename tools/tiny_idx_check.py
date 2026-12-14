"""24 tokenlık koşuda CPU indexer yolunu HF ile karşılaştırır (venv'de çalışır)."""
import sys

import numpy as np
import torch
from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig

sys.path.insert(0, "tools")
from tiny_ref import CFG  # noqa: E402

import os
N = int(os.environ.get("IDX_N", "24"))
IDS = [(37 * i + 10) % 255 + 1 for i in range(N)]

torch.manual_seed(1234)
model = Qwen4ExpForCausalLM(Qwen4ExpTextConfig(**CFG))
model.eval()
with torch.no_grad():
    for _, p in model.named_parameters():
        p.add_(torch.randn_like(p) * 0.02)
with torch.no_grad():
    out = model(torch.tensor([IDS]))
logits = out.logits[0, -1].float().numpy()
logits.astype(np.float32).tofile(f"/tmp/tinyref/expected{N}.f32")
print("HF top5:", np.argsort(-logits)[:5], "std:", float(logits.std()))
