# SPDX-License-Identifier: Apache-2.0
import json
import os
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - register NPU backend
from transformers import AutoModelForCausalLM, AutoTokenizer

cfg = json.loads(Path(__file__).with_name("plan.json").read_text())

root = Path(__file__).resolve().parent
device = os.getenv("NPUSHIFT_DEVICE", cfg["device"])
torch.npu.set_device(device)
tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
mapping = cfg.get("device_map")
if mapping and device != cfg["device"]:
    raise ValueError("多卡模型请通过 ASCEND_RT_VISIBLE_DEVICES 重映射物理设备")
m = AutoModelForCausalLM.from_pretrained(
    root,
    local_files_only=True,
    use_safetensors=True,
    trust_remote_code=True,
    device_map=mapping,
).eval()
if not mapping:
    m.to(device)
x = tok(sys.argv[1], return_tensors="pt").to(m.device)
with torch.inference_mode():
    y = m.generate(**x, max_new_tokens=16, do_sample=False)
print(tok.decode(y[0], skip_special_tokens=True))
