# SPDX-License-Identifier: Apache-2.0
import ast
import json
import platform
import sys
from importlib import metadata

import torch


def doctor():
    import torch_npu  # noqa: F401 - register NPU backend

    packages = {}
    for p in (
        "torch",
        "torch-npu",
        "transformers",
        "accelerate",
        "tokenizers",
        "safetensors",
        "numpy",
        "huggingface-hub",
    ):
        try:
            packages[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return dict(
        python=sys.version.split()[0],
        arch=platform.machine(),
        npu=torch.npu.device_count(),
        versions=packages,
    )


def scan(root):
    cfg = json.loads((root / "config.json").read_text())
    flags = []
    for f in root.glob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Call)):
                snippet = ast.unparse(node).split("(")[0]
                for key in ("cuda", "flash_attn", "triton", "xformers", "nccl"):
                    if key in snippet:
                        flags.append([f.name, node.lineno, key])
    return dict(
        architecture=cfg.get("architectures"),
        model_type=cfg.get("model_type"),
        custom=bool(cfg.get("auto_map")),
        layers=cfg.get("num_hidden_layers"),
        bytes=sum(f.stat().st_size for f in root.glob("*.safetensors")),
        risks=flags,
    )


def export(dest):
    info = doctor()
    (dest / "environment.json").write_text(json.dumps(info, indent=2))
    (dest / "requirements.lock").write_text(
        "".join(f"{k}=={v}\n" for k, v in info["versions"].items())
    )
    (dest / "README.md").write_text(
        "Load CANN and use the matching Ascend Python environment in environment.json. Run python run.py 'Hello'. This folder includes the weights. Review modeling_npushift_*.py before using AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True). See verification.json for acceptance.\n"
    )
