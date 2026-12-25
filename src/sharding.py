# SPDX-License-Identifier: Apache-2.0
"""Single-host placement and bounded CPU reference loading for dense decoders."""

import json
import torch
from safetensors import safe_open


def skeleton(root):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(root, local_files_only=True)
    if cfg.model_type not in ("llama", "qwen2", "qwen3", "mistral") or getattr(
        cfg, "quantization_config", None
    ):
        raise ValueError("分层模式仅支持未量化的 Llama、Qwen2、Qwen3、Mistral")
    with init_empty_weights():
        net = AutoModelForCausalLM.from_config(
            cfg, torch_dtype=torch.float32, attn_implementation="eager"
        )
    return net.eval()


def partition(sizes, budgets, fixed):
    # Reserve embeddings, final norm and LM head on the first card.
    remaining = list(budgets)
    remaining[0] -= fixed
    if len(sizes) < len(remaining) or remaining[0] < 0:
        raise ValueError("卡数超过层数或首卡空间不足")
    from functools import lru_cache
    from itertools import accumulate

    prefix = list(accumulate(sizes, initial=0))

    @lru_cache(None)
    def solve(i, start):
        if i == len(remaining):
            return () if start == len(sizes) else None
        goal = (prefix[-1] - prefix[start]) / (len(remaining) - i)
        ends = range(start + 1, len(sizes) - len(remaining) + i + 2)
        for end in sorted(ends, key=lambda j: abs(prefix[j] - prefix[start] - goal)):
            if prefix[end] - prefix[start] > remaining[i]:
                continue
            tail = solve(i + 1, end)
            if tail is not None:
                return (i,) * (end - start) + tail
        return None

    result = solve(0, 0)
    if result is None:
        raise ValueError("显存不足，请增加可见卡数")
    return list(result)


def placement(root, device, dtype, cards):
    import torch_npu  # noqa: F401

    start = int(device.split(":")[1])
    count = torch.npu.device_count() - start
    if cards < 0 or cards > count or count < 1:
        raise ValueError("可见卡不足，请检查 ASCEND_RT_VISIBLE_DEVICES")
    budgets = []
    for i in range(start, start + (cards or count)):
        free, _ = torch.npu.mem_get_info(i)
        budgets.append(int(free * 0.85))
        if (
            not cards
            and i == start
            and sum(f.stat().st_size for f in root.glob("*.safetensors"))
            * (2 if dtype == torch.float32 else 1)
            < budgets[0]
        ):
            return None
    net = skeleton(root)
    unit = dtype.itemsize
    sizes = [
        sum(p.numel() for p in layer.parameters()) * unit for layer in net.model.layers
    ]
    fixed = sum(p.numel() for p in net.parameters()) * unit - sum(sizes)
    for n in range(cards or 1, len(budgets) + 1):
        try:
            indices = partition(sizes, budgets[:n], fixed)
            break
        except ValueError:
            if n == len(budgets):
                raise
    mapping = {
        k: device
        for k in ("model.embed_tokens", "model.norm", "model.rotary_emb", "lm_head")
    }
    mapping.update(
        {f"model.layers.{j}": f"npu:{start + i}" for j, i in enumerate(indices)}
    )
    torch.npu.set_device(device)
    return mapping


def streamed(root):
    from accelerate.utils import set_module_tensor_to_device as move

    net = skeleton(root)
    index = root / "model.safetensors.index.json"
    if index.exists():
        files = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(root / "model.safetensors", framework="pt") as f:
            files = dict.fromkeys(f.keys(), "model.safetensors")
    if any(
        (root / name).resolve().parent != root.resolve() for name in set(files.values())
    ):
        raise ValueError("invalid weight path")
    keys = set(net.state_dict())
    tied = net.config.tie_word_embeddings and "lm_head.weight" not in files
    if tied:
        files["lm_head.weight"] = files["model.embed_tokens.weight"]
    if keys != set(files):
        raise ValueError("流式参考权重与模型结构不一致")

    def attach(name, block):
        names = list(dict(block.named_parameters()))

        def load(module, inputs):
            for key in names:
                full = name + "." + key
                if full == "lm_head.weight" and tied:
                    full = "model.embed_tokens.weight"
                with safe_open(root / files[full], framework="pt") as f:
                    move(module, key, "cpu", value=f.get_tensor(full).float())

        def unload(module, inputs, output):
            for key in names:
                move(module, key, "meta")

        block.register_forward_pre_hook(load)
        block.register_forward_hook(unload, always_call=True)

    for name in ["model.embed_tokens", "model.norm", "lm_head"] + [
        f"model.layers.{i}" for i in range(len(net.model.layers))
    ]:
        attach(name, net.get_submodule(name))
    net.streaming_reference = True
    return net
