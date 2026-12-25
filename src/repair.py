# SPDX-License-Identifier: Apache-2.0
import ast
import difflib
import inspect
import json
import re
import textwrap
from types import MethodType

import torch
from agent import propose
from experience import identify, local, lookup, record


def error(a, b):
    return float((a - b).norm() / a.norm().clamp_min(1e-12))


def category(m):
    name = type(m).__name__
    return isinstance(
        m, (torch.nn.Linear, torch.nn.LayerNorm, torch.nn.Softmax)
    ) or name.endswith(
        ("RMSNorm", "MLP", "Attention", "RotaryEmbedding", "DecoderLayer")
    )


def transfer(obj, device, dtype):
    if isinstance(obj, torch.Tensor):
        return (
            obj.detach()
            .to(device=device, dtype=dtype if obj.is_floating_point() else obj.dtype)
            .clone()
        )
    if isinstance(obj, (tuple, list)):
        return type(obj)(transfer(x, device, dtype) for x in obj)
    if isinstance(obj, dict):
        return {k: transfer(v, device, dtype) for k, v in obj.items()}
    if obj is None or isinstance(obj, (bool, str, float, int)):
        return obj
    raise TypeError(type(obj).__name__)


@torch.inference_mode()
def diagnose(cpu, npu, ids, force=None):
    probes, trace = {}, []

    def capture(name, reference):
        def hook(mod, args, kwargs, out):
            y = out[0] if isinstance(out, tuple) else out
            if not isinstance(y, torch.Tensor):
                return
            y = y.float().cpu().clone()
            if reference:
                try:
                    inputs = transfer((args, kwargs), "cpu", torch.float32)
                except TypeError:
                    inputs = None
                probes[name] = (inputs, y)
            elif name in probes:
                trace.append(dict(module=name, global_error=error(probes[name][1], y)))

        return hook

    for net, ref in [(cpu, True), (npu, False)]:
        handles = []
        try:
            for name, m in net.named_modules():
                if category(m):
                    handles.append(
                        m.register_forward_hook(capture(name, ref), with_kwargs=True)
                    )
            net(input_ids=ids.to("cpu" if ref else net.device), use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
    for item in trace:
        name = item["module"]
        inputs, ref = probes[name]
        if inputs is None or (name != force and item["global_error"] < 0.02):
            continue
        try:
            param = next(npu.get_submodule(name).parameters(), None)
            device = param.device if param is not None else npu.device
            args, kw = transfer(inputs, device, npu.dtype)
            y = npu.get_submodule(name)(*args, **kw)
            y = y[0] if isinstance(y, tuple) else y
            item["local_error"] = error(ref, y.float().cpu())
        except (TypeError, ValueError, RuntimeError) as e:
            item["skip"] = type(e).__name__
    return trace


def validate(source, edit):
    old, new = edit["old"], edit["new"]
    if not old or source.count(old) != 1 or old == new or "\n" in old + new:
        raise ValueError("ambiguous edit")
    updated = source.replace(old, new)
    # A single whitelisted token substitution, never arbitrary model-generated code.
    groups = [
        ("1", "-1", "0", "-2"),
        ("float16", "float32", "bfloat16"),
        ("silu", "gelu", "relu"),
        ("*", "/", "+", "-"),
        ("sin", "cos"),
    ]
    valid = False
    for group in groups:
        for before in group:
            for match in re.finditer(
                r"(?<![\w.])" + re.escape(before) + r"(?!\w)"
                if before[0].isalnum()
                else re.escape(before),
                source,
            ):
                if any(
                    source[: match.start()] + after + source[match.end() :] == updated
                    for after in group
                ):
                    valid = True
    if not valid:
        raise ValueError("edit outside operator policy")
    tree = ast.parse(updated)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("expected a single function")
    fn = tree.body[0]
    fn.decorator_list = []
    fn.name = "forward"
    return ast.unparse(fn) + "\n"


def repair(cpu, net, rows, history, dest, check, plan, store, focus="auto"):
    for i, row in enumerate(rows):
        trace = diagnose(cpu, net, row[:, :-3])
        (dest / f"trace_{plan}_{i}.json").write_text(json.dumps(trace, indent=2))
        suspects = [t for t in trace if t.get("local_error", 0) > 0.03]
        if suspects:
            break
    else:
        raise ValueError("no reproducible prefill divergence")
    preferred = [
        t
        for t in suspects
        if type(net.get_submodule(t["module"])).__name__.endswith(focus)
    ]
    issue = max(preferred or suspects, key=lambda t: t["local_error"])
    name = issue["module"]
    module = net.get_submodule(name)
    original = module.forward
    source = textwrap.dedent(inspect.getsource(original))
    key = identify(type(module).__name__, source)
    old = module.__dict__.get("forward")
    pool = iter(local(store, key, source))
    seen = set()
    requests = 0
    for _ in range(10):
        candidate = next(pool, None)
        if candidate:
            origin, edit = candidate
        elif requests < 3:
            origin = "agent"
            requests += 1
            try:
                edit = propose(source, issue, lambda action: lookup(store, key, action))
            except ValueError:
                continue
        else:
            break
        if not isinstance(edit, dict) or not all(
            isinstance(edit.get(k), str) and len(edit[k]) <= 512 for k in ("old", "new")
        ):
            continue
        edit = {k: edit[k] for k in ("old", "new")}
        proposed = source.replace(edit["old"], edit["new"], 1)
        if proposed in seen:
            issue["rejected"] = "duplicate"
            continue
        seen.add(proposed)
        success = False
        try:
            fixed = validate(source, edit)
            scope = {"torch": torch, "F": torch.nn.functional}
            exec(
                compile(
                    "from __future__ import annotations\n" + fixed, "patch.py", "exec"
                ),
                scope,
            )
            module.forward = MethodType(scope["forward"], module)
            after = diagnose(cpu, net, row[:, :-3], name)
            residual = next(
                t.get("local_error", 1.0) for t in after if t["module"] == name
            )
            result = check(net)
            result["passed"] = bool(result["passed"] and residual <= 0.03)
            history.append(
                dict(
                    plan=plan,
                    module=name,
                    origin=origin,
                    local_before=issue["local_error"],
                    replay_or_global_after=residual,
                    **result,
                )
            )
            print(origin, name, edit, result["passed"], flush=True)
            if result["passed"]:
                (dest / "patch.py").write_text(
                    "from __future__ import annotations\nimport torch\nimport torch.nn.functional as F\n"
                    + fixed
                )
                (dest / "migration.diff").write_text(
                    "".join(
                        difflib.unified_diff(
                            source.splitlines(True),
                            fixed.splitlines(True),
                            fromfile=name,
                            tofile="patch.py",
                        )
                    )
                )
                record(
                    store,
                    key,
                    source,
                    plan,
                    origin,
                    edit,
                    "verified",
                    issue["local_error"],
                    residual,
                )
                success = True
                return name
            record(
                store,
                key,
                source,
                plan,
                origin,
                edit,
                "end_to_end" if residual <= 0.03 else "local_error",
                issue["local_error"],
                residual,
            )
            if residual <= 0.03:
                break
            issue["previous_failed"] = edit
        except (ValueError, SyntaxError, KeyError, TypeError, RuntimeError) as e:
            record(
                store,
                key,
                source,
                plan,
                origin,
                edit,
                type(e).__name__,
                issue["local_error"],
            )
            issue["rejected"] = type(e).__name__
        finally:
            if not success:
                if old is None:
                    module.__dict__.pop("forward", None)
                else:
                    module.forward = old
    raise ValueError("patch rejected")
