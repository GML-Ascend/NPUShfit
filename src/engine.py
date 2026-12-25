# SPDX-License-Identifier: Apache-2.0
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
import planner
from experience import db
from inventory import doctor, export, scan
from safetensors.torch import load_file, save_file
from settings import HOME, VERSION
from transformers import AutoModelForCausalLM, AutoTokenizer

CASES = [
    "The capital of France is",
    "计算 12 加 8 的结果是",
    "def square(x):\n    return",
    "List three colors in English.",
    "A little bird flew across the river.",
    "请介绍一下长城的历史。",
    "2, 4, 8, 16,",
    "The quick brown fox jumps over the lazy dog. " * 12,
]
PLANS = {
    "eager-bf16": ("eager", torch.bfloat16),
    "eager-fp32": ("eager", torch.float32),
    "sdpa-bf16": ("sdpa", torch.bfloat16),
}


def fingerprint(root):
    h = hashlib.sha256()
    files = sorted(root.glob("*.safetensors"))
    if not files:
        raise ValueError("Local HF safetensors required")
    for f in files + [root / "config.json"]:
        h.update(f.name.encode())
        with f.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 22), b""):
                h.update(chunk)
    return h.hexdigest()


def model(root, device, plan, mapping=None):
    if device.startswith("npu"):
        import torch_npu  # noqa: F401 - register NPU backend

        torch.npu.set_device(device)
    attn, dtype = PLANS[plan]
    m, info = AutoModelForCausalLM.from_pretrained(
        root,
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
        device_map=mapping,
        torch_dtype=dtype,
        attn_implementation=attn,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(str(info[key])[:400])
    if mapping:
        for name, p in m.named_parameters():
            if not any(
                name.startswith(k + ".") and str(p.device) == v
                for k, v in mapping.items()
            ):
                raise ValueError("分卡结果与计划不符 " + name)
        return m.eval()
    m = m.eval().to(device)
    if any(p.device != torch.device(device) for p in m.parameters()):
        raise ValueError("wrong parameter device")
    return m


@torch.inference_mode()
def collect(m, ids, trace=None):
    result = {}
    for i, row in enumerate(ids):
        device = (
            torch.device("cpu")
            if getattr(m, "streaming_reference", False)
            else m.device
        )
        x = row.to(device)
        if getattr(m, "streaming_reference", False):
            print(f"  流式参考 {i + 1}/{len(ids)}", flush=True)
        cache = None
        for step in range(4):
            part = (
                x[:, : x.shape[1] - 3]
                if not step
                else x[:, x.shape[1] - 4 + step : x.shape[1] - 3 + step]
            )
            hooks = []
            if trace is not None and i == step == 0:

                def record(module, inputs, output):
                    y = output[0] if isinstance(output, tuple) else output
                    trace.append(y.detach().float().cpu().clone())

                hooks = [
                    layer.register_forward_hook(record) for layer in m.model.layers
                ]
            try:
                out = m(input_ids=part, past_key_values=cache, use_cache=True)
            finally:
                for hook in hooks:
                    hook.remove()
            cache = out.past_key_values
            if cache is None or out.logits.device != device:
                raise ValueError("missing cache or incorrect device")
            result[f"{i}.{step}"] = out.logits[0].float().cpu().contiguous().clone()
    return result


def verify(ref, got):
    if not ref or ref.keys() != got.keys():
        raise ValueError("incomplete coverage")
    report = {}
    for stage in ("prefill", "decode"):
        pairs = []
        for k, r in ref.items():
            if (k.endswith(".0")) != (stage == "prefill"):
                continue
            t = got[k]
            if (
                r.shape != t.shape
                or not torch.isfinite(r).all()
                or not torch.isfinite(t).all()
            ):
                raise ValueError("invalid tensor " + k)
            pairs.append((r, t))
        a, b = (torch.cat(v) for v in zip(*pairs))
        cos = torch.nn.functional.cosine_similarity(a.double(), b.double()).clamp(-1, 1)
        err = float(
            (a.double() - b.double()).norm() / a.double().norm().clamp_min(1e-12)
        )
        acc = float((a.argmax(-1) == b.argmax(-1)).double().mean())
        report[stage] = dict(
            tokens=len(a),
            cosine=float(cos.mean()),
            minimum=float(cos.min()),
            nrmse=err,
            top1=acc,
            passed=err <= 0.05,
            warning=bool(cos.mean() < 0.999 or acc < 0.99),
        )
    report["passed"] = all(v["passed"] for v in report.values())
    return report


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def reference(root, dest, stream=False):
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    rows = [tok(s, return_tensors="pt").input_ids for s in CASES]
    assert min(x.numel() for x in rows) > 3
    from sharding import streamed

    stream = stream or scan(root)["bytes"] >= 32 * 2**30
    if stream:
        print("CPU FP32 逐层加载 · 8 条输入，每条 4 次前向", flush=True)
    trace = [] if stream else None
    net = streamed(root) if stream else model(root, "cpu", "eager-fp32")
    data = collect(net, rows, trace)
    del net
    if stream:
        data.update({f"layer{i}": x for i, x in enumerate(trace)})
    data.update({f"x{i}": x for i, x in enumerate(rows)})
    save_file(data, str(dest / "ref.safetensors"))
    dump(
        dest / "manifest.json",
        dict(
            weights=fingerprint(root),
            cases=CASES,
            device="cpu",
            dtype="float32",
            streaming=stream,
            sha256=hashlib.file_digest(
                (dest / "ref.safetensors").open("rb"), "sha256"
            ).hexdigest(),
        ),
    )


def migrate(args):
    src, dest = args.reference, args.output
    meta = json.loads((src / "manifest.json").read_text())
    if meta["weights"] != fingerprint(args.model) or meta["cases"] != CASES:
        raise ValueError("reference mismatch")
    with (src / "ref.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("corrupt reference")
    data = load_file(str(src / "ref.safetensors"))
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = [data.pop(f"x{i}") for i in range(len(CASES))]
    if any(
        not torch.equal(tok(s, return_tensors="pt").input_ids, x)
        for s, x in zip(CASES, rows)
    ):
        raise ValueError("tokenizer mismatch")
    dump(dest / "inspection.json", scan(args.model))
    layers = [
        data.pop(f"layer{i}") for i in range(sum(k.startswith("layer") for k in data))
    ]
    cards = getattr(args, "cards", 0)
    store = db(args.recipes)
    ctx = args.planning_context
    decisions = []
    options = list(PLANS)
    history = []
    patch = None
    while options:
        proposal = planner.decide(ctx, options, history) if history else args.first_plan
        plan = proposal["plan"]
        actions = proposal["actions"]
        decisions.append(proposal)
        dump(
            dest / "migration.json", dict(analysis=ctx["analysis"], decisions=decisions)
        )
        if "rewrite_scripts" in actions:
            planner.review_scripts(args.model, dest, ctx)
        spec = None
        applied = {}
        if getattr(args, "progress", None):
            args.progress(
                "执行 "
                + plan
                + " · "
                + (", ".join(actions) or "原生算子")
                + " · 诊断 "
                + proposal["focus"]
            )
        options.remove(plan)
        patch = None
        print("Testing", plan, flush=True)
        try:
            from sharding import placement

            mapping = placement(args.model, args.target, PLANS[plan][1], cards)
            if mapping:
                print("分层设备", sorted(set(mapping.values())), flush=True)
            net = model(args.model, args.target, plan, mapping)
            if "rms_fp32" in actions:
                applied["rms_fp32"] = planner.install_rms(net)
            if args.gated_mlp or "gate_fp32" in actions:
                from opport import install

                spec = (
                    json.loads(args.gated_mlp.read_text())
                    if args.gated_mlp
                    else dict(expr="silu(x) * y", passed=True, origin="builtin")
                )
                install(net, spec)
                applied["gated_mlp"] = len(net.model.layers)

            def check(m):
                trace = [] if layers else None
                scores = verify(data, collect(m, rows, trace))
                if layers:
                    errors = [
                        float((x - y).norm() / x.norm().clamp_min(1e-12))
                        for x, y in zip(layers, trace, strict=True)
                    ]
                    scores["layer_errors"] = errors
                    scores["first_above_5pct"] = next(
                        (i for i, e in enumerate(errors) if e > 0.05), None
                    )
                return scores

            result = check(net)
            from repair import repair
            from sharding import streamed

            cpu = (
                streamed(args.model)
                if layers or mapping
                else model(args.model, "cpu", "eager-fp32")
            )
            held = [
                tok(t, return_tensors="pt").input_ids
                for t in [
                    "The largest ocean on Earth is",
                    "太阳从东方升起，向西方落下。",
                ]
            ]

            def full_check(m):
                scores = check(m) if not result["passed"] else result.copy()
                scores["holdout"] = verify(collect(cpu, held), collect(m, held))
                scores["passed"] = scores["passed"] and scores["holdout"]["passed"]
                return scores

            if not result["passed"]:
                history.append({**result, "plan": plan})
                patch = repair(
                    cpu,
                    net,
                    rows,
                    history,
                    dest,
                    full_check,
                    plan,
                    store,
                    proposal["focus"],
                )
                result = history.pop()
            else:
                result = full_check(net)
            del cpu
            model_class = type(net).__name__
            del net
        except (RuntimeError, ValueError, ImportError) as exc:
            print(str(exc)[:500], flush=True)
            result = dict(
                passed=False,
                error=type(exc).__name__,
                reason=str(exc)[:100]
                if str(exc) == "patch rejected"
                else "execution failed",
            )
        finally:
            net = cpu = None
            import gc

            gc.collect()
        history.append({**result, "plan": plan, "actions": actions, "applied": applied})
        report = dict(
            target=args.target,
            weights=meta["weights"],
            samples=len(rows),
            relative_limit=0.05,
            attempts=history,
            passed=False,
        )
        dump(dest / "verification.json", report)
        print(json.dumps(result), flush=True)
        if result["passed"]:
            from hf_export import prepare, reload_check

            if getattr(args, "progress", None):
                args.progress("[4/4] 导出 HF 权重并离线重载验收")
            else:
                print("导出 HF 权重并离线重载验收", flush=True)
            if spec:
                dump(dest / "operator.json", spec)
            hashes = prepare(
                args.model,
                dest,
                tok,
                model_class,
                plan,
                patch,
                spec,
                "rms_fp32" in actions,
            )
            report["exported_files"] = hashes
            report["reload"] = reload_check(
                dest, args.target, rows, CASES, data, collect, verify, plan, mapping
            )
            report["passed"] = report["reload"]["passed"]
            dump(dest / "verification.json", report)
            if not report["passed"]:
                raise ValueError("导出目录复测失败")
            export(dest)
            dump(
                dest / "plan.json",
                dict(
                    root=".",
                    plan=plan,
                    device=args.target,
                    device_map=mapping,
                    patch=patch,
                    gated_mlp=bool(spec),
                    actions=actions,
                    applied=applied,
                ),
            )
            template = Path(__file__).with_name("run.py")
            if template.exists():
                shutil.copyfile(template, dest / "run.py")
            else:
                import sys
                import zipfile

                with zipfile.ZipFile(sys.argv[0]) as z:
                    (dest / "run.py").write_bytes(z.read("run.py"))
            return
    raise SystemExit(1)


def main():
    cli = argparse.ArgumentParser(prog="npushift")
    subs = cli.add_subparsers(dest="cmd", required=True)
    for name in ("reference", "migrate"):
        sub = subs.add_parser(name)
        if name == "reference":
            sub.add_argument("--stream", action="store_true")
        sub.add_argument("model", type=Path)
        sub.add_argument("--output", type=Path, required=True)
    sub.add_argument(
        "--gated-mlp", type=Path, help="verified operator.json for all gated MLPs"
    )
    sub.add_argument("--cards", type=int, default=0, help="分层卡数，默认自动")
    sub.add_argument("--target", default="npu:0")
    sub.add_argument("--reference", type=Path, required=True)
    sub.add_argument("--recipes", default=str(HOME / "recipes.sqlite"))
    cli.add_argument("--version", action="version", version=f"NPUShift {VERSION}")
    subs.add_parser("doctor")
    subs.add_parser("inspect").add_argument("model", type=Path)
    rw = subs.add_parser("rewrite")
    rw.add_argument("source", type=Path)
    rw.add_argument("--output", type=Path, required=True)
    op = subs.add_parser("port-op")
    op.add_argument("source", type=Path)
    op.add_argument("--entry", required=True)
    op.add_argument("--golden", type=Path, required=True)
    op.add_argument("--output", type=Path, required=True)
    op.add_argument("--target", default="npu:0")
    op.add_argument("--fallback")
    op.add_argument("--recipes", default=str(HOME / "recipes.sqlite"))
    a = cli.parse_args()
    if a.cmd == "rewrite":
        from rules import rewrite

        return rewrite(a.source, a.output)
    if a.cmd in ("doctor", "inspect"):
        print(json.dumps(doctor() if a.cmd == "doctor" else scan(a.model), indent=2))
        return
    if a.cmd in ("migrate", "port-op"):
        from agent import require_agent

        try:
            require_agent()
            if a.cmd == "migrate":
                HOME.mkdir(parents=True, exist_ok=True)
                a.planning_context = planner.context(
                    a.model, scan(a.model), a.cards, a.recipes, bool(a.gated_mlp)
                )
                a.first_plan = planner.decide(a.planning_context, list(PLANS))
        except (ConnectionError, ValueError) as exc:
            cli.error(str(exc))
        HOME.mkdir(parents=True, exist_ok=True)
    if a.cmd == "port-op":
        from opport import port

        return port(a)
    if a.cmd == "migrate":
        import torch_npu  # noqa: F401 - register NPU backend

        if (
            not a.target.startswith("npu:")
            or not a.target[4:].isdigit()
            or int(a.target[4:]) >= torch.npu.device_count()
        ):
            cli.error("target must be a visible NPU, e.g. npu:0")
    a.output.mkdir(parents=True)
    if a.cmd == "reference":
        reference(a.model, a.output, a.stream)
    else:
        migrate(a)


if __name__ == "__main__":
    main()
