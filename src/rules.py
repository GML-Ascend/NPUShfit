# SPDX-License-Identifier: Apache-2.0
"""Offline rewrite of local standalone inference scripts; never imports them."""

import ast
import difflib
import json


class Rewrite(ast.NodeTransformer):
    def __init__(self):
        self.events = []

    def record(self, node, kind):
        self.events.append({"line": node.lineno, "rule": kind})

    def visit_Call(self, n):
        self.generic_visit(n)
        f = n.func
        if (
            isinstance(f, ast.Attribute)
            and f.attr == "cuda"
            and not (n.args or n.keywords)
        ):
            self.record(n, "tensor.cuda")
            f.attr = "to"
            n.args = [ast.Constant("npu")]
        if (
            isinstance(f, ast.Attribute)
            and isinstance(f.value, ast.Attribute)
            and ast.unparse(f.value) == "torch.cuda"
            and f.attr
            in {
                "synchronize",
                "empty_cache",
                "device_count",
                "current_device",
                "is_available",
                "set_device",
                "manual_seed_all",
            }
        ):
            self.record(n, "torch.cuda")
            f.value.attr = "npu"
        if (
            ast.unparse(f) == "torch.device"
            or isinstance(f, ast.Attribute)
            and f.attr == "to"
        ):
            if n.args and isinstance(n.args[0], ast.Constant):
                self.device(n.args[0])
        for kw in n.keywords:
            if not isinstance(kw.value, ast.Constant):
                continue
            if kw.arg == "device":
                self.device(kw.value)
            if kw.arg == "attn_implementation" and kw.value.value in (
                "flash_attention_2",
                "flash_attention_3",
            ):
                self.record(kw, "flash_to_eager")
                kw.value.value = "eager"
        return n

    def device(self, node):
        value = node.value
        if isinstance(value, str) and (
            value == "cuda" or (value.startswith("cuda:") and value[5:].isdigit())
        ):
            self.record(node, "device")
            node.value = "npu" + value[4:]


def rewrite(path, dest):
    source = path.read_text(encoding="utf8")
    tree = ast.parse(source)
    changes = Rewrite()
    changes.visit(tree)
    if changes.events:
        idx = 1 if ast.get_docstring(tree) is not None else 0
        while (
            idx < len(tree.body)
            and isinstance(tree.body[idx], ast.ImportFrom)
            and tree.body[idx].module == "__future__"
        ):
            idx += 1
        tree.body.insert(idx, ast.parse("import torch_npu").body[0])
    new = ast.unparse(tree) + "\n" if changes.events else source
    compile(new, str(path), "exec")
    dest.mkdir(parents=True)
    (dest / path.name).write_text(new)
    (dest / "rewrite.json").write_text(json.dumps(changes.events, indent=2))
    (dest / "changes.diff").write_text(
        "".join(
            difflib.unified_diff(
                source.splitlines(True),
                new.splitlines(True),
                fromfile=path.name,
                tofile="npu/" + path.name,
            )
        )
    )
    print("Unverified code changes:", len(changes.events))
