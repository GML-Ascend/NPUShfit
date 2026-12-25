# SPDX-License-Identifier: Apache-2.0
"""Local, verified edit memory. Never persist full functions or input tensors."""

import ast
import hashlib
import io
import json
import sqlite3
import tokenize
from contextlib import closing

from settings import HOME

RULES = {
    "tensor.cuda": "无参数 .cuda() 转 .to('npu')",
    "torch.cuda": "支持的设备管理接口转 torch.npu",
    "device": "转换显式 CUDA 设备参数",
    "flash_to_eager": "FlashAttention 配置改为 eager",
    "RMSNorm": "检查隐藏维归一化 mean(dim=1) → mean(dim=-1)",
}


def db(path):
    con = sqlite3.connect(path, timeout=10)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS recipes(signature TEXT PRIMARY KEY,edit TEXT,hits INTEGER);
    CREATE TABLE IF NOT EXISTS events(
      id INTEGER PRIMARY KEY, ts TEXT DEFAULT CURRENT_TIMESTAMP,
      sig TEXT, family TEXT, structure TEXT, plan TEXT, origin TEXT,
      edit TEXT, delta TEXT, reason TEXT, before REAL, after REAL, passed INTEGER);
    CREATE INDEX IF NOT EXISTS family_lookup ON events(family,structure,passed);
    """)
    return con


def tokens(src):
    return [
        t
        for t in tokenize.generate_tokens(io.StringIO(src).readline)
        if t.type
        not in (
            tokenize.NEWLINE,
            tokenize.NL,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.COMMENT,
            tokenize.ENDMARKER,
        )
    ]


def identify(cls, src):
    family = next(
        (
            f
            for f in (
                "RMSNorm",
                "MLP",
                "Attention",
                "LayerNorm",
                "Linear",
                "RotaryEmbedding",
            )
            if cls.endswith(f)
        ),
        cls,
    )
    tree = ast.parse(src)
    local = {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}
    local.update(
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )
    names = {}
    normalized = []
    prev = ""
    for token in tokens(src):
        v = token.string
        if v in local and prev != ".":
            v = names.setdefault(v, "$" + str(len(names)))
        elif prev == "def":
            v = "$function"
        normalized.append(v)
        prev = token.string
    return (
        hashlib.sha256((cls + src).encode()).hexdigest(),
        family,
        hashlib.sha256(json.dumps(normalized).encode()).hexdigest(),
    )


def delta(src, edit):
    # Learn a single changed token, accounting for the unary minus in e.g. -1.
    a = [t.string for t in tokens(src)]
    b = [t.string for t in tokens(src.replace(edit["old"], edit["new"], 1))]
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j, k = len(a), len(b)
    while j > i and k > i and a[j - 1] == b[k - 1]:
        j -= 1
        k -= 1
    if i == j or i == k:
        j += 1
        k += 1
    if j > len(a) or k > len(b) or max(j, k) - i > 2:
        return None
    return [i, j, "".join(b[i:k])]


def rebind(src, d):
    i, j, new = d
    seq = tokens(src)
    start, end = seq[i].start, seq[j - 1].end
    if start[0] != end[0]:
        return None
    line = src.splitlines()[start[0] - 1]
    return {
        "old": line.strip(),
        "new": (line[: start[1]] + new + line[end[1] :]).strip(),
    }


def local(con, key, src):
    sig, family, structure = key
    exact = con.execute("SELECT edit FROM recipes WHERE signature=?", (sig,)).fetchone()
    if exact:
        yield "sqlite", json.loads(exact[0])
    for row in con.execute(
        "SELECT delta FROM events WHERE family=? AND structure=? AND passed=1 AND sig<>? AND delta IS NOT NULL ORDER BY id DESC LIMIT 5",
        (family, structure, sig),
    ):
        edit = rebind(src, json.loads(row[0]))
        if edit:
            yield "structure", edit
    if family == "RMSNorm" and "mean(dim=1," in src:
        yield "rule", dict(old="mean(dim=1,", new="mean(dim=-1,")


def record(con, key, src, plan, origin, edit, reason, before, after=None):
    passed = reason == "verified"
    data = json.dumps(edit, ensure_ascii=False)
    diff = delta(src, edit) if passed else None
    with con:
        con.execute(
            "INSERT INTO events(sig,family,structure,plan,origin,edit,delta,reason,before,after,passed) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                *key,
                plan,
                origin,
                data,
                json.dumps(diff) if diff else None,
                reason,
                before,
                after,
                int(passed),
            ),
        )
        if passed:
            con.execute(
                "INSERT INTO recipes VALUES(?,?,1) ON CONFLICT(signature) DO UPDATE SET edit=excluded.edit,hits=hits+1",
                (key[0], data),
            )


def lookup(con, key, action):
    if action == "search_rules":
        return {k: v for k, v in RULES.items() if k == key[1] or k != "RMSNorm"}
    if action not in ("search_patches", "search_failures"):
        raise ValueError("unsupported memory action")
    rows = con.execute(
        """SELECT id,plan,origin,edit,reason,before,after FROM events
      WHERE family=? AND passed=? ORDER BY (structure=?) DESC,id DESC LIMIT 3""",
        (key[1], int(action == "search_patches"), key[2]),
    )
    return [
        dict(id=i, plan=p, origin=o, edit=e[:250], reason=r, before=b, after=a)
        for i, p, o, e, r, b, a in rows
    ]


def display(name, arg):
    HOME.mkdir(parents=True, exist_ok=True)
    with closing(db(HOME / "recipes.sqlite")) as con:
        if name == "rules":
            for k, v in RULES.items():
                print(k, v)
            for family, structure, d, n, exemplar in con.execute(
                "SELECT family,structure,delta,count(distinct sig),min(edit) FROM events WHERE passed AND delta IS NOT NULL GROUP BY family,structure,delta"
            ):
                print(
                    "已复验" if n >= 2 else "候选",
                    family,
                    structure[:10],
                    json.loads(exemplar)["old"] + " → " + json.loads(exemplar)["new"],
                    "独立源码数",
                    n,
                )
            return
        if name == "memory" and arg.strip() in ("", "stats"):
            patches = con.execute("SELECT count(*) FROM recipes").fetchone()[0]
            total, ok, reused, hits = (
                con.execute("""SELECT count(*),coalesce(sum(passed),0),
                count(case when origin in ('sqlite','structure') then 1 end),
                count(case when origin in ('sqlite','structure') and passed then 1 end) FROM events""").fetchone()
            )
            ops = (
                con.execute("SELECT count(*) FROM operators").fetchone()[0]
                if con.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='operators'"
                ).fetchone()
                else 0
            )
            print(
                f"模型补丁 {patches} · 算子表达式 {ops} · 修复成功 {ok}/{total} · 复用通过 {hits}/{reused}"
            )
            return
        query = arg.removeprefix("search ").strip().lower()
        if name == "patches":
            patches = con.execute(
                """SELECT r.signature,coalesce((SELECT e.family FROM events e WHERE e.sig=r.signature AND e.passed ORDER BY id DESC LIMIT 1),'legacy') AS family,r.edit,r.hits
                FROM recipes r WHERE instr(lower(family||r.edit||r.signature),?)>0 ORDER BY hits DESC LIMIT 20""",
                (query,),
            ).fetchall()
            for sig, family, edit, hits in patches:
                print(sig[:12], family, edit, "验证通过次数", hits)
            if not patches:
                print("没有匹配的补丁。")
            return
        rows = con.execute(
            """SELECT id,family,plan,origin,reason,edit FROM events
             WHERE instr(lower(family||plan||origin||reason||edit),?)>0 ORDER BY id DESC LIMIT 20""",
            (query,),
        ).fetchall()
        for row in rows:
            print(*row)
        if not rows:
            print("没有匹配的记录。")
