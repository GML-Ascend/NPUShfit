# SPDX-License-Identifier: Apache-2.0
"""Local Agent profile. Only an explicit choice can persist a credential."""

import getpass
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path
from urllib.parse import urlsplit

_session = None


def path():
    root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "npushift" / "agent.json"


def endpoint(value):
    url = value.strip().rstrip("/")
    for suffix in ("/chat/completions", "/v1/messages"):
        url = url.removesuffix(suffix)
    parsed = urlsplit(url)
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or any(c.isspace() or not c.isprintable() for c in url)
        or "\\" in url
    ):
        raise ValueError("请填写有效的 API 基础地址，不要包含密钥、用户名或查询参数。")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")
    ):
        raise ValueError("远程接口必须使用 HTTPS。")
    _ = parsed.port
    return url


def profile():
    if _session is not None:
        return _session
    file = path()
    saved = {}
    if file.exists():
        try:
            if file.is_symlink() or file.stat().st_mode & 0o077:
                raise ValueError("配置文件权限过宽，请改为 600。")
            saved = json.loads(file.read_text(encoding="utf8"))
            if not isinstance(saved, dict) or not all(
                isinstance(v, str) for v in saved.values()
            ):
                raise ValueError("配置文件格式错误。")
        except OSError:
            raise ValueError("无法读取 Agent 配置。") from None
    url = os.getenv("NPUSHIFT_BASE_URL", "").strip() or saved.get("url", "")
    same = url == saved.get("url", "")
    protocol = os.getenv("NPUSHIFT_PROTOCOL") or (
        saved.get("protocol") if same else None
    )
    return dict(
        url=url,
        model=os.getenv("NPUSHIFT_MODEL") or (saved.get("model", "") if same else ""),
        protocol=protocol
        or (
            "anthropic"
            if url.rstrip("/").endswith(("/anthropic", "/v1/messages"))
            else "openai"
        ),
        key=os.getenv("NPUSHIFT_API_KEY") or (saved.get("key", "") if same else ""),
    )


def secret(label):
    if not sys.stdin.isatty():
        raise ValueError("密钥只能在交互终端输入，也可使用 NPUSHIFT_API_KEY。")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass(label).strip()
        except getpass.GetPassWarning:
            raise ValueError("当前终端不支持隐藏输入，已取消。") from None


def configuration(prompt=False):
    global _session
    p = profile()
    if not p["url"] or not p["model"] or p["protocol"] not in ("openai", "anthropic"):
        raise ValueError("请先用 /agent setup 配置服务地址、协议和模型。")
    url = endpoint(p["url"])
    if not p["key"] and prompt:
        p = dict(p, key=secret("本会话 API Key（不回显）："))
        _session = p
    if not p["key"] or not p["key"].isprintable():
        raise ValueError("缺少有效密钥，请运行 /agent setup。")
    return url, p["model"], p["key"]


def save(p, with_key):
    dest = path()
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = {k: v for k, v in p.items() if with_key or k != "key"}
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf8", dir=dest.parent, delete=False
    ) as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    try:
        os.replace(f.name, dest)
    finally:
        Path(f.name).unlink(missing_ok=True)


def setup():
    global _session
    try:
        prev = profile()
    except ValueError:
        prev = {}
    print("  Agent 配置   ·   回车沿用方括号内的值，Ctrl+C 取消")

    def field(name, default=""):
        return (
            input("  " + name + (f" [{default}]" if default else "") + " › ").strip()
            or default
        )

    raw = field("1/4  API 地址", prev.get("url", ""))
    url = endpoint(raw)
    same = url == prev.get("url")
    default = prev.get("protocol") if same else None
    kind = field(
        "2/4  协议  1 OpenAI  /  2 Anthropic",
        "2"
        if default == "anthropic"
        or raw.rstrip("/").endswith(("/anthropic", "/v1/messages"))
        else "1",
    )
    if kind not in ("1", "2"):
        raise ValueError("协议请选择 1 或 2。")
    model = field("3/4  模型 ID", prev.get("model", "") if same else "")
    if not model or not model.isprintable():
        raise ValueError("模型 ID 不能为空。")
    reuse = prev.get("key", "") if same else ""
    key = (
        secret("  4/4  API Key（隐藏输入" + ("，回车沿用" if reuse else "") + "）› ")
        or reuse
    )
    if not key or not key.isprintable():
        raise ValueError("未输入密钥，原配置保持不变。")
    new = dict(
        url=url, model=model, protocol={"1": "openai", "2": "anthropic"}[kind], key=key
    )
    print("  1 仅本会话    2 保存配置但不存密钥    3 连同密钥明文保存（权限 600）")
    choice = field("保存方式", "2" if sys.argv[1:] else "1")
    if choice not in ("1", "2", "3"):
        raise ValueError("保存方式无效，原配置保持不变。")
    if choice != "1":
        save(new, choice == "3")
        print("  已保存", path(), "·", "含明文密钥" if choice == "3" else "不含密钥")
    else:
        print("  仅当前会话生效，未写入配置文件。")
    _session = new


def clear():
    global _session
    if (
        input("清除当前会话及本机已保存的 Agent 配置？输入 yes 确认 › ").strip()
        == "yes"
    ):
        path().unlink(missing_ok=True)
        _session = None
        print("已清除。外部环境变量不受影响。")
