# SPDX-License-Identifier: Apache-2.0
"""Terminal presentation. Batch commands never need an interactive dependency."""

import os
import re
import shutil
import sys
import time
from pathlib import Path
from unicodedata import combining, east_asian_width

from settings import VERSION

COMMANDS = {
    "run": "指定模型，开始迁移",
    "models": "列出本地模型",
    "doctor": "检查设备与环境",
    "status": "查看最近任务",
    "report": "查看精度与导出路径",
    "history": "浏览最近十次任务",
    "retry": "重新运行最近任务",
    "agent": "查看 Agent 配置",
    "agent setup": "配置接口、协议、模型和密钥",
    "agent test": "发送合成请求检查连接",
    "agent clear": "清除本地配置",
    "memory": "查看经验库",
    "memory search": "搜索修复案例",
    "rules": "查看迁移规则",
    "patches": "查看已验证补丁",
    "help": "显示命令帮助",
    "clear": "清屏并返回首页",
    "exit": "退出",
}
PALETTE = {"accent": 111, "teal": 44, "quiet": 247, "error": 203, "violet": 141}


def width():
    return min(104, shutil.get_terminal_size((80, 24)).columns - 1)


def tty():
    return sys.stdout.isatty() and os.environ.get("TERM") != "dumb"


def color():
    return tty() and "NO_COLOR" not in os.environ


def clean(text):
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", str(text))


def paint(text, tone="quiet", bold=False):
    if not color():
        return str(text)
    return f"\033[{'1;' if bold else ''}38;5;{PALETTE[tone]}m{text}\033[0m"


def cells(text):
    return sum(
        0 if combining(c) else 2 if east_asian_width(c) in "FW" else 1 for c in text
    )


def fit(text, n):
    text = clean(text)
    if cells(text) > n:
        while text and cells(text) > n - 1:
            text = text[:-1]
        text += "…"
    return text + " " * max(0, n - cells(text))


def banner(agent, latest):
    w = width()
    label = f" NPUShift {VERSION} "
    if w < 68:
        print("\n" + paint(label, "accent", True) + " · 昇腾模型迁移")
        print(fit(agent, w).rstrip())
        print("输入模型名，或按 / 查看命令。")
        return
    l = 28 if w < 84 else 33
    r = w - l - 3
    print("\n" + paint("╭─" + label + "─" * (w - 3 - len(label)) + "╮", "accent", True))
    recent = (
        "暂无任务，输入模型名开始"
        if not latest
        else f"{Path(latest['model']).name}  ·  {latest['phase']}"
    )
    left = [
        "",
        "  ▄██▄   ▄██▄ ",
        "   ▀██▄   ▀██▄",
        "   ▄██▀   ▄██▀",
        "  ▀██▀   ▀██▀ ",
        "",
        "昇腾模型迁移",
        agent,
        "",
    ]
    right = [
        "",
        "快速开始",
        "输入本地模型名或完整路径",
        "/agent setup  配置模型服务"
        if "待配置" in agent
        else "例如   把 Qwen3-0.6B 迁移到昇腾",
        "",
        "最近任务",
        recent,
        "/report  查看报告    /history  历史",
        "",
    ]
    for i, (a, b) in enumerate(zip(left, right)):
        a = clean(a)
        margin = max(0, (l - cells(a)) // 2)
        a = fit(" " * margin + a, l)
        if i in (1, 2, 3, 4):
            a = paint(a[: margin + 7], "violet", True) + paint(
                a[margin + 7 :], "teal", True
            )
        if i == 7:
            a = paint(a, "teal")
        b = fit("   " + b, r)
        if i in (1, 5):
            b = paint(b, "accent", True)
        elif i in (3, 7):
            b = paint(b)
        elif i == 4:
            b = paint("   " + "─" * (r - 6) + "   ")
        print(paint("│", "accent") + a + paint("│") + b + paint("│", "accent"))
    print(paint("╰" + "─" * (w - 2) + "╯", "accent"))


def suggestions(text, models):
    if text.startswith("/run ") or (
        text and not text.startswith("/") and " " not in text
    ):
        prefix = "/run " if text.startswith("/run ") else ""
        token = text[len(prefix) :].casefold()
        return [
            (prefix + str(p if len(paths) > 1 else p.name), "本地模型")
            for k, paths in sorted(models().items())
            if k.startswith(token)
            for p in sorted(paths)
        ]
    return [("/" + k, v) for k, v in COMMANDS.items() if ("/" + k).startswith(text)]


def reader(models, status):
    if not tty() or not sys.stdin.isatty() or not color():
        return lambda: input("\n› ")
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.styles import Style
    except ImportError:
        import readline

        readline.parse_and_bind("tab: complete")
        return lambda: input("\n› ")
    catalog = {}

    class Menu(Completer):
        def get_completions(self, doc, event):
            if doc.text_after_cursor:
                return
            text = doc.text_before_cursor
            for name, desc in suggestions(text, lambda: catalog):
                if name != text:
                    yield Completion(
                        name, -len(text), display=clean(name), display_meta=desc
                    )

    style = Style.from_dict(
        {
            "mark": "bold #87afff",
            "sub": "#848b96",
            "state": "#00d7d7",
            "completion-menu.completion": "bg:#1b2539 #e3e7ef",
            "completion-menu.completion.current": "bg:#87afff #10192b bold",
            "completion-menu.meta.completion": "bg:#1b2539 #acb5c5",
            "completion-menu.meta.completion.current": "bg:#87afff #10192b",
        }
    )
    kb = KeyBindings()

    @kb.add("enter")
    def accept(event):
        buf = event.current_buffer
        state = buf.complete_state
        if state and state.current_completion:
            buf.apply_completion(state.current_completion)
        if buf.text in ("/run", "/memory search"):
            buf.insert_text(" ")
            return
        buf.validate_and_handle()

    os.environ.setdefault("PROMPT_TOOLKIT_NO_CPR", "1")
    session = PromptSession(
        completer=Menu(),
        complete_while_typing=True,
        reserve_space_for_menu=6,
        style=style,
        key_bindings=kb,
        enable_history_search=False,
    )

    from prompt_toolkit.filters import is_done
    from prompt_toolkit.layout import ConditionalContainer, Window
    from prompt_toolkit.layout.controls import FormattedTextControl

    def footer():
        w = width()
        hint = "  / 命令   Tab 补全   ↑ 历史" if w >= 63 else "  / 命令"
        return [
            ("class:sub", "─" * w + "\n"),
            ("class:state", "  " + fit(status(), max(1, w - cells(hint) - 2))),
            ("class:sub", hint),
        ]

    session.app.layout.container.children.append(
        ConditionalContainer(
            Window(FormattedTextControl(footer), height=2), filter=~is_done
        )
    )

    def menu_space(app):
        state = session.default_buffer.complete_state
        session.reserve_space_for_menu = (
            min(7, len(state.completions) + 1) if state else 0
        )

    session.app.before_render += menu_space

    def read():
        nonlocal catalog
        catalog = models()
        print("\n" + paint("─" * width()))
        return session.prompt(
            [("class:mark", "❯ ")],
            placeholder=[("class:sub", "输入模型名、路径或 / …")],
        )

    return read


def progress(start, msg):
    if not tty():
        print(msg, flush=True)
        return
    match = re.match(r"\[(\d)/4\] (.+)", msg)
    if match:
        i = int(match[1])
        print(
            "  "
            + paint("●" * i, "accent")
            + paint("○" * (4 - i))
            + "  "
            + match[2]
            + "  "
            + paint(f"{time.monotonic() - start:.1f}s"),
            flush=True,
        )
    else:
        print(
            "  "
            + paint(
                "✓ " + msg if msg == "已完成" else "× " + msg,
                "teal" if msg == "已完成" else "error",
                True,
            )
            + paint(f"  {time.monotonic() - start:.1f}s")
        )
