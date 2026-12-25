# SPDX-License-Identifier: Apache-2.0
import contextlib
import json
import os
import re
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

import terminal as ui
from settings import HOME, VERSION

ROOTS = [Path(s) for s in os.getenv("NPUSHIFT_MODELS", "./models").split(":") if s]

import agent_config as config
from agent import require_agent, ready


HELP = f"""NPUShift {VERSION}  ·  昇腾模型迁移
输入「把 Qwen3-0.6B 迁移到昇腾」或本地模型目录即可启动。
/models   列出可用模型          /doctor   检查运行环境
/status   查看最近任务          /report   查看精度与交付路径
/history  查看最近十次任务      /run      指定模型开始迁移
/retry    重新运行最近任务      /agent    查看 Agent 配置
/agent setup  配置服务与密钥    /agent test  测试连接
/memory   经验统计与检索        /rules    查看规则
/patches  查看已验证补丁
/clear    清屏返回首页
/help     查看帮助              /exit     退出
可输入「用2张卡迁移 Qwen3-0.6B」，预填充与解码相对误差分别不超过 5%。
可追加 npu:0 指定逻辑设备。迁移需要 Agent，请使用 /agent setup 配置。
进阶命令用 npushift migrate --help 或 npushift port-op --help 查看。"""
ADV = {"reference", "migrate", "inspect", "rewrite", "port-op", "doctor"}


def say(*a):
    print(*a, flush=True)


def models():
    found = {}
    for root in ROOTS:
        if not root.is_dir():
            continue
        for folder in root.iterdir():
            if (folder / "config.json").is_file() and any(folder.glob("*.safetensors")):
                found.setdefault(folder.name.casefold(), set()).add(folder.resolve())
    return found


def parse(line):
    match = re.search(r"(?i)npu\s*[:：]\s*(\d+)", line)
    target = "npu:" + str(int(match[1])) if match else "npu:0"
    line = re.sub(r"(?<![a-zA-Z0-9/_.-])(?:Qwen|meta-llama)/(?=[A-Za-z0-9])", "", line)
    path = Path(line.strip(" \"'")).expanduser()
    if len(line) < 512 and (path / "config.json").is_file():
        return path.resolve(), target
    paths = re.findall(r"""["']([^"']+)["']|((?:/|\./|~/)[^\s，。；、"'到]+)""", line)
    for pair in paths:
        p = Path(pair[0] or pair[1]).expanduser()
        if (p / "config.json").is_file():
            return p.resolve(), target
        if not pair[0]:
            raise ValueError("找不到模型目录 " + str(p))
    names = models()
    hits = [
        v
        for k, v in names.items()
        if re.search(
            r"(?<![\w.-])" + re.escape(k) + r"(?![\w.-])", line.casefold(), re.ASCII
        )
    ]
    if len(hits) != 1 or len(hits[0]) != 1:
        raise ValueError("请指定一个本地模型名或完整目录。输入 /models 查看。")
    return next(iter(hits[0])), target


def state(job_id=""):
    files = sorted(HOME.glob("*/state.json"))
    if job_id:
        files = [p for p in files if p.parent.name == job_id]
    if not files:
        raise ValueError("还没有任务。输入模型名开始迁移。")
    return json.loads(files[-1].read_text())


def agent_status():
    return "Agent · " + (ui.clean(config.profile()["model"]) if ready() else "待配置")


def welcome():
    try:
        latest = state()
    except (ValueError, OSError):
        latest = None
    ui.banner(agent_status(), latest)


def report(s):
    p = Path(s["dir"]) / "model"
    say(
        "\n  "
        + ui.paint(ui.clean(Path(s["model"]).name), "accent", True)
        + "  ·  "
        + s["target"]
        + "  ·  "
        + s["phase"]
    )
    if (p / "verification.json").exists():
        v = json.loads((p / "verification.json").read_text())
        if (p / "migration.json").exists():
            for item in json.loads((p / "migration.json").read_text())["decisions"]:
                say(
                    "  Agent",
                    item["plan"],
                    ", ".join(item["actions"]) or "原生算子",
                    ui.clean(item["reason"]),
                )
        if "relative_limit" in v:
            say(f"  相对误差上限 {v['relative_limit']:.0%}")
        if (p / "plan.json").exists():
            mapping = json.loads((p / "plan.json").read_text()).get("device_map")
            if mapping:
                from collections import Counter

                counts = Counter(
                    dev
                    for name, dev in mapping.items()
                    if name.startswith("model.layers.")
                )
                say(
                    "  分层",
                    " · ".join(f"{dev} {count} 层" for dev, count in counts.items()),
                )
        if "reload" in v:
            say("  HF 离线重载", "通过" if v["reload"]["passed"] else "未通过")
        for a in v["attempts"]:
            say(
                "  "
                + ui.paint(
                    "✓ 通过" if a["passed"] else "× 未通过",
                    "teal" if a["passed"] else "error",
                )
                + "  "
                + a["plan"]
            )
            for stage, label in (("prefill", "预填充"), ("decode", "解码")):
                value = a.get("holdout", {}).get(stage, {})
                if value.get("warning"):
                    say(
                        f"  附加样本提醒 · {label} {value['tokens']} 个位置 · 余弦 {value['cosine']:.6f} · Top-1 {value['top1']:.2%}"
                    )
            if "prefill" in a and ui.width() >= 61:
                say(
                    ui.paint(
                        "     阶段          余弦相似度     相对误差     Top-1 一致率"
                    )
                )
            for k, label in (("prefill", "预填充"), ("decode", "解码")):
                if k in a:
                    t = a[k]
                    if t.get("warning"):
                        say(
                            "  提醒",
                            label,
                            "余弦相似度低于 0.999 或 Top-1 一致率低于 99%",
                        )
                    if ui.width() >= 61:
                        say(
                            f"     {ui.fit(label, 10)}    {t['cosine']:10.6f}     {t['nrmse']:8.3%}       {t['top1']:8.2%}"
                        )
                        continue
                    say(
                        f"    {label}  余弦 {t['cosine']:.6f}  相对误差 {t['nrmse']:.3%}  首选词一致率 {t['top1']:.2%}"
                    )
    if (p / "run.py").exists() and s["phase"] == "已完成":
        if (p / "config.json").exists():
            say("HF 模型目录：", p)
        say("运行模型：python", shlex.quote(str(p / "run.py")), "'你好'")
    say("任务目录：", s["dir"])


def requested_cards(line):
    match = re.search(r"(\d+)\s*张\s*(?:NPU\s*)?卡", line, re.I)
    return int(match[1]) if match else 0


def launch(path, target, cards=0):
    require_agent()
    job = HOME / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    job.mkdir(parents=True)
    s = dict(cards=cards, model=str(path), target=target, dir=str(job), pid=os.getpid())

    start = time.monotonic()
    output_stream = sys.stdout

    def phase(msg):
        s["phase"] = msg
        tmp = job / "state.tmp"
        tmp.write_text(json.dumps(s, ensure_ascii=False))
        tmp.replace(job / "state.json")
        with contextlib.redirect_stdout(output_stream):
            ui.progress(start, msg)

    try:
        phase("[1/4] 检查模型、依赖和可见设备")
        import engine

        info = engine.scan(path)
        hw = engine.doctor()
        if hw["npu"] < int(target[4:]) + max(cards, 1):
            raise ValueError("目标 NPU 不可见，检查 ASCEND_RT_VISIBLE_DEVICES")
        say("  分卡", str(cards) + " 张" if cards else "自动", "· 相对误差上限 5%")
        say("  ", path.name, info["model_type"], str(info["layers"]) + " 层", target)
        if info["risks"]:
            say("  检测到设备专用调用，详见 inspection.json。自定义代码不会自动执行。")
        engine.dump(job / "inspection.json", info)
        import planner

        phase("分析模型源码、依赖与修复记录")
        ctx = planner.context(path, info, cards, str(HOME / "recipes.sqlite"))
        first_plan = planner.decide(ctx, list(engine.PLANS))
        engine.dump(
            job / "migration.json",
            dict(analysis=ctx["analysis"], decisions=[first_plan]),
        )
        say("  Agent", first_plan["plan"], ui.clean(first_plan["reason"]))
        phase("[2/4] 校验权重并准备 CPU 参考")
        cache = HOME / "refs" / engine.fingerprint(path)
        if cards > 1 or info["bytes"] >= 32 * 2**30:
            cache = cache.with_name(cache.name + "-stream")
        if not (cache / "manifest.json").exists():
            tmp = job / "reference"
            tmp.mkdir()
            engine.reference(path, tmp, cards > 1)
            cache.parent.mkdir(exist_ok=True)
            if not cache.exists():
                tmp.rename(cache)
        else:
            say("  复用已缓存参考，迁移前将核对权重、分词和文件指纹。")
        phase("[3/4] 在 NPU 上运行并验收预填充和缓存解码")
        out = job / "model"
        out.mkdir()
        from argparse import Namespace

        args = Namespace(
            model=path,
            progress=phase,
            target=target,
            cards=cards,
            output=out,
            reference=cache,
            first_plan=first_plan,
            planning_context=ctx,
            gated_mlp=None,
            recipes=str(HOME / "recipes.sqlite"),
        )

        with (job / "execution.log").open("w") as log, contextlib.redirect_stdout(log):
            try:
                engine.migrate(args)
            except SystemExit:
                raise ValueError("候选方案未通过验收，输入 /report 查看")

        for name in (
            "config.json",
            "run.py",
            "plan.json",
            "verification.json",
            "requirements.lock",
        ):
            if not (out / name).is_file():
                raise ValueError("缺少导出文件 " + name)
        phase("已完成")
        report(s)
    except (Exception, KeyboardInterrupt) as e:
        phase("已中断" if isinstance(e, KeyboardInterrupt) else "未完成")
        (job / "error.txt").write_text(str(e))
        say("记录：", job)
        raise


def command(line):
    if line in ("-h", "--help", "?"):
        line = "/help"
    cmd, _, arg = line.partition(" ")
    if (
        cmd.startswith("/")
        and not cmd[1:].count("/")
        and (
            cmd[1:]
            in "clear help models agent doctor run report retry history status memory rules patches exit quit".split()
            or not Path(cmd).is_dir()
        )
    ):
        name = cmd[1:]
        if name in ("exit", "quit"):
            return False
        if name == "clear":
            if ui.tty():
                print("\033[2J\033[H", end="")
            welcome()
        elif name == "help":
            say(HELP)
        elif name == "models":
            paths = sorted(str(p) for v in models().values() for p in v)
            if paths and ui.tty():
                say(ui.paint(f"  本地模型  ·  {len(paths)}", "accent", True))
                for path in paths:
                    say(
                        "  "
                        + ui.fit(Path(path).name, min(30, ui.width() // 2))
                        + ui.paint("  " + ui.clean(str(Path(path).parent)))
                    )
            else:
                say("\n".join(paths) or "未找到模型，请输入完整目录。")
        elif name == "doctor":
            from inventory import doctor

            d = doctor()
            say("可见 NPU", d["npu"], "Python", d["python"], d["versions"])
        elif name == "history":
            files = sorted(HOME.glob("*/state.json"))[-10:]
            if not files:
                say("暂无历史任务。")
            for p in reversed(files):
                item = json.loads(p.read_text())
                say(p.parent.name, Path(item["model"]).name, item["phase"])
        elif name == "status":
            s = state()
            say(s["phase"], s["model"], s["dir"])
        elif name == "report":
            report(state(arg.strip()))
        elif name == "retry":
            s = state()
            launch(Path(s["model"]), s["target"], s.get("cards", 0))
        elif name in ("memory", "patches", "rules"):
            from experience import display

            display(name, arg)
        elif name == "agent":
            arg = arg.strip()
            if arg == "setup":
                config.setup()
            elif arg == "clear":
                config.clear()
            elif arg == "test":
                from agent import ask

                config.configuration(prompt=True)
                answer = ask(
                    ["2+2"],
                    ["4"],
                    "Return only the number answering the arithmetic question.",
                )
                if answer.strip() != "4":
                    raise ValueError("服务已响应，但没有按要求返回测试结果。")
                say(ui.paint("  ✓ 接口测试通过", "teal", True))
            elif arg:
                raise ValueError("用法：/agent [setup|test|clear]")
            say("  " + ui.paint(agent_status(), "teal", True))
            if not arg or arg == "setup":
                p = config.profile()
                address = config.endpoint(p["url"]) if p["url"] else "未配置"
                say("  接口   ", address)
                say("  协议   ", p["protocol"] if p["url"] else "未配置")
                say("  模型   ", ui.clean(p["model"]) or "未配置")
                say("  密钥   ", "已设置" if p["key"] else "未设置")
                say(
                    ui.paint(
                        "  /agent setup 配置    /agent test 测试    /agent clear 清除"
                    )
                )
        elif name == "run":
            launch(*parse(arg), requested_cards(arg))
        else:
            raise ValueError("未知命令。输入 /help 查看帮助。")
    else:
        launch(*parse(line), requested_cards(line))
    return True


def main():
    if sys.argv[1:] and sys.argv[1] in ADV:
        import engine

        return engine.main()
    if sys.argv[1:] == ["--version"]:
        return say(f"NPUShift {VERSION}")
    single = bool(sys.argv[1:])
    if not single:
        welcome()
        read = ui.reader(models, agent_status)
    while True:
        try:
            line = (" ".join(sys.argv[1:]) if single else read()).strip()
            if line and not command(line):
                return
        except BrokenPipeError:
            with open(os.devnull, "w") as null:
                os.dup2(null.fileno(), sys.stdout.fileno())
            return 0
        except EOFError:
            return
        except KeyboardInterrupt:
            if single:
                raise SystemExit(130)
            say("已取消。")
        except Exception as e:
            say(ui.paint("× 未能完成", "error", True), ui.clean(e)[:320])
            if single:
                raise SystemExit(1)
        if single:
            return 0


if __name__ == "__main__":
    sys.exit(main())
