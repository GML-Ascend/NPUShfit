# NPUShift 1.0

NPUShift 将本地 Hugging Face 因果语言模型迁移到单机一张或多张昇腾 NPU。Agent 分析模型结构、依赖和历史修复记录，制定算子适配与精度调整计划。工具在本地比较 CPU 和 NPU 的输出，导出通过验收的模型，并从导出目录离线重载复测。

| 项目 | 说明 |
| --- | --- |
| 输入 | 本地 HF 模型目录，包含 `config.json`、分词器文件和 `model.safetensors`，或带索引的 safetensors 分片。单个权重文件不足以启动迁移。 |
| 输出 | 可整体移动的 HF 模型目录，包含完整权重、分词器、适配代码、推理入口和精度报告。原始权重保持不变。 |

## 快速开始

需要 Python 3.11 或更高版本、匹配的昇腾驱动和 CANN，以及已安装 torch、torch-npu、transformers 和 safetensors 的 Python 环境。支持 Transformers 内置架构和本地 safetensors 权重。执行前确认目标卡空闲，并为 CPU FP32 参考模型预留内存，为导出副本预留至少一份权重的磁盘空间。

```bash
export NPUSHIFT_MODELS=/path/to/models
./npushift
```

在同一会话中依次输入以下命令。已配置时可直接输入迁移请求。

```text
/agent setup
/agent test
/doctor
把 Qwen3-0.6B 迁移到昇腾
/report
```

也可以直接输入本地模型目录。默认从逻辑设备 `npu:0` 开始分配。通过 `ASCEND_RT_VISIBLE_DEVICES` 选择物理设备。工具按本地名称匹配模型，不下载权重。

迁移完成后，`/report` 会显示 HF 模型目录和可直接复制的运行命令。默认输出到 `<NPUSHIFT_HOME>/<任务编号>/model/`。在同一个昇腾 Python 环境中运行以下命令，将路径替换为报告中的实际目录。

```bash
python /path/to/model/run.py "你好"
```

### 已配置后用一句话迁移

如果已保存完整配置或通过环境变量提供凭据，可以直接从终端启动。仅保存在交互会话中的配置不会传给新进程。

```bash
./npushift "把 Qwen3-0.6B 迁移到昇腾"
```

## 系统架构

[![NPUShift 架构图](docs/architecture.png)](docs/architecture.pdf)

图 1　模型迁移与精度验收。上图展示 CPU 参考推理和 NPU 推理如何使用同一组输入进行比较。下图展示误差超限后，工具如何重放异常模块、检索历史补丁并验证新的候选方案。

### 迁移计划如何执行

1. 工具读取模型配置，静态分析模型目录顶层的 Python 文件和已安装的 Transformers 模型实现。它提取模块名、导入依赖、设备调用及可改写位置，记录本地 CUDA 扩展文件的类型。
2. Agent 结合上述摘要、请求卡数、内置规则和各模块族最近的成功与失败记录，给出运行配置、适配动作、优先诊断的模块类型及理由。
3. 执行器检查动作与模型是否匹配，拒绝未知动作和额外字段。运行后，工具对照 CPU FP32 参考结果计算误差。若验证失败，工具先重放可疑模块并尝试修复，再按需将失败记录交给 Agent，在剩余配置中重新规划。
4. `/report` 展示每轮计划。`migration.json` 记录静态分析和决策，`plan.json` 中的 `applied` 记录通过验收的模型实际改动了多少个模块。

| 动作 | 执行内容 |
| --- | --- |
| `rms_fp32` | 使用 FP32 计算 RMSNorm 的归一化和权重乘法，输出转回输入精度。 |
| `gate_fp32` | 使用 FP32 计算 SiLU 激活和门控乘积。显式指定门控算子时，保留用户配置。 |
| `rewrite_scripts` | 在 `script_review/` 中生成设备调用和 FlashAttention 配置的改写副本与差异文件。原文件保持不变，副本需单独审核和测试。 |

前两项适用于未量化的 Llama、Qwen2 和 Qwen3，门控改写还要求 SiLU 激活。没有适用动作时使用原生算子。工具不会执行模型目录中的自定义 Python 文件。CUDA 扩展的表达式迁移仍由 `port-op` 单独处理。

## Agent 配置

工具不预设服务商、模型或密钥。可以通过 `NPUSHIFT_BASE_URL`、`NPUSHIFT_MODEL` 和 `NPUSHIFT_API_KEY` 配置接口。配置缺失、服务不可达或首选方案无效时，迁移停止，修复配置后重试。环境检查、生成 CPU 参考、查看报告和运行导出的模型均可离线完成。

外部请求可能包含模型结构、源码文件名、导入依赖、候选配置、误差摘要、模型函数、同类历史补丁片段及失败原因；算子迁移还可能发送 CUDA 源文件。请按项目隔离 `NPUSHIFT_HOME`，只在授权范围内启用。

输入 `/agent setup`，按提示填写 API 基础地址、协议、模型 ID 和 API Key。OpenAI 兼容接口支持以 `/v1` 结尾的基础地址，Anthropic 兼容接口可提供 Messages 地址。密钥输入不回显。切换地址后需重新输入密钥。配置不触发网络请求。

| 命令 | 用途 |
| --- | --- |
| `/agent` | 查看接口、模型和密钥是否已设置 |
| `/agent setup` | 配置当前会话，选择是否保存 |
| `/agent test` | 发出一次合成算术请求，检查服务返回结果 |
| `/agent clear` | 确认后清除本机配置和当前会话配置，环境变量仍生效 |

交互模式默认只在当前会话使用配置。也可以只保存接口、协议和模型，或明确选择把密钥一起以明文保存到 `~/.config/npushift/agent.json`，文件权限为 600。配置目录遵循 XDG_CONFIG_HOME。共用系统账号时请勿保存密钥。环境变量可覆盖已保存的配置，向导新输入的值在当前会话优先。

### 配置与重试

| 情况 | 处理方式 |
| --- | --- |
| 首次使用或更换接口 | 运行 `/agent setup`，再用 `/agent test` 检查连接。测试只发送合成算术问题。 |
| 批处理或非交互环境 | 设置 `NPUSHIFT_BASE_URL`、`NPUSHIFT_PROTOCOL`（`openai` 或 `anthropic`）、`NPUSHIFT_MODEL` 和 `NPUSHIFT_API_KEY`。通过环境注入密钥，避免写入脚本。 |
| 配置检查未通过 | 此时尚未创建任务。修正配置后重新输入原迁移请求。 |
| 已创建任务后中断 | 用 `/status` 确认最近任务，再用 `/retry` 按原模型和设备重新运行。可复用已校验的参考缓存。 |

## 多卡迁移与导出

### 单机多卡

需要安装 `accelerate`。先用 `ASCEND_RT_VISIBLE_DEVICES` 限定分配给当前任务的空闲物理卡。以下示例假设已分配物理卡 0 和 1。工具在进程内使用逻辑编号。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
./npushift "用2张卡迁移 Qwen3-1.7B，误差控制在5%以内"
./npushift /report
```

省略卡数时，工具优先尝试单卡，容量不足时按逻辑编号依次增加卡数。每卡按当前空闲显存的 85% 估算权重预算。首卡容纳嵌入层、末端归一化和输出头，连续的 Transformer 层按预算分配。实际峰值还受激活、KV Cache 和运行时影响。

- 分层路径面向未量化的 Llama、Qwen2、Qwen3 和 Mistral 密集模型。最少需要一张卡能放下完整的一层。目前不支持跨节点、张量并行、专家并行或 MXFP4 权重。
- 一句话指定多卡或权重文件合计达到 32 GiB 时，CPU FP32 参考逐层加载并释放参数。8 条输入共执行 32 次前向，每次重新读取权重，首次验证可能受磁盘带宽限制。后续任务可复用参考缓存。
- 流式参考记录第一条输入预填充时的层输出。`verification.json` 的 `attempts[].layer_errors` 和 `first_above_5pct` 提供逐层相对误差和首个超过 5% 的层号，从 0 开始。局部误差用于诊断。
- 分卡方案保存在 `plan.json` 的 `device_map`。使用导出的 `run.py` 可复用该方案，移动目录后须提供对应数量及容量的可见卡。

### 指定输出目录

需要自行命名输出目录或复用参考结果时，可以分两步执行。请使用两个新的输出目录。`reference` 可离线运行，`migrate` 需要 Agent 配置。

```bash
MODEL=/path/to/models/Qwen3-0.6B
./npushift reference "$MODEL" --output ./ref
./npushift migrate "$MODEL" --reference ./ref --output ./Qwen3-0.6B-NPU
python ./Qwen3-0.6B-NPU/run.py "你好"
```

| 导出文件 | 用途 |
| --- | --- |
| `config.json`、`modeling_npushift_*.py` | 通过 `auto_map` 加载经过验证的模型实现 |
| `*.safetensors`、分片索引（如有）、分词器文件 | 支持脱离原始模型目录离线加载 |
| `run.py`、`plan.json` | 运行推理，查看选用的精度和注意力实现 |
| `environment.json`、`requirements.lock` | 核对验证环境和核心依赖版本 |
| `verification.json` | 查看候选结果及导出后的重载复测结果 |

多卡分步运行时，在 `reference` 命令后追加 `--stream`，在 `migrate` 命令后追加 `--cards 2`。

## 加载导出的 HF 模型

交互模式输出在任务下的 `model/`，高级命令 `migrate --output` 指定的目录本身就是 HF 模型目录。每次成功导出都会复制一份权重，保留原始 safetensors 文件内容与分片布局，逐文件核对 SHA-256。需要相应的额外磁盘空间。目录可以整体移动，运行时仍需匹配的 Transformers、torch_npu 和 CANN。旧任务不会自动补齐权重。

```python
import json
from pathlib import Path
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "./Qwen3-0.6B-NPU"
plan = json.loads((Path(path) / "plan.json").read_text())
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = (
    AutoModelForCausalLM.from_pretrained(
        path,
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
        device_map=plan.get("device_map") or {"": plan["device"]},
    )
    .eval()
)
inputs = tokenizer("你好", return_tensors="pt").to(model.device)
tokens = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tokenizer.decode(tokens[0], skip_special_tokens=True))
```

`trust_remote_code=True` 允许执行目录内的模型代码。只加载可信目录，先检查 `modeling_npushift_*.py`。此文件封装通过验收的运行精度、Attention 选项和必要的算子或模块修改。手动覆盖精度会改变验证条件。查看 `verification.json` 中的 `reload` 了解导出后的复测结果。

## 交互命令

直接运行 `./npushift`。输入 `/` 展开命令菜单，方向键选择，Tab 补全，回车执行。输入 `/run ` 后可补全本地模型。按 ↑ 浏览本次会话输入，Ctrl+C 取消当前输入或中断任务。输入历史不写入磁盘。

增强交互依赖可通过 `python -m pip install -r requirements-ui.txt` 安装。无依赖时使用基础输入。设置 `NO_COLOR=1` 使用纯文本。

| 命令 | 用途 |
| --- | --- |
| `/models`、`/doctor` | 列出本地候选模型、检查可见设备和依赖 |
| `/run 模型名`、`/retry` | 启动迁移、使用最近一次的模型和设备重新运行 |
| `/status`、`/history` | 查看最近任务状态、最近十次记录 |
| `/report [任务编号]` | 查看精度和输出目录，省略编号时显示最近任务 |
| `/clear`、`/help`、`/exit` | 清屏返回首页、查看帮助、退出 |

## 精度验收

基础运行配置包括 eager BF16、eager FP32 和 SDPA BF16。对八条固定输入使用相同的 token，保留末尾三个 token 逐步检查 KV Cache 解码。预填充和解码分别计算全体位置的 logits 相对 L2 误差。两个阶段分别按 5% 的阈值验收。输出缺失、形状不匹配或包含 NaN、Inf 时，验收失败。

| 指标 | 阈值 |
| --- | --- |
| 平均 logits 余弦相似度 | 低于 0.999 时告警 |
| 相对 L2 误差 | ≤ 5%，含边界 |
| Top-1 一致率 | 低于 99% 时告警 |

导出后，工具从新目录离线重载模型，再用八条主测试输入复测。可在 `/report` 中确认“HF 离线重载 通过”。

### 实测示例

在单张昇腾 NPU 上，模拟 Agent 为 Qwen3-0.6B 下发 `eager-bf16` 和两项适配动作。执行器修改了 113 个 RMSNorm 模块和 28 个门控 MLP 模块。导出后离线重载得到以下结果。

| 阶段 | 比较位置数 | 平均余弦相似度 | 相对 L2 误差 | Top-1 一致率 |
| --- | ---: | ---: | ---: | ---: |
| 预填充 | 149 | 0.999837 | 1.915% | 99.33% |
| 缓存解码 | 24 | 0.999864 | 1.648% | 100.00% |

额外两条选型样本的预填充和解码相对误差为 1.514% 和 1.403%。Top-1 一致率分别为 8/9 和 5/6，触发告警。此次测试验证了计划执行和模型重载，未评估外部模型的自主规划质量。

双卡测试覆盖分层推理和离线重载。两个模型均采用 eager BF16，每卡运行 14 层。该组测试未调用外部 Agent。Qwen3-0.6B 的流式 CPU 参考与整模型 CPU 参考逐项比较，最大绝对差为 0。

| 模型 | 权重分片数 | 预填充相对误差 | 解码相对误差 | 离线重载 |
| --- | ---: | ---: | ---: | --- |
| Qwen3-0.6B | 1 | 2.119% | 1.775% | 通过 |
| Qwen3-1.7B | 2 | 3.623% | 1.246% | 通过 |

尚未用 70B 或数百 B 规模的真实权重完成端到端验证。

解码时两端逐步输入相同的固定 token。上述结果衡量这些位置上的跨设备数值一致性，不能推断自由生成文本完全相同，也不能替代下游任务评测。

## 配置与高级功能

- `NPUSHIFT_HOME` 指定任务、参考缓存和 SQLite 经验库目录，默认使用 `~/.local/share/npushift`。`NPUSHIFT_MODELS` 支持冒号分隔的多个模型根目录。启动脚本可读取本地可信的 `runtime.env`，请勿提交机器配置或密钥。
- 迁移失败时可在本地重放可疑模块并尝试受限修复，使用 CPU FP32 参考，分层模式按需加载。附加两条样本参与选型。无法保证自动修复任意自定义模型。
- `rewrite` 为独立 Python 脚本生成设备与 Attention 配置改写，需自行审核差异。`port-op` 仅处理可静态解析的双输入单输出逐元素算子，需要提供至少两组独立的 safetensors 参考数据，每组包含同前缀的 `.x`、`.y` 和 `.out`。用 `./npushift port-op --help` 查看参数。

## 本地迁移经验

- `/memory` 或 `/memory stats` 统计当前经验库，分母为实际记录的候选复测次数。用 `/memory search RMSNorm` 检索最近 20 条匹配的成功与失败记录。
- `/patches [关键词]` 显示已验证的模型补丁和成功计数。`/rules` 查看内置规则与从单处源码变化提取的候选。两个不同源码签名验证相同改动后标记为已复验；不等同于跨模型泛化。
- 主验证失败后自动尝试重放。先匹配原始源码签名，再匹配归一化后的函数结构，再试内置修复。候选每次都要重新通过局部和模型级验证，失败回滚并记入事件表。内置规则文件不自动改写。
- 修复 Agent 可见同类成功与失败摘要，并可只读请求 search_rules、search_patches 和 search_failures。查询限定当前模块族，每次最多三条案例。算子表达式另表保存，按入口和 CUDA 源码精确匹配。

## 开发与测试

```bash
PYTHONPATH=src python -m unittest discover -s tests
python build.py
python dist/npushift.pyz --version
```

可选的 `bash bootstrap.sh` 创建继承当前 Python 环境依赖的虚拟环境并安装命令行入口。源码位于 `src/`，回归测试位于 `tests/`。许可证为 Apache-2.0。
