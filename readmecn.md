# ClinMAIA

**面向母胎医学纵向临床决策支持的通用多模态智能体。**

本仓库提供 ClinMAIA 论文配套的模型训练、推理与评估代码。Python 分发包名称为 `ClinMAIA`，实现包与命令入口为 `clinmaia`，环境变量前缀为 `CLINMAIA_*`。

[English README](README.md)

## 研究概述

ClinMAIA 整合临床文本、影像、生理时间序列和遗传证据，覆盖妊娠、分娩及新生儿早期照护。论文中的系统由临床规划器、四个专科智能体（母体医学、胎儿医学、普通产科、新生儿科）、四个共享模态智能体（文本、影像、时间序列、遗传）及多学科会诊（MDT）智能体组成。专科评估与检索知识共同支持 MDT 决策，持久化病例状态记录不同临床时间点的证据与判断。任务模型主要基于 Qwen3.5-9B，通过 LoRA 进行适配。

论文报告：

- 十个开发中心提供 **1,630 万条记录**，来源人群包括 1,934,338 名孕妇及 616,014 名胎儿或新生儿。
- 评估覆盖五个领域的 **34 项临床任务**，另在五个独立中心开展外部验证。
- 八个中心的 **240 名临床医生**参与有 AI 辅助和无 AI 辅助的交叉研究。
- 妊娠期糖尿病识别的内部验证 AUROC 为 **0.945**；AI 辅助使八项主要二分类结局中的六项改善 **3.1–23.2 个百分点**，六项任务的判读时间减少 **3.4–41.9%**。

以上数值概括论文报告的结果。医生研究的主要分类指标为七项不良结局的敏感度和 VBAC 的准确率，各任务队列规模及估计值见补充材料。

| 临床领域 | 论文任务编号 | 任务数 | 示例 |
| --- | --- | ---: | --- |
| 母体健康与妊娠风险 | M1-01–M1-07 | 7 | 妊娠期糖尿病、高血压疾病、自发性早产 |
| 胎儿影像与产前遗传 | M2-01–M2-09 | 9 | 超声、MRI 报告、NIPT、CMA/CNV-seq、WES |
| 胎儿生长与监测 | M3-01–M3-04 | 4 | 羊水、胎儿生长、脐动脉多普勒 |
| 产时与产后照护 | M4-01–M4-07 | 7 | 分娩方式、VBAC、胎监、酸血症、出血 |
| 新生儿评估与结局 | M5-01–M5-07 | 7 | Apgar、窒息、通气、胆红素、新生儿并发症 |

完整任务定义见补充表 S2，输入边界及模型配置见 S33–S37，训练和评估方法见补充方法 7–11。

## 仓库范围与目录

当前代码提供模型与数据组件、LoRA 训练、CTG 与 Apgar 模型、pH 和时间序列模型、文本生成与评分、协议评估、bootstrap 汇总和结果绘图，同时包含临床提示词、词表和输出约定。

论文描述完整临床智能体系统，本次代码交付覆盖其中的模型训练与评估组件。共享任务 LoRA 配置使用 Qwen3.5-9B 进行结构化生成；CTG、pH 和 Moirai 模块提供专门的开发模型与数值分析。

```text
src/clinmaia/
  clinical/          临床协议、提示词、词表与输出格式
  data/              已审核数据读取、验证、清单和归档目录
    builders/        已审核 JSONL 转换、媒体复制与 WebDataset 导出
  models/            模型加载、分词器、视觉适配与窒息规则
  training/          LoRA、自适应批处理、pH 和时间序列训练
  ctg/               胎监、多实例学习与 Apgar 模型
  text/              文本训练、生成、评分与纵向评估
  evaluation/        推理、指标、bootstrap 与结果导出
  analysis/          结果读取与绘图
scripts/             评估、训练、服务和发布入口
cfg/                 数据、训练、服务和发布配置模板
examples/            合成输入、预测与评分样例
third_party/         精简 uni2ts 核心及第三方来源说明
```

## 安装

使用 Python **3.13** 和 [uv](https://docs.astral.sh/uv/)，从仓库根目录执行：

```bash
uv sync --locked
uv run --no-sync clinmaia --version
uv run --no-sync clinmaia --list-commands
```

更新已有工作目录后，先运行一次 `uv sync --locked` 刷新安装的 `clinmaia` 命令，再使用 `--no-sync`。

按需安装可选依赖：

```bash
uv sync --locked --extra eval        # vLLM 推理和服务；vLLM 限 Linux
uv sync --locked --extra timeseries  # Moirai 依赖
uv sync --locked --extra server      # 文本 MCP 服务
uv sync --locked --extra all         # 上述全部运行时扩展
uv sync --locked --group training    # Linux CUDA 训练扩展
```

需要多个组件时可组合参数，例如 `uv sync --locked --extra eval --group training`。`all` 不包含 `training` 依赖组；Ruff 等开发工具默认安装。

所有组件共用根目录 `pyproject.toml` 和 `uv.lock`。环境固定 PyTorch 2.11.0 与 Transformers 5.12.1；Linux 和 Windows 的 PyTorch wheel 使用 CUDA 13.0 源。GPU 工作流需要兼容的硬件和驱动，CUDA 扩展还需要匹配的工具链与编译器。具体资源需求取决于模型、上下文长度、媒体和批处理配置。Moirai 使用仓库内的 [uni2ts 核心](third_party/README.md)，并需显式提供本地基座 checkpoint。

若 `UV_DEFAULT_INDEX` 覆盖项目配置的 HTTPS 源，可使用 `env -u UV_DEFAULT_INDEX uv sync --locked`。

## 快速开始

先查看接口，再配置本地模型和已审核数据：

```bash
uv run --no-sync clinmaia --help
uv run --no-sync clinmaia train.lora --help
uv run --no-sync clinmaia train.adaptive-lora --help
uv run --no-sync clinmaia text --help
uv run --no-sync clinmaia eval.general-obstetrics --help
```

仅使用合成评分和预测数据的指标演示：

```bash
uv run --no-sync clinmaia text demo --out outputs/examples/demo_metrics.json
```

该命令读取 [examples/text/](examples/text/)，输出二分类、多标签与纵向指标，无需加载模型权重。[VBAC 请求](examples/inference_input.synthetic.json)和[手工响应](examples/output.synthetic.json)用于展示推理接口。`examples/` 内全部为合成样例。

### 训练

[训练配置说明](cfg/training/README.md)提供启动方式和必要路径：

| 配置文件 | 命令 | 用途 |
| --- | --- | --- |
| `cfg/training/general_obstetrics_lora.yaml` | `train.lora` | 普通产科监督微调 |
| `cfg/training/joint_lora_initial.yaml` | `train.adaptive-lora` | 共享任务 LoRA 初始训练 |
| `cfg/training/joint_lora_resume.yaml` | `train.adaptive-lora` | 从完整 checkpoint 恢复共享任务训练 |
| `cfg/training/m503_lora.yaml` | `train.adaptive-lora` | 新生儿专科任务 M5-03 |

运行前替换模型、数据集、清单、采样计划和缓存占位路径。自适应训练配置读取 `CLINMAIA_MODEL_PATH`，以及 `CLINMAIA_STAGE_DATA_ROOT` 或 `CLINMAIA_M503_DATA_ROOT`。启动器中需明确设置可见 GPU 和进程数。补充表 S36 记录论文各智能体的训练设置；仓库模板和其他模型命令需配置各自的运行参数及来源记录。

外部已审核训练数据的根目录通过 `CLINMAIA_TRAINING_ROOT` 指向现有存储位置；Agent SFT 还支持用 `CLINMAIA_READONLY_TRAINING_ROOT` 指定只读挂载。`train.check-data --training-root` 可显式传入根目录。仓库内的数据集沿用其文档指定位置。

### 推理与评估

[评估说明](src/clinmaia/evaluation/README.md)涵盖输入验证、推理、保护标签评分及结果导出。普通产科推理使用 OpenAI 兼容模型服务；[服务环境模板](cfg/serving/general_obstetrics.env.example)用于配置基座、适配器、GPU 和媒体根目录。

无需连接模型服务即可检查已准备数据。将 `/path/to/reviewed_dataset` 替换为本地数据目录，并选择新的输出目录：

```bash
uv run --no-sync clinmaia eval.general-obstetrics \
  --root /path/to/reviewed_dataset --split val \
  --output outputs/input_audit --validate-only
```

该操作核对输入消息、身份、清单数量与媒体，并写出 `INPUT_AUDIT.json`。推理仅发送 system/user 消息，参考标签单独提供给评分程序。结果审计核对预测身份、队列成员、来源行、单位、预测时间、标签与信息泄漏。

## 数据与复现约定

医院数据库连接、中心导入和来源抽取不在本包范围内。训练和评估使用符合[数据约定](src/clinmaia/data/readmecn.md)的已审核数据。真实病例、媒体、模型权重、凭据和内部运行结果不随代码交付。论文说明，去标识临床数据的访问请求需提交给通讯作者，并由参与机构审核。

- 保留患者、妊娠、住院、检查和母婴关联，记录来源行、字段、单位与时间。
- 预测输入仅包含任务时间点可用的证据；未来结局和参考标签不得进入推理输入，缺失信息需明确保留。
- 固定评估队列；测试、人工验证和外部验证队列不得用于选择提示词、阈值、checkpoint、参数或队列成员。
- CTG 工作流需要已准备记录和特征数组，信号模型还需要信号数组。pH 外部专家与模型要求见 [assets.py](src/clinmaia/training/ph/assets.py)。
- 时间序列工作流需要来源行 sidecar、拟合集清单及配套缓存和标签清单。
- 文本训练记录包含 `instruction`、`input`、`output`。推理使用纯输入记录，必须提供唯一整数或非空字符串 `idx` 或 `original_idx`，可选 `frozen_idx`。评估通过 `--references` 读取标签并核对任务、身份和顺序。

默认普通产科协议 `s3_general_obstetrics_protocol_en_v3` 按补充表 S2、方法 9.3，将前置胎盘术中大量出血定义为 **>=1000 mL**。已审核参考记录绑定目标、人群和术前输入边界；显式选择的历史 `en_v2` 协议保留 **严格 >1000 mL**。每份数据集记录各自的协议 ID、目标字段及参考来源。

指标分母与解析策略按任务确定。文本 Task-8 生成指标使用成功解析病例，并单列失败；三任务评分使用全队列分母并计入失败。候选答案分数不是校准概率。论文的模型评估置信区间使用 1,000 次非参数 bootstrap，重采样应遵循任务的独立评估单位。

复现论文结果时，使用对应的获批数据、已选 checkpoint、记录的提示词、解码设置和冻结评估配置。补充表 S37 列出了运行来源记录字段。

新生成的提示词、词表和输出标识统一使用 `clinmaia` 命名空间。十二任务读取器保留输入声明的 schema 标识，并按版本识别支持的 `v1` 与 `en-v2` 格式。已有数据清单和 checkpoint 保留原有来源记录。

## 代码交付

使用维护中的发布入口创建新的交付包：

```bash
uv run --no-sync python -m scripts.release.package_paper_code --output outputs/release/new_bundle
```

[发布白名单](cfg/release/paper_code_bundle.json)决定交付内容，包含代码、配置和合成样例。第三方来源与许可见 [third_party/](third_party/README.md)。
