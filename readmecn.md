# ClinMAIA

**面向母胎医学纵向临床决策支持的通用多模态智能体。**

ClinMAIA 论文配套代码，覆盖多智能体多学科会诊（MDT）运行时、图增强知识检索、统一多模态推理路由、模型训练与评估。

[English README](README.md) · [医生交叉研究 R 分析模块](clinician_evaluation/README.md)

## 研究概述

ClinMAIA 整合临床文本、影像、生理时间序列和遗传证据，覆盖妊娠、分娩及新生儿早期照护。论文系统包含证据处理器、带确定性护栏的临床规划器、四个专科智能体（母体医学、胎儿医学、普通产科、新生儿科）、四个共享模态智能体（文本、影像、时间序列、遗传）、图增强知识检索模块（HippoRAG 个性化 PageRank）以及多学科会诊（MDT）智能体（含声明对齐、单轮受限反思、确定性冲突裁决、共识矩阵与人工复核门控）。持久化病例状态记录连续临床时间点的证据与决策。任务模型主要基于 Qwen3.5-9B，通过 LoRA 进行适配。

论文报告：

- 十个开发中心的**来源人群共 2,550,352 名参与者**（**1,934,338** 名孕妇及 **616,014** 名胎儿或新生儿）；经筛选后的**内部开发数据集**包含 **16,324,946 条记录（1,630 万条）**，覆盖 **722,102** 名孕妇及 **209,390** 名新生儿。
- 评估覆盖五个领域的 **34 项临床任务**，另在**五个独立中心**开展外部验证（**95,283** 名孕妇、**12,050** 名胎儿或新生儿及 **760 万条**记录）。
- 八个中心的 **240 名临床医生**参与有 AI 辅助和无 AI 辅助的交叉研究。
- 妊娠期糖尿病识别的内部验证 AUROC 为 **0.945**；AI 辅助使八项主要二分类结局中的六项改善 **3.1–23.2 个百分点**，六项任务的判读时间减少 **3.4–41.9%**。

医生研究的主要分类指标为七项不良结局的敏感度和 VBAC 的准确率，各任务队列规模及估计值见补充材料。

| 临床领域 | 论文任务编号 | 任务数 | 示例 |
| --- | --- | ---: | --- |
| 母体健康与妊娠风险 | M1-01–M1-07 | 7 | 妊娠期糖尿病、高血压疾病、自发性早产 |
| 胎儿影像与产前遗传 | M2-01–M2-09 | 9 | 超声、MRI 报告、NIPT、CMA/CNV-seq、WES |
| 胎儿生长与监测 | M3-01–M3-04 | 4 | 羊水、胎儿生长、脐动脉多普勒 |
| 产时与产后照护 | M4-01–M4-07 | 7 | 分娩方式、VBAC、胎监、酸血症、出血 |
| 新生儿评估与结局 | M5-01–M5-07 | 7 | Apgar、窒息、通气、胆红素、新生儿并发症 |

完整任务定义见补充表 S2，输入边界及模型配置见 S33–S37，训练和评估方法见补充方法 7–11。

## 代码结构

```text
src/clinmaia/
  agent/             证据处理器、临床规划器及护栏、四专科智能体、MDT 声明对齐、
                     单轮反思、冲突裁决、共识矩阵、纵向状态更新与人工复核门控
  rag/               HippoRAG 个性化 PageRank 检索（3,000 字符分块加单句重叠、
                     余弦 0.8 同义边、top-5 事实链接、beta=0.05、alpha=0.5、top-3 段落）
  inference/         统一模态推理服务（文本、影像/CV 13 项任务含超声/MRI/胸片、
                     时间序列与遗传分发器）
  clinical/          临床协议、提示词、词表与输出格式
  data/              已审核数据读取、验证、清单和归档目录
    builders/        已审核 JSONL 转换、媒体复制与 WebDataset 导出
  models/            模型加载、分词器、视觉适配与窒息规则
  training/          LoRA、自适应批处理、pH 和时间序列训练
  ctg/               胎监、多实例学习与 Apgar 模型
  text/              文本训练、生成、评分与纵向评估
  evaluation/        推理、指标、bootstrap 与结果导出
  analysis/          结果读取与绘图
clinician_evaluation/ R 4.4.1 分析，生成图 5、补充表 S4–S32 和补充图 S15–S17
scripts/             评估、训练和服务入口
cfg/                 数据、训练、服务和示例配置模板
examples/            合成 MDT、推理、文本预测与评分样例
third_party/         精简 uni2ts 核心及第三方来源说明
```

### 仓库范围说明

- **本仓库包含：** 完整多智能体 MDT 运行时（`agent/`）、HippoRAG PPR 知识检索（`rag/`）、四模态统一推理路由（`inference/`）、七项专科预测工具、临床协议与提示词（`clinical/`），以及共享时间序列 LoRA、文本任务、普通产科、新生儿专科任务 M5-03 和补充 CTG/pH/Moirai 开发基线的训练与评估流程。
- **不在本仓库内：** 影像、遗传、母体医学与胎儿医学智能体的独立 LoRA 训练脚本、外部 `genediag` 遗传运行时与 SQLite 知识库（本地具备时可通过 `CLINMAIA_GENEDIAG_RUNTIME_ROOT` 挂载）。

## 医生交叉研究分析

[人机对比分析模块](clinician_evaluation/README.md)使用 **R 4.4.1** 生成图 5a–i、补充图 S15–S17 和补充表 S4–S32，可独立于 Python 环境运行。公开示例在本地生成合成记录。复算论文结果需要获得[四份研究输入文件](clinician_evaluation/docs/input_schema.md)的访问授权。

如需按锁定版本运行快速示例，请在仓库根目录执行以下命令。

```bash
(
  cd clinician_evaluation || exit 1
  Rscript scripts/install.R --locked &&
  Rscript scripts/install.R --check &&
  Rscript run.R demo &&
  Rscript tests/check_demo.R outputs/demo
)
```

[模块说明](clinician_evaluation/README.md)还提供常规安装、完整示例、模型诊断和代码引用方法。

## 系统要求与安装

### 系统要求

- **操作系统：** Linux（x86_64，主力环境；`vllm` 与 CUDA 训练扩展需 Linux）。Python 离线评测/智能体工具及 `clinician_evaluation/`（R 模块）亦可在 macOS 和 Windows 上运行。
- **软件依赖：** Python **3.13** 与 [uv](https://docs.astral.sh/uv/)（精确锁定版本见 [pyproject.toml](pyproject.toml) 与 [uv.lock](uv.lock)，含 `torch==2.11.0`、`transformers==5.12.1`、`accelerate==1.13.0`、`peft==0.19.1`、`vllm==0.20.0`）；医生交叉研究模块需 **R 4.4.1** 及 [clinician_evaluation/renv.lock](clinician_evaluation/renv.lock) 中锁定的 52 个 R 包。
- **已验证测试环境：** Ubuntu 22.04.5 LTS（Linux x86_64）、Python 3.13.13、CUDA 13.0、PyTorch 2.11.0+cu130、Transformers 5.12.1、PEFT 0.19.1 及 R 4.4.1。
- **硬件要求：**
  - *普通桌面电脑（仅需 CPU，无需 GPU）：* 可直接运行离线合成样例（`agent.run --dry-run`、`text demo`）、指标评估、RAG 切分及完整的 `clinician_evaluation/` R 统计分析模块。
  - *非标准硬件（NVIDIA CUDA GPU）：* 仅在运行 Qwen3.5-9B vLLM 推理服务（`--extra eval`）、多模态 LoRA 推理与模型训练（`--group training`）时需要（多卡训练配置见 [cfg/training/README.md](cfg/training/README.md)）。

### 安装

`uv.lock` 默认绑定官方 PyPI 源；如需通过 `UV_DEFAULT_INDEX` 使用自定义镜像源，请将命令中的 `--locked` 替换为 `--frozen`（或省略 `--locked`）。在普通宽带桌面机上执行 `uv sync --locked` 的典型安装耗时约为 **2–5 分钟**（若从源码编译 `--group training` 中的可选 CUDA 扩展则耗时更长）。从仓库根目录执行：

```bash
uv sync --locked
uv run --no-sync clinmaia --version
uv run --no-sync clinmaia --list-commands
```

更新已有工作目录后，先运行一次 `uv sync --locked` 刷新安装的 `clinmaia` 命令，再使用 `--no-sync`。

按需安装可选依赖：

```bash
uv sync --locked --extra agent       # MDT 编排器、规划器、命令行运行器与 FastAPI 服务
uv sync --locked --extra rag         # HippoRAG PPR 图检索与服务
uv sync --locked --extra imaging     # CV/影像推理所需的 DICOM、OpenCV 与 PDF 组件
uv sync --locked --extra eval        # vLLM 推理和服务；vLLM 限 Linux
uv sync --locked --extra timeseries  # Moirai 依赖
uv sync --locked --extra server      # 文本 MCP 服务
uv sync --locked --extra all         # 上述全部运行时扩展（eval、timeseries、server、agent、rag、imaging）
uv sync --locked --group training    # Linux CUDA 训练扩展
```

需要多个组件时可组合参数，例如 `uv sync --locked --extra eval --group training`。`all` 不包含 `training` 依赖组；代码检查与类型检查工具默认安装。

所有组件共用根目录 `pyproject.toml` 和 `uv.lock`。环境固定 PyTorch 2.11.0 与 Transformers 5.12.1；Linux 和 Windows 的 PyTorch wheel 使用 CUDA 13.0 源。GPU 工作流需要兼容的硬件和驱动，CUDA 扩展还需要匹配的工具链与编译器。具体资源需求取决于模型、上下文长度、媒体和批处理配置。Moirai 使用仓库内的 [uni2ts 核心](third_party/README.md)，并需显式提供本地基座 checkpoint。

## 快速开始

查看可用命令及参数：

```bash
uv run --no-sync clinmaia --help
uv run --no-sync clinmaia agent.run --help
uv run --no-sync clinmaia agent.serve --help
uv run --no-sync clinmaia rag.serve --help
uv run --no-sync clinmaia rag.chunk --help
uv run --no-sync clinmaia rag.index --help
uv run --no-sync clinmaia rag.retrieve --help
uv run --no-sync clinmaia inference.serve --help
uv run --no-sync clinmaia train.lora --help
uv run --no-sync clinmaia train.adaptive-lora --help
uv run --no-sync clinmaia text --help
uv run --no-sync clinmaia eval.general-obstetrics --help
```

### 离线合成样例快速体验（Demo）

以下两个离线演示均可在普通 CPU 桌面机上运行，无需 GPU 或模型权重：

1. 先安装 `agent` 扩展依赖，再在合成母胎病例上离线运行 MDT 证据处理器与临床规划器确定性护栏（无需连接大模型服务）：

```bash
uv sync --locked --extra agent
uv run --no-sync clinmaia agent.run --input examples/mdt/demo_case.synthetic.json --dry-run
```

- **预期运行耗时：** 普通桌面机 `< 2 秒`（Linux CPU 实测约 0.4 秒）。
- **预期输出：** 标准输出 JSON，包含 `"mode": "dry_run"`、`"case_id": "demo_mfm_001"`、`"case_phase": "mixed"`、`"evidence_count": 14`、8 类 `available_evidence_types`，以及覆盖全部四个专科（`maternal_medicine`、`fetal_medicine`、`general_obstetrics`、`neonatology`）的确定性 `guardrail_selected_agents`。

2. 使用合成样例计算二分类、多标签与纵向文本指标，无需加载模型权重：

```bash
uv run --no-sync clinmaia text demo --out outputs/examples/demo_metrics.json
```

- **预期运行耗时：** 普通桌面机 `< 5 秒`（Linux CPU 实测约 1.5 秒）。
- **预期输出：** 标准输出并写入 `outputs/examples/demo_metrics.json`，包含 `"data_type": "synthetic_examples"`、二分类指标（`n=8`、`auroc=0.8125`、`auprc=0.8542`）、多标签 `M5-05`（`macro_f1=0.8730`）与 `M5-06`（`macro_f1=0.9167`）指标，以及纵向 `continuous` 时间点结果（`early` AUROC `0.8125` → `late` AUROC `1.0`）。

医生交叉研究 R 模块的快速示例（预计耗时 `10–20 秒`，输出 10 张 CSV 表格、1 份 Excel 工作簿及 2 份 PDF 图表并由 `check_demo.R` 校验）见上文[医生交叉研究分析](#医生交叉研究分析)。

[examples/](examples/README.md) 内全部为合成样例，包括 [examples/mdt/demo_case.synthetic.json](examples/mdt/demo_case.synthetic.json)、[examples/text/](examples/text/)、[examples/inference_input.synthetic.json](examples/inference_input.synthetic.json) 与 [examples/output.synthetic.json](examples/output.synthetic.json)。

### 多智能体 MDT、RAG 与模态服务

参考 [cfg/serving/mdt_system.env.example](cfg/serving/mdt_system.env.example) 配置本地模型、LoRA 适配器、语料目录（`CLINMAIA_RAG_CORPUS_DIR`）与端点路径，按需启动以下服务：

- 四专科 vLLM 服务：`scripts/serving/serve_four_specialties.sh` 在 `:28086`（`MDT_PREDICTION_VLLM_BASE_URL`）提供四个专科 LoRA（`maternal-medicine-specialist`、`fetal-medicine-specialist`、`general-obstetrics-specialist`、`neonatology-specialist`），与 `:28082` 上的基座 LLM 服务独立（详见 [cfg/README.md](cfg/README.md)）。
- 统一模态推理服务：`uv run --no-sync clinmaia inference.serve`（文本、影像/CV 13 项任务、时间序列与遗传分发器；读取本地 CV 影像文件时需配置 `CLINMAIA_ALLOWED_MEDIA_ROOT`）。
- HippoRAG 语料分块、离线图索引、命令行检索与检索服务：`clinmaia rag.chunk`、`clinmaia rag.index`、`clinmaia rag.retrieve` 与 `clinmaia rag.serve`（读取 `CLINMAIA_RAG_CORPUS_DIR`）。
- MDT 编排服务与命令行运行器（支持通过 `--prior-state` 或 `POST /mdt/update` 执行纵向病例更新）：`clinmaia agent.serve` 与 `clinmaia agent.run`。

所有 FastAPI 服务默认仅绑定 `127.0.0.1`；若需绑定非回环地址，必须设置 `CLINMAIA_AGENT_API_KEY` 或 `CLINMAIA_INFERENCE_API_KEY`。

### 训练

[训练配置说明](cfg/training/README.md)提供启动方式和必要路径：

| 配置文件 | 命令 | 用途 |
| --- | --- | --- |
| `cfg/training/general_obstetrics_lora.yaml` | `train.lora` | 普通产科监督微调 |
| `cfg/training/joint_lora_initial.yaml` | `train.adaptive-lora` | 共享任务 LoRA 初始训练 |
| `cfg/training/joint_lora_resume.yaml` | `train.adaptive-lora` | 从完整 checkpoint 恢复共享任务训练 |
| `cfg/training/m503_lora.yaml` | `train.adaptive-lora` | 新生儿专科任务 M5-03 |

运行前替换模型、数据集、清单、采样计划和缓存占位路径。自适应训练配置读取 `CLINMAIA_MODEL_PATH`，以及 `CLINMAIA_STAGE_DATA_ROOT` 或 `CLINMAIA_M503_DATA_ROOT`。启动器中需明确设置可见 GPU 和进程数。补充表 S36 记录论文各智能体的训练设置；仓库模板以及补充 CTG、pH 与 Moirai 开发模型命令需配置各自的运行参数及来源记录。

在训练配置中设置数据路径。运行 `train.check-data` 时，通过 `--training-root` 或 `CLINMAIA_TRAINING_ROOT` 指定数据根目录。

### 推理与评估

[评估说明](src/clinmaia/evaluation/README.md)介绍输入验证、推理、参考标签评分及结果导出。普通产科推理使用 OpenAI 兼容模型服务；[服务环境模板](cfg/serving/general_obstetrics.env.example)用于配置基座、适配器、GPU 和媒体根目录。

无需连接模型服务即可检查已准备数据。将 `/path/to/reviewed_dataset` 替换为本地数据目录，并选择新的输出目录：

```bash
uv run --no-sync clinmaia eval.general-obstetrics \
  --root /path/to/reviewed_dataset --split val \
  --output outputs/input_audit --validate-only
```

该操作核对输入消息、身份、清单数量与媒体，并写出 `INPUT_AUDIT.json`。推理仅发送 system/user 消息，参考标签单独提供给评分程序。结果审计核对预测身份、队列成员、来源行、单位、预测时间、标签与信息泄漏。

## 数据准备

运行前准备对应任务的数据和模型权重，并在配置中填写本地路径。数据格式和转换命令见[数据说明](src/clinmaia/data/readmecn.md)，合成的输入输出样例见 [examples/](examples/README.md)。

## 数据与模型可用性

本研究所用个体级临床数据涉及患者隐私、机构数据治理与伦理限制，不予公开。去标识化数据可按论文“数据可用性（Data Availability）”说明，向通讯作者（`luoq@zju.edu.cn`）提交简要研究计划申请，经参与医院数据访问委员会审核后按规范获取。基于受限临床数据训练的模型权重不随本仓库发布。

### 公开数据集

与本研究胎儿超声任务对应的代表性公开数据集可直接从原始平台获取：

| 论文任务编号 | 缩写 | 任务 | 公开数据集 | 链接 |
| --- | --- | --- | --- | --- |
| M2-01 | FUS-L | 胎儿超声定位与分割 | Ultrasound Fetus Dataset | https://data.mendeley.com/datasets/yrzzw9m6kk/1 |
| M2-02 | FUSP-C | 胎儿超声切面分类 | FETAL_PLANES_DB: Common maternal-fetal ultrasound images | https://zenodo.org/records/3904280 |

## 临床免责声明

本仓库仅用于学术研究与方法复现。ClinMAIA 并非获批临床医疗器械，未经具备资质的临床医生审核及相应监管审批，不得直接用于临床诊断、预后判断或患者诊疗决策。

## 许可证

本项目采用 **知识共享署名-非商业性使用 4.0 国际许可协议（CC BY-NC 4.0）** 发布，仅限非商业性学术与科研用途，详见 [LICENSE](LICENSE)。未经通讯作者书面授权，禁止用于任何商业用途。仓库内精简集成的 `uni2ts` 第三方源码保留原始 Apache License 2.0 声明，详见 [third_party/uni2ts/LICENSE.txt](third_party/uni2ts/LICENSE.txt)。
