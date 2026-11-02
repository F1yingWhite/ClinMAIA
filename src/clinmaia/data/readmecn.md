# 已准备数据

[English guide](README.md)

本包读取已准备的记录，并将已审核 JSONL 转换为模型输入。请提供所选读取器要求的记录及其引用媒体。

转换已审核普通产科视图时，先设置 [cfg/data/general_obstetrics.yaml](../../../cfg/data/general_obstetrics.yaml) 中的输入输出路径，再从仓库根目录运行：

```bash
uv run --no-sync clinmaia data.build.general-obstetrics --config cfg/data/general_obstetrics.yaml
```

转换使用随包提供的[临床资源](../clinical/resources/)，保留来源成员。标签及来源链写入单独的保护文件；评估分区只含 system/user 消息。

| 读取器 | Profile | 协议或行格式 |
| --- | --- | --- |
| [general_obstetrics.py](general_obstetrics.py) | `s3_general_obstetrics_protocol_en_v3` | `s3-specialist-en-v3.0.0` |
| [general_obstetrics.py](general_obstetrics.py)，显式选择的历史输入 | `s3_general_obstetrics_protocol_en_v2` | `s3-specialist-en-v2.0.0` |
| [agent_records.py](agent_records.py) | `s3_general_obstetrics_agent_v1` | `s3-department-agent-sft-v3` 或 `s3-department-agent-sft-v4` |
| [specialty_records.py](specialty_records.py) | `s3_general_obstetrics_v1` | `s3-specialist-row-v2` |

协议训练需要匹配的 `PROTOCOL.json`、`MANIFEST.json`、`REVIEW.json`、`READY`、保护文件中的来源链和参考答案，以及配置所需的采样计划。读取器据此核对身份、计数与监督目标。

默认 v3 协议与补充方法 9.3 对齐：自发性早产使用孕 28 周前的记录，VBAC 使用首次明确 TOLAC 评估，M4-06 根据前置胎盘患者的术前资料预测术中累计失血 `>=1000 mL`，目标字段为 `intraoperative_hemorrhage_ge_1000ml`。显式选择 v2 时保留历史字段 `intraoperative_hemorrhage_gt_1000ml`，恰好 1000 mL 仍为阴性。转换器不会自动改写历史布尔标签的含义。

v3 转换要求每条受保护的来源参考答案具有 `prediction_review`。审核针对最终准备好的输入；来源修正须先于审核完成。

| 字段 | 含义 |
| --- | --- |
| `reviewed_by` | 审核者标识 |
| `source_sample_id`、`source_episode_ref` | 精确绑定来源样本和就诊事件 |
| `target_field`、`reference` | 已审核的目标名称和布尔标签，或明确缺失的标签 |
| `prediction_time` | 带 UTC 偏移的 ISO 8601 预测时间 |
| `evidence_available_at` | 每个原始证据 ID 到其可用时间的映射，使用带 UTC 偏移的 ISO 8601 时间；均不得晚于预测时点 |
| `input_cutoff` | M1-05 为 `before_28_gestational_weeks`，M4-02 为 `first_explicit_tolac_assessment`，M4-06 为 `preoperative` |
| `latest_input_gestational_week` | 仅 M1-05：最新输入孕周，严格小于 28 |
| `population`、`threshold` | 仅 M4-06：`placenta_praevia` 和 `{"comparison": ">=", "value": 1000, "unit": "mL"}` |

构建输出 `PROTOCOL.json` 和 `MANIFEST.json`，记录任务计数、患者计数、排除项和分区重叠。受保护的 `lineage.jsonl`、`references.jsonl`、`input_changes.jsonl` 和 `media_lineage.jsonl` 保留来源行绑定、已审核标签及输入转换。请按患者和住院身份、来源字段及单位、预测时间、标签、行数、去重、分区重叠和答案泄漏核对生成记录；训练读取完成的 `REVIEW.json` 和 `READY` 文件。来源列名、文件名、匹配表达式及类别别名保留原值。
