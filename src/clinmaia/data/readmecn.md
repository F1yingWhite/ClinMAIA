# 数据格式与转换

[English guide](README.md)

本模块读取整理完成的数据，并将已审核的 JSONL 转换为模型输入。输入记录及其引用的媒体文件须符合所选读取器的要求。

任务标识统一使用论文的 `Mx-xx` 编号，包括 `task`、`task_key` 和 `task_id` 字段的值。

转换已审核的普通产科数据时，先设置 [cfg/data/general_obstetrics.yaml](../../../cfg/data/general_obstetrics.yaml) 中的输入输出路径，再从仓库根目录运行：

```bash
uv run --no-sync clinmaia data.build.general-obstetrics --config cfg/data/general_obstetrics.yaml
```

转换使用随包提供的[临床资源](../clinical/resources/)，不改变来源数据的样本归属。标签及来源信息写入单独的受保护文件；评估分区只含 system/user 消息。

[普通产科读取器](general_obstetrics.py) 使用 `s3_general_obstetrics_protocol_en_v3` profile，协议为 `s3-specialist-en-v3.0.0`。

使用协议数据训练时，需要匹配的 `PROTOCOL.json`、`MANIFEST.json`、`REVIEW.json`、`READY`、受保护的来源信息和参考答案，以及配置要求的采样计划。读取器据此核对样本身份、数量与监督目标。

协议遵循补充方法 9.3：自发性早产使用孕 28 周前的记录，VBAC 使用首次明确 TOLAC 评估，M4-06 根据前置胎盘患者的术前资料预测术中累计失血 `>=1000 mL`，目标字段为 `intraoperative_hemorrhage_ge_1000ml`。

转换要求每条受保护的来源参考记录都包含 `prediction_review`。审核以最终准备好的输入为准；来源数据如有修正，须在审核前完成。

| 字段                                     | 含义                                                                                                        |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `reviewed_by`                            | 审核者标识                                                                                                  |
| `source_sample_id`、`source_episode_ref` | 来源样本及就诊事件的标识，须与原记录一致                                                                    |
| `target_field`、`reference`              | 已审核的目标名称和布尔标签，或明确缺失的标签                                                                |
| `prediction_time`                        | 带 UTC 偏移的 ISO 8601 预测时间                                                                             |
| `evidence_available_at`                  | 每个原始证据 ID 到其可用时间的映射，使用带 UTC 偏移的 ISO 8601 时间；均不得晚于预测时点                     |
| `input_cutoff`                           | M1-05 为 `before_28_gestational_weeks`，M4-02 为 `first_explicit_tolac_assessment`，M4-06 为 `preoperative` |
| `latest_input_gestational_week`          | 仅 M1-05：最新输入孕周，严格小于 28                                                                         |
| `population`、`threshold`                | 仅 M4-06：`placenta_praevia` 和 `{"comparison": ">=", "value": 1000, "unit": "mL"}`                         |

转换会生成 `PROTOCOL.json` 和 `MANIFEST.json`，记录各任务的样本数、患者数、排除项和分区重叠情况。受保护的 `lineage.jsonl`、`references.jsonl`、`input_changes.jsonl` 和 `media_lineage.jsonl` 保留来源行对应关系、已审核标签及输入转换记录。

审核生成的数据时，需核对患者和住院身份、来源字段及单位、预测时间、标签、行数、去重、分区重叠和答案泄漏。训练需要审核完成后的 `REVIEW.json` 和 `READY` 文件。来源列名、文件名、匹配表达式及类别别名保留原值。
