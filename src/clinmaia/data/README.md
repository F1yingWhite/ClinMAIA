# Prepared data

[中文说明](readmecn.md)

This package reads prepared records and converts reviewed JSONL into model inputs. Supply the records and referenced media required by the selected loader.

Task identifiers use the paper's `Mx-xx` IDs, including values in `task`, `task_key` and `task_id` fields.

To convert reviewed general-obstetrics views, set the input and output paths in [cfg/data/general_obstetrics.yaml](../../../cfg/data/general_obstetrics.yaml), then run from the project root:

```bash
uv run --no-sync clinmaia data.build.general-obstetrics --config cfg/data/general_obstetrics.yaml
```

The converter uses bundled [clinical resources](../clinical/resources/) and preserves source membership. Labels and lineage are written to separate protected files; evaluation splits contain only system/user messages.

The [general-obstetrics loader](general_obstetrics.py) accepts profile `s3_general_obstetrics_protocol_en_v3` with protocol `s3-specialist-en-v3.0.0`.

Protocol training requires matching `PROTOCOL.json`, `MANIFEST.json`, `REVIEW.json`, `READY`, protected lineage/references and any configured sampling plan. The loader checks identities, counts and supervised targets against these files.

The protocol follows Supplementary Method 9.3: spontaneous-preterm-birth inputs precede 28 gestational weeks, VBAC uses the first explicit TOLAC assessment, and M4-06 predicts intraoperative blood loss `>=1000 mL` in women with placenta praevia from preoperative inputs. Its target field is `intraoperative_hemorrhage_ge_1000ml`.

Every protected source reference must contain `prediction_review` with the following fields. The reviewer assesses the final prepared input; source corrections must precede this review.

| Field | Meaning |
| --- | --- |
| `reviewed_by` | Reviewer identifier |
| `source_sample_id`, `source_episode_ref` | Exact source sample and episode binding |
| `target_field`, `reference` | Reviewed target name and boolean label, or an explicitly missing label |
| `prediction_time` | ISO 8601 prediction time with a UTC offset |
| `evidence_available_at` | Mapping from every original evidence ID to its availability time, using ISO 8601 with a UTC offset; all times must be at or before prediction |
| `input_cutoff` | `before_28_gestational_weeks` for M1-05, `first_explicit_tolac_assessment` for M4-02, or `preoperative` for M4-06 |
| `latest_input_gestational_week` | M1-05 only: latest input gestational week, strictly below 28 |
| `population`, `threshold` | M4-06 only: `placenta_praevia` and `{"comparison": ">=", "value": 1000, "unit": "mL"}` |

The build writes `PROTOCOL.json` and `MANIFEST.json`, with task counts, patient counts, exclusions and partition overlap. Protected `lineage.jsonl`, `references.jsonl`, `input_changes.jsonl` and `media_lineage.jsonl` retain source-row bindings, reviewed labels and input transformations. Review the generated records against patient/admission identity, source fields and units, prediction times, labels, row counts, deduplication, partition overlap and answer leakage; training then reads the completed `REVIEW.json` and `READY` files. Source column names, filenames, matching expressions and categorical aliases retain their original values.
