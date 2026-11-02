# Synthetic examples

[inference_input.synthetic.json](inference_input.synthetic.json) is a fictional VBAC request; send only its system/user messages to the service. [output.synthetic.json](output.synthetic.json) is a manually written response.

The files in `text/` illustrate inputs, predictions, scores and timepoint mappings. All examples are synthetic. For actual datasets, follow the [data contract](../src/clinmaia/data/README.md).

[text/sample_input.json](text/sample_input.json) uses the training format. For text inference, give each record a unique `idx` or `original_idx` and omit `output`. Evaluation loads labels separately with `--references`.
