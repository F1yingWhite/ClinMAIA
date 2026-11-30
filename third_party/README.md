# Bundled third-party source

`uni2ts/` contains the Moirai 2 decoder core from [Salesforce uni2ts](https://github.com/SalesforceAIResearch/uni2ts), used by `clinmaia.training.timeseries.model_moirai_history.Model` and `clinmaia train.moirai`. The root project packages it as `uni2ts`; dependencies are managed by the root `pyproject.toml`, `uv.lock` and `timeseries` extra:

```bash
uv sync --locked --extra timeseries
```

The bundled source retains Salesforce attribution and Apache 2.0 notices; see [LICENSE.txt](uni2ts/LICENSE.txt). Its `__about__.py` declares version `2.0.0`; an exact upstream commit is not recorded.

Local modifications to the bundled core:

- Package entrypoints expose `Moirai2Module` and the four positional components required by the decoder, without forecasting wrappers or Lightning/GluonTS imports.
- Unused attention/projection alternatives, absolute-mean scaling, embedding utilities and tensor helpers are omitted. Modified source files carry ClinMAIA notices.
- Upstream training, evaluation, data pipelines and other models are omitted. Dependencies come from the root project, including `jaxtyping==0.3.2` and `wadler-lindig==0.1.7`.

The full upstream PyPI `uni2ts==2.0.0` declares `torch<2.5`, `numpy~=1.26.0` and `jaxtyping~=0.2.24`, which differ from this project's environment. Use the bundled core with the root environment. The root wheel includes this guide as `uni2ts/VENDOR.md` and the license as `uni2ts/LICENSE.txt`.
