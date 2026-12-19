# Chiller6 experiments — Ran Tao

Minimal source package from the completed `complete_new_20261214_045814_4cbc25f4` run. Entry point: `acquisition_code/run_complete.py`. The run acquired 30 formal timing groups (1,800 measured requests) and six separate GPU profiling cases.

## Included

- `acquisition_code/`: the original experiment orchestration, serving, timing, resource sampling, GPU profiling, scoring verification, analysis and plotting modules, plus the configuration and numerical-validation files required by their preflight.
- `environment/source_changes.patch`: the two prompt additions (Need reporting / Temporal grounding).
- `environment/prefix_prefill_patched.py`: the exact T4 kernel used with vLLM 0.10.2.
- `scenarios/`: the exact Chiller6 scenario and ground-truth inputs needed to match the runner's configuration checks.

All Python files are unchanged from the original handoff. Only `package_checksums.json` was reduced to the retained dependencies, removing references to omitted development documentation and self-tests. No checksum for a retained file was changed.

The upstream benchmark framework is by Haocheng Lu. Its duplicate snapshot, development self-test, historical validation reports, generated figures, full logs and GPU traces are omitted here. Raw measurements remain in the original `complete_new_20261214_045814_4cbc25f4_HANDOFF.tar.gz`; this package supplies code/configuration only.

## Reproduction

Requires a matching NVIDIA T4 inference environment and cached model/tokenizer. The original runner checks exact identities; it does not run against arbitrary newer main versions.

- Upstream commit: `7902d637ba8f7c300d52d338b9fd19b4921967f0`.
- Model: `Qwen/Qwen2.5-7B-Instruct-AWQ`, revision `b25037543e9394b818fdfca67ab2a00ecc7dd641`.
- vLLM 0.10.2, torch 2.8.0, Triton 3.4.0, xformers 0.0.32.post1, transformers 4.55.2.
- Temperature 0, seed 42, max_tokens 2048, maximum three decisions per tick.
- Cache OFF/ON x concurrency 1/4/8 x five timing repeats. Profiling diagnostics are separate from formal timing.
- Exact source/scenario/package/kernel checks: `acquisition_code/alignment_lock.json`.

1. Create a separate benchmark checkout at the pinned commit; retain the current group checkout.
2. Apply `environment/source_changes.patch` with `git apply` in that pinned checkout. Copy the supplied scenario/GT into its matching `scenarios/public/` and `scenarios/gt/` directories.
3. In an isolated matching vLLM environment, retain the installed original `vllm/attention/ops/prefix_prefill.py`, then install the supplied T4 kernel there. Match all identities to `alignment_lock.json`; the supplied kernel validation records are historical evidence, not a new validation run.
4. Activate that inference environment. Set `chiller6_archive` to this directory and `chiller6_checkout` to the separate pinned checkout, then run:

```bash
python "$chiller6_archive/acquisition_code/run_complete.py" \
  --repo "$chiller6_checkout" --prepare-report-env --check-only
```

The reporting environment is separate and uses matplotlib 3.9.4 / numpy 1.26.4. After preflight passes, launch the full acquisition with:

```bash
python -u "$chiller6_archive/acquisition_code/run_complete.py" \
  --repo "$chiller6_checkout"
```

Full acquisition controls/restarts the local vLLM endpoint and records a new `outputs/complete_new_*` batch. Completion requires `completion.state=completed`, `validation_report.passed=true` and a `COMPLETE_HANDOFF_READY` message. Profiling covers one bounded window per configuration, not each timed request or five independent profiling repeats.
