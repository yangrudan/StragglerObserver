# Compatibility matrix

The observer package supports CPython 3.8 through 3.15 with the same `py3-none-any`
wheel. Python 3.8–3.14 use its `.pth` startup file; Python 3.15 uses the matching
`.start` entry point. The CI Python matrix runs the full test suite on all eight
minor versions, including wheel build/install/uninstall, direct script and module
entrypoints, spawned workers, and the MUSA initialization order. Source builds on
Python 3.8 select `setuptools>=68,<75.4`; wheel installation has no build dependency.

These checks cover the observer's Python runtime and packaging. PyTorch, Megatron,
and accelerator plugins must separately support the selected Python version;
the interpreter matrix does not replace hardware training validation below.

`tests/integration/compatibility_matrix.json` is the executable minimum matrix for Megatron
revision, accelerator, model family, and TP/PP/EP topology coverage. A result is revision-specific:
the probe and startup capability record include the exact Megatron Git SHA.

Static contract check for a checkout:

```bash
PYTHONPATH=python/src python3 python/tools/compat_matrix.py probe \
  --case cuda-dense-tp1-pp1-dp4 \
  --megatron-root /path/to/Megatron-LM
```

Add `--require-provider` on the target GPU node. Static success proves that required paths and
signatures install; it is not hardware evidence.

After a real training run, require exported rank samples and complete analyzer cohorts:

```bash
python3 python/tools/compat_matrix.py verify-logs \
  --case cuda-dense-tp1-pp1-dp4 \
  --training-log logs/JOB/training.log \
  --analyzer-log logs/JOB/analyzer.log
```

Run the same case against every supported Megatron checkout. Store the JSON result with the
revision in CI artifacts. CUDA and MUSA results are separate; a CUDA pass cannot satisfy a MUSA
case. Dense, MoE, transfer, TP, PP, and EP cases likewise cannot substitute for one another.

For the current Kimi-K2 DeepEP production path use
`musa-kimi-deepep-tp1-pp2-ep8-dp32`. It requires real exported and analyzed samples for
`batch_h2d`, `deepep_metadata_d2h`, `expert_metadata_d2h`,
`iteration_device_span`, `forward_device_span`, `local_expert_compute`, `attention_core_compute`, and `optimizer_update_compute`;
a capability status of `installed` alone is not sufficient. Attention coverage is currently a
TP1/CP1 contract; TP2 remains in the matrix for existing MLP coverage but does not require the
attention sentinel.
