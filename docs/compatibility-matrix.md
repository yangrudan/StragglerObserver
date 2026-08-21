# Compatibility matrix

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
