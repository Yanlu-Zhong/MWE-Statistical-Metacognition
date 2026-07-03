# Reproducibility

Run:

```bash
PYTHONPATH=src python scripts/run_all.py
PYTHONPATH=src pytest -q
```

The scripts validate the dataset, recompute descriptive summaries, create a compact ML feature view, run baseline models, and regenerate the main summary figure.
