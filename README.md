# MWE Statistical Metacognition ML

A public data and Python workflow companion for the article:

> Zhong, Y., Todd, S., Gries, S. Th., & Brehm, L. (2025). *Metacognition of frequency, directional association strength, and dispersion of MWEs in first and second language speakers*. **Studies in Second Language Acquisition**. https://doi.org/10.1017/S0272263125101411

This repository supports corpus-based research on multiword expressions (MWEs), statistical learning, and human metacognitive judgments. It provides an analysis-ready version of the published supplementary data, Python utilities for feature construction and model evaluation, and examples for ML and LLM evaluation workflows.

## What is included

- 300 English noun-and-noun binomials with corpus-derived statistical features
- anonymized long-format human ratings for frequency, dispersion, forward association, and backward association
- speaker-group metadata for L1, advanced L2, and intermediate L2 groups
- corpus-to-rating alignment tables for speaker-corpus consistency analysis
- re-leveled model-result workbook from the published supplement
- ML-ready feature matrix
- LLM-style JSONL examples for statistical-intuition evaluation
- Python scripts for validation, descriptive summaries, feature construction, ML baselines, and figures

## Why this is useful for corpus, ML, and LLM work

The dataset can be used for:

1. **Corpus-based NLP feature engineering**: frequency, dispersion, directional association strength, word length, and neighborhood features.
2. **Human-grounded ML modeling**: predicting human ratings or speaker-corpus divergence from corpus statistics and word-level predictors.
3. **LLM evaluation**: testing whether language models show human-like or corpus-like intuitions about multiword expression frequency, contextual dispersion, and directional predictability.
4. **Second-language analytics**: comparing L1, advanced L2, and intermediate L2 statistical metacognition.

## Repository structure

```text
data/raw_public/        # public supplementary result workbook and source notes
data/processed/         # anonymized CSV/JSONL files for analysis and modeling
data/schema/            # data dictionaries
src/mwe_metacognition_ml/ # reusable Python utilities
scripts/                # reproducible analysis scripts
docs/                   # dataset and ML/LLM use-case notes
examples/               # example usage
results/                # generated summary tables and figures
tests/                  # unit tests
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src python scripts/run_all.py
PYTHONPATH=src pytest -q
```

## Main files

- `data/processed/binomial_features.csv`: item-level corpus and word-level features.
- `data/processed/rating_data_long_anonymized.csv`: anonymized long-format ratings.
- `data/processed/rating_corpus_merged_analysis.csv`: corpus-rating merged table with standardized values and speaker-corpus difference.
- `data/processed/ml_feature_matrix.csv`: ML-ready feature matrix.
- `data/processed/llm_eval_examples.jsonl`: example prompts/labels for LLM evaluation.

## Citation

If you use this dataset, code, or derived materials, please cite:

Zhong, Y., Todd, S., Gries, S. Th., & Brehm, L. (2025). *Metacognition of frequency, directional association strength, and dispersion of MWEs in first and second language speakers*. **Studies in Second Language Acquisition**. https://doi.org/10.1017/S0272263125101411

## Notes

The participant identifiers in the modeling CSV files are local anonymized IDs. The package is designed for public reuse as a clean computational companion to the published article.
