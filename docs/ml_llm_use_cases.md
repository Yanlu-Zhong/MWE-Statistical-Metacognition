# ML and LLM use cases

## ML baselines

The `ml_feature_matrix.csv` file supports supervised prediction of human statistical ratings and speaker-corpus divergence using corpus statistics, word-level features, rating type, and speaker group.

## LLM evaluation

The `llm_eval_examples.jsonl` file frames corpus-derived statistical bins as prediction tasks. It can be used to evaluate whether LLMs approximate corpus-based statistics, human metacognitive ratings, or a hybrid of both.

Potential tasks include:

- predicting whether a binomial is low/medium/high frequency;
- predicting directional association from word1 to word2 or word2 to word1;
- comparing model predictions against L1 and L2 human metacognitive judgments;
- probing whether models over-rely on surface familiarity or word-level features.
