from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/processed/ml_feature_matrix.csv")
summary = df.groupby(["speaker_group","rating_type"], as_index=False)["speaker_corpus_abs_difference"].mean()
piv = summary.pivot(index="rating_type", columns="speaker_group", values="speaker_corpus_abs_difference")
ax = piv.plot(kind="bar", figsize=(8,4))
ax.set_xlabel("Statistical regularity")
ax.set_ylabel("Mean absolute z-difference")
ax.set_title("Speaker-corpus difference by group")
plt.tight_layout()
plt.savefig(ROOT / "results/figures/mean_abs_difference_by_group.png", dpi=200)
print("Wrote results/figures/mean_abs_difference_by_group.png")
