from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
out = Path("plots")
def load_sample(name):
    stats = pd.read_csv(out / f"{name}-event-stats.csv")
    ae = pd.read_csv(out / f"{name}-ae-scores.csv")
    leading = pd.read_csv(out / f"{name}-leading-error-scores.csv")
    angles = pd.read_csv(out / f"{name}-angular-scores.csv")
    for extra in [ae, leading, angles]:
        if set(stats["iEvent"]) != set(extra["iEvent"]):
            raise ValueError(f"{name}: event IDs do not match")

        stats = stats.merge(
            extra,
            on="iEvent",
            how="inner",
            validate="one_to_one",
        )

    return stats


background = load_sample("minbias")
signal = load_sample("hllhc-z")
scores = [
    "leading_pt",
    "total_pt",
    "ae_score",
    "ae_top2",
    "ae_top8",
    "ae_angles"
]

for name, df in [("minbias", background), ("hllhc-z", signal)]:
    if df.empty or df["iEvent"].duplicated().any():
        raise ValueError(f"{name}: empty data or duplicate event IDs")
    if not np.isfinite(df[scores].to_numpy()).all():
        raise ValueError(f"{name}: invalid score values")

if len(background) != 10000:
    raise ValueError("This split expects 10,000 minbias events")

# Fixed, reproducible split of whole events.
def select_split(name):
    ids = pd.read_csv(out / f"minbias-{name}-ids.csv")["iEvent"]
    if ids.duplicated().any():
        raise ValueError(f"Duplicate IDs in {name} split")
    return background.set_index("iEvent").loc[ids].reset_index()


train = select_split("train")
validation = select_split("validation")
test = select_split("test")

assert set(train["iEvent"]).isdisjoint(validation["iEvent"])
assert set(train["iEvent"]).isdisjoint(test["iEvent"])
assert set(validation["iEvent"]).isdisjoint(test["iEvent"])
assert len(train) + len(validation) + len(test) == len(background)
results = []
for score in scores:
    for target in [0.10, 0.05, 0.01]:
        # Accept score > threshold. Ties can reduce acceptance.
        threshold = np.quantile(
            validation[score], 1 - target, method="higher"
        )

        row = {
            "score": score,
            "target_background_pct": 100 * target,
            "threshold": threshold,
            "threshold_unit": (
                "dimensionless" if score.startswith("ae_") else "GeV"
            ),
        }

        for name, df in [
            ("validation", validation),
            ("background_test", test),
            ("signal", signal),
        ]:
            passed = int((df[score] > threshold).sum())
            row[f"{name}_passed"] = passed
            row[f"{name}_total"] = len(df)
            row[f"{name}_pct"] = 100 * passed / len(df)

        results.append(row)

results = pd.DataFrame(results)
results.to_csv(out / "separation_benchmark.csv", index=False)

print("\nSelection rule: score > threshold\n")
print(results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ROC curves on the independent test samples.
fig, ax = plt.subplots(figsize=(7, 5))

for score in scores:
    b = np.sort(test[score].to_numpy())
    s = np.sort(signal[score].to_numpy())
    thresholds = np.r_[
        -np.inf, np.unique(np.concatenate([b, s])), np.inf
    ]

    b_acceptance = (
        len(b) - np.searchsorted(b, thresholds, side="right")
    ) / len(b)
    s_efficiency = (
        len(s) - np.searchsorted(s, thresholds, side="right")
    ) / len(s)

    ax.plot(b_acceptance, s_efficiency, label=score)

ax.plot([0, 1], [0, 1], "k--", label="Random selection")
ax.set(
    xlabel="Background acceptance",
    ylabel="hllhc-z efficiency",
    title="Simple event-score benchmarks",
    xlim=(0, 1),
    ylim=(0, 1),
)
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out / "separation_roc.png", dpi=160)