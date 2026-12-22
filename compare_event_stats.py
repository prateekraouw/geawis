from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

samples = {
    "minbias": "data/minbias.csv",
    "hllhc-z": "data/hllhc-z.csv",
}

out = Path("plots")
out.mkdir(exist_ok=True)
summaries = {}

for label, filename in samples.items():
    df = pd.read_csv(filename, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    groups = df.groupby("iEvent", sort=False)

    # Check the event structure before calculating statistics.
    if not groups.size().eq(144).all():
        raise ValueError(f"{label}: expected 144 rows per event")
    if not df["iParticle"].eq(groups.cumcount()).all():
        raise ValueError(f"{label}: incorrect particle indices")
    if not np.isfinite(df["pt"]).all() or (df["pt"] < 0).any():
        raise ValueError(f"{label}: invalid pT values")

    df["nonzero"] = (df["pt"] > 0).astype(int)
    events = df.groupby("iEvent").agg(
        leading_pt=("pt", "max"),
        total_pt=("pt", "sum"),
        nonzero_count=("nonzero", "sum"),
    )

    assert (events["total_pt"] >= events["leading_pt"]).all()
    assert events["nonzero_count"].between(0, 144).all()

    events.to_csv(out / f"{label}-event-stats.csv")
    summaries[label] = events

    print(f"\n{label}: {len(events)} events")
    print(events.describe().round(2))
    print(
        "Events filling all 144 slots:",
        events["nonzero_count"].eq(144).sum(),
    )

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

quantities = [
    ("leading_pt", "Leading particle pT [GeV]"),
    ("total_pt", "Total retained particle pT [GeV]"),
    ("nonzero_count", "Nonzero particle count"),
]

for ax, (column, xlabel) in zip(axes, quantities):
    combined = np.concatenate([
        events[column].to_numpy() for events in summaries.values()
    ])

    if column == "nonzero_count":
        bins = np.arange(-0.5, 145.5, 1)
    else:
        # Shared bins spanning the full range of both samples.
        bins = np.linspace(0, max(float(combined.max()), 1), 61)

    for label, events in summaries.items():
        values = events[column].to_numpy()
        ax.hist(
            values,
            bins=bins,
            weights=np.full(len(values), 1 / len(values)),
            histtype="step",
            linewidth=1.5,
            label=label,
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fraction of events per bin")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(out / "event_stats_comparison.png", dpi=160)