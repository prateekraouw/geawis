from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

samples = {
    "minbias": "data/minbias.csv",
    "hllhc-z": "data/hllhc-z.csv",
}

bins = np.arange(0, 152, 2)  # Same 2 GeV bins for both samples
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

for label, filename in samples.items():
    df = pd.read_csv(filename, skipinitialspace=True)
    df.columns = df.columns.str.strip()

    groups = df.groupby("iEvent", sort=False)
    if not groups.size().eq(144).all():
        raise ValueError(f"{label}: an event does not contain 144 rows")

    expected = np.tile(np.arange(144), len(df) // 144)
    if not np.array_equal(df["iParticle"].to_numpy(), expected):
        raise ValueError(f"{label}: unexpected particle row ordering")

    n_events = groups.ngroups
    electrons = df["pid"].isin([4, 5])
    nonzero = df["pt"] > 0

    for ax, selection in zip(
        axes,
        [nonzero & electrons, nonzero & ~electrons],
    ):
        pt = df.loc[selection, "pt"].to_numpy()
        ax.hist(
            pt,
            bins=bins,
            weights=np.full(len(pt), 1.0 / n_events),
            histtype="step",
            linewidth=1.5,
            label=label,
        )

    print(
        f"{label}: {n_events} events, "
        f"{(nonzero & electrons).sum()} electron/positron candidates"
    )

for ax, title in zip(axes, ["Electrons and positrons", "Other particles"]):
    ax.set_title(title)
    ax.set_xlabel("Particle pT [GeV]")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.2)

axes[0].set_ylabel("Particles per event per 2 GeV bin")
fig.tight_layout()
Path("plots").mkdir(exist_ok=True)
fig.savefig("plots/electron_pt_comparison.png", dpi=160)