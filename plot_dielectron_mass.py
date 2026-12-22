from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ANGLE_LSB = np.pi / 720


def invariant_mass(pt1, eta1, phi1, pt2, eta2, phi2):
    # Neglect the small electron mass.
    m2 = 2 * pt1 * pt2 * (
        np.cosh(eta1 - eta2) - np.cos(phi1 - phi2)
    )
    return np.sqrt(np.maximum(m2, 0))


# Two back-to-back 45.5 GeV electrons at eta=0 give 91 GeV.
assert np.isclose(invariant_mass(45.5, 0, 0, 45.5, 0, np.pi), 91)

samples = {
    "minbias": "data/minbias.csv",
    "hllhc-z": "data/hllhc-z.csv",
}

out = Path("plots")
out.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 5))

for label, filename in samples.items():
    df = pd.read_csv(filename, skipinitialspace=True)
    df.columns = df.columns.str.strip()

    groups = df.groupby("iEvent", sort=False)
    if not groups.size().eq(144).all():
        raise ValueError(f"{label}: expected 144 rows per event")
    if not df["iParticle"].eq(groups.cumcount()).all():
        raise ValueError(f"{label}: incorrect particle indices")

    values = df[["pt", "eta", "phi"]].to_numpy()
    if not np.isfinite(values).all() or (df["pt"] < 0).any():
        raise ValueError(f"{label}: invalid particle values")

    n_events = groups.ngroups
    electrons = df[(df["pt"] > 0) & df["pid"].isin([4, 5])]

    # Select the highest-pT candidate of each charge in each event.
    leading = electrons.sort_values("pt", ascending=False).drop_duplicates(
        ["iEvent", "pid"]
    )
    minus = leading[leading["pid"] == 4].set_index("iEvent")
    plus = leading[leading["pid"] == 5].set_index("iEvent")
    pairs = minus.join(plus, how="inner", lsuffix="_m", rsuffix="_p")

    masses = invariant_mass(
        pairs["pt_m"],
        pairs["eta_m"] * ANGLE_LSB,
        pairs["phi_m"] * ANGLE_LSB,
        pairs["pt_p"],
        pairs["eta_p"] * ANGLE_LSB,
        pairs["phi_p"] * ANGLE_LSB,
    )

    pd.DataFrame({
        "iEvent": pairs.index,
        "mass_GeV": masses.to_numpy(),
    }).to_csv(out / f"{label}-dielectron-mass.csv", index=False)

    ax.hist(
        masses,
        bins=np.arange(0, 202, 2),
        weights=np.full(len(masses), 1 / n_events),
        histtype="step",
        linewidth=1.5,
        label=label,
    )

    print(f"{label}: {len(masses)}/{n_events} events have both charges")
    print(f"  Pairs in 80–100 GeV: {masses.between(80, 100).sum()}")
    print(f"  Pairs at or above 200 GeV: {(masses >= 200).sum()}")

ax.axvline(91.2, color="black", linestyle="--", label="Z mass")
ax.set(
    xlabel="Electron–positron invariant mass [GeV]",
    ylabel="Selected pairs per generated event per 2 GeV bin",
    title="Leading opposite-charge electron pair",
    yscale="log",
)
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(out / "dielectron_mass_comparison.png", dpi=160)
