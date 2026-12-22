from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

out = Path("plots")

checkpoint = torch.load(
    "models/pt_autoencoder.pt",
    map_location="cpu",
    weights_only=True,
)

model = nn.Sequential(
    nn.Linear(144, 32),
    nn.ReLU(),
    nn.Linear(32, 8),
    nn.ReLU(),
    nn.Linear(8, 32),
    nn.ReLU(),
    nn.Linear(32, 144),
)
model.load_state_dict(checkpoint["model_state"])
model.eval()

mean = checkpoint["mean"]
scale = checkpoint["scale"]
assert np.isfinite([mean, scale]).all() and scale > 0

for name in ["minbias", "hllhc-z"]:
    df = pd.read_csv(f"data/{name}.csv", skipinitialspace=True)
    df.columns = df.columns.str.strip()

    events = df.pivot(
        index="iEvent", columns="iParticle", values="pt"
    ).sort_index()

    if list(events.columns) != list(range(144)):
        raise ValueError(f"{name}: expected 144 particle slots")

    pt = events.to_numpy(dtype=np.float32)
    if not np.isfinite(pt).all() or (pt < 0).any():
        raise ValueError(f"{name}: missing or invalid pT")
    if (np.diff(pt, axis=1) > 1e-5).any():
        raise ValueError(f"{name}: particles are not sorted by pT")

    x = (np.log1p(pt) - mean) / scale

    with torch.no_grad():
        predicted = model(torch.from_numpy(x)).numpy()

    errors = (predicted - x) ** 2
    if not np.isfinite(errors).all():
        raise ValueError(f"{name}: invalid reconstruction errors")

    # Confirm that we reproduce the original score.
    saved = pd.read_csv(
        out / f"{name}-ae-scores.csv"
    ).set_index("iEvent")

    if saved.index.has_duplicates or set(saved.index) != set(events.index):
        raise ValueError(f"{name}: saved score IDs do not match")

    np.testing.assert_allclose(
        errors.mean(axis=1),
        saved.loc[events.index, "ae_score"],
        rtol=1e-4,
        atol=1e-7,
    )

    # Save separately to preserve the original scores.
    pd.DataFrame({
        "iEvent": events.index,
        "ae_top2": errors[:, :2].mean(axis=1),
        "ae_top8": errors[:, :8].mean(axis=1),
    }).to_csv(out / f"{name}-leading-error-scores.csv", index=False)

    print(f"{name}: saved {len(events)} events; original scores verified")
