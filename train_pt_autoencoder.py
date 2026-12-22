from pathlib import Path
import copy

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)

out = Path("plots")
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)


def read_events(filename):
    df = pd.read_csv(filename, skipinitialspace=True)
    df.columns = df.columns.str.strip()

    if df.duplicated(["iEvent", "iParticle"]).any():
        raise ValueError(f"{filename}: duplicate particle rows")

    events = df.pivot(
        index="iEvent", columns="iParticle", values="pt"
    ).sort_index()

    if list(events.columns) != list(range(144)):
        raise ValueError(f"{filename}: expected particle indices 0–143")

    values = events.to_numpy(dtype=np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{filename}: missing or invalid pT values")

    return events


background = read_events("data/minbias.csv")


def load_ids(split):
    ids = pd.read_csv(out / f"minbias-{split}-ids.csv")["iEvent"]
    if ids.duplicated().any():
        raise ValueError(f"Duplicate IDs in {split}")
    return ids.to_numpy()


train_ids = load_ids("train")
val_ids = load_ids("validation")
test_ids = load_ids("test")

assert set(train_ids).isdisjoint(val_ids)
assert set(train_ids).isdisjoint(test_ids)
assert set(val_ids).isdisjoint(test_ids)
assert set(np.concatenate([train_ids, val_ids, test_ids])) == set(
    background.index
)

# Fit preprocessing exclusively on training background.
train_log = np.log1p(
    background.loc[train_ids].to_numpy(dtype=np.float32)
)
mean = float(train_log.mean())
scale = float(train_log.std())
if scale <= 0:
    raise ValueError("Training data have no pT variation")


def transform(events):
    values = events.to_numpy(dtype=np.float32)
    return torch.from_numpy(
        ((np.log1p(values) - mean) / scale).astype(np.float32)
    )


x_train = transform(background.loc[train_ids])
x_val = transform(background.loc[val_ids])

loader = DataLoader(
    TensorDataset(x_train),
    batch_size=128,
    shuffle=True,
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

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

best_loss = float("inf")
best_weights = None
best_epoch = 0
patience = 15
stale_epochs = 0
history = []

for epoch in range(1, 201):
    model.train()
    total_loss = 0.0

    for (batch,) in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(batch), batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch)

    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(x_val), x_val).item()

    train_loss = total_loss / len(x_train)
    if not np.isfinite([train_loss, val_loss]).all():
        raise RuntimeError("Training produced a nonfinite loss")

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": val_loss,
    })

    print(
        f"Epoch {epoch:3d}: "
        f"train={train_loss:.6f}, validation={val_loss:.6f}"
    )

    if val_loss < best_loss:
        best_loss = val_loss
        best_weights = copy.deepcopy(model.state_dict())
        best_epoch = epoch
        stale_epochs = 0
    else:
        stale_epochs += 1
        if stale_epochs >= patience:
            break

model.load_state_dict(best_weights)
model.eval()

torch.save({
    "model_state": best_weights,
    "mean": mean,
    "scale": scale,
    "best_epoch": best_epoch,
}, model_dir / "pt_autoencoder.pt")

pd.DataFrame(history).to_csv(
    out / "autoencoder-training-history.csv", index=False
)

# Evaluate only after training and checkpoint selection are finished.
signal = read_events("data/hllhc-z.csv")

with torch.no_grad():
    for label, events in [
        ("minbias", background),
        ("hllhc-z", signal),
    ]:
        x = transform(events)
        scores = ((model(x) - x) ** 2).mean(dim=1).numpy()

        pd.DataFrame({
            "iEvent": events.index,
            "ae_score": scores,
        }).to_csv(out / f"{label}-ae-scores.csv", index=False)

print(f"\nSaved best model from epoch {best_epoch}")
print(f"Best validation loss: {best_loss:.6f}")
