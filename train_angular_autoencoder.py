"""Run from the geawis root. Train on background; preserve the pT model."""
from pathlib import Path
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
torch.set_num_threads(4)
out = Path('plots')
models = Path('models')
models.mkdir(exist_ok=True)


def read_events(name):
    df = pd.read_csv(f'data/{name}.csv', skipinitialspace=True)
    df.columns = df.columns.str.strip()
    arrays = []
    ids = None
    for feature in ['pt', 'eta', 'phi']:
        wide = df.pivot(index='iEvent', columns='iParticle', values=feature).sort_index()
        if list(wide.columns) != list(range(144)):
            raise ValueError(f'{name}: expected particle indices 0 through 143')
        arrays.append(wide.to_numpy(dtype=np.float32))
        ids = wide.index.to_numpy()
    raw = np.stack(arrays, axis=-1)
    if not np.isfinite(raw).all() or (raw[:, :, 0] < 0).any():
        raise ValueError(f'{name}: missing or invalid particle values')
    if (np.diff(raw[:, :, 0], axis=1) > 1e-5).any():
        raise ValueError(f'{name}: expected descending pT ordering')
    return ids, raw


ids, background = read_events('minbias')
positions = pd.Series(np.arange(len(ids)), index=ids)
splits = {}
for split in ['train', 'validation', 'test']:
    selected = pd.read_csv(out / f'minbias-{split}-ids.csv')['iEvent']
    if selected.empty or selected.duplicated().any():
        raise ValueError(f'Invalid {split} IDs')
    splits[split] = positions.loc[selected].to_numpy()
combined = np.concatenate(list(splits.values()))
assert len(combined) == len(ids) and len(np.unique(combined)) == len(ids)

train_raw = background[splits['train']]
valid = train_raw[:, :, 0] > 0
if not valid.any():
    raise ValueError('No nonzero training particles')
logpt = np.log1p(train_raw[:, :, 0])
pt_mean, pt_scale = float(logpt.mean()), float(logpt.std())
eta_train = train_raw[:, :, 1][valid] * (np.pi / 720)
eta_mean, eta_scale = float(eta_train.mean()), float(eta_train.std())
assert pt_scale > 0 and eta_scale > 0


def transform(raw):
    valid = raw[:, :, 0] > 0
    phi = raw[:, :, 2] * (np.pi / 720)
    features = np.stack([
        (np.log1p(raw[:, :, 0]) - pt_mean) / pt_scale,
        (raw[:, :, 1] * (np.pi / 720) - eta_mean) / eta_scale,
        np.sin(phi), np.cos(phi),
    ], axis=-1).astype(np.float32)
    # Padding has no direction. Keep pT reconstruction, ignore padded angles.
    features[:, :, 1:] *= valid[:, :, None]
    mask = np.ones_like(features)
    mask[:, :, 1:] = valid[:, :, None]
    return torch.from_numpy(features), torch.from_numpy(mask)


model = nn.Sequential(nn.Linear(576, 32), nn.ReLU(), nn.Linear(32, 8),
                      nn.ReLU(), nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 576))


def scores(x, mask):
    prediction = model(x.reshape(-1, 576)).reshape(-1, 144, 4)
    error = (prediction - x).square() * mask
    # Equal weighting of the four feature types, independent of particle count.
    per_feature = error.sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return per_feature.mean(dim=1)


# Self-check: padded angular inputs and weights are zero, pT remains active.
dummy = np.zeros((1, 144, 3), dtype=np.float32)
dx, dm = transform(dummy)
assert torch.count_nonzero(dx[:, :, 1:]) == 0
assert torch.count_nonzero(dm[:, :, 1:]) == 0
assert dm[:, :, 0].sum() == 144

x_train, m_train = transform(train_raw)
x_val, m_val = transform(background[splits['validation']])
loader = DataLoader(TensorDataset(x_train, m_train), batch_size=128, shuffle=True)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
best_loss, stale, best_epoch = float('inf'), 0, 0
history = []
for epoch in range(1, 201):
    model.train()
    total = 0.0
    for x, mask in loader:
        optimizer.zero_grad()
        loss = scores(x, mask).mean()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(x)
    model.eval()
    with torch.no_grad():
        val_loss = scores(x_val, m_val).mean().item()
    train_loss = total / len(x_train)
    if not np.isfinite([train_loss, val_loss]).all():
        raise RuntimeError('Nonfinite training loss')
    history.append({'epoch': epoch, 'train_loss': train_loss, 'validation_loss': val_loss})
    print(f'Epoch {epoch:3d}: train={train_loss:.6f}, validation={val_loss:.6f}')
    if val_loss < best_loss:
        best_loss, best_epoch, stale = val_loss, epoch, 0
        best_weights = copy.deepcopy(model.state_dict())
    else:
        stale += 1
        if stale >= 15:
            break

model.load_state_dict(best_weights)
model.eval()
torch.save({'model_state': best_weights, 'pt_mean': pt_mean, 'pt_scale': pt_scale,
            'eta_mean': eta_mean, 'eta_scale': eta_scale, 'angle_lsb': np.pi / 720,
            'best_epoch': best_epoch, 'features': ['logpt', 'eta', 'sinphi', 'cosphi']},
           models / 'angular_autoencoder.pt')
pd.DataFrame(history).to_csv(out / 'angular-training-history.csv', index=False)
signal_ids, signal = read_events('hllhc-z')
with torch.no_grad():
    for name, event_ids, raw in [('minbias', ids, background), ('hllhc-z', signal_ids, signal)]:
        values = []
        for start in range(0, len(raw), 512):
            x, mask = transform(raw[start:start+512])
            values.append(scores(x, mask).numpy())
        values = np.concatenate(values)
        assert np.isfinite(values).all()
        pd.DataFrame({'iEvent': event_ids, 'ae_angles': values}).to_csv(
            out / f'{name}-angular-scores.csv', index=False)
print(f'Saved angular model from epoch {best_epoch}; validation loss={best_loss:.6f}')
