"""Run in geawis root: train pT+PID AE and benchmark saved validation/test splits."""
from pathlib import Path
import copy
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def encode(pt, pid, mean, scale):
    valid = pt > 0
    category = F.one_hot(pid, num_classes=8).float() * valid.unsqueeze(-1)
    x = torch.cat([((pt.log1p()-mean)/scale).unsqueeze(-1), category], dim=-1)
    return x, valid


def errors(pred, x, pid, valid):
    pt_error = (pred[:, :, 0]-x[:, :, 0]).square().mean(1)
    ce = F.cross_entropy(pred[:, :, 1:].reshape(-1, 8), pid.reshape(-1),
                         reduction='none').reshape_as(pid)
    pid_error = (ce*valid).sum(1)/valid.sum(1).clamp_min(1)
    return pt_error, pid_error


def self_test():
    pt = torch.tensor([[0., 2., 3.]])
    pid = torch.tensor([[0, 0, 4]])
    x, valid = encode(pt, pid, 0., 1.)
    assert x[0, 0, 1:].sum() == 0  # padding
    assert x[0, 1, 1] == 1  # physical PID 0 is distinct from padding
    pred = torch.zeros_like(x)
    a, b = errors(pred, x, pid, valid)
    pred[:, 0, 1:] = torch.arange(8)*100.
    c, d = errors(pred, x, pid, valid)
    torch.testing.assert_close(a, c)
    torch.testing.assert_close(b, d)
    torch.testing.assert_close(b, torch.tensor([np.log(8)], dtype=torch.float32))
    print('Self-test passed: categorical PID, padding, and loss normalization')


def read_events(name):
    df = pd.read_csv(f'data/{name}.csv', skipinitialspace=True)
    df.columns = df.columns.str.strip()
    arrays = []
    for column in ['pt', 'pid']:
        wide = df.pivot(index='iEvent', columns='iParticle', values=column).sort_index()
        if list(wide.columns) != list(range(144)):
            raise ValueError(f'{name}: expected indices 0 through 143')
        arrays.append(wide.to_numpy())
    pt, pid = arrays
    if not np.isfinite(pt).all() or not np.isfinite(pid).all() or (pt < 0).any():
        raise ValueError(f'{name}: invalid or missing values')
    if ((pid < 0) | (pid > 7) | (pid != np.floor(pid))).any():
        raise ValueError(f'{name}: PID must be integer 0 through 7')
    if (np.diff(pt, axis=1) > 1e-5).any():
        raise ValueError(f'{name}: expected descending pT order')
    return wide.index, torch.tensor(pt, dtype=torch.float32), torch.tensor(pid, dtype=torch.long)


def main():
    self_test()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    root = Path('plots')
    out = root / 'pid_experiment'
    out.mkdir(parents=True, exist_ok=True)
    Path('models').mkdir(exist_ok=True)
    ids, pt, pid = read_events('minbias')
    splits = {}
    for name in ['train', 'validation', 'test']:
        selected = pd.read_csv(root / f'minbias-{name}-ids.csv')['iEvent']
        if selected.empty or selected.duplicated().any():
            raise ValueError(f'Invalid {name} split')
        splits[name] = selected.to_numpy()
    all_ids = np.concatenate(list(splits.values()))
    assert len(np.unique(all_ids)) == len(all_ids) and set(all_ids) == set(ids)
    positions = pd.Series(np.arange(len(ids)), index=ids)
    tr = positions.loc[splits['train']].to_numpy()
    va = positions.loc[splits['validation']].to_numpy()
    # Reuse exactly the original pT scaling, verifying it against this split.
    old = torch.load('models/pt_autoencoder.pt', map_location='cpu', weights_only=True)
    mean, scale = old['mean'], old['scale']
    logs = np.log1p(pt[tr].numpy())
    np.testing.assert_allclose([mean, scale], [logs.mean(), logs.std()], rtol=1e-5)
    assert scale > 0
    x, valid = encode(pt, pid, mean, scale)
    model = nn.Sequential(nn.Linear(1296, 32), nn.ReLU(), nn.Linear(32, 8),
                          nn.ReLU(), nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 1296))

    def evaluate(xb, pb, vb):
        pred = model(xb.reshape(-1, 1296)).reshape(-1, 144, 9)
        return errors(pred, xb, pb, vb)

    loader = DataLoader(TensorDataset(x[tr], pid[tr], valid[tr]), batch_size=128, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history, best_loss, stale, best_epoch = [], float('inf'), 0, 0
    for epoch in range(1, 201):
        model.train()
        total = 0.
        for xb, pb, vb in loader:
            optimizer.zero_grad()
            pe, ce = evaluate(xb, pb, vb)
            loss = (pe+ce).mean()
            loss.backward()
            optimizer.step()
            total += loss.item()*len(xb)
        model.eval()
        with torch.no_grad():
            pe, ce = evaluate(x[va], pid[va], valid[va])
            vp, vc = pe.mean().item(), ce.mean().item()
        vl, tl = vp+vc, total/len(tr)
        if not np.isfinite([vl, tl]).all():
            raise RuntimeError('Nonfinite loss')
        history.append(dict(epoch=epoch, train_loss=tl, validation_loss=vl,
                            validation_pt_loss=vp, validation_pid_loss=vc))
        print(f'Epoch {epoch:3}: train={tl:.6f}, val={vl:.6f} (pT={vp:.6f}, PID={vc:.6f})')
        if vl < best_loss:
            best_loss, best_epoch, stale = vl, epoch, 0
            best_weights = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= 15:
                break
    model.load_state_dict(best_weights)
    model.eval()
    torch.save(dict(model_state=best_weights, mean=mean, scale=scale,
                    best_epoch=best_epoch, pid_loss_weight=1., pid_classes=8),
               'models/pid_autoencoder.pt')
    history = pd.DataFrame(history)
    history.to_csv(out/'training_history.csv', index=False)
    fig, ax = plt.subplots()
    for column in ['train_loss', 'validation_loss', 'validation_pt_loss', 'validation_pid_loss']:
        ax.plot(history['epoch'], history[column], label=column)
    ax.set(xlabel='Epoch', ylabel='Loss', yscale='log')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/'training_history.png', dpi=160)

    tables = {}
    for name in ['minbias', 'hllhc-z']:
        if name == 'hllhc-z':
            ids, pt, pid = read_events(name)
            x, valid = encode(pt, pid, mean, scale)
        parts = []
        with torch.no_grad():
            for start in range(0, len(ids), 512):
                pe, ce = evaluate(x[start:start+512], pid[start:start+512], valid[start:start+512])
                parts.append(torch.stack([pe, ce], dim=1).numpy())
        values = np.concatenate(parts)
        assert np.isfinite(values).all()
        table = pd.DataFrame(values, index=ids, columns=['ae_pid_pt', 'ae_pid_ce'])
        table.index.name = 'iEvent'
        table['ae_pid_combined'] = values.sum(1)
        table.to_csv(out/f'{name}-scores.csv')
        for file, columns in [(root/f'{name}-event-stats.csv', ['leading_pt']),
                              (root/f'{name}-ae-scores.csv', ['ae_score']),
                              (root/'angular_diagnostics'/f'{name}-feature-scores.csv', ['pt_error'])]:
            baseline = pd.read_csv(file).set_index('iEvent')
            if baseline.index.has_duplicates or set(baseline.index) != set(ids):
                raise ValueError(f'{file}: mismatched event IDs')
            table = table.join(baseline[columns], validate='one_to_one')
        assert np.isfinite(table.to_numpy()).all()
        tables[name] = table
    val = tables['minbias'].loc[splits['validation']]
    test = tables['minbias'].loc[splits['test']]
    signal = tables['hllhc-z']
    results = []
    fig, ax = plt.subplots(figsize=(8, 6))
    for score in test.columns:
        for target in [.1, .05, .01]:
            threshold = np.quantile(val[score], 1-target, method='higher')
            row = dict(score=score, target_background_pct=100*target, threshold=threshold)
            for name, sample in [('validation', val), ('background_test', test), ('signal', signal)]:
                passed = int((sample[score] > threshold).sum())
                row.update({f'{name}_passed': passed, f'{name}_total': len(sample),
                            f'{name}_pct': 100*passed/len(sample)})
            results.append(row)
        b, s = np.sort(test[score]), np.sort(signal[score])
        thresholds = np.r_[-np.inf, np.unique(np.r_[b, s]), np.inf]
        ax.plot(1-np.searchsorted(b, thresholds, side='right')/len(b),
                1-np.searchsorted(s, thresholds, side='right')/len(s), label=score)
    results = pd.DataFrame(results)
    results.to_csv(out/'benchmark.csv', index=False)
    print(f'\nBest checkpoint: epoch {best_epoch}\n')
    print(results.to_string(index=False))
    ax.plot([0, 1], [0, 1], 'k--', label='Random selection')
    ax.set(xlabel='Background acceptance', ylabel='hllhc-z efficiency', xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/'roc.png', dpi=160)


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        self_test()
    else:
        main()
