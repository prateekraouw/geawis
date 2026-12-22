"""Run from geawis root; evaluates saved weights without training."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn

FEATURES = ['pt_error', 'eta_error', 'sinphi_error', 'cosphi_error']


def feature_errors(prediction, x, mask):
    return ((prediction - x).square() * mask).sum(1) / mask.sum(1).clamp_min(1)


def self_test():
    x = torch.zeros(1, 144, 4)
    mask = torch.zeros_like(x)
    mask[:, :, 0] = 1
    mask[:, :2, 1:] = 1
    prediction = torch.ones_like(x)
    prediction[:, 2:, 1:] = 1000
    # Arbitrarily large padded angular errors must not affect the result.
    torch.testing.assert_close(feature_errors(prediction, x, mask), torch.ones(1, 4))
    mask[:, :, 1:] = 0
    torch.testing.assert_close(feature_errors(prediction, x, mask),
                               torch.tensor([[1., 0., 0., 0.]]))
    print('Self-test passed: padding masks and per-feature normalization')


def load_indexed(path):
    df = pd.read_csv(path).set_index('iEvent')
    if df.empty or df.index.has_duplicates:
        raise ValueError(f'{path}: empty file or duplicate event IDs')
    return df


def main():
    self_test()
    torch.set_num_threads(4)
    root = Path('plots')
    out = root / 'angular_diagnostics'
    out.mkdir(exist_ok=True)
    ck = torch.load('models/angular_autoencoder.pt', map_location='cpu', weights_only=True)
    assert ck['features'] == ['logpt', 'eta', 'sinphi', 'cosphi']
    assert ck['pt_scale'] > 0 and ck['eta_scale'] > 0
    model = nn.Sequential(nn.Linear(576, 32), nn.ReLU(), nn.Linear(32, 8),
                          nn.ReLU(), nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 576))
    model.load_state_dict(ck['model_state'])
    model.eval()
    split_ids = {}
    for split in ['train', 'validation', 'test']:
        ids = pd.read_csv(root / f'minbias-{split}-ids.csv')['iEvent']
        if ids.empty or ids.duplicated().any():
            raise ValueError(f'Invalid {split} IDs')
        split_ids[split] = ids.to_numpy()
    combined_ids = np.concatenate(list(split_ids.values()))
    assert len(combined_ids) == len(np.unique(combined_ids))
    tables, summaries = {}, []
    rank_fig, rank_axes = plt.subplots(2, 2, figsize=(11, 7))

    for name in ['minbias', 'hllhc-z']:
        df = pd.read_csv(f'data/{name}.csv', skipinitialspace=True)
        df.columns = df.columns.str.strip()
        arrays = []
        for feature in ['pt', 'eta', 'phi']:
            wide = df.pivot(index='iEvent', columns='iParticle', values=feature).sort_index()
            if list(wide.columns) != list(range(144)):
                raise ValueError(f'{name}: expected 144 slots')
            arrays.append(wide.to_numpy(dtype=np.float32))
        ids = wide.index
        pt, eta, phi = arrays
        if not np.isfinite(arrays).all() or (pt < 0).any():
            raise ValueError(f'{name}: invalid inputs')
        if (np.diff(pt, axis=1) > 1e-5).any():
            raise ValueError(f'{name}: particles not sorted by pT')
        valid = pt > 0
        phi = phi * ck['angle_lsb']
        values = np.stack([(np.log1p(pt)-ck['pt_mean'])/ck['pt_scale'],
                           (eta*ck['angle_lsb']-ck['eta_mean'])/ck['eta_scale'],
                           np.sin(phi), np.cos(phi)], axis=-1).astype(np.float32)
        values[:, :, 1:] *= valid[:, :, None]
        masks = np.ones_like(values)
        masks[:, :, 1:] = valid[:, :, None]
        if name == 'minbias':
            assert set(ids) == set(combined_ids)
            use = ids.isin(split_ids['test'])
        else:
            use = np.ones(len(ids), dtype=bool)
        per_event = []
        rank_error = np.zeros((144, 4))
        rank_count = np.zeros((144, 4))
        with torch.no_grad():
            for start in range(0, len(ids), 512):
                x = torch.from_numpy(values[start:start+512])
                mask = torch.from_numpy(masks[start:start+512])
                pred = model(x.reshape(-1, 576)).reshape(-1, 144, 4)
                per_event.append(feature_errors(pred, x, mask).numpy())
                selected = use[start:start+512]
                rank_error += (((pred-x).square()*mask).numpy()[selected]).sum(0)
                rank_count += mask.numpy()[selected].sum(0)
        errors = np.concatenate(per_event)
        assert np.isfinite(errors).all()
        table = pd.DataFrame(errors, index=ids, columns=FEATURES)
        table.index.name = 'iEvent'
        table['ae_angles'] = errors.mean(1)
        saved = load_indexed(root / f'{name}-angular-scores.csv')
        assert set(saved.index) == set(ids)
        np.testing.assert_allclose(table['ae_angles'], saved.loc[ids, 'ae_angles'],
                                   rtol=1e-4, atol=1e-7)
        table.to_csv(out / f'{name}-feature-scores.csv')
        means = errors[use].mean(0)
        for feature, value in zip(FEATURES, means):
            summaries.append({'sample': name, 'feature': feature, 'mean_error': value,
                              'fraction_of_combined_mean_score': value / means.sum() if means.sum() else 0})
        for i, ax in enumerate(rank_axes.flat):
            rank_mean = np.divide(rank_error[:, i], rank_count[:, i],
                                  out=np.full(144, np.nan), where=rank_count[:, i] > 0)
            ax.plot(np.arange(1, 145), rank_mean, label=name)
            ax.set(title=FEATURES[i], xlabel='Input pT rank', ylabel='Mean squared error')
            ax.legend()
        for filename, columns in [(f'{name}-ae-scores.csv', ['ae_score']),
                                  (f'{name}-event-stats.csv', ['leading_pt'])]:
            other = load_indexed(root / filename)
            assert set(other.index) == set(ids)
            table = table.join(other[columns], validate='one_to_one')
        assert np.isfinite(table.to_numpy()).all()
        tables[name] = table
        print(f'{name}: combined scores match saved angular scores')

    rank_fig.tight_layout()
    rank_fig.savefig(out / 'feature_error_by_rank.png', dpi=160)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / 'feature_summary.csv', index=False)
    print('\nFeature errors (test background and all signal):\n', summary.to_string(index=False))
    val = tables['minbias'].loc[split_ids['validation']]
    test = tables['minbias'].loc[split_ids['test']]
    signal = tables['hllhc-z']
    rows = []
    fig, ax = plt.subplots(figsize=(8, 6))
    for score in ['leading_pt', 'ae_score', 'ae_angles'] + FEATURES:
        for target in [0.10, 0.05, 0.01]:
            threshold = np.quantile(val[score], 1-target, method='higher')
            row = {'score': score, 'target_background_pct': target*100, 'threshold': threshold}
            for label, sample in [('validation', val), ('background_test', test), ('signal', signal)]:
                passed = int((sample[score] > threshold).sum())
                row.update({f'{label}_passed': passed, f'{label}_total': len(sample),
                            f'{label}_pct': 100*passed/len(sample)})
            rows.append(row)
        b, s = np.sort(test[score]), np.sort(signal[score])
        thresholds = np.r_[-np.inf, np.unique(np.r_[b, s]), np.inf]
        ax.plot(1-np.searchsorted(b, thresholds, side='right')/len(b),
                1-np.searchsorted(s, thresholds, side='right')/len(s), label=score)
    results = pd.DataFrame(rows)
    results.to_csv(out / 'feature_benchmark.csv', index=False)
    print('\nThreshold benchmark:\n', results.to_string(index=False))
    ax.plot([0, 1], [0, 1], 'k--', label='Random selection')
    ax.set(xlabel='Background acceptance', ylabel='hllhc-z efficiency', xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / 'feature_roc.png', dpi=160)
    history = pd.read_csv(root / 'angular-training-history.csv')
    best = history.loc[history['validation_loss'].idxmin()]
    print(f"\nCheckpoint epoch: {ck['best_epoch']}; history best epoch: {int(best['epoch'])}")
    fig, ax = plt.subplots()
    ax.plot(history['epoch'], history['train_loss'], label='Training')
    ax.plot(history['epoch'], history['validation_loss'], label='Validation')
    ax.set(xlabel='Epoch', ylabel='Combined loss', yscale='log')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'training_history.png', dpi=160)


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        self_test()
    else:
        main()
