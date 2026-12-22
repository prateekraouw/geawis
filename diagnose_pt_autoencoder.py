from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn

out = Path('plots/ae_diagnostics')
out.mkdir(parents=True, exist_ok=True)
checkpoint = torch.load('models/pt_autoencoder.pt', map_location='cpu', weights_only=True)
model = nn.Sequential(nn.Linear(144, 32), nn.ReLU(), nn.Linear(32, 8),
                      nn.ReLU(), nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 144))
model.load_state_dict(checkpoint['model_state'])
model.eval()
mean, scale = checkpoint['mean'], checkpoint['scale']
assert np.isfinite([mean, scale]).all() and scale > 0
rank_fig, axes = plt.subplots(1, 2, figsize=(12, 4))
summary = []

for label in ['minbias', 'hllhc-z']:
    df = pd.read_csv(f'data/{label}.csv', skipinitialspace=True)
    df.columns = df.columns.str.strip()
    events = df.pivot(index='iEvent', columns='iParticle', values='pt').sort_index()
    if list(events.columns) != list(range(144)):
        raise ValueError('Expected particle indices 0 through 143')
    if label == 'minbias':
        ids = pd.read_csv('plots/minbias-test-ids.csv')['iEvent']
        if ids.duplicated().any():
            raise ValueError('Duplicate test event IDs')
        events = events.loc[ids]
    pt = events.to_numpy(dtype=np.float32)
    if not np.isfinite(pt).all() or (pt < 0).any():
        raise ValueError('Missing or invalid pT values')
    if (np.diff(pt, axis=1) > 1e-5).any():
        raise ValueError('Particles are not ordered by descending pT')
    x = (np.log1p(pt) - mean) / scale
    with torch.no_grad():
        reconstruction = model(torch.from_numpy(x)).numpy()
    error = (reconstruction - x) ** 2
    score = error.mean(axis=1)
    restored_pt = np.expm1(reconstruction * scale + mean)
    if not np.isfinite(restored_pt).all():
        raise ValueError('Nonfinite reconstructed pT')

    # Verify against the scores already used in the benchmark.
    saved = pd.read_csv(f'plots/{label}-ae-scores.csv').set_index('iEvent')
    if saved.index.has_duplicates:
        raise ValueError('Duplicate saved score IDs')
    np.testing.assert_allclose(score, saved.loc[events.index, 'ae_score'],
                               rtol=1e-4, atol=1e-7)
    ranks = np.arange(1, 145)
    axes[0].plot(ranks, error.mean(axis=0), label=label)
    axes[1].plot(ranks, np.mean(np.abs(restored_pt - pt), axis=0), label=label)
    pd.DataFrame({'rank': ranks, 'mean_squared_transformed_error': error.mean(axis=0),
                  'mean_absolute_pt_error_GeV': np.abs(restored_pt-pt).mean(axis=0)
                  }).to_csv(out / f'{label}-rank-errors.csv', index=False)

    # Select by score quantile, never by how visually striking a reconstruction is.
    order = np.argsort(score)
    fig, panels = plt.subplots(1, 3, figsize=(15, 4))
    for ax, fraction in zip(panels, [0.1, 0.5, 0.9]):
        i = order[round(fraction * (len(order)-1))]
        ax.plot(ranks, pt[i], label='Input')
        ax.plot(ranks, restored_pt[i], label='Reconstructed')
        ax.set_title(f'{label}: event {events.index[i]}\nScore percentile ~{100*fraction:.0f}, score={score[i]:.4g}')
        ax.set_xlabel('Particle rank (1 = highest input pT)')
        ax.set_ylabel('pT [GeV]')
        ax.set_yscale('symlog', linthresh=1)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / f'{label}-reconstructions.png', dpi=160)
    plt.close(fig)
    total_error = error.sum()
    for region, mask in [
        ('leading_two_nonzero', (pt > 0) & (ranks <= 2)),
        ('remaining_nonzero', (pt > 0) & (ranks > 2)),
        ('padding', pt == 0),
    ]:
        summary.append({'sample': label, 'region': region,
                        'slots': int(mask.sum()),
                        'mean_error_per_slot': float(error[mask].mean()) if mask.any() else np.nan,
                        'fraction_of_total_error': float(error[mask].sum()/total_error) if total_error else 0})
    print(f'{label}: {len(events)} events; scores match saved benchmark scores')
    print(f'Negative reconstructed pT slots: {(restored_pt < 0).sum()}')

for ax in axes:
    ax.set_xlabel('Particle rank (1 = highest input pT)')
    ax.legend()
    ax.grid(alpha=0.2)
axes[0].set_ylabel('Mean squared error in transformed space')
axes[1].set_ylabel('Mean absolute pT error [GeV]')
rank_fig.tight_layout()
rank_fig.savefig(out / 'error_by_rank.png', dpi=160)
table = pd.DataFrame(summary)
table.to_csv(out / 'error_summary.csv', index=False)
print(table.to_string(index=False))
