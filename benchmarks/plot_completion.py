"""Plot only recorded completion-study measurements."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    plt.switch_backend('Agg')
    source = Path('benchmarks/completion_results.json')
    payload = source.read_bytes()
    data = json.loads(payload)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout='constrained')
    groups = data['independent_evaluation']['group_evidence']
    means = np.array([row['empirical_support_coverage'] for row in groups])
    lower = np.array([row['empirical_coverage_interval'][0] for row in groups])
    upper = np.array([row['empirical_coverage_interval'][1] for row in groups])
    axes[0].bar(range(len(groups)), means, color='#12685d')
    axes[0].errorbar(range(len(groups)), means, yerr=[means-lower, upper-means], fmt='none',
        capsize=4, color='#172635')
    axes[0].set(xticks=range(len(groups)), xticklabels=[row['group']+'\nn='+str(row['n_audited']) for row in groups],
        ylim=(0, 1.05), title='Synthetic group support coverage', ylabel='Empirical case coverage')
    for cached, label, color in [(False, 'Uncached', '#697d8c'), (True, 'Scoped cache', '#12685d')]:
        measurements = sorted([r for r in data['cache_measurements'] if r['cached']==cached], key=lambda r:r['repeat'])
        axes[1].plot([r['repeat']+1 for r in measurements], [r['wall_seconds'] for r in measurements],
            marker='o', label=label, color=color)
    axes[1].set(title='Repeated attribution workload', xlabel='Paired repeat', ylabel='Wall time (seconds)', xticks=[1,2,3])
    axes[1].legend(frameon=False)
    shortcut = data['controlled_shortcut']
    names = list(shortcut['training_holdout_performance'])
    x = np.arange(len(names))
    axes[2].bar(x-.18, [shortcut['training_holdout_performance'][name]['accuracy'] for name in names],
        width=.36, label='Original holdout', color='#697d8c')
    axes[2].bar(x+.18, [shortcut['reversed_proxy_performance'][name]['accuracy'] for name in names],
        width=.36, label='Reversed proxy', color='#a4483b')
    axes[2].set(xticks=x, xticklabels=[name.replace('_', ' ') for name in names], ylim=(0, 1.05),
        title='Deliberate shortcut reversal', ylabel='Accuracy')
    axes[2].legend(frameon=False)
    figure.suptitle('ModelWitness recorded completion evidence', fontsize=16)
    for axis in axes:
        axis.spines[['top','right']].set_visible(False)
    figure.savefig('benchmarks/completion-results.png', dpi=160)
    figure.savefig('benchmarks/completion-results.svg')
    Path('benchmarks/completion_figure_metadata.json').write_text(json.dumps({
        'input':source.as_posix(), 'input_sha256':hashlib.sha256(payload).hexdigest(),
        'scope':'Group intervals require independent cases; cache workload is explicitly repeated; proxy reversal is a known synthetic challenge.'}, indent=2)+'\n')


if __name__ == '__main__':
    main()
