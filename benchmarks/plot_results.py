"""Render recorded results without recomputing experiments."""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).parent
result=json.loads((root/'results.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
rows=result['statistical_validation']['sample_size_support']
for p in [.8,.95,1.]:
    selected=[r for r in rows if r['true_support']==p]
    axes[0].plot([r['n'] for r in selected],[r['model_lower_bound'] for r in selected],marker='o',label=f'True support {p}')
axes[0].axhline(.8,color='black',linestyle='--',label='Verification threshold')
axes[0].set(xlabel='Independent synthetic model draws',ylabel='Simultaneous lower support bound',ylim=(0,1))
axes[0].legend(fontsize=8)
rows=result['shift_detection']['rows']
axes[1].plot([r['mean_shift'] for r in rows],[r['alert_rate'] for r in rows],marker='o',color='#207b85')
axes[1].set(xlabel='Gaussian mean shift (standard deviations)',ylabel='Alert fraction over 30 trials',ylim=(0,1.05))
fig.suptitle('ModelWitness controlled experiments | seed 42')
fig.savefig(root/'controlled-results.png',dpi=160)
print(root/'controlled-results.png')
