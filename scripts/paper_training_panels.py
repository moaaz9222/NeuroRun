"""Split the nine recorded validation histories into readable column figures."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/paper'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,
    'xtick.labelsize':8,'ytick.labelsize':8,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False})
manifest=json.loads((OUT/'figure_manifest.json').read_text())
manifest=[r for r in manifest if not r['name'].startswith('17_learning_curves')]
for group in range(3):
    start=group*3+1
    fig,axes=plt.subplots(3,1,figsize=(3.8,4.15),layout='constrained')
    for ax,subject in zip(axes,range(start,start+3)):
        path=ROOT/f'artifacts/models/fusion_v2/training/fusion_A{subject:02d}_fusion/selection/progress.json'
        progress=json.loads(path.read_text())
        history=progress['history']
        ax.plot([v['epoch'] for v in history],[100*v['val_balanced_accuracy'] for v in history],
                color='#7656a0',lw=1)
        ax.axvline(progress['best_epoch'],color='#b66b28',ls='--',lw=.8)
        ax.axhline(25,color='#777777',ls=':',lw=.7)
        ax.set(ylim=(0,100),ylabel='Val. BA (%)',title=f'A{subject:02d}')
        ax.grid(alpha=.15)
    axes[-1].set_xlabel('Epoch')
    key=f'17_learning_curves_{group+1}'
    fig.savefig(OUT/f'figures/{key}.png',dpi=300,bbox_inches='tight',pad_inches=.06)
    fig.savefig(OUT/f'figures/{key}.svg',bbox_inches='tight',pad_inches=.06)
    plt.close(fig)
    manifest.append({'name':key,'kind':'measured',
        'origin':f'saved fusion T-run-6 validation histories, A{start:02d}-A{start+2:02d}',
        'png':f'figures/{key}.png','svg':f'figures/{key}.svg'})
(OUT/'figure_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Three column-sized validation-history figures created.')
