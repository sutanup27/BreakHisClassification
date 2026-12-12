"""Render descriptive M3 research figures from verified saved predictions only."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.run_m3 import OUT,read,require,save,e
from tools.m3_analysis import mean


def main():
    require(6)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    summaries=read('balanced_summaries.json')
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    colors={'magnitude':'#3274a1','taylor':'#e1812c','random':'#3a923a'}
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for col,model in enumerate(('resnet18','vgg')):
        for row,phase in enumerate(('before','after')):
            ax=axes[row,col]
            for ranking,color in colors.items():
                for seed,marker in [(102,'o'),(103,'^')]:
                    points=[s[phase]['malignant'] for s in summaries if s['case']['model']==model and s['case']['ranking']==ranking and s['case']['seed']==seed]
                    ax.scatter([p['mean_loss_delta'] for p in points],[p['tail_mean_loss_delta'] for p in points],
                        color=color,marker=marker,alpha=.75,label=ranking+f' / s{seed}')
            ax.axhline(0,color='gray',lw=.7);ax.axvline(0,color='gray',lw=.7)
            ax.set_title(f'{model}: '+('immediate damage' if phase=='before' else 'after adaptation vs sham'))
            ax.set_xlabel('Mean malignant-group loss change')
            ax.set_ylabel('Worst-quarter malignant-group loss change')
            ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('M3 output ablations: average and concentrated damage (positive = harm)')
    fig.savefig(figures/'damage.png',dpi=160);plt.close(fig)
    damage=read('group_damage.json')
    group_ids=sorted(g for g,v in damage[0]['before'].items() if v['target']==1)
    fig,axes=plt.subplots(2,1,figsize=(12,7),layout='constrained')
    for ax,phase in zip(axes,('before','after')):
        matrix=[];labels=[]
        for model in ('resnet18','vgg'):
            for seed in (102,103):
                subset=[r for r in damage if r['case']['model']==model and r['case']['seed']==seed]
                matrix.append([mean([r[phase][g]['loss_delta'] for r in subset]) for g in group_ids]);labels.append(model+f' / s{seed}')
        matrix=np.array(matrix);bound=max(float(np.abs(matrix).max()),1e-9)
        im=ax.imshow(matrix,cmap='coolwarm',vmin=-bound,vmax=bound,aspect='auto')
        ax.set_yticks(range(4),labels);ax.set_xticks(range(len(group_ids)),group_ids,rotation=35,ha='right',fontsize=8)
        ax.set_title('Before adaptation' if phase=='before' else 'After adaptation, relative to no-ablation sham')
        fig.colorbar(im,ax=ax,label='Mean signed loss change across 24 probes')
    fig.suptitle('Nine malignant filename groups: descriptive damage across seeds')
    fig.savefig(figures/'groups.png',dpi=160);plt.close(fig)
    save('verification/figures.json',dict(status='verified',source_step=6,
        files={str(p.relative_to(OUT)):e.digest(p) for p in figures.glob('*.png')},
        note='Saved-data descriptive figures; no new inference, training or significance claim'))
    print('Rendered M3 damage and group figures')


if __name__=='__main__':main()
