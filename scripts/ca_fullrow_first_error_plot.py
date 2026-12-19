"""Readable first-error counts and a matched-column attention example."""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root=Path('artifacts/fullrow_20261206_001/first_error_analysis')
    stats=json.loads((root/'first_error_statistics.json').read_text())
    probes=json.loads((root/'first_error_attention/summary.json').read_text())
    columns=Counter(r['first_error_column'] for r in stats['samples'] if not r['complete_correct'])
    stats['overall']['first_error_columns']={str(k):v for k,v in sorted(columns.items())}
    stats['overall']['boundary_first_errors']=columns[0]+columns[63]
    stats['overall']['first_errors_beyond_training']=sum(r['first_error_row']>=256 for r in stats['samples'] if not r['complete_correct'])
    stats['attention_replay_count']=len(probes)
    stats['attention_errors_reproduced']=sum(r['first_error_reproduced'] for r in probes)
    (root/'first_error_statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    chosen=next(r for r in probes if r['quadrant']=='test_rule_test_state' and r['rule_id']==131)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    labels=['2-127','128-255','256-383','384-511','512-767','768-1023','No error']
    counts=list(stats['overall']['histogram'].values())+[stats['overall']['complete_correct']]
    bars=axes[0].bar(np.arange(7),counts,color=['#638cb4']*6+['#459176'])
    axes[0].bar_label(bars)
    axes[0].axvline(1.5,color='#bb5e36',linestyle='--',label='Training ends at X255')
    axes[0].set_xticks(np.arange(7),labels,rotation=35,ha='right')
    axes[0].set(title='First-error row distribution (200 samples)',xlabel='Zero-based CA row X_t',ylabel='Samples',ylim=(0,155))
    axes[0].legend(fontsize=8)
    all_path=root/'first_error_attention_all/summary.json'
    population=json.loads(all_path.read_text()) if all_path.exists() else [chosen]
    matched=[r for r in population if r['first_error_reproduced']]
    local=np.array([np.mean([r[k]['layer4_head2_correct_neighborhood_mass'] for r in matched])*100 for k in ('early','late')])
    other=100-local
    x=np.arange(2)
    axes[1].bar(x,local,label='Correct 3 neighbors in previous row',color='#4383ac')
    axes[1].bar(x,other,bottom=local,label='All other available input tokens',color='#d8b46b')
    for i in x:
        axes[1].text(i,local[i]/2,f'{local[i]:.2f}%',ha='center',va='center',color='white',fontsize=12)
        axes[1].text(i,local[i]+other[i]/2,f'{other[i]:.2f}%',ha='center',va='center',fontsize=11)
    axes[1].set_xticks(x,['Early correct prediction\nSame cell column','First wrong prediction\nReproduced cases'])
    axes[1].set(title=f'{len(matched)} cases: mean of layer 4 / head 2',ylabel='Attention mass (%) — not accuracy',ylim=(0,118))
    axes[1].legend(loc='upper center',fontsize=8)
    fig.savefig(root/'first_error_overview.png',dpi=170)
    fig.savefig(root/'first_error_overview.svg')
    plt.close(fig)

    arrays=np.load(root/'first_error_attention/case_6.npz')
    head=arrays['late_attention'][3,1]
    row,col=chosen['first_error_row'],chosen['first_error_column']
    row_mass=head[1:1+64*row].reshape(row,64).sum(-1)
    top=np.argsort(row_mass)[-10:][::-1]
    findings={'all_first_errors':stats['overall'],'example':chosen,
        'example_layer4_head2_top_attended_rows':top.tolist(),
        'example_layer4_head2_top_row_attention':row_mass[top].tolist(),
        'probe_count':len(probes),'reproduced_error_count':sum(r['first_error_reproduced'] for r in probes),
        'all_probe_comparisons':[{'quadrant':r['quadrant'],'rule_id':r['rule_id'],'row':r['first_error_row'],'column':r['first_error_column'],
            'early_local_mass':r['early']['layer4_head2_correct_neighborhood_mass'],'late_local_mass':r['late']['layer4_head2_correct_neighborhood_mass'],
            'recent_true_coverage':r['late']['recent_true_neighborhood_coverage']} for r in probes]}
    (root/'attention_findings.json').write_text(json.dumps(findings,indent=2)+'\n')
    print(json.dumps({k:v for k,v in findings.items() if k not in ('example','all_first_errors')},indent=2))


if __name__=='__main__':
    main()
