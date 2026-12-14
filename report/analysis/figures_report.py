"""Run from the checkout on the saved budget outputs with numpy and matplotlib."""
from collections import Counter
import csv, json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out = Path('tmp/pdfs/paper')
out.mkdir(exist_ok=True,parents=True)
data = Path('data/commit_study/budgets')
def read(path):
    return list(csv.DictReader((data/path).open()))
scores = {(int(x['passes']),x['method']):x for x in read('results.csv')}
hits = {(int(x['passes']),x['method']):x for x in read('hit_types.csv')}
budgets = [4,8,16,32]
labels = {'confidence':'Confidence', 'lr':'Logistic', 'mlp':'MLP'}
with (out/'scores.tex').open('w') as tab:
    for p in budgets:
        if p!=4: print(r'\midrule',file=tab)
        for m,label in labels.items():
            cells = [str(p) if m=='confidence' else '',label]
            for col,n in [('exact_pct',2),('bertscore_F1',4),('rougeL_F1',2),('repeated_sentence_pct',1)]:
                for mode in ['plain','counts']:
                    value = float(scores[p,m+'_'+mode][col])
                    cells.append(f'{value:.{n}f}')
            print(' & '.join(cells)+r' \\',file=tab)
# Exact hits and expected matches under within-sentence uniform permutation.
refs=json.loads((data.parent/'test/manifest.json').read_text())['rows']
articles,ix=np.unique([r['article'] for r in refs],return_inverse=True)
n=len(articles)
rng=np.random.default_rng(53)
weights=np.vstack([np.bincount(draw,minlength=n) for draw in rng.integers(n,size=(10000,n))])
obs={}
for ranker in labels:
    for mode in ('plain','counts'):
        m=ranker+'_'+mode
        agg=np.zeros((n,5))
        preds=json.loads((data/'predictions'/('08_'+m+'.json')).read_text())
        for i,(r,v) in enumerate(zip(refs,preds,strict=True)):
            assert r['window_start']==v['window_start']
            gen=v['fill_ids']
            g=r['reference_ids']
            ids=Counter(gen)
            ok=[t for t,y in zip(gen,g,strict=True) if t==y]
            shuf=sum(ids[t] for t in g)/len(g)
            agg[ix[i]] += [len(g),len(ok),shuf,len(ok)-shuf,sum(t not in (262,11) for t in ok)]
        obs[m]=agg
        assert agg[:,1].sum()==float(hits[8,m]['exact_hits'])
        assert agg[:,4].sum()==float(hits[8,m]['all_other_hits'])
        print(m,agg.sum(0).round(3))
for lhs,rhs in [('mlp_plain','confidence_plain'),('mlp_counts','confidence_counts'),('mlp_counts','lr_counts')]:
    diff=obs[lhs][:,1:]-obs[rhs][:,1:]
    lengths=obs[lhs][:,:1]
    boot=(weights@diff)/(weights@lengths)*100
    print(lhs,'minus',rhs,'exact, shuffle, excess, other (percentage points)')
    print(np.vstack((diff.sum(0)/lengths.sum()*100,np.percentile(boot,[2.5,97.5],axis=0))).round(3))
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8.4,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,
                     'axes.labelcolor':'#162736','text.color':'#162736',
                     'xtick.color':'#30414e','ytick.color':'#30414e'})
blue,amber,teal='#225283','#f0bc67','#027d74'
keys = [(1,'one_shot')]+[(8,m+'_'+mode) for mode in ['plain','counts'] for m in labels]
y=np.array([7.2,5.8,4.8,3.8,2.4,1.4,.4])
fig,ax=plt.subplots(figsize=(5.48,2.08))
fig.subplots_adjust(left=.25,right=.991,bottom=.012,top=.835)
x=np.zeros(len(keys))
for col,desc,color in [('all_other_hits','Other tokens',blue),('lowercase_the_with_space','“ the”',amber),('comma','Comma',teal)]:
    a=np.array([int(hits[k][col]) for k in keys])
    ax.barh(y,a,left=x,height=.79,label=desc,color=color)
    for j in range(len(a)):
        if a[j]>=32:
            ax.text(x[j]+a[j]/2,y[j],str(a[j]),ha='center',va='center',fontsize=7.6,color='#142330' if color==amber else 'white')
    x+=a
for v,h in zip(x,y):
    ax.text(v+6,h,str(int(v)),ha='left',va='center',weight='bold',fontsize=8)
ax.set_yticks(y,['One-shot']+list(labels.values())+[v+' + rule' for v in labels.values()])
ax.set_ylim(-.1,7.8)
ax.set_xticks([])
ax.set_xlim(0,466)
ax.legend(loc='lower center',bbox_to_anchor=(.41,.989),frameon=False,ncols=3,handlelength=1.2,columnspacing=1.6)
fig.savefig(out/'matches.pdf')
plt.close(fig)
# Show the probability of seeing a repeated phrase at each pass budget.
fig,axes=plt.subplots(1,2,sharey=True,figsize=(5.48,1.96))
fig.subplots_adjust(left=.083,right=.976,top=.73,bottom=.208,wspace=.11)
for mode,title,ax in zip(('plain','counts'),('Without rule','With rule'),axes):
    for m,c,style,marker in zip(labels,[blue,'#b25517',teal],['-','--','-.'],['o','s','^']):
        vals=[float(scores[p,m+'_'+mode]['repeated_sentence_pct']) for p in budgets]
        ax.plot(range(4),vals,style,marker=marker,markersize=4.3,markeredgecolor='white',markeredgewidth=.38,lw=1.65,color=c,label=labels[m])
    ax.set_xticks(range(4),budgets)
    ax.set_yticks(range(0,101,25),[str(v)+'%' for v in range(0,101,25)])
    ax.set(xlim=(-.1,3.1),ylim=(-2,101))
    ax.set_title(title,fontsize=8.6,fontweight='bold',pad=4)
    ax.grid(axis='y',color='#d6dfe3',linewidth=.6)
    ax.set_axisbelow(True)
axes[0].legend(ncols=3,bbox_to_anchor=(1.02,1.56),loc='upper center',frameon=False,columnspacing=1.7,handletextpad=.5)
fig.text(.53,.013,'Model passes',ha='center',va='bottom')
fig.savefig(out/'budget.pdf')
