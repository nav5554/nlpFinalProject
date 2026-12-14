"""Plot the matched eight-pass comparisons from score.py."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out=Path(__file__).resolve().parent
with (out/'with_vs_without.csv').open() as f:
    rows=list(csv.DictReader(f))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#162C40',
                     'axes.labelcolor':'#354961','xtick.color':'#455D73','ytick.color':'#162C40'})
fig,(a,b)=plt.subplots(ncols=2,figsize=(11,4.05),gridspec_kw={'width_ratios':[1.12,1]})
fig.subplots_adjust(left=.201,right=.946,bottom=.235,top=.685,wspace=.23)
fig.text(.024,.895,'Word order recovery with and without the repetition rule',fontsize=17,weight='bold')
fig.text(.024,.82,'WikiText-2  /  128 missing sentences  /  56 articles  /  8 decoding passes',color='#455D73')
blue='#42618B'
green='#007765'
for ax in (a,b):
    ax.set_ylim(-.48,2.48)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.grid(axis='x',color='#E4EAF0',zorder=0)
    ax.set_axisbelow(True)
a.set_yticks([2,1,0],['Confidence-first','Logistic regression','MLP'])
a.set_xlim(14.9,20.15)
a.set_xticks([15,16,17,18,19,20])
b.set_xlim(-.6,5.35)
b.set_xticks([0,1,2,3,4,5])
b.set_yticks([])
b.axvline(0,color='#7E8F9E',ls='--',lw=1.2)
a.legend([Line2D([],[],marker='o',lw=0,color=c,ms=8) for c in (blue,green)],
         ['Without rule','With rule'],loc='lower center',bbox_to_anchor=(.5,1.00),ncol=2,frameon=False,handletextpad=.05,columnspacing=1)
b.set_title('Change with paired 95% interval',size=11,pad=10,weight='bold')
for i,row in enumerate(rows):
    y=2-i
    l,r,d,lo,hi=[float(row[key]) for key in ('without_rule','with_rule','change','low95','high95')]
    a.plot([l,r],[y,y],lw=3,color='#BDCDD6',zorder=2)
    for x,col,shift,align in [(l,blue,-.135,'right'),(r,green,.135,'left')]:
        a.scatter(x,y,s=90,color=col,zorder=3,edgecolors='white')
        a.text(x+shift,y,f'{x:.2f}',ha=align,va='center',color=col,weight='bold',size=10)
    b.plot([lo,hi],[y,y],lw=3,color=green,solid_capstyle='round')
    b.scatter(d,y,s=85,color=green,edgecolors='white',zorder=3)
    b.text(d,y+.18,f'{d:+.2f}',ha='center',va='bottom',weight='bold',size=10)
a.set_xlabel('Mean ROUGE-L F1 (0–100)',labelpad=6)
b.set_xlabel('Difference in ROUGE-L points',labelpad=6)
fig.text(.024,.028,'Intervals resample whole articles 10,000 times. Scores use the missing sentence only. Higher is better.',fontsize=9.5,color='#455D73')
fig.savefig(out/'comparison.png',dpi=165)
fig.savefig(out/'comparison.pdf')
