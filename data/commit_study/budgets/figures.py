"""Publish all 24 methods by metric with a common vertical scale within each column."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages

BASE=Path(__file__).resolve().parent
with (BASE/'results.csv').open() as f:
    data={(int(r['passes']),r['method']):r for r in csv.DictReader(f)}
ink='#142E3F'
slate='#516778'
grid='#DBE4EA'
on='#00786E'
off='#9B4B28'
tint='#F1F6F8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':slate,'ytick.color':slate,'pdf.fonttype':42,'axes.unicode_minus':False})
passes=[4,8,16,32]
ranks={'confidence':'Confidence-first','lr':'Logistic regression','mlp':'MLP'}
metrics=[
 ('exact_pct','Exact recovery','Higher is better',[4,5,6,7,8],(3.85,8.1),lambda v:f'{v:.0f}%'),
 ('bertscore_F1','BERTScore F1','Higher is better',[.845,.855,.865,.875,.885],(.843,.887),lambda v:f'{v:.3f}'),
 ('rougeL_F1','ROUGE-L F1','Higher is better',[14,15,16,17,18,19,20],(13.8,20.1),lambda v:f'{v:.0f}'),
 ('repeated_sentence_pct','Repeated phrases','Lower is better',[0,20,40,60,80],(-3,86),lambda v:f'{v:.0f}%')]

def val(n,r,m,flag):
    return float(data[n,r+'_'+flag][m])

def grid_chart():
    fig,axs=plt.subplots(3,4,figsize=(14.5,8.75))
    fig.subplots_adjust(left=.167,right=.97,top=.769,bottom=.138,wspace=.32,hspace=.36)
    fig.text(.025,.928,'How the repetition rule changes sentence infilling',weight='bold',size=22)
    fig.text(.026,.875,'WikiText-2 test   /   128 missing sentences   /   5,076 tokens   /   Frozen MDLM',size=12,color=slate)
    legend=[Line2D([0],[0],color=off,linestyle='--',marker='o',markerfacecolor='white',lw=2,ms=7),
            Line2D([0],[0],color=on,marker='o',lw=2.4,ms=7)]
    fig.legend(legend,['Rule off','Rule on'],loc='upper right',bbox_to_anchor=(.98,.92),frameon=False,ncol=2,
               fontsize=12,handlelength=2.25,columnspacing=1.6)
    for col,(metric,title,better,ticks,lim,fmt) in enumerate(metrics):
        ax=axs[0,col]
        mid=(ax.get_position().x0+ax.get_position().x1)/2
        fig.text(mid,.815,title,size=14,ha='center',weight='bold')
        fig.text(mid,.79,better,color=slate,size=10,ha='center')
        for row,(rank,name) in enumerate(ranks.items()):
            ax=axs[row,col]
            box=ax.get_position()
            if col==0:
                fig.text(.025,(box.y0+box.y1)/2,name.replace('Logistic regression','Logistic\nregression').replace('Confidence-first','Confidence-\nfirst'),va='center',size=14,weight='bold',linespacing=1.2)
            if col==0 and row:
                fig.add_artist(Line2D([.024,.975],[box.y1+.036]*2,color=grid,lw=1,transform=fig.transFigure))
            ax.spines[:].set_visible(False)
            ax.set_yticks(ticks)
            ax.set_ylim(*lim)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos,fmt=fmt:fmt(v)))
            ax.tick_params(length=0,labelsize=10,pad=6)
            ax.set_xticks(range(4),[str(x) for x in passes])
            ax.set_xlim(-.15,3.15)
            ax.set_axisbelow(True)
            ax.grid(axis='y',color=grid,lw=.85)
            for flag,color,style,face in [('plain',off,'--','white'),('counts',on,'-',on)]:
                y=[val(n,rank,metric,flag) for n in passes]
                assert min(y)>lim[0] and max(y)<lim[1], (metric,rank,y)
                ax.plot(range(4),y,linestyle=style,color=color,linewidth=2.2,marker='o',ms=6.7,
                        markerfacecolor=face,markeredgewidth=1.6,markeredgecolor=color)
    fig.text(.555,.071,'Decoding passes',size=12,ha='center',weight='bold')
    fig.text(.025,.019,'Repeated phrases measure the share of completions with a repeated three-word sequence, ignoring case and punctuation. All scores use the missing sentence only.',size=10,color=slate)
    return fig

def numbers():
    fig=plt.figure(figsize=(14.5,8.75))
    fig.text(.025,.921,'Scores at each decoding budget',size=22,weight='bold')
    fig.text(.026,.87,'Each pair shows the same ranker on the same passages. BERTScore and ROUGE-L are sentence averages.',size=12,color=slate)
    x=[.025,.202,.337,.512,.687,.865]
    for k,(pos,label) in enumerate(zip(x,['Ranker','Passes','Exact recovery','BERTScore F1','ROUGE-L F1','Repeated phrases'])):
        fig.text(pos,.804,label,ha='left' if k==0 else 'center',weight='bold',size=13)
        if k>=2:
            for dx,flag,col in [(-.043,'Off',off),(.043,'On',on)]:
                fig.text(pos+dx,.764,flag,color=col,ha='center',size=11,weight='bold')
    rows=[(n,r) for n in passes for r in ranks]
    for j,(n,r) in enumerate(rows):
        y=.712-.046*j-.011*(j//3)
        if j//3 in (0,2):
            fig.add_artist(Rectangle((.02,y-.023),.949,.0463,transform=fig.transFigure,facecolor=tint,edgecolor='none',zorder=0))
        fig.text(x[0],y,ranks[r],va='center',size=12)
        fig.text(x[1],y,str(n),ha='center',va='center',weight='bold',size=12)
        for pos,(metric,*_),pattern in zip(x[2:],metrics,['{:.2f}%','{:.4f}','{:.2f}','{:.1f}%']):
            for dx,flag,col in [(-.043,'plain',off),(.043,'counts',on)]:
                fig.text(pos+dx,y,pattern.format(val(n,r,metric,flag)),ha='center',va='center',size=12.5,color=col)
    fig.add_artist(Line2D([.02,.969],[.741]*2,color=grid,lw=1,transform=fig.transFigure))
    one=data[1,'one_shot']
    fig.text(.025,.098,'One-shot reference',size=11,weight='bold')
    fig.text(.20,.098,'1',ha='center',size=11)
    for pos,(metric,*_),pattern in zip(x[2:],metrics,['{:.2f}%','{:.4f}','{:.2f}','{:.1f}%']):
        fig.text(pos,.098,pattern.format(float(one[metric])),ha='center',size=11)
    fig.text(.025,.036,'Higher scores favor recovery and similarity. Lower repetition is better. One-shot fills every blank in one pass, so the order has no effect.',size=10.5,color=slate)
    return fig

if __name__=='__main__':
    fig1=grid_chart()
    fig2=numbers()
    fig1.savefig(BASE/'trends.png',dpi=155)
    fig2.savefig(BASE/'table.png',dpi=155)
    with PdfPages(BASE/'comparison.pdf') as pdf:
        pdf.savefig(fig1)
        pdf.savefig(fig2)
    plt.close('all')
