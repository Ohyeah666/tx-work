"""Figures use measurements from CSVs; no training access."""
from summarize import *
from curves import series
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter
cjk='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
plt.rcParams.update({'font.family':FontProperties(fname=cjk).get_name(),'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#35485b',
                     'text.color':'#163047','xtick.color':'#486174','ytick.color':'#486174','axes.titleweight':'bold',
                     'axes.titlesize':13,'axes.titlepad':12,'legend.frameon':False,'xtick.major.size':0,'ytick.major.size':0})
navy='#173450';orange='#c64b2e';green='#007a73';violet='#705998';gray='#8199ad'
def style(ax,axis='y'):
    ax.grid(axis=axis,color='#e4eaf0',linewidth=.9)
    ax.set_axisbelow(True)
def save(fig,name):
    fig.savefig(D/name,dpi=170,bbox_inches='tight',pad_inches=.18,facecolor='white')
    plt.close(fig)
def trainfig():
    z=series()
    fig,axs=plt.subplots(2,1,figsize=(10.1,5.15),gridspec_kw={'height_ratios':[1.75,1]},sharex=True)
    for a in axs:
        style(a)
        a.axvspan(6832,8848,facecolor='#e9f0f5',alpha=.75,zorder=-1)
    a=axs[0]
    smooth=lambda y:np.convolve(y,np.ones(32)/32,'valid')
    for k,color,lab in [('Origin',navy,'原版 Origin'),('Repro',gray,'原版 Repro'),('CNN',green,'历史 CNN + 边长'),('Full',orange,'Full')]:
        x=z[k][:len(z['Full'])]
        a.plot(x['step'][31:],smooth(x['distance']),color=color,label=lab,lw=2.4 if k=='Full' else 1.75)
    a.legend(ncol=4,loc='upper right',fontsize=10)
    a.set_title('训练路程   /   最近 32 个日志点的移动均值',loc='left')
    a.text(7840,1492,'末 64 个日志点',color=navy,ha='center',fontsize=10)
    a.set_ylim(1200,1610)
    a.set_yticks([1250,1350,1450,1550])
    axs[1].set_title('Full 激活率   /   同一平滑窗口',loc='left')
    for name,label,col in [('h7','H7',violet),('h8','H8',green)]:
        axs[1].plot(x['step'][31:],smooth(x[name])*100,color=col,label=label,lw=2)
    axs[1].set_xlim(1600,8900)
    axs[1].set_ylim(13,42)
    axs[1].set_yticks([15,25,35],['15%','25%','35%'])
    axs[1].legend(ncol=2,loc='center right')
    axs[1].set_xlabel('训练日志中的 Episode')
    fig.subplots_adjust(hspace=.39)
    save(fig,'training.png')

def pairedfig(m):
    fig,axs=plt.subplots(1,2,figsize=(10.4,4.4),sharex=True)
    for a,d in zip(axs,['complex','test']):
        style(a,'x')
        a.axvline(0,color=gray,lw=1.15,ls='--')
        subset=group(m,d)
        f=subset[subset['mode']=='full']
        for j,(mode,label) in enumerate([('disable_h7','关 H7'),('disable_h8','关 H8'),('disable_both','双关'),('repro','成熟原版')]):
            r=subset[subset['mode']==mode]
            for k,ix in enumerate([np.ones(len(f),bool),(f['done']*r['done'])==1]):
                diff=(f['distance']-r['distance'])[ix]
                mid=np.mean(diff)
                y=3-j+(.14 if k==0 else -.14)
                ci=intervals(diff)
                a.plot(ci,[y,y],color=[orange,green][k],lw=2)
                a.scatter(mid,y,s=35,c=[orange,green][k],edgecolors='white',linewidths=.7,zorder=3,
                          label=('全部地图','双方完成')[k] if not j else None)
                a.text(ci[1]+3,y,f'{mid:+.1f}',va='center',fontsize=9,color=[orange,green][k])
        a.set_title(d+'   /   100 图',loc='left')
        a.set_yticks(range(4),['成熟原版','双关','关 H8','关 H7'])
        a.set_ylim(-.6,3.55)
        a.set_xticks([-50,0,50,100,150])
        a.set_xlim(-65,180)
    axs[0].legend(loc='lower left',ncol=2,bbox_to_anchor=(-.03,-.28))
    fig.text(.61,-.025,'均值差及 95% 地图重采样区间     ·     正值表示 Full 更远',ha='center',fontsize=10)
    fig.subplots_adjust(wspace=.28)
    save(fig,'paired.png')
def tracefig(z):
    fig,axs=plt.subplots(1,2,figsize=(10,3.1),sharey=True)
    for a,i,idx,j,name in zip(axs,[66,79],[40,19],[71,41],['img_9933.png','img_9920.png']):
        style(a)
        x=z[(z['dataset']=='test')&(z['index']==i)]
        a.axvspan(idx,128,facecolor='#fcefe9')
        a.plot(x['step'],x['coverage']*100,color=navy,lw=2.4)
        a.axvline(idx,color=orange,ls='--',lw=1)
        a.scatter([j],[100],color=green,zorder=4)
        a.annotate(f'单步干预后第 {j} 步完成',(j,100),xytext=(0,9),textcoords='offset points',ha='center',color=green,fontsize=9.3)
        a.set_title(name,loc='left')
        a.text((idx+128)/2,40 if i==79 else 66,'两节点循环\n覆盖率 '+format(x['coverage'][-1],'.1%'),ha='center',va='center',color=orange,fontsize=10)
        a.set_xlim(0,128);a.set_ylim(0,120);a.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%'])
        a.set_xticks([0,32,64,96,128]);a.set_xlabel('已执行动作数')
    axs[0].set_ylabel('Full 动作前覆盖率')
    save(fig,'loops.png')
if __name__=='__main__':
    trainfig()
    m=read('maps.csv')
    assert len(m)==1000
    pairedfig(m)
    tracefig(read('states.csv'))
