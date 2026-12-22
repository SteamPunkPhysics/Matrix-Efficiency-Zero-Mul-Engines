"""Create a portable chart of the two measured timelines."""
from pathlib import Path
import json, csv, sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from analyze import ROOT
from compare import read

def trace(path):
    e=[json.loads(line) for line in (path/'events.jsonl').read_text().splitlines()]
    t0=next(r['t'] for r in e if r['phase']=='load')
    end=e[-1]['t']
    t=[];v=[]
    with (path/'samples.csv').open() as f:
        for row in csv.DictReader(f):
            n=int(row['t'])
            if t0<=n<=end:
                t.append((n-t0)/1e9)
                v.append(int(row['used'])/2**30)
    return t,v

def draw(paths):
    labels=['Our AutoStreamer','Stock PyTorch']
    data=[read(p/'summary.json') for p in paths]
    ink='#142939'; mild='#506478'; lines='#dce5e8'
    colors=['#007769','#ae4b12']
    mpl.rcParams.update({'font.family':'Segoe UI','text.color':ink,'axes.labelcolor':mild,
                 'xtick.color':mild,'ytick.color':mild,'font.size':11,'axes.spines.top':False,
                 'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
    fig=plt.figure(figsize=(13.4,8.2),facecolor='#ffffff')
    text=fig.text
    speed=data[0]['all']['tokens_s']/data[1]['all']['tokens_s']
    saving=100*(1-data[0]['whole']['max_dedicated_MiB']/data[1]['whole']['max_dedicated_MiB'])
    text(.057,.933,f'{speed:.2f}× the output rate with {saving:.1f}% less peak process VRAM',size=22,weight='bold')
    text(.058,.884,'Qwen2.5-7B   /   BF16   •   RTX 3060 Ti   •   Active 8 GB Windows desktop   •   Batch 1   •   Greedy   •   32 tokens per reply',size=11.5,color=mild)
    text(.058,.812,'GPU memory during load and generation',size=15,weight='bold')
    text(.942,.812,'Elapsed seconds from each model load',size=10.5,color=mild,ha='right')
    for k,(path,s,col) in enumerate(zip(paths,data,colors)):
        pos=.075+.462*k
        ax=fig.add_axes([pos,.55,.397,.181])
        xs,ys=trace(path)
        assert abs(max(ys)-s['whole']['max_used_MiB']/1024)<1e-8
        ax.set_ylim(0,8.35)
        ax.set_yticks([0,2,4,6,8])
        ax.set_ylabel('GiB')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=lines,lw=.8)
        ax.tick_params(length=0,pad=5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]))
        ax.set_xlim(0,xs[-1]+.02*xs[-1])
        ax.axhline(8,ls=(0,(3,2)),lw=1,color=mild)
        ax.axvspan(0,s['load']['end_s'],color='#ebeff2',zorder=0)
        with (path/'samples.csv').open() as f:
            raw=list(csv.DictReader(f))
        start=next(json.loads(l)['t'] for l in (path/'events.jsonl').read_text().splitlines() if json.loads(l)['phase']=='load')
        process=[int(t['dedicated'] or 0)/2**30 for t in raw if 0<=(int(t['t'])-start)/1e9<=xs[-1]]
        assert len(process)==len(xs) and abs(max(process)-s['whole']['max_dedicated_MiB']/1024)<1e-8
        ax.plot(xs,ys,color=mild,lw=1.25)
        ax.plot(s['peak_s'],max(ys),marker='o',markersize=4.5,color=mild)
        ax.fill_between(xs,0,process,color=col,alpha=.10)
        ax.plot(xs,process,color=col,lw=1.8)
        ax.text(.96,.19,f"Process peak   {max(process):.2f} GiB",ha='right',transform=ax.transAxes,color=col,size=12,weight='bold')
        text(pos,.757,labels[k],color=col,size=12,weight='bold')
        text(pos+.397,.757,f"Whole card peak   {max(ys):.3f} GiB",color=mild,ha='right',weight='bold',size=11)
        note='load failed' if not s['all'] else f"load {s['load']['end_s']:.1f} s"
        text(pos,.475,f"Before load {s['baseline']['used_MiB']:,} MiB   /   {note}   /   peak host RAM {s['peak_rss_MiB']/1024:.2f} GiB",size=10,color=mild)
    text(.058,.396,'Text generation by question',size=15,weight='bold')
    if all(s['all'] for s in data):
        for i,(s,col) in enumerate(zip(data,colors)):
            text([.47,.745][i],.396,f"{labels[i]}   {s['all']['tokens_s']:.2f} tokens/s",color=col,weight='bold',size=11.5)
    ax=fig.add_axes([.083,.153,.851,.205])
    ax.set_xlim(.55,11.45)
    ax.set_ylim(0,max(x['tokens_s'] for s in data for x in s['turns'])*1.21)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=lines,lw=.8)
    ax.tick_params(length=0,pad=5)
    ax.set_xticks(range(1,12),['Sky','Haiku','River']+[f'Turn {n}' for n in range(1,9)])
    ax.axvline(3.5,color='#b1c0c8',ls='--',lw=1.1)
    ax.set_ylabel('Tokens / s')
    for k,(s,col) in enumerate(zip(data,colors)):
        ys=[x['tokens_s'] for x in s['turns']]
        if not ys: continue
        xs=[i+1+(k-.5)*.335 for i in range(len(ys))]
        ax.bar(xs,ys,width=.31,color=col)
    text(.083,.075,'3 independent prompts',color=mild,size=10.5)
    text(.313,.075,'8 turns with the accumulated key/value cache',color=mild,size=10.5)
    text(.942,.075,'Gray shading shows model load',ha='right',color=mild,size=10.5)
    text(.058,.023,'Whole-device NVML samples every ~25 ms. Separate runs during normal desktop use. Rates include prompt processing and exclude model load.',color=mild,size=9.5)
    fig.savefig(ROOT/'desktop-results.png',dpi=165)
    fig.savefig(ROOT/'preview.png',dpi=82)

if __name__=='__main__':
    draw([ROOT/name for name in sys.argv[1:]])
