"""Rebuild memory and response metrics from monotonic timestamps, including incomplete runs."""
import csv
import json
import statistics as stats
import sys
from pathlib import Path
from bench import TARGET, FORUM, DIALOG

ROOT = Path(__file__).resolve().parent
MiB = 2**20
def write_csv(dest,rows):
    if not rows: return
    with dest.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def analyze(path):
    events=[json.loads(line) for line in (path/'events.jsonl').read_text(encoding='utf8').splitlines()]
    def find(key):
        return [x for x in events if x['event']==key]
    with (path/'samples.csv').open() as f:
        samples=[{k:int(v) if v else None for k,v in row.items()} for row in csv.DictReader(f)]
    meta=json.loads((path/'metadata.json').read_text())
    baseline=find('baseline')[0]['gpu']
    load=next(x for x in find('begin') if x['phase']=='load')
    zero=load['t']
    last=events[-1]
    finished=last['event']=='finish'
    stop=last['t'] if last['event'] in ('finish','error') else samples[-1]['t']
    def maxval(rows,key):
        return max((r[key] for r in rows if r[key]!=None),default=None)
    def span(start,end):
        rows=[r for r in samples if start<=r['t']<end]
        info=dict(start_s=(start-zero)/1e9,end_s=(end-zero)/1e9,samples=len(rows))
        for key in ('used','dedicated','shared','local','nonlocal','rss'):
            v=maxval(rows,key)
            info['max_'+key+'_MiB']=v/MiB if v is not None else None
        info['mean_used_MiB']=stats.mean(r['used'] for r in rows)/MiB if rows else None
        return info
    selected=[r for r in samples if zero<=r['t']<=stop]
    gaps=[(b['t']-a['t'])/1e6 for a,b in zip(selected,selected[1:])]
    peak=max(selected,key=lambda r:r['used'])
    load_end=find('ready')[0]['t'] if find('ready') else stop
    areas=[dict(phase='load',case='',**span(zero,load_end))]
    turns=[]
    id_rows=[]
    replies={}
    starts=[x for x in find('begin') if x['phase']=='prefill']
    previous=None
    for start in starts:
        case=start['case']
        tokens=[x for x in find('token') if x['case']==case]
        nums=[x['token_id'] for x in tokens]
        assert [r['index'] for r in tokens]==list(range(1,len(tokens)+1))
        completions=[x for x in find('answer') if x['case']==case]
        tt=[x['completed'] for x in tokens]
        first=tt[0] if tt else stop
        end=tt[-1] if completions else stop
        t0=completions[0]['start'] if completions else start['t']
        for i,tok in enumerate(tokens):
            id_rows.append(dict(case=case,token_number=i+1,token_id=tok['token_id'],
                                t_seconds=(tt[i]-zero)/1e9,elapsed_ms=(tt[i]-(tt[i-1] if i else t0))/1e6))
        a=span(start['t'],first)
        b=span(first,end)
        areas.append(dict(phase='prefill',case=case,**a))
        if tt: areas.append(dict(phase='decode',case=case,**b))
        if not completions: continue
        x=completions[0]
        assert len(nums)==TARGET and nums==x['ids'] and tt[0]==x['first'] and tt[-1]==x['end']
        assert start['context']+TARGET==x['context_after']
        if case.startswith('forum') or case=='turn1':
            assert start['cached']==0
        else:
            assert previous and start['cached']==previous['context_after']-1
            assert start['input_ids'][0]==previous['ids'][-1]
        previous=x
        replies[case]=dict(prompt=start['prompt'],full_added_text=start['text'],cached_tokens=start['cached'],
                           input_ids=start['input_ids'],output_ids=nums,decoded_text=x['text'])
        turns.append(dict(case=case,context=start['context'],new_tokens=len(nums),start_s=(t0-zero)/1e9,
                  end_s=(end-zero)/1e9,seconds=(end-t0)/1e9,first_s=(first-t0)/1e9,decode_s=(end-first)/1e9,
                  tokens_s=len(nums)*1e9/(end-t0),decode_tokens_s=(len(nums)-1)*1e9/(end-first),
                  prefill_MiB=a['max_used_MiB'],decode_MiB=b['max_used_MiB']))
    if finished:
        assert [r['prompt'] for r in replies.values()]==FORUM+DIALOG
    def aggregate(lines):
        if not lines: return None
        n=sum(r['new_tokens'] for r in lines)
        ds=sum(r['decode_s'] for r in lines)
        wall=lines[-1]['end_s']-lines[0]['start_s']
        elapsed=sum(r['seconds'] for r in lines)
        return dict(answers=len(lines),tokens=n,generation_s=elapsed,wall_s=wall,tokens_s=n/elapsed,wall_tokens_s=n/wall,
                    decode_tokens_s=(n-len(lines))/ds,mean_first_s=stats.mean(r['first_s'] for r in lines),
                    mean_reply_s=elapsed/len(lines),min_tokens_s=min(r['tokens_s'] for r in lines),
                    max_tokens_s=max(r['tokens_s'] for r in lines))
    whole=span(zero,stop)
    where=next((a for a in areas if a['start_s']<=(peak['t']-zero)/1e9<a['end_s']),{})
    summary=dict(mode=meta['mode'],baseline=baseline,utc=meta['utc'],finished=finished,
        software=find('software')[0],model=find('start')[0]['model'],revision=find('start')[0]['revision'],
        status=last['event'],error=find('error'),load=areas[0],whole=whole,peak_s=(peak['t']-zero)/1e9,
        peak_case=where.get('case'),peak_phase=where.get('phase','between phases'),
        peak_rss_MiB=max(maxval(samples,'peak_wset'),last.get('peak_rss',0))/MiB,
        peak_commit_MiB=max(maxval(samples,'peak_commit'),last.get('peak_commit',0))/MiB,
        process_lifetime_peak_gpu_MiB=maxval(samples,'used')/MiB,
        gaps_ms=dict(median=stats.median(gaps),max=max(gaps),p99=stats.quantiles(gaps,n=100)[-1]),
        all=aggregate(turns),forum=aggregate(turns[:3]),context=aggregate(turns[3:]),turns=turns)
    write_csv(path/'phases.csv',areas)
    write_csv(path/'responses.csv',turns)
    write_csv(path/'tokens.csv',id_rows)
    (path/'answers.json').write_text(json.dumps(replies,indent=2,ensure_ascii=False),encoding='utf8')
    (path/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(path.name,json.dumps({k:v for k,v in summary.items() if k not in ('software','turns','error')},indent=1))
    return summary
if __name__=='__main__':
    for name in sys.argv[1:]: analyze(ROOT/name)
