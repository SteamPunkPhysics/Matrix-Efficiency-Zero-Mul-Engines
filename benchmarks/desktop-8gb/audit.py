import csv
import json
from analyze import ROOT
from statistics import mean
from compare import read

def measure(path):
    events=[json.loads(s) for s in (path/'events.jsonl').read_text().splitlines()]
    at=lambda event: next(e for e in events if e['event']==event)
    start=at('begin')['t']
    ready=at('ready')['t']
    last=at('finish')['t']
    with (path/'samples.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if ready<=int(r['t'])<=last]
    metrics={k:mean(int(r[k]) for r in rows)/2**30 for k in ['used','dedicated','shared','rss','local','nonlocal']}
    for k,alias in [('local','dedicated'),('nonlocal','shared')]:
        metrics[k+'_different_samples']=sum(r[k]!=r[alias] for r in rows)
        assert max(int(r[k]) for r in rows)==max(int(r[alias]) for r in rows)
    metrics.update(weight_bytes=at('step')['weight_bytes'],torch_allocated=at('ready')['torch_allocated'],
                   attention=at('step')['attention'],map_s=(at('step')['t']-start)/1e9)
    return metrics

def audit():
    paths=[ROOT/'engine-01',ROOT/'stock-01']
    e,s=[measure(p) for p in paths]
    assert e['attention']==s['attention']=='sdpa' and e['weight_bytes']==s['weight_bytes']
    with (ROOT/'id-comparison.csv').open() as f:
        comparisons=list(csv.DictReader(f))
    assert len(comparisons)==352 and all(x['identical_initial_history']=='True' for x in comparisons)
    same=[i for i,x in enumerate(comparisons) if x['identical_prefix']=='True']
    matched={x['case'] for x in comparisons}-{x['case'] for x in comparisons if x['match']=='False'}
    tokens=[]
    for p in paths:
        with (p/'tokens.csv').open() as f:
            part=list(csv.DictReader(f))
            assert [(x['case'],x['token_number']) for x in part]==[(x['case'],x['position']) for x in comparisons]
            tokens.append(part)
    times=[sum(float(part[i]['elapsed_ms'])/1000 for i in same) for part in tokens]
    assert len(same)==329 and len(matched)==9
    a,b=[read(p/'summary.json') for p in paths]
    full=[sum(t['seconds'] for t in summary['turns'] if t['case'] in matched) for summary in [a,b]]
    paired=[y['seconds']/x['seconds'] for x,y in zip(a['turns'],b['turns'])]
    crossing=[i+1 for i,(l,r) in enumerate(zip(*tokens)) if float(l['t_seconds'])<float(r['t_seconds'])]
    assert crossing==list(range(crossing[0],353))
    result=dict(engine=e,stock=s,identical_replies=len(matched),matching_times=full,identical_ratio=full[1]/full[0],
        common_decisions=len(same),same_history_time=times,same_history_ratio=times[1]/times[0],ratios=paired,
        overtook=crossing[0],times_at_crossing=[float(p[crossing[0]-1]['t_seconds']) for p in tokens],
        peak_dedicated_saved_pct=(1-a['whole']['max_dedicated_MiB']/b['whole']['max_dedicated_MiB'])*100,
        avg_dedicated_saved_pct=(1-e['dedicated']/s['dedicated'])*100,avg_rss_saved_pct=(1-e['rss']/s['rss'])*100,
        generation_wait_saved_pct=(1-a['all']['generation_s']/b['all']['generation_s'])*100)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result
if __name__=='__main__': print(json.dumps(audit(),indent=2))
