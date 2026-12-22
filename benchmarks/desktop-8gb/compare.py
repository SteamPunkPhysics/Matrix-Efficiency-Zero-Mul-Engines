"""Check exact input and output IDs and give both peak and throughput details."""
import json
import csv
from pathlib import Path
import sys
from analyze import ROOT, write_csv
import statistics as st

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def compare(a,b):
    data=[read(p/'summary.json') for p in (a,b)]
    runs=[read(p/'answers.json') for p in (a,b)]
    assert data[0]['revision']==data[1]['revision']
    assert data[0]['mode']=='engine' and data[1]['mode']=='stock'
    assert data[0]['software']['torch']==data[1]['software']['torch']
    rows=[]
    same_history=True
    for name in runs[0]:
        if name not in runs[1]: continue
        left,right=[run[name] for run in runs]
        assert left['full_added_text']==right['full_added_text']
        if name.startswith('forum') or name=='turn1': same_history=True
        if same_history: assert left['input_ids']==right['input_ids']
        ids=left['output_ids']
        ref=right['output_ids']
        assert len(ids)==len(ref)
        diffs=[i+1 for i,(x,y) in enumerate(zip(ids,ref)) if x!=y]
        print(name,'same inputs',same_history,'first difference',diffs[:1],'matches',len(ids)-len(diffs))
        for i,(x,y) in enumerate(zip(ids,ref),1):
            rows.append(dict(case=name,identical_initial_history=same_history,position=i,engine=x,stock=y,
                             match=x==y,identical_prefix=same_history and (not diffs or i<=diffs[0])))
        same_history=bool(same_history and not diffs)
    write_csv(ROOT/'id-comparison.csv',rows)
    for key in ('forum','context','all'):
        x,y=[s[key] for s in data]
        if x and y and x['tokens']==y['tokens']:
            print(key,'tokens',x['tokens'],'rates',x['tokens_s'],y['tokens_s'],'speed ratio',x['tokens_s']/y['tokens_s'])
    for path,summary in zip((a,b),data):
        events=[json.loads(line) for line in (path/'events.jsonl').read_text().splitlines()]
        zero=next(e['t'] for e in events if e['phase']=='load')
        ready=next((e['t'] for e in events if e['event']=='ready'),None)
        end=events[-1]['t']
        with (path/'samples.csv').open() as f:
            samples=[r for r in csv.DictReader(f) if zero<=int(r['t'])<=end]
        assert all(int(r['used'])+int(r['free'])==8192*2**20 for r in samples)
        assert all(int(r['t'])<int(s['t']) for r,s in zip(samples,samples[1:]))
        peaks=[]
        for row in csv.DictReader((path/'phases.csv').open()):
            if row['samples']=='0': raise ValueError(f'no samples for {row}')
            peaks.append(float(row['max_used_MiB']))
        assert max(peaks)<=summary['whole']['max_used_MiB']
        if ready:
            gen=[r for r in samples if int(r['t'])>=ready]
            print(path.name,'after load mean/peak MiB',
                  [(k,round(st.mean(int(r[k]) for r in gen if r[k])/2**20,2),
                      round(max(int(r[k]) for r in gen if r[k])/2**20,2))
                   for k in ('used','dedicated','shared','rss')])
    return rows

if __name__=='__main__':
    compare(*[ROOT/x for x in sys.argv[1:]])
