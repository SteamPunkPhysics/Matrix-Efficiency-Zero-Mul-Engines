"""Independent recomputation from the event log and raw sampling timeline. No GPU required."""
import csv
import json
from pathlib import Path
from statistics import median
from tokenizers import Tokenizer
from bench import HERE, SNAP, FORUM, DIALOG

def read_json(p): return json.loads(p.read_text(encoding='utf8'))

def verify(path):
    events=[json.loads(x) for x in (path/'events.jsonl').read_text(encoding='utf8').splitlines()]
    assert read_json(path/'exit.json')['code']==0 and events[-1]['event']=='finish'
    assert not any(x['event']=='error' for x in events)
    out=read_json(path/'summary.json')
    data=read_json(path/'answers.json')
    tok=Tokenizer.from_file(str(SNAP/'tokenizer.json'))
    t0=next(r['t'] for r in events if r['phase']=='load')
    ready=next(r['t'] for r in events if r['event']=='ready')
    replies=[r for r in events if r['event']=='answer']
    tokens=[r for r in events if r['event']=='token']
    entries=[r for r in events if r['phase']=='prefill']
    assert len(replies)==len(entries)==11 and len(tokens)==352
    assert len({r['case'] for r in entries})==11
    assert all(r['t']<=s['t'] for r,s in zip(events,events[1:]))
    assert out['baseline']['used_MiB']==int(next(r['gpu']['raw'] for r in events if r['event']=='baseline').split(',')[-1])
    with (path/'samples.csv').open() as f:
        rows=[(int(s['t']),int(s['used']),int(s['peak_wset'])) for s in csv.DictReader(f)]
    peak=lambda start,end:max(u for t,u,_ in rows if start<=t<end)/1048576
    stop=events[-1]['t']
    assert peak(t0,stop)==out['whole']['max_used_MiB']
    assert peak(t0,ready)==out['load']['max_used_MiB']
    assert peak(t0,replies[2]['end'])==max([out['load']['max_used_MiB']]+[y[z] for y in out['turns'][:3] for z in ('prefill_MiB','decode_MiB')])
    assert max(rss for t,u,rss in rows)/1048576==out['peak_rss_MiB']
    prev=[]
    for n,(prompt,r,a) in enumerate(zip(FORUM+DIALOG,entries,replies)):
        assert prompt==r['prompt']
        if n<=3: prev=[]
        assert r['cached']==max(0,len(prev)-1)
        assert r['input_ids']==prev[-1:]+tok.encode(r['text'],add_special_tokens=False).ids
        if n<3: assert r['text']==prompt
        prev=prev[:r['cached']]+r['input_ids']
        assert len(prev)==r['context']
        ids=[k['token_id'] for k in tokens if k['case']==a['case']]
        assert len(ids)==32 and ids==data[a['case']]['output_ids']
        assert tok.decode(ids,skip_special_tokens=False)==data[a['case']]['decoded_text']
        prev+=ids
        assert peak(r['t'],a['first'])==out['turns'][n]['prefill_MiB']
        assert peak(a['first'],a['end'])==out['turns'][n]['decode_MiB']
    assert len(prev)==391
    for key,part in [('all',replies),('forum',replies[:3]),('context',replies[3:])]:
        t=sum(r['end']-r['start'] for r in part)/1e9
        rate=sum(len(r['ids']) for r in part)/t
        assert abs(rate-out[key]['tokens_s'])<1e-9
    print(path.name,'OK: 11 prompts / 352 IDs, retained history, 23 phase maxima, throughput, baseline and host peak.')
    return data

if __name__=='__main__':
    import sys
    for p in sys.argv[1:]: verify(HERE/p)
