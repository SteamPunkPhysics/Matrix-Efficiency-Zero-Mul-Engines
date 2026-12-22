"""Recheck the matched stock repeat and the separate engine configuration."""
import csv
import json
from analyze import ROOT,write_csv
from compare import read

def secondary():
    folders=['engine-01','stock-01','unfolded-01','stock-02']
    default,stock,alternate,repeat=records=[read(ROOT/name/'summary.json') for name in folders]
    answers=[read(ROOT/name/'answers.json') for name in folders]
    assert all(d['finished'] and d['all']['answers']==11 and d['all']['tokens']==352 for d in records)
    for k in ['torch','cuda','transformers']:
        assert len({r['software'][k] for r in records})==1
    assert len({r['revision'] for r in records})==1
    initial,extra=[read(ROOT/name/'engine.json') for name in ('engine-01','unfolded-01')]
    assert initial['folded_rmsnorms']==56 and extra['folded_rmsnorms']==0
    assert initial['autostreamer']['budget_bytes']==extra['autostreamer']['budget_bytes']
    times=[]
    for name in folders:
        with (ROOT/name/'tokens.csv').open() as f:
            times.append({(x['case'],int(x['token_number'])):float(x['elapsed_ms'])/1000 for x in csv.DictReader(f)})
    rows=[]
    first_split=[]
    for case in answers[0]:
        if case.startswith('forum') or case=='turn1':
            same=True
        assert len({a[case]['full_added_text'] for a in answers})==1
        if same: assert answers[2][case]['input_ids']==answers[3][case]['input_ids']
        for pos,tokens in enumerate(zip(*[a[case]['output_ids'] for a in answers]),1):
            if same and tokens[2]!=tokens[3]: first_split.append((case,pos))
            rows.append(dict(case=case,position=pos,engine_1=tokens[0],stock_1=tokens[1],
                           engine_2=tokens[2],stock_2=tokens[3],same_history_pair_2=same,
                           engine_2_s=times[2][case,pos],stock_2_s=times[3][case,pos]))
            same=bool(same and tokens[2]==tokens[3])
    write_csv(ROOT/'all-output-ids.csv',rows)
    aligned=[r for r in rows if r['same_history_pair_2']]
    common=[sum(r[k] for r in aligned) for k in ['engine_2_s','stock_2_s']]
    result=dict(stock_repeated=sum(r['stock_1']==r['stock_2'] for r in rows),first_splits=first_split,
        ratio=alternate['all']['tokens_s']/repeat['all']['tokens_s'],
        speed_with_load=repeat['whole']['end_s']/alternate['whole']['end_s'],
        time_saved_with_load_pct=100*(1-alternate['whole']['end_s']/repeat['whole']['end_s']),
        dedicated_saved_pct=100*(1-alternate['whole']['max_dedicated_MiB']/repeat['whole']['max_dedicated_MiB']),
        same_history_steps=len(aligned),same_history_time=common,same_history_ratio=common[1]/common[0],
        forum_ratio=alternate['forum']['tokens_s']/repeat['forum']['tokens_s'],
        series_ratios=[r['seconds']/e['seconds'] for e,r in zip(alternate['turns'],repeat['turns'])])
    (ROOT/'second-pair.json').write_text(json.dumps(result,indent=2))
    return result

if __name__=='__main__': print(secondary())
