"""Offline Qwen 7B test on an active Windows desktop. Python 3.13 + PyTorch + HF."""
import argparse
import csv
import ctypes as C
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
BACKEND = Path(os.environ.get('ZERO_MUL_BACKEND_DIR', str(HERE.parent.parent / 'rust_backend'))).resolve()
REV = 'd149729398750b98c0af14eb82c78cfe92750796'
MODEL = 'Qwen/Qwen2.5-7B'


def resolve_snapshot(allow_download: bool = False) -> Path:
    override = os.environ.get('QWEN_7B_SNAPSHOT_DIR')
    if override and Path(override).exists():
        return Path(override).resolve()
    roots = []
    if os.environ.get('HF_HUB_CACHE'):
        roots.append(Path(os.environ['HF_HUB_CACHE']))
    if os.environ.get('HUGGINGFACE_HUB_CACHE'):
        roots.append(Path(os.environ['HUGGINGFACE_HUB_CACHE']))
    if os.environ.get('HF_HOME'):
        roots.append(Path(os.environ['HF_HOME']) / 'hub')
    roots.append(Path.home() / '.cache/huggingface/hub')
    roots.append(Path('D:/hf_offload/huggingface_hub'))
    for root in roots:
        cand = root / 'models--Qwen--Qwen2.5-7B/snapshots' / REV
        if cand.exists():
            return cand.resolve()
    if allow_download:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo_id=MODEL, revision=REV)).resolve()
    return roots[0] / 'models--Qwen--Qwen2.5-7B/snapshots' / REV


SNAP = resolve_snapshot(allow_download=False)
TARGET = 32
FORUM = [
    'Explain in two sentences why the sky is blue.',
    'Write a haiku about a lighthouse in winter.',
    'List three differences between a river and a road.',
]
DIALOG = [
    'Why does the sky usually look blue during the day?',
    'How does that same effect change the colors of a sunset?',
    'What changes if the air contains smoke from a forest fire?',
    'How would that smoke affect a lighthouse seen across the bay?',
    'Why might a ship also need a foghorn?',
    'How would a sailor estimate distance from a flash and a delayed horn?',
    'If the delay is six seconds, roughly how far away is the lighthouse?',
    'Which factors could make that estimate inaccurate?',
]
clock = time.perf_counter_ns
def dump(x):
    return json.dumps(x, ensure_ascii=True, default=str)

def smi():
    line = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=name,driver_version,display_active,memory.total,memory.used',
                                    '--format=csv,noheader,nounits'],text=True).strip()
    name,driver,display,total,used = [s.strip() for s in line.split(',')]
    return dict(name=name,driver=driver,display_active=display,total_MiB=int(total),used_MiB=int(used),raw=line)

def worker(args, out):
    import psutil
    proc = psutil.Process()
    log = (out/'events.jsonl').open('w',buffering=1,encoding='utf8')
    state = dict(phase='startup',case='',output_number=None)
    def event(kind, **data):
        record = dict(t=clock(),event=kind,**state,**data)
        print(dump(record),file=log)
        if kind in ('begin','baseline','answer','error','finish','ready','step'):
            print(kind, data.get('summary',data.get('message',state['case']+' '+state['phase'])),flush=True)
    def phase(name,case='',number=None,**data):
        state.update(phase=name,case=case,output_number=number)
        event('begin',**data)
    try:
        event('start',mode=args.mode,model=MODEL,revision=REV,utc=dt.datetime.now(dt.timezone.utc).isoformat(),
              pid=os.getpid(),python=sys.version,framework='framework-v1.1 507e59913dd0fe184c163a6a8a4601383a573729',
              backend_reference='5294f8e97429c9ba7b75d12adaec2e70abdfe832')
        import torch, transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if BACKEND.exists():
            sys.path.insert(0,str(BACKEND))
        if args.mode in ('engine','unfolded'):
            from zero_mul_bf16 import patch_hybrid_gpu_llm, get_hybrid_vram_stats
        snap_dir = resolve_snapshot(allow_download=not args.offline)
        local_only = bool(args.offline or snap_dir.exists())
        tok=AutoTokenizer.from_pretrained(snap_dir,local_files_only=local_only)
        event('software',torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,
              cpu_threads=torch.get_num_threads(),host_ram=psutil.virtual_memory().total)
        base=smi()
        event('baseline',gpu=base,available_ram=psutil.virtual_memory().available,summary=base['raw'])
        phase('load')
        dev=torch.device('cuda:0')
        model=AutoModelForCausalLM.from_pretrained(snap_dir,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,
                                                   local_files_only=local_only).eval()
        event('step',summary='BF16 weights mapped on CPU',attention=model.config._attn_implementation,
              weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),dtype=str(model.dtype))
        if args.mode in ('engine','unfolded'):
            budget=None
            if args.mode=='unfolded':
                budget=json.loads((HERE/'engine-01/engine.json').read_text())['autostreamer']['budget_bytes']
            stats=patch_hybrid_gpu_llm(model,device=dev,codebook_bits=0,max_vram_bytes=budget,fold_rmsnorm=args.mode=='engine',
                        fuse_siblings=True,fuse_swiglu_mlp=True,compress_embeddings=True,include_untied_lm_head=True,
                        free_original_weights=True,release_cpu_plan_on_gpu=True)
            (out/'engine.json').write_text(dump(stats),encoding='utf8')
        else:
            model.to(dev)
        torch.cuda.synchronize()
        event('ready',summary='Model on GPU, starting prompts',peak_rss=proc.memory_info().peak_wset,
              torch_allocated=torch.cuda.memory_allocated(),torch_peak=torch.cuda.max_memory_allocated())
        def runset(name, prompts):
            cache=None
            tail=None
            history=[]
            for i,prompt in enumerate(prompts,1):
                case=f'{name}{i}'
                phase('prepare',case)
                if name=='forum':
                    cache=tail=None
                    history=[]
                text=prompt if name=='forum' else ('\n\n' if i>1 else '')+'Question: '+prompt+'\nAnswer:'
                suffix=tok.encode(text,add_special_tokens=False)
                input_ids=([tail] if tail is not None else [])+suffix
                history.extend(suffix)
                x=torch.tensor([input_ids],device=dev,dtype=torch.long)
                cached=int(cache.get_seq_length()) if cache is not None else 0
                assert cached+len(input_ids)==len(history),(case,cached,len(input_ids),len(history))
                torch.cuda.synchronize()
                generated=[]
                phase('prefill',case,1,prompt=prompt,text=text,input_ids=input_ids,cached=cached,context=len(history))
                start=clock()
                for j in range(1,TARGET+1):
                    state['output_number']=j
                    result=model(input_ids=x,past_key_values=cache,use_cache=True,num_logits_to_keep=1)
                    cache=result.past_key_values
                    x=result.logits[:,-1:,:].argmax(dim=-1)
                    val=int(x.item())
                    del result
                    torch.cuda.synchronize()
                    t=clock()
                    generated.append(val)
                    if j==1:
                        first=t
                        phase('decode',case,2)
                    event('token',index=j,token_id=val,completed=t)
                end=t
                tail=generated[-1]
                history.extend(generated)
                phase('record',case)
                seconds=(end-start)/1e9
                event('answer',ids=generated,text=tok.decode(generated,skip_special_tokens=False),
                      start=start,first=first,end=end,seconds=seconds,context_after=len(history),
                      peak_rss=proc.memory_info().peak_wset,torch_peak=torch.cuda.max_memory_allocated(),
                      summary=f'{case}: {len(history)-TARGET} in context, {TARGET} out in {seconds:.3f} s, {TARGET/seconds:.3f} tok/s')
        with torch.inference_mode():
            runset('forum',FORUM)
            runset('turn',DIALOG)
        phase('complete')
        if args.mode in ('engine','unfolded'):
            event('streaming',stats=get_hybrid_vram_stats(model,0))
        event('finish',peak_rss=proc.memory_info().peak_wset,peak_commit=proc.memory_info().peak_pagefile)
    except BaseException as exc:
        event('error',message=str(exc),error_type=type(exc).__name__,trace=traceback.format_exc(),
              peak_rss=proc.memory_info().peak_wset,peak_commit=proc.memory_info().peak_pagefile)
        raise
    finally:
        log.close()

class Counters:
    class Val(C.Structure):
        _fields_=[('status',C.c_uint),('v',C.c_longlong)]
    class Item(C.Structure):
        pass
    Item._fields_=[('name',C.c_wchar_p),('x',Val)]
    def __init__(self):
        self.p=C.WinDLL('pdh')
        self.q=C.c_void_p()
        self.check(self.p.PdhOpenQueryW(None,0,C.byref(self.q)))
        self.hs=[]
        for name in ('Dedicated','Shared','Local','Non Local'):
            h=C.c_void_p()
            self.check(self.p.PdhAddEnglishCounterW(self.q,r'\GPU Process Memory(*)\%s Usage'%name,0,C.byref(h)))
            self.hs.append(h)
    @staticmethod
    def check(code):
        if code: raise OSError(hex(code&0xffffffff))
    def value(self,h,prefix):
        n,count=C.c_uint(),C.c_uint()
        def get(b):
            return self.p.PdhGetFormattedCounterArrayW(h,0x400,C.byref(n),C.byref(count),b)&0xffffffff
        for _ in range(4):
            if get(None)!=0x800007d2: return None
            buf=C.create_string_buffer(n.value)
            err=get(buf)
            if err==0x800007d2: continue
            self.check(err)
            items=C.cast(buf,C.POINTER(self.Item))
            vals=[items[i].x.v for i in range(count.value)
                  if items[i].x.status<2 and items[i].name.lower().startswith(prefix)]
            return sum(vals) if vals else None
    def sample(self,pid):
        self.check(self.p.PdhCollectQueryData(self.q))
        return [self.value(h,f'pid_{pid}_') for h in self.hs]
    def close(self):
        self.p.PdhCloseQuery(self.q)

def observe(args,out):
    import psutil
    pdh=Counters()
    nv=C.WinDLL('nvml.dll')
    handle=C.c_void_p()
    mem=(C.c_ulonglong*3)()
    util=(C.c_uint*2)()
    Counters.check(nv.nvmlInit_v2())
    Counters.check(nv.nvmlDeviceGetHandleByIndex_v2(0,C.byref(handle)))
    detail=subprocess.check_output(['nvidia-smi','-i','0','-q'],text=True)
    info=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),t=clock(),gpu=smi(),
              display=[s.strip() for s in detail.splitlines() if 'Display Attached' in s or 'Display Active' in s],
              interval_ms=25,mode=args.mode,system_ram=psutil.virtual_memory().total)
    out.mkdir(parents=True,exist_ok=False)
    (out/'metadata.json').write_text(dump(info))
    print(dump(info),flush=True)
    offline_env = {'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'} if (args.offline or SNAP.exists()) else {}
    env={**os.environ,**offline_env,'TOKENIZERS_PARALLELISM':'false',
         'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1'}
    cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),args.mode,args.name,'--worker',*(['--offline'] if args.offline else [])]
    with (out/'samples.csv').open('w',newline='',buffering=1) as csvfile, (out/'console.txt').open('w',encoding='utf8') as log:
        writer=csv.writer(csvfile)
        writer.writerow('t,used,free,gpu_pct,mem_pct,rss,peak_wset,commit,peak_commit,available,dedicated,shared,local,nonlocal'.split(','))
        child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        proc=psutil.Process(child.pid)
        tick=clock()
        try:
            while child.poll() is None:
                t=clock()
                Counters.check(nv.nvmlDeviceGetMemoryInfo(handle,C.byref(mem)))
                rc=nv.nvmlDeviceGetUtilizationRates(handle,C.byref(util))
                try:
                    p=proc.memory_info()
                except psutil.NoSuchProcess:
                    break
                try:
                    counters=pdh.sample(child.pid)
                except OSError:
                    counters=[None]*4
                writer.writerow([t,mem[2],mem[1],*(list(util) if not rc else [None,None]),p.rss,p.peak_wset,
                                p.pagefile,p.peak_pagefile,psutil.virtual_memory().available,*counters])
                tick=max(tick+25_000_000,clock())
                time.sleep(max(0,(tick-clock())/1e9))
        finally:
            pdh.close()
            nv.nvmlShutdown()
        code=child.wait()
    (out/'exit.json').write_text(dump(dict(code=code,utc=dt.datetime.now(dt.timezone.utc).isoformat(),t=clock())))
    print((out/'console.txt').read_text(encoding='utf8',errors='replace')[-2300:].encode('ascii','replace').decode())
    return code

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['engine','stock','unfolded'])
    parser.add_argument('name')
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--offline',action='store_true',help='Require pre-cached local Hugging Face snapshot only.')
    args=parser.parse_args()
    assert Path(args.name).name==args.name and args.name not in ('.','..')
    out=HERE/args.name
    if args.worker: worker(args,out)
    else: sys.exit(observe(args,out))
