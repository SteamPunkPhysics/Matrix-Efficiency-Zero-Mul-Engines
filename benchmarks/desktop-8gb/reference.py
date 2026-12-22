"""Offline CPU reference on the unchanged weights at every common input history."""
import contextlib
import csv
import json
import math
import os
import sys
import time
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
from bench import HERE, SNAP
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
torch.set_num_threads(6)

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def histories():
    engine,stock=[read(HERE/job/'answers.json') for job in ['engine-01','stock-01']]
    blocks=[]
    points=[]
    for name,a in engine.items():
        b=stock[name]
        if name.startswith('forum') or name=='turn1':
            blocks.append([])
            seq=blocks[-1]
        assert a['input_ids']==b['input_ids'] and len(seq)==a['cached_tokens']==b['cached_tokens']
        seq.extend(a['input_ids'])
        for k,(left,right) in enumerate(zip(a['output_ids'],b['output_ids']),1):
            points.append([name,k,left,right,len(blocks)-1,len(seq)-1])
            if left!=right or k==32: break
            seq.append(left)
    assert [len(x) for x in blocks]==[42,42,35,373] and len(points)==329
    offsets=[sum(map(len,blocks[:i])) for i in range(len(blocks))]
    rows=[offsets[p[4]]+p[5] for p in points]
    return blocks,points,rows

def fp64(blocks, rows):
    cfg=read(SNAP/'config.json')
    index=read(SNAP/'model.safetensors.index.json')['weight_map']
    assert cfg['hidden_act']=='silu' and not cfg['use_sliding_window'] and not cfg.get('rope_scaling')
    d=cfg['hidden_size']//cfg['num_attention_heads']
    repeat=cfg['num_attention_heads']//cfg['num_key_value_heads']
    lengths=[len(s) for s in blocks]
    positions=torch.cat([torch.arange(m) for m in lengths])
    angles=positions[:,None]*(1.0/(float(cfg['rope_theta'])**(torch.arange(0,d,2,dtype=torch.float64)/d)))
    sin,cos=[f(angles).repeat(1,2)[:,None,:] for f in (torch.sin,torch.cos)]
    masks=[torch.triu(torch.ones(m,m,dtype=torch.bool),diagonal=1) for m in lengths]
    def rotate(x):
        x=x.view(len(positions),-1,d)
        a,b=x.chunk(2,dim=-1)
        return x*cos+torch.cat([-b,a],dim=-1)*sin
    def attend(q,k,v):
        out=[]
        for sub in zip(q.split(lengths),k.split(lengths),v.split(lengths),masks):
            qi,ki,vi=[z.transpose(0,1) for z in sub[:3]]
            sc=qi @ ki.repeat_interleave(repeat,dim=0).transpose(1,2) / math.sqrt(d)
            prob=sc.masked_fill_(sub[3],float('-inf')).softmax(dim=-1)
            out.append((prob @ vi.repeat_interleave(repeat,dim=0)).transpose(0,1).reshape(len(sub[3]),-1))
        return torch.cat(out)
    with contextlib.ExitStack() as stack:
        files={n:stack.enter_context(safe_open(str(SNAP/n),framework='pt',device='cpu')) for n in set(index.values())}
        seen=set()
        def raw(key):
            seen.add(key)
            w=files[index[key]].get_tensor(key)
            assert w.dtype==torch.bfloat16
            return w
        def norm(x,key):
            return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+cfg['rms_norm_eps'])*raw(key+'.weight').double()
        def linear(x,key,bias=False):
            return F.linear(x,raw(prefix+key+'.weight').double(),raw(prefix+key+'.bias').double() if bias else None)
        x=raw('model.embed_tokens.weight')[torch.tensor(sum(blocks,[]))].double()
        for i in range(cfg['num_hidden_layers']):
            prefix=f'model.layers.{i}.'
            y=norm(x,prefix+'input_layernorm')
            q=rotate(linear(y,'self_attn.q_proj',True))
            k=rotate(linear(y,'self_attn.k_proj',True))
            v=linear(y,'self_attn.v_proj',True).view(len(positions),-1,d)
            x=x+linear(attend(q,k,v),'self_attn.o_proj')
            y=norm(x,prefix+'post_attention_layernorm')
            x=x+linear(F.silu(linear(y,'mlp.gate_proj'))*linear(y,'mlp.up_proj'),'mlp.down_proj')
            if i%4==3: print('FP64 layers',i+1,flush=True)
        y=norm(x[rows],'model.norm')
        w=raw('lm_head.weight')
        assert seen==set(index)
        return torch.cat([F.linear(y,chunk.double()) for chunk in w.split(8192)],dim=1)

def fp32(blocks,rows):
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(SNAP,local_files_only=True,torch_dtype=torch.bfloat16,
                                     attn_implementation='eager',low_cpu_mem_usage=True).eval()
    # Convert each original BF16 layer exactly to float32 before use, then release it.
    def cast(m,args): m.float()
    def release(m,args,out): m.to_empty(device='meta')
    for m in [model.model.embed_tokens,*model.model.layers,model.model.norm,model.lm_head]:
        m.register_forward_pre_hook(cast)
        m.register_forward_hook(release)
    ids=torch.tensor([sum(blocks,[])])
    pos=torch.cat([torch.arange(len(s)) for s in blocks])[None,:]
    allowed=torch.block_diag(*[torch.ones(len(s),len(s)).tril() for s in blocks])
    mask=torch.zeros_like(allowed).masked_fill_(allowed==0,torch.finfo(torch.float32).min)[None,None]
    return model(input_ids=ids,position_ids=pos,attention_mask=mask,use_cache=False).logits[0,rows,:]

@torch.inference_mode()
def run(mode):
    blocks,points,rows=histories()
    t=time.perf_counter()
    logits={'fp64':fp64,'fp32':fp32}[mode](blocks,rows)
    assert logits.shape==(329,152064) and torch.isfinite(logits).all()
    assert logits.dtype==getattr(torch,{'fp64':'float64','fp32':'float32'}[mode])
    tk=Tokenizer.from_file(str(SNAP/'tokenizer.json'))
    best,top=logits.topk(2,dim=-1)
    result=[]
    for i,(case,idx,e,s,block,offset) in enumerate(points):
        ref=int(top[i,0])
        entry=dict(case=case,position=idx,context_tokens=offset+1,engine=e,stock=s,ref=ref,runner_up=int(top[i,1]),
             best_score=float(best[i,0]),margin=float(best[i,0]-best[i,1]),engine_score=float(logits[i,e]),
             stock_score=float(logits[i,s]),engine_rank=int((logits[i]>logits[i,e]).sum()+1),
             stock_rank=int((logits[i]>logits[i,s]).sum()+1))
        result.append(entry)
        if e!=s: print(mode,entry,[(j,repr(tk.decode([j]))) for j in (e,s,ref)],flush=True)
    with (HERE/(mode+'-reference.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    print(mode,'engine matches',sum(p['engine']==p['ref'] for p in result),
          'stock matches',sum(p['stock']==p['ref'] for p in result),'elapsed',round(time.perf_counter()-t,2))

if __name__=='__main__':
    run(sys.argv[1])
