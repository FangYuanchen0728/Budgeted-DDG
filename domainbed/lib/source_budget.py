"""Predeclared source-only, class-stratified nested data budgets.
No augmentation changes, target subsampling, global RNG calls or donor pools.
"""
import hashlib,json,math
from pathlib import Path
import numpy as np
from domainbed.lib.misc import seed_hash

def choose_positions(split,fraction,trial_seed,env):
    assert fraction in (0.25,0.5,1.0)
    if fraction==1.0:return list(range(len(split)))
    pools={}
    for pos,key in enumerate(split.keys):
        label=int(split.underlying_dataset.samples[int(key)][1])
        pools.setdefault(label,[]).append(pos)
    selected=[]
    for label,positions in sorted(pools.items()):
        ranked=np.array(positions,dtype=np.int64)
        np.random.RandomState(seed_hash('source_budget_v1',trial_seed,env,label)).shuffle(ranked)
        selected.extend(ranked[:max(1,math.floor(len(ranked)*fraction))].tolist())
    return sorted(selected)

def apply_source_budget(in_splits,out_splits,test_envs,args,hparams):
    from domainbed.datasets import _SplitDataset
    fraction=float(hparams['source_train_fraction'])
    meta={'dataset':args.dataset,'target_envs':list(test_envs),'fraction_requested':fraction,
          'trial_seed':args.trial_seed,'sampler':'class-stratified nested; original split order retained',
          'rounding':'max(1,floor(class_train_count*fraction))','environments':[]}
    new=[]
    for env,((ins,w),(outs,ow)) in enumerate(zip(in_splits,out_splits)):
        assert w is None and ow is None,'Protocol currently requires unweighted sampling'
        source=env not in test_envs
        positions=choose_positions(ins,fraction,args.trial_seed,env) if source else list(range(len(ins)))
        keys=[int(ins.keys[i]) for i in positions]
        if not source or fraction==1.0:chosen=ins
        else:
            chosen=_SplitDataset(ins.underlying_dataset,keys)
            chosen.transforms=ins.transforms.copy()
        assert not (set(keys)&set(int(i) for i in outs.keys))
        counts={}
        for key in keys:
            y=int(ins.underlying_dataset.samples[key][1]);counts[y]=counts.get(y,0)+1
        meta['environments'].append({'env':env,'source':source,'full_in_n':len(ins),'used_in_n':len(keys),
            'used_in_keys':keys,'out_keys':[int(i) for i in outs.keys],'class_counts':counts})
        new.append((chosen,w))
    digest=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    hparams['source_budget_manifest_sha256']=digest
    hparams['source_budget_counts']=[m['used_in_n'] for m in meta['environments']]
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_rank()==0:
        p=Path(args.out_dir)/('source_budget_TE'+'-'.join(map(str,test_envs))+'.json')
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(dict(meta,manifest_sha256=digest),indent=2))
    return new
