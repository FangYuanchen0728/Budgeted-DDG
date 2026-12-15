"""Uniform domain-stratified sampling; full-domain negative reference is upstream."""
import hashlib
import torch
import torch.distributed as dist

def choose(sizes,rho,step,device):
 assert rho in (1.0,.75,.5,.25) and len(set(sizes))==1
 if rho==1:return None
 if rho==.5 and sizes[0]%2:
  from odd_budget import half_indices
  assert dist.is_initialized() and dist.get_world_size()==2
  return half_indices(sizes,step,dist.get_rank(),device)
 assert all(int(n*rho)==n*rho and n*rho>=1 for n in sizes)
 rank=dist.get_rank() if dist.is_initialized() else 0
 g=torch.Generator(device='cpu');g.manual_seed(20261127+100003*int(step)+1009*rank)
 ids=[];start=0
 for n in sizes:
  ids.append(torch.randperm(n,generator=g)[:int(n*rho)]+start);start+=n
 return torch.cat(ids).sort().values.to(device)

def sha(x):return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def record(m,latent,t,noise,neg,ids):
 if not getattr(m,'budget_audit',False):return
 assert not neg.requires_grad
 m.budget_trace={k:sha(v) for k,v in dict(latent=latent,t=t,noise=noise,negative=neg).items()}
 m.budget_trace['indices']=None if ids is None else ids.cpu().tolist()
