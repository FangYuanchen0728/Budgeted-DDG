"""Project only the frozen image teacher target into the original class-text span."""
from contextlib import contextmanager
import hashlib, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def tensor_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


@contextmanager
def projection_precision(device_type):
    # Local to the cheap target projection/audit; original teacher and student
    # forward/backward retain their existing precision flags.
    previous = torch.backends.cuda.matmul.allow_tf32
    previous_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
        torch.set_float32_matmul_precision(previous_precision)
        assert torch.backends.cuda.matmul.allow_tf32 == previous
        assert torch.get_float32_matmul_precision() == previous_precision


@torch.no_grad()
def build_basis(sd, dataset, classnames, asset_path=None):
    start = time.perf_counter()
    actual = sd.clip_cls.weight.detach().cpu()
    texts = F.normalize(sd.text_feature.detach().cpu().double(), dim=-1)
    counts = {"PACS":7,"VLCS":5,"TerraIncognita":10,"OfficeHome":65,"DomainNet":345}
    assert len(classnames) == len(set(classnames))
    if dataset in counts:
        assert len(classnames) == counts[dataset]
    assert list(texts.shape) == list(actual.shape) == [len(classnames), 768]
    # Optionally compare archived vocabulary heads when provided; the basis
    # always comes from the current teacher's native text features.
    asset_sha = None
    if asset_path is not None and Path(asset_path).exists():
        asset_path = Path(asset_path)
        asset_sha = hashlib.sha256(asset_path.read_bytes()).hexdigest()
        with np.load(asset_path) as stored:
            key = dataset + "_weights"
            if key in stored:
                old = torch.from_numpy(stored[key].copy()).double()
                similarity = F.normalize(actual.double(),dim=1) @ F.normalize(old,dim=1).T
                assert torch.equal(similarity.argmax(dim=1), torch.arange(len(classnames)))
                assert bool((similarity.diagonal() > .9999).all())
    assert torch.allclose(texts,F.normalize(actual.double(),dim=-1),atol=1e-6,rtol=1e-5)
    assert sd.prompt_style == 2
    rendered = [name.replace('_',' ') for name in classnames]
    assert sd._get_templates(rendered) == ['a photo of a {class_name}.']
    # Full thin SVD: no PCA truncation, selected rank or spectrum tuning.
    _, singular, vh = torch.linalg.svd(texts, full_matrices=False)
    tol = max(texts.shape)*torch.finfo(torch.float64).eps*singular[0]
    assert int((singular>tol).sum())==len(classnames), 'Unexpected rank deficiency; no rank rescue'
    basis64=vh.T.contiguous()
    eye=torch.eye(len(classnames),dtype=torch.float64)
    orth=float((basis64.T@basis64-eye).abs().max())
    reconstruction=float((texts@basis64@basis64.T-texts).abs().max())
    assert orth<1e-10 and reconstruction<1e-10
    device = sd.text_feature.device
    basis=basis64.float().to(device); text_vectors=texts.float().to(device)
    with projection_precision(device.type):
        fp32_orth=float((basis.T@basis-torch.eye(len(classnames),device=basis.device)).abs().max())
        fp32_reconstruction=float((text_vectors@basis@basis.T-text_vectors).abs().max())
    assert fp32_orth<1e-5 and fp32_reconstruction<1e-5
    audit=dict(dataset=dataset,rank=len(classnames),all_singular_values=singular.tolist(),
               numerical_rank_tolerance=float(tol),condition_number=float(singular[0]/singular[-1]),
               full_basis_no_truncation=True,centered=False,teacher_target_only=True,
               orthogonality_fp64=orth,text_reconstruction_fp64=reconstruction,
               orthogonality_fp32=fp32_orth,text_reconstruction_fp32=fp32_reconstruction,
               asset_sha256=asset_sha,
               original_classifier_sha256=tensor_sha(actual),basis_sha256=tensor_sha(basis),
               classnames=list(classnames),rendered_classnames=rendered,
               setup_seconds=time.perf_counter()-start,
               interpretation='Class inner products/top1 retained; confidence can change. Orthogonal complement is not identified as style.')
    return basis,text_vectors,audit


class SubspaceDFC:
    def __init__(self, arm, basis, texts, original_dfc):
        assert arm in ['ddg','projected_image','text_only']
        self.arm=arm;self.basis=basis;self.texts=texts;self.original_dfc=original_dfc
        self.audit=False;self.last={};self.last_geometry={}
        assert not basis.requires_grad and not texts.requires_grad

    @torch.no_grad()
    def project_target(self,img):
        with projection_precision(img.device.type):
            v=img.detach().float()
            projected=(v@self.basis)@self.basis.T
            norms=projected.norm(dim=-1)
            assert torch.isfinite(projected).all() and bool((norms>1e-6).all()), 'Degenerate projected teacher target; stop without fallback'
            before=v@self.texts.T;after=projected@self.texts.T
            err=float((before-after).abs().max())
            assert torch.allclose(before,after,atol=1e-6,rtol=1e-5), ('Class inner product mismatch',err)
            assert torch.equal(before.argmax(1),after.argmax(1)), 'Teacher top1 changed by numerical projection'
            audit=dict(inner_product_max_error=err,teacher_top1_equal=True,
                       projected_norm_min=float(norms.min()),projected_norm_mean=float(norms.mean()),projected_norms=norms.cpu().tolist(),
                       original_norm_mean=float(v.norm(dim=-1).mean()))
        assert not projected.requires_grad
        return projected,audit

    def __call__(self,img,txt,proj,feat,labels,lmd):
        assert lmd==.5 and proj.shape[-1]==768
        target=img;projection_audit={}
        if self.arm=='projected_image':
            target,projection_audit=self.project_target(img)
            self.last_geometry=projection_audit
        elif self.arm=='text_only':target=txt
        # DDG's return is the exact original function; the other arms only change
        # its first target. text_only gives .5*text+.5*text, not .5*text.
        result=self.original_dfc(target,txt,proj,lmd)
        if self.audit:
            with torch.no_grad():
                h=proj/proj.norm(dim=-1,keepdim=True)
                image_loss=-F.cosine_similarity(h,target).mean()
                text_loss=-F.cosine_similarity(h,txt).mean()
                if self.arm=='text_only':assert torch.equal(result.detach(),text_loss)
                self.last=dict(image_loss=float(image_loss),text_loss=float(text_loss),
                               target_sha=tensor_sha(target),text_target_sha=tensor_sha(txt),raw_image_sha=tensor_sha(img),
                               target_requires_grad=target.requires_grad,**projection_audit)
        return result
