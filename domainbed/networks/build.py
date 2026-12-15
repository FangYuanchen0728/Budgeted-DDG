import os
import torch
from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler

class UnNormalize(object):
    """Unformalize image as: image = (image * std) + mean
    """

    def __init__(self, mean, std):
        self.mean = torch.tensor(mean)
        self.std = torch.tensor(std)

    def __call__(self, tensor):
        """
        Args:
            tensor: A tensor of shape [C, H, W] or [N, C, H, W]

        Returns:
            tensor: A tensor of shape [C, H, W] or [N, C, H, W]
        """
        std = self.std.to(tensor.device)
        mean = self.mean.to(tensor.device)
        if tensor.ndim == 3:
            std, mean = (std.view(-1, 1, 1), mean.view(-1, 1, 1))
        elif tensor.ndim == 4:
            std, mean = (std.view(1, -1, 1, 1), mean.view(1, -1, 1, 1))
        tensor = tensor * std + mean
        return tensor

class VQVAEUnNormalize(UnNormalize):
    """Unformalize image as:
    First: image = (image * std) + mean
    Second: image = (image * 2) - 1
    """

    def __call__(self, tensor):
        """
        Args:
            tensor (Tensor): Tensor image of size (C, H, W) or (N, C, H, W)
                             to be unnormalized.
        Returns:
            Tensor: UnNormalized image.
        """
        tensor = super().__call__(tensor)
        tensor = 2 * tensor - 1
        return tensor

def load_sd_model(config, device):
    if config.model.sd_version != '1-4' or not config.model.use_flash:
        raise ValueError('Only the aligned SD 1.4 pipeline path is supported')
    model_id = os.environ.get('DDG_SD_MODEL', 'CompVis/stable-diffusion-v1-4')
    local_only = os.path.isdir(model_id)
    scheduler = EulerDiscreteScheduler.from_pretrained(model_id, subfolder='scheduler', local_files_only=local_only)
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, scheduler=scheduler, torch_dtype=torch.bfloat16, local_files_only=local_only
    ).to(device)
    pipe.encode_prompt('test test test', device, 1, True)
    vae, unet = pipe.vae.to(device), pipe.unet.to(device)
    for model in [vae, unet]:
        model.eval().requires_grad_(False)
    renormalizer = VQVAEUnNormalize(mean=config.input.mean, std=config.input.std)
    return vae, unet, scheduler, renormalizer
