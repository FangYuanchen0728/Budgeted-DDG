from domainbed.lib.public_alignment import detached_domain_mean
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T
import random
import os
from omegaconf import OmegaConf
from domainbed import networks
from transformers import CLIPModel, CLIPTokenizer
from domainbed.algorithms import Algorithm
from domainbed.networks.build import load_sd_model
from tqdm import tqdm
from contextlib import ExitStack
from torch.utils.checkpoint import checkpoint
dims = {'RN50': 1024, 'RN101': 512, 'ViT-B/32': 512, 'ViT-B/16': 512, 'ViT-L/14': 768}
import torch.distributed as dist

def is_master():
    return not dist.is_initialized() or dist.get_rank() == 0

@torch.no_grad()
def prepare_vae_latent(batch, autoencoder, image_renormalizer):
    """A helper function to prepare latent code from VQVAE
    Args:
        batch: a dictionary with following entries:
               - image_gen: a tensor of shape (1, 3, H, W)
               - image_disc: a tensor of shape (1, 3, H, W)
        autoencoder: a autoencoder that encodes images to latent space (VQVAE)
        image_renoramlizer: a function that unnorm and renorm dataset processed
                            images in consistent with the normalization used
                            by the autoencoder

    Returns:
        latent: a tensor of shape (1, C, H, W)
    """
    renormed_image = image_renormalizer(batch).detach()
    x0 = autoencoder.encode(renormed_image).latent_dist.mean
    latent = x0 * 0.18215
    return latent

def initiate_time_steps(total_timestep, batch_size, config):
    """A helper function to initiate time steps for the diffusion model.

    Args:
        step: An integer of the constant step
        total_timestep: An integer of the total timesteps of the diffusion model
        batch_size: An integer of the batch size
        config: A config object

    Returns:
        timesteps: A tensor of shape [batch_size,] of the time steps
    """
    if config.tta.rand_timestep_equal_int:
        interval_val = total_timestep // batch_size
        start_point = random.randint(0, interval_val - 1)
        timesteps = torch.tensor(list(range(start_point, total_timestep, interval_val))).long()
        return timesteps
    elif config.tta.random_timestep_per_iteration:
        return torch.randint(0, total_timestep, (batch_size,)).long()
    else:
        return torch.randint(0, total_timestep, (batch_size,)).long()

class SD_Teacher(nn.Module):

    def __init__(self, hparams, device):
        super().__init__()
        config_path = hparams['sd_config_path']
        if not os.path.exists(config_path):
            raise FileNotFoundError(f'Config file not found at: {config_path}')
        config = OmegaConf.load(config_path)
        self.config = config
        self.checkpoint_frozen_unet = bool(hparams.get('checkpoint_frozen_unet', False))
        classnames = [name.replace('_', ' ') for name in hparams['class_names']]
        vae, unet, scheduler, image_renormalizer = load_sd_model(config, device)
        vae.eval()
        unet.eval()
        if self.checkpoint_frozen_unet:
            dropout = getattr(unet.config, 'dropout', 0.0) or 0.0
            if float(dropout) != 0.0:
                raise ValueError('checkpoint_frozen_unet requires a zero-dropout frozen UNet')

            def checkpoint_block(module, *args):
                return checkpoint(module.__call__, *args, use_reentrant=False, preserve_rng_state=True)
            unet.enable_gradient_checkpointing(gradient_checkpointing_func=checkpoint_block)
        self.dtype_unet = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.dtype_teacher = torch.float32
        self.unet_model = unet.to(self.dtype_unet)
        self.autoencoder = vae.to(self.dtype_unet)
        self.config = config
        self.image_renormalizer = image_renormalizer
        self.scheduler = scheduler
        clip_model_id = os.environ.get('DDG_CLIP_TEACHER', 'openai/clip-vit-large-patch14')
        self.clip_model = CLIPModel.from_pretrained(clip_model_id, torch_dtype=self.dtype_teacher).to(device)
        self.clip_tokenizer = CLIPTokenizer.from_pretrained(clip_model_id)
        self.clip_model.eval()
        self.clip_model.requires_grad_(False)
        self.prompt_style = hparams['prompt_style']
        templates = self._get_templates(classnames)
        self.clip_cls, self.class_text_embeddings, self.text_feature, self.dummy_class_embeddings, self.insert_idx, self.eos_embedding, self.suffix_seq = get_zeroshot_classifier(classnames=classnames, templates=templates, clip_model=self.clip_model, tokenizer=self.clip_tokenizer, device=device, classifier_dtype=self.dtype_teacher, condition_dtype=self.dtype_unet)
        if is_master():
            print(f'Init Done.')
            print(f'Teacher (Classifier) dtype: {self.clip_cls.weight.dtype}')
            print(f'UNet Condition dtype: {self.class_text_embeddings.dtype}')

    def forward(self, images):
        """
        推理时的 Forward 函数
        """
        with torch.no_grad():
            image_features = self.clip_model.get_image_features(pixel_values=images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            image_features = image_features.float()
        logits = self.clip_cls(image_features)
        return (logits, image_features)

    def _unet_pred_noise(self, x_start, t, noise, context):
        """A helper function to predict noise using the U-Net

        Args:
            x_start: A tensor of shape [1, C, H, W]
            t: A tensor of shape [num_timesteps]
            noise: A tensor of shape [num_timesteps, C, H, W]
            context: A tensor of shape [1, C] or [1, num_tokens, C]

        Returns:
            pred_noise: A tensor of shape [num_timesteps, C, H, W]
        """
        device = t.device
        nt = t.shape[0]
        alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        noised_latent = x_start * (alphas_cumprod[t] ** 0.5).view(-1, 1, 1, 1).to(device) + noise * ((1 - alphas_cumprod[t]) ** 0.5).view(-1, 1, 1, 1).to(device)
        expanded_context = context.expand(nt, -1, -1)

        def run_unet(latent_arg, timestep_arg, context_arg):
            return self.unet_model(latent_arg, timestep_arg, encoder_hidden_states=context_arg).sample
        pred_noise = run_unet(noised_latent, t, expanded_context)
        return pred_noise

    def _get_templates(self, classnames):
        if self.prompt_style == 1:
            print('Prompt Template: \\{class\\}')
            templates = ['{class_name}']
        elif self.prompt_style == 2:
            print('Prompt Template: a photo of a \\{class\\}')
            templates = ['a photo of a {class_name}.']
        elif self.prompt_style == 3:
            print('Prompt Template: a \\{dom\\} photo of a \\{class\\}')
            templates = ['an art of a {class_name}', 'a clipart of a {class_name}', 'a photo of a {class_name} product', 'a photo of a {class_name}']
        elif self.prompt_style == 4:
            print('Prompt Template: a \\{dom\\} photo of a \\{small/big\\} \\{class\\}')
            templates = ['an art photo of a {size} {{class_name}}', 'a clipart photo of a {size} {{class_name}}', 'a product photo of a {size} {{class_name}}', 'a real photo of a {size} {{class_name}}']
        elif self.prompt_style == 5:
            print('Prompt Template: a \\{dom\\} photo of a \\{class\\} w/o target')
            templates = ['an art of a {class_name}', 'a clipart of a {class_name}', 'a photo of a {class_name} product', 'a photo of a {class_name}']
        elif self.prompt_style == 6:
            classnames_idx = [str(i) for i in range(len(classnames))]
            print('Prompt Template: a photo of a \\{class_label\\}')
            templates = ['a photo of a {class_name}']
        return templates

def get_zeroshot_classifier(classnames, templates, clip_model, tokenizer, device, classifier_dtype=torch.float32, condition_dtype=torch.bfloat16):
    """
    生成 Zero-shot 权重和 SD Condition。
    
    Args:
        classifier_dtype: 用于分类头的精度 (建议 float32 以用于蒸馏)
        condition_dtype: 用于 UNet 的精度 (建议 bf16)
    """
    logit_scale = clip_model.logit_scale.exp().float()
    zeroshot_weights = []
    sd_weights = []
    with torch.no_grad():
        for classname in tqdm(classnames):
            texts = [template.format(class_name=classname) for template in templates]
            inputs = tokenizer(texts, padding='max_length', max_length=77, truncation=True, return_tensors='pt').to(device)
            class_embeddings = clip_model.get_text_features(**inputs)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            class_embeddings = class_embeddings.mean(dim=0, keepdim=True)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            zeroshot_weights.append(class_embeddings)
            text_outputs = clip_model.text_model(**inputs)
            seq_embeddings = text_outputs.last_hidden_state
            sd_weights.append(seq_embeddings[0])
        dummy_texts = ['']
        dummy_inputs = tokenizer(dummy_texts, padding='max_length', max_length=77, truncation=True, return_tensors='pt').to(device)
        dummy_class_embeddings = clip_model.text_model(**dummy_inputs).last_hidden_state
        eos_embedding = dummy_class_embeddings[0, 1, :]
        suffix_seq = dummy_class_embeddings[0, 1:]
    zeroshot_weights = torch.cat(zeroshot_weights, dim=0).to(dtype=classifier_dtype)
    text_feature = zeroshot_weights
    sd_weights = torch.stack(sd_weights, dim=0).to(dtype=condition_dtype)
    zeroshot_weights *= logit_scale
    target_template = templates[0]
    prefix_str = target_template.split('{class_name}')[0]
    prefix_ids = tokenizer.encode(prefix_str)
    insert_idx = len(prefix_ids) - 1
    classification_head = ClassificationHead(normalize=True, weights=zeroshot_weights)
    return (classification_head, sd_weights, text_feature, dummy_class_embeddings, insert_idx, eos_embedding, suffix_seq)

class ClassificationHead(torch.nn.Linear):

    def __init__(self, normalize, weights, biases=None):
        output_size, input_size = weights.shape
        super().__init__(input_size, output_size)
        self.normalize = normalize
        if weights is not None:
            self.weight = torch.nn.Parameter(weights.clone())
        if biases is not None:
            self.bias = torch.nn.Parameter(biases.clone())
        else:
            self.bias = torch.nn.Parameter(torch.zeros_like(self.bias))

    def forward(self, inputs):
        if self.normalize:
            inputs = inputs / inputs.norm(dim=-1, keepdim=True)
        return super().forward(inputs)

class Feature_Trans_Module_two_layer(nn.Module):

    def __init__(self, input_dim=100, out_dim=256):
        super(Feature_Trans_Module_two_layer, self).__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, out_dim), nn.LayerNorm(out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))

    def forward(self, input_feat):
        return self.net(input_feat)

class DistillDiffusion(Algorithm):
    """DDG with an optional AdaIN cross-view condition and style classification."""
    transforms = {'x_sd': T.Compose([T.RandomResizedCrop(256, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.ColorJitter(0.3, 0.3, 0.3, 0.3), T.RandomGrayscale(p=0.1), T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])}

    def __init__(self, input_shape, num_classes, num_domains, hparams, sd_model):
        super(DistillDiffusion, self).__init__(input_shape, num_classes, num_domains, hparams)
        self.hparams = hparams
        self.lmd = hparams['lmd']
        self.cls_num = num_classes
        self.dom_num = num_domains + 1
        self.temperature = 1.0
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.featurizer = networks.Featurizer(input_shape, self.hparams)
        self.embed_dim = dims[hparams['clip_backbone']]
        self.classifier = sd_model.clip_cls
        for param in self.classifier.parameters():
            param.requires_grad = False
        self.proj_lyr = Feature_Trans_Module_two_layer(self.featurizer.n_outputs, self.embed_dim)
        self.network = nn.Sequential(self.featurizer, self.proj_lyr, self.classifier)
        self.stage1_steps = hparams.get('stage1_steps', 500)
        self.current_stage = 0

    def set_stage(self, stage):
        """
        统一管理训练阶段切换：冻结/解冻参数，设置优化器。
        这是最标准的 Transfer Learning 写法。
        """
        if self.current_stage == stage:
            return
        self.current_stage = stage
        if is_master():
            print(f'\n[Algorithm] Switching to Stage {stage}...')
        if stage == 1:
            self.featurizer.eval()
            self.optimizer = torch.optim.Adam(self.proj_lyr.parameters(), lr=self.hparams['lr'], weight_decay=self.hparams['weight_decay'])
        elif stage == 2:
            self.featurizer.requires_grad_(True)
            self.featurizer.train()
            bb_mult = float(self.hparams.get('stage2_backbone_lr_mult', 0.1))
            freeze_proj = bool(self.hparams.get('freeze_proj_stage2', False))
            if freeze_proj:
                # Match original ICME'26 VL2V-dmdg-ddp: omit proj_lyr from optimizer without
                # setting requires_grad_(False), so DDP buckets stay non-empty during SWAD copy.
                params = [{'params': self.featurizer.parameters(), 'lr': self.hparams['lr'] * bb_mult}]
            else:
                params = [{'params': self.featurizer.parameters(), 'lr': self.hparams['lr'] * bb_mult}, {'params': self.proj_lyr.parameters(), 'lr': self.hparams['lr']}]
            self.optimizer = torch.optim.Adam(params, weight_decay=self.hparams['weight_decay'])

    @staticmethod
    def dfc_loss(img, txt, proj, lmd):
        proj = proj / proj.norm(dim=-1, keepdim=True)
        kd_loss_1 = -torch.mean(F.cosine_similarity(proj, img))
        kd_loss_2 = -torch.mean(F.cosine_similarity(proj, txt))
        kd_loss = lmd * kd_loss_1 + (1 - lmd) * kd_loss_2
        return kd_loss

    def update(self, x, y, x_sd, sd_model, step, accumulation_index=0, accumulation_steps=1, **kwargs):
        if self.current_stage == 0:
            self.set_stage(1)
        if self.current_stage == 1 and step >= self.stage1_steps:
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            self.set_stage(2)
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
        accumulation_steps = int(accumulation_steps)
        accumulation_index = int(accumulation_index)
        if accumulation_steps < 1 or not 0 <= accumulation_index < accumulation_steps:
            raise ValueError(f'invalid accumulation state: index={accumulation_index}, steps={accumulation_steps}')
        synchronize_gradients = accumulation_index == accumulation_steps - 1
        if accumulation_index == 0:
            self.optimizer.zero_grad()
        sync_stack = ExitStack()
        if not synchronize_gradients:
            for module in (self.featurizer, self.proj_lyr):
                if hasattr(module, 'no_sync'):
                    sync_stack.enter_context(module.no_sync())
        domain_sizes = [d.shape[0] for d in x]
        all_x = torch.cat(x)
        all_y = torch.cat(y)
        all_x_sd = torch.cat(x_sd)
        if self.current_stage == 1:
            self.featurizer.eval()
        else:
            self.featurizer.train()
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                teacher_logits, clip_img_feat = sd_model(all_x)
                clip_txt_feat = sd_model.text_feature[all_y, :]
            if self.current_stage == 1:
                with torch.no_grad():
                    img_feat_all = self.featurizer(all_x)
            else:
                img_feat_all = self.featurizer(all_x)
            if img_feat_all.dim() == 3:
                img_feat_cls = img_feat_all[:, 0, :]
            else:
                img_feat_cls = img_feat_all
            proj_feat = self.proj_lyr(img_feat_cls)
            # Alignment loss (raw image target or residual class-text subspace target)
            from formal_target import image_target
            target = image_target(sd_model, self.hparams, clip_img_feat, clip_txt_feat, step)
            loss_dfc = self.dfc_loss(target, clip_txt_feat, proj_feat, self.lmd)
            loss_dfc_value = loss_dfc.detach().item()
            total_loss = loss_dfc
            loss_diff = torch.tensor(0.0).to(self.device)
            if self.current_stage == 2:
                bs = all_x_sd.size(0)
                condition_feat = proj_feat
                diffusion_image = all_x_sd
                insert_idx = sd_model.insert_idx
                prefix = sd_model.class_text_embeddings[0][:insert_idx].unsqueeze(0).expand(bs, -1, -1)
                suffix = sd_model.suffix_seq.unsqueeze(0).expand(bs, -1, -1)
                context_pos = torch.cat([prefix, condition_feat.unsqueeze(1), suffix], dim=1)
                # Negative condition uses detached full-batch global domain means.
                neg_feat_list = []
                start_idx = 0
                for d_size in domain_sizes:
                    end_idx = start_idx + d_size
                    curr_dom_feat = proj_feat[start_idx:end_idx]
                    dom_avg = detached_domain_mean(curr_dom_feat)
                    neg_feat_list.append(dom_avg.repeat(d_size, 1, 1))
                    start_idx = end_idx
                neg_feat_seq = torch.cat(neg_feat_list, dim=0)
                context_neg = torch.cat([prefix, neg_feat_seq, suffix], dim=1)
                max_len = sd_model.class_text_embeddings.shape[1]
                context_pos = context_pos[:, :max_len]
                context_neg = context_neg[:, :max_len]
                latent = prepare_vae_latent(diffusion_image, sd_model.autoencoder, sd_model.image_renormalizer)
                total_timestep = sd_model.scheduler.num_train_timesteps
                timesteps = initiate_time_steps(total_timestep, bs, sd_model.config).to(self.device)
                c, h, w = latent.shape[1:]
                noise = torch.randn((bs, c, h, w), device=self.device)
                latent_input = torch.cat([latent, latent], dim=0)
                timesteps_input = torch.cat([timesteps, timesteps], dim=0)
                context_input = torch.cat([context_neg, context_pos], dim=0)
                noise_pred_all = sd_model._unet_pred_noise(latent_input, timesteps_input, torch.cat([noise, noise], dim=0), context_input)
                noise_pred_neg, noise_pred_pos = noise_pred_all.chunk(2)
                guidance_scale = float(self.hparams.get('cfg_scale', 6.0))
                pred_noise = noise_pred_neg + guidance_scale * (noise_pred_pos - noise_pred_neg)
                if sd_model.config.tta.loss == 'l1':
                    loss_diff = F.l1_loss(pred_noise, noise)
                else:
                    loss_diff = F.mse_loss(pred_noise, noise)
                diffusion_weight = float(self.hparams.get('diffusion_weight', 1.0))
                total_loss = total_loss + diffusion_weight * loss_diff
            (total_loss / accumulation_steps).backward()
        sync_stack.close()
        if synchronize_gradients:
            self.optimizer.step()
        return {
            'loss_total': total_loss.item(),
            'loss_dfc': loss_dfc_value,
            'loss_diff': loss_diff.item(),
            'diffusion_weight': float(self.hparams.get('diffusion_weight', 1.0)),
            'stage': self.current_stage,
        }

    def budget_update(self, x, y, x_sd, sd_model, step, accumulation_index=0, accumulation_steps=1, **kwargs):
        if self.current_stage == 0:
            self.set_stage(1)
        if self.current_stage == 1 and step >= self.stage1_steps:
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            self.set_stage(2)
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
        accumulation_steps = int(accumulation_steps)
        accumulation_index = int(accumulation_index)
        if accumulation_steps < 1 or not 0 <= accumulation_index < accumulation_steps:
            raise ValueError(f'invalid accumulation state: index={accumulation_index}, steps={accumulation_steps}')
        synchronize_gradients = accumulation_index == accumulation_steps - 1
        if accumulation_index == 0:
            self.optimizer.zero_grad()
        sync_stack = ExitStack()
        if not synchronize_gradients:
            for module in (self.featurizer, self.proj_lyr):
                if hasattr(module, 'no_sync'):
                    sync_stack.enter_context(module.no_sync())
        domain_sizes = [d.shape[0] for d in x]
        all_x = torch.cat(x)
        all_y = torch.cat(y)
        all_x_sd = torch.cat(x_sd)
        if self.current_stage == 1:
            self.featurizer.eval()
        else:
            self.featurizer.train()
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                teacher_logits, clip_img_feat = sd_model(all_x)
                clip_txt_feat = sd_model.text_feature[all_y, :]
            if self.current_stage == 1:
                with torch.no_grad():
                    img_feat_all = self.featurizer(all_x)
            else:
                img_feat_all = self.featurizer(all_x)
            if img_feat_all.dim() == 3:
                img_feat_cls = img_feat_all[:, 0, :]
            else:
                img_feat_cls = img_feat_all
            proj_feat = self.proj_lyr(img_feat_cls)
            # Residual class-text subspace alignment target (or raw image target when dfc_image_target='ddg').
            from formal_target import image_target
            target = image_target(sd_model, self.hparams, clip_img_feat, clip_txt_feat, step)
            loss_dfc = self.dfc_loss(target, clip_txt_feat, proj_feat, self.lmd)
            loss_dfc_value = loss_dfc.detach().item()
            total_loss = loss_dfc
            loss_diff = torch.tensor(0.0).to(self.device)
            if self.current_stage == 2:
                bs = all_x_sd.size(0)
                condition_feat = proj_feat
                diffusion_image = all_x_sd
                insert_idx = sd_model.insert_idx
                prefix = sd_model.class_text_embeddings[0][:insert_idx].unsqueeze(0).expand(bs, -1, -1)
                suffix = sd_model.suffix_seq.unsqueeze(0).expand(bs, -1, -1)
                context_pos = torch.cat([prefix, condition_feat.unsqueeze(1), suffix], dim=1)
                # Negative condition uses detached full-batch global domain means.
                neg_feat_list = []
                start_idx = 0
                for d_size in domain_sizes:
                    end_idx = start_idx + d_size
                    curr_dom_feat = proj_feat[start_idx:end_idx]
                    dom_avg = detached_domain_mean(curr_dom_feat)
                    neg_feat_list.append(dom_avg.repeat(d_size, 1, 1))
                    start_idx = end_idx
                neg_feat_seq = torch.cat(neg_feat_list, dim=0)
                context_neg = torch.cat([prefix, neg_feat_seq, suffix], dim=1)
                max_len = sd_model.class_text_embeddings.shape[1]
                context_pos = context_pos[:, :max_len]
                context_neg = context_neg[:, :max_len]
                latent = prepare_vae_latent(diffusion_image, sd_model.autoencoder, sd_model.image_renormalizer)
                total_timestep = sd_model.scheduler.num_train_timesteps
                timesteps = initiate_time_steps(total_timestep, bs, sd_model.config).to(self.device)
                c, h, w = latent.shape[1:]
                noise = torch.randn((bs, c, h, w), device=self.device)
                from domainbed.lib.budget_sampling import choose, record
                budget_idx = choose(domain_sizes, self.hparams.get('teacher_budget', 1.0), step, self.device)
                record(self, latent, timesteps, noise, context_neg, budget_idx)
                budget_masked = self.hparams.get('budget_masked_reference', False)
                if budget_idx is not None and not budget_masked:
                    latent, timesteps, noise = latent[budget_idx], timesteps[budget_idx], noise[budget_idx]
                    context_neg, context_pos = context_neg[budget_idx], context_pos[budget_idx]
                latent_input = torch.cat([latent, latent], dim=0)
                timesteps_input = torch.cat([timesteps, timesteps], dim=0)
                context_input = torch.cat([context_neg, context_pos], dim=0)
                noise_pred_all = sd_model._unet_pred_noise(latent_input, timesteps_input, torch.cat([noise, noise], dim=0), context_input)
                noise_pred_neg, noise_pred_pos = noise_pred_all.chunk(2)
                guidance_scale = float(self.hparams.get('cfg_scale', 6.0))
                pred_noise = noise_pred_neg + guidance_scale * (noise_pred_pos - noise_pred_neg)
                if budget_idx is not None and budget_masked:
                    pred_noise, noise = pred_noise[budget_idx], noise[budget_idx]
                if sd_model.config.tta.loss == 'l1':
                    loss_diff = F.l1_loss(pred_noise, noise)
                else:
                    loss_diff = F.mse_loss(pred_noise, noise)
                if self.hparams.get('teacher_budget') == .5 and domain_sizes[0] % 2:
                    assert not budget_masked and budget_idx is not None
                    # DDP averages local gradients equally; scale only diffusion to obtain
                    # the exact pooled mean over all selected queries.
                    loss_diff = loss_diff * (len(budget_idx) / (sum(domain_sizes) * .5))
                diffusion_weight = float(self.hparams.get('diffusion_weight', 1.0))
                total_loss = total_loss + diffusion_weight * loss_diff
            (total_loss / accumulation_steps).backward()
        sync_stack.close()
        if synchronize_gradients:
            self.optimizer.step()
        return {
            'loss_total': total_loss.item(),
            'loss_dfc': loss_dfc_value,
            'loss_diff': loss_diff.item(),
            'diffusion_weight': float(self.hparams.get('diffusion_weight', 1.0)),
            'stage': self.current_stage,
        }

    def predict(self, x):
        img_feat_all = self.featurizer(x)
        if img_feat_all.dim() == 3:
            img_feat_cls = img_feat_all[:, 0, :]
        else:
            img_feat_cls = img_feat_all
        feature = self.proj_lyr(img_feat_cls)
        return self.classifier(feature)

    def forward(self, x):
        return self.predict(x)
