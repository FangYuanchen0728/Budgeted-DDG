import os
import argparse
import collections
import random
import sys
from pathlib import Path
import numpy as np
import PIL
import torch
import torchvision
import torch.distributed as dist
from sconf import Config
from prettytable import PrettyTable
from domainbed.datasets import get_dataset
from domainbed import hparams_registry
from domainbed.lib import misc
from domainbed.lib.writers import get_writer
from domainbed.lib.logger import Logger
from domainbed.trainer import train
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def is_master():
    return not dist.is_initialized() or dist.get_rank() == 0

def str2bool(string):
    if string == 'True':
        return True
    else:
        return False

def main():
    os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'DETAIL'
    os.environ['TORCH_SHOW_CPP_STACKTRACES'] = '1'
    parser = argparse.ArgumentParser(description='Domain generalization', allow_abbrev=False)
    parser.add_argument('name', type=str)
    parser.add_argument('configs', nargs='*')
    parser.add_argument('--data_dir', type=str, default='datadir/')
    parser.add_argument('--dataset', type=str, default='PACS')
    parser.add_argument('--algorithm', type=str, default='ERM')
    parser.add_argument('--trial_seed', type=int, default=0, help='Trial number (used for seeding split_dataset and random_hparams).')
    parser.add_argument('--hparams_seed', type=int, default=0, help='Hparams seed number (used for seeding split_dataset and random_hparams).')
    parser.add_argument('--seed', type=int, default=0, help='Seed for everything else')
    parser.add_argument('--steps', type=int, default=None, help='Number of steps. Default is dataset-dependent.')
    parser.add_argument('--checkpoint_freq', type=int, default=None, help='Checkpoint every N steps. Default is dataset-dependent.')
    parser.add_argument('--test_envs', type=int, nargs='+', default=None)
    parser.add_argument('--holdout_fraction', type=float, default=0.2)
    parser.add_argument('--model_save', default=None, type=int, help='Model save start step')
    parser.add_argument('--tb_freq', default=10)
    parser.add_argument('--debug', action='store_true', help='Run w/ debug mode')
    parser.add_argument('--show', action='store_true', help='Show args and hparams w/o run')
    parser.add_argument('--evalmode', default='fast', help='[fast, all]. if fast, ignore train_in datasets in evaluation time.')
    parser.add_argument('--prebuild_loader', action='store_true', help='Pre-build eval loaders')
    parser.add_argument('--lmd', type=float, default=0.5)
    parser.add_argument('--source_train_fraction', type=float, choices=[0.25,0.5,1.0], default=1.0)
    parser.add_argument('--cfg_scale', type=float, choices=[1.0, 6.0], default=6.0)
    parser.add_argument('--diffusion_weight', type=float, choices=[0.0,1.0], default=1.0)
    parser.add_argument('--dfc_image_target', choices=['ddg', 'projected_image', 'text_only'], default='projected_image',
                        help='Alignment image target: ddg (raw image), projected_image (residual subspace), or text_only.')
    parser.add_argument('--residual_gamma', type=float, default=None,
                        help='Residual attenuation gamma in [0, 1] for projected_image target (default: 0.15 or $DDG_RESIDUAL_GAMMA).')
    parser.add_argument('--teacher_budget', type=float, choices=[1.0, 0.75, 0.5, 0.25], default=0.5,
                        help='Stage-II uniform diffusion query sampling ratio rho (1.0=full queries, 0.5=default Budgeted DDG).')
    parser.add_argument('--tmp', type=float, default=0.1)
    parser.add_argument('--clip_backbone', type=str, default='')
    parser.add_argument('--backbone', type=str, default='')
    parser.add_argument('--prompt_style', type=int, default=2)
    parser.add_argument('--stage1_steps', default=600, type=int)
    parser.add_argument('--stage2_backbone_lr_mult', default=0.1, type=float)
    parser.add_argument('--freeze_proj_stage2', action='store_true')
    parser.add_argument('--gradient_accumulation_steps', default=1, type=int)
    parser.add_argument('--local_batch_per_domain', default=None, type=int)
    parser.add_argument('--save_final_swad', action='store_true')
    parser.add_argument('--checkpoint_frozen_unet', action='store_true')
    parser.add_argument('--swadstart_steps', default=2500, type=int)
    parser.add_argument('--pretrained', default=None, type=str)
    parser.add_argument('--sweep', type=str, default='', help='Hparam Sweep')
    parser.add_argument('--output_dir', default=None, type=str)
    parser.add_argument('--miro_swad', default=None, type=str)
    parser.add_argument('--hpt_st', type=int, default=0)
    parser.add_argument('--cls_pth', type=str, default='')
    parser.add_argument('--check_acc', action='store_true')
    parser.add_argument('--open_set', action='store_true')
    parser.add_argument('--model_load', type=int, default=0)
    parser.add_argument('--swad_fix', action='store_false')
    parser.add_argument('--addn_proj', default='False', type=str)
    parser.add_argument('--beta', type=float, default=0.0)
    parser.add_argument('--cutmix_prob', type=float, default=0.0)
    args, left_argv = parser.parse_known_args()
    if args.teacher_budget != 1.0:
        if args.diffusion_weight != 1.0:
            raise ValueError('Budgeted DDG requires diffusion_weight=1.0')
        if args.source_train_fraction != 1.0 or args.cfg_scale != 6.0:
            raise ValueError('Budgeted DDG protocol uses full source data and CFG scale 6.0')
    args.deterministic = True
    if args.algorithm != 'DistillDiffusion' or args.backbone not in ('clip_vit-b16', 'resnet50', 'vit-base', 'vit-small', 'deit-small'):
        raise ValueError('Supported backbones for DistillDiffusion: clip_vit-b16, vit-base, vit-small, deit-small, resnet50')
    if args.gradient_accumulation_steps != 1:
        raise ValueError('Full-reference protocol requires gradient_accumulation_steps=1')
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')
        print(f'[Init] Process rank {dist.get_rank()} initialized.')
    else:
        pass
    if args.hpt_st == 0:
        hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)
    elif args.hpt_st == 1:
        if is_master():
            print('HP Tuning strategy 1 .....')
        hparams = hparams_registry.random_hparams(args.algorithm, args.dataset, misc.seed_hash(args.hparams_seed, args.trial_seed))
    else:
        if is_master():
            print('HP Tuning strategy 2 .....')
        hparams = hparams_registry.random_hparams_st2(args.algorithm, args.dataset, misc.seed_hash(args.hparams_seed, args.trial_seed))
    keys = ['config.yaml'] + args.configs
    keys = [open(key, encoding='utf8') for key in keys if os.path.exists(key)]
    hparams = Config(*keys, default=hparams)
    hparams.argv_update(left_argv)
    if args.debug:
        args.checkpoint_freq = 5
        args.steps = 10
        args.name += '_debug'
    timestamp = misc.timestamp()
    args.unique_name = args.name
    args.unique_name = args.name
    hparams['stage1_steps'] = args.stage1_steps
    hparams['stage2_backbone_lr_mult'] = args.stage2_backbone_lr_mult
    hparams['freeze_proj_stage2'] = args.freeze_proj_stage2
    hparams['gradient_accumulation_steps'] = args.gradient_accumulation_steps
    hparams['diffusion_weight'] = args.diffusion_weight
    hparams['teacher_budget'] = args.teacher_budget
    hparams['dfc_image_target'] = args.dfc_image_target
    hparams['residual_gamma'] = args.residual_gamma if args.residual_gamma is not None else float(os.environ.get('DDG_RESIDUAL_GAMMA', '0.15'))
    hparams['dfc_dataset'] = args.dataset
    hparams['source_train_fraction'] = args.source_train_fraction
    hparams['cfg_scale'] = args.cfg_scale
    hparams['checkpoint_frozen_unet'] = args.checkpoint_frozen_unet
    hparams['swadstart_steps'] = args.swadstart_steps
    hparams['prompt_style'] = args.prompt_style
    hparams['pretrained'] = args.pretrained
    hparams['cutmix_prob'] = args.cutmix_prob
    hparams['addn_proj'] = str2bool(args.addn_proj)
    if args.test_envs is not None:
        args.test_envs = [[env] for env in args.test_envs]
    if args.dataset == 'DomainNet':
        hparams['test_batchsize'] = 64
    hparams['lmd'] = args.lmd
    hparams['cls_pth'] = args.cls_pth
    hparams['tmp'] = args.tmp
    hparams['backbone'] = args.backbone
    if args.clip_backbone != '':
        hparams['clip_backbone'] = args.clip_backbone
    else:
        hparams['clip_backbone'] = 'ViT-B/16'
    args.work_dir = Path('.')
    args.data_dir = Path(args.data_dir)
    if args.sweep == '':
        default_root = args.output_dir if args.output_dir else os.environ.get('DDG_OUTPUT_ROOT', 'train_output')
        args.out_root = Path(default_root) / args.dataset
        args.out_dir = args.out_root / args.unique_name
    else:
        if is_master():
            print('Creating sweep directory ...')
        args.out_dir = Path(args.output_dir)
    if is_master():
        args.out_dir.mkdir(exist_ok=True, parents=True)
    writer = None
    logger = None
    if is_master():
        writer = None
        logger = Logger.get(args.out_dir / 'log.txt')
        if args.debug:
            logger.setLevel('DEBUG')
        cmd = ' '.join(sys.argv)
        logger.info(f'Command :: {cmd}')
        logger.nofmt('Environment:')
        logger.nofmt('\tPython: {}'.format(sys.version.split(' ')[0]))
        logger.nofmt('\tPyTorch: {}'.format(torch.__version__))
        logger.nofmt('\tTorchvision: {}'.format(torchvision.__version__))
        logger.nofmt('\tCUDA: {}'.format(torch.version.cuda))
        logger.nofmt('\tCUDNN: {}'.format(torch.backends.cudnn.version()))
        logger.nofmt('\tNumPy: {}'.format(np.__version__))
        logger.nofmt('\tPIL: {}'.format(PIL.__version__))
        logger.nofmt('Args:')
        for k, v in sorted(vars(args).items()):
            logger.nofmt('\t{}: {}'.format(k, v))
        logger.nofmt('HParams:')
        for line in hparams.dumps().split('\n'):
            logger.nofmt('\t' + line)
    if not is_master():

        class DummyLogger:

            def info(self, *args):
                pass

            def nofmt(self, *args):
                pass

            def warning(self, *args):
                pass

            def debug(self, *args):
                pass
        logger = DummyLogger()
        writer = None
    assert torch.cuda.is_available(), 'CUDA is not available'
    if args.show:
        if dist.is_initialized():
            dist.destroy_process_group()
        exit()
    if dist.is_initialized():
        world_size = dist.get_world_size()
        effective_batch_size = int(hparams['batch_size'])
        accumulation_steps = int(args.gradient_accumulation_steps)
        if accumulation_steps < 1:
            raise ValueError('gradient_accumulation_steps must be positive')
        if args.local_batch_per_domain is None:
            denominator = world_size * accumulation_steps
            if effective_batch_size % denominator:
                raise ValueError(f'effective per-domain batch {effective_batch_size} is not divisible by world_size*accumulation_steps={denominator}')
            per_gpu_batch_size = effective_batch_size // denominator
        else:
            per_gpu_batch_size = int(args.local_batch_per_domain)
        recovered_effective = per_gpu_batch_size * world_size * accumulation_steps
        if recovered_effective != effective_batch_size:
            raise ValueError(f'batch invariant failed: local={per_gpu_batch_size}, world={world_size}, accum={accumulation_steps}, recovered={recovered_effective}, expected={effective_batch_size}')
        if is_master():
            logger.info(f'[DDP] Effective-batch invariant:')
            logger.info(f'\tEffective Batch Per Domain: {effective_batch_size}')
            logger.info(f'\tWorld Size (GPUs):         {world_size}')
            logger.info(f'\tAccumulation Steps:        {accumulation_steps}')
            logger.info(f'\tLocal Batch Per Domain:    {per_gpu_batch_size}')
            logger.info(f'\tRecovered Effective Batch: {recovered_effective}')
        hparams['batch_size'] = per_gpu_batch_size
    if args.gradient_accumulation_steps != 1:
        raise ValueError('Public alignment requires one global domain batch per update; accumulation must be 1')
    hparams['negative_domain_mean_scope'] = 'all_ranks_current_batch'
    hparams['public_reference_commit'] = 'aa561414a7bbd02a217885c7dc04f60a6293f9d2'
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.deterministic
    torch.backends.cudnn.benchmark = not args.deterministic
    dataset, _in_splits, _out_splits = get_dataset([0], args, hparams)
    if is_master():
        logger.nofmt('Dataset:')
        logger.nofmt(f'\t[{args.dataset}] #envs={len(dataset)}, #classes={dataset.num_classes}')
        for i, env_property in enumerate(dataset.environments):
            logger.nofmt(f'\tenv{i}: {env_property} (#{len(dataset[i])})')
        logger.nofmt('')
    n_steps = args.steps or dataset.N_STEPS
    checkpoint_freq = args.checkpoint_freq or dataset.CHECKPOINT_FREQ
    if is_master():
        logger.info(f'n_steps = {n_steps}')
        logger.info(f'checkpoint_freq = {checkpoint_freq}')
    org_n_steps = n_steps
    n_steps = n_steps // checkpoint_freq * checkpoint_freq + 1
    if is_master():
        logger.info(f'n_steps is updated to {org_n_steps} => {n_steps} for checkpointing')
    if not args.test_envs:
        args.test_envs = [[te] for te in range(len(dataset))]
    if is_master():
        logger.info(f'Target test envs = {args.test_envs}')
    all_records = []
    results = collections.defaultdict(list)
    if args.check_acc:
        for test_env in args.test_envs:
            dom_name = dataset.environments[int(test_env[0])]
            result = train(test_env, args=args, hparams=hparams, n_steps=n_steps, checkpoint_freq=checkpoint_freq, logger=logger, writer=None)
            if is_master():
                all_records.append((dom_name, result))
            if dist.is_initialized():
                local_rank = int(os.environ.get('LOCAL_RANK', 0))
                dist.barrier(device_ids=[local_rank])
        if is_master():
            if args.cls_pth != '':
                columns = ['Acc. Table'] + dataset.environments
                acc_table = PrettyTable(columns)
                row = ['Avg. Cls']
                for i in range(len(all_records)):
                    name, acc_val = all_records[i]
                    row += [f'{acc_val * 100:.2f}']
                acc_table.add_row(row)
            else:
                columns = ['Domain'] + hparams['class_names']
                acc_table = PrettyTable(columns)
                for i in range(len(all_records)):
                    name, acc_dict = all_records[i]
                    row = [name] + [f'{acc.item() * 100:.2f}' for acc in list(acc_dict.values())]
                    acc_table.add_row(row)
            print(acc_table)
        if dist.is_initialized():
            dist.destroy_process_group()
        exit()
    for test_env in args.test_envs:
        res, records = train(test_env, args=args, hparams=hparams, n_steps=n_steps, checkpoint_freq=checkpoint_freq, logger=logger, writer=None)
        if is_master():
            all_records.append(records)
            for k, v in res.items():
                results[k].append(v)
        if dist.is_initialized():
            local_rank = int(os.environ.get('LOCAL_RANK', 0))
            dist.barrier(device_ids=[local_rank])
    if is_master():
        logger.info('=== Summary ===')
        logger.info(f"Command: {' '.join(sys.argv)}")
        logger.info('Unique name: %s' % args.unique_name)
        logger.info('Out path: %s' % args.out_dir)
        logger.info('Algorithm: %s' % args.algorithm)
        logger.info('Dataset: %s' % args.dataset)
        selected_environments = [dataset.environments[i] for i in args.real_test_envs]
        table = PrettyTable(['Selection'] + selected_environments + ['Avg.'])
        for key, row in results.items():
            row.append(np.mean(row))
            row = [f'{acc:.3%}' for acc in row]
            table.add_row([key] + row)
        logger.nofmt(table)
    if dist.is_initialized():
        dist.destroy_process_group()
if __name__ == '__main__':
    main()
