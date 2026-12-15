import collections
import json
import time
import copy
import inspect
import gc
from pathlib import Path

import numpy as np
import torch
import torch.utils.data
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import os
import gc


from domainbed.datasets import get_dataset, split_dataset
from domainbed import algorithms
from domainbed.evaluator import Evaluator
from domainbed.lib.public_alignment import ExactDistributedEvalSampler
from domainbed.lib import misc
from domainbed.lib import swa_utils
from domainbed.lib.query import Q
# [DDP] 引入 SingleCardInfiniteDataLoader 用于 SWAD 最后阶段
from domainbed.lib.fast_data_loader import InfiniteDataLoader, FastDataLoader, SingleCardInfiniteDataLoader
from domainbed import swad as swad_module

open_set_config = {
    "OfficeHome": 50
}

# [DDP] 辅助函数：判断是否是主进程
def is_master():
    return not dist.is_initialized() or dist.get_rank() == 0

# [DDP] 显存清理
def free_memory(to_delete: list):
    calling_namespace = inspect.currentframe().f_back
    for _var in to_delete:
        calling_namespace.f_locals.pop(_var, None)
    gc.collect()
    torch.cuda.empty_cache()

def json_handler(v):
    if isinstance(v, (Path, range)):
        return str(v)
    raise TypeError(f"`{type(v)}` is not JSON Serializable")

# 在 trainer_ddp.py 中替换
def setup_algorithm_ddp(algorithm, local_rank):
    """
    [高雅版] 智能 DDP 包装器
    自动维护一个 'managed_params' 集合，确保同一个参数只被 DDP 包裹一次。
    彻底解决 Sequential 容器导致的双重包裹死锁问题。
    """
    managed_params = set()

    def wrap(m):
        # 登记这个模块的所有参数
        for p in m.parameters():
            managed_params.add(p)
        return DDP(m, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    def is_already_managed(m):
        # 如果模块的参数已经被登记过了，说明它是某个已包裹模块的父容器
        params = list(m.parameters())
        if not params: return False
        return any(p in managed_params for p in params)
    
    # 按照 named_children 顺序遍历
    # 关键：通常先遍历到 featurizer (子)，后遍历到 network (父)
    for name, child in algorithm.named_children():
        if isinstance(child, (nn.ModuleList, nn.ModuleDict)):
            # 容器类不做处理，让它里面的元素自己被处理（简化逻辑）
            continue 
            
        # 如果需要梯度 且 还没被 DDP 接管
        has_grad = any(p.requires_grad for p in child.parameters())
        if has_grad:
            if is_already_managed(child):
                if is_master():
                    print(f"  -> Skipping '{name}' (Already wrapped internally)")
                continue
            if is_master():
                print(f"  -> Wrapping '{name}'")
            setattr(algorithm, name, wrap(child))

    return algorithm

def train(
    test_envs, args, hparams, n_steps, checkpoint_freq, logger, writer, target_env=None
):
    # [DDP] 1. 初始化设备
    if dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device("cuda", local_rank)
    else:
        local_rank = 0
        device = torch.device("cuda")

    if is_master():
        logger.info("")

    #######################################################
    # setup dataset & loader
    #######################################################
    args.real_test_envs = test_envs  # for log
    algorithm_class = algorithms.get_algorithm_class(args.algorithm)
    
    # [#] open-set config
    if args.open_set:
        if is_master(): print("Setting up open-set datasets ...")
        open_target = (test_envs[0], open_set_config[args.dataset])
    else:
        open_target = None
        
    # [#] ================
    
    dataset, in_splits, out_splits = get_dataset(
        test_envs, args, hparams, algorithm_class, open_target
    )
    from domainbed.lib.source_budget import apply_source_budget
    in_splits = apply_source_budget(in_splits, out_splits, test_envs, args, hparams)
    hparams["class_names"] = dataset.class_names
    def training_dataset(source):
        return source
    test_splits = []

    if target_env is not None:
        testenv_name = f"te_{dataset.environments[target_env]}"
        if is_master(): logger.info(f"Target env = {target_env}")
    else:
        testenv_properties = [str(dataset.environments[i]) for i in test_envs]
        testenv_name = "te_" + "_".join(testenv_properties)

    if is_master():
        logger.info(f"class names: {dataset.class_names}")
        logger.info(
            "Testenv name escaping {} -> {}".format(
                testenv_name, testenv_name.replace(".", "")
            )
        )
    testenv_name = testenv_name.replace(".", "")
    if is_master():
        logger.info(f"Test envs = {test_envs}, name = {testenv_name}")

    n_envs = len(dataset)
    train_envs = sorted(set(range(n_envs)) - set(test_envs))
    iterator = misc.SplitIterator(test_envs)
    batch_sizes = np.full([n_envs], hparams["batch_size"], dtype=int)

    batch_sizes[test_envs] = 0
    batch_sizes = batch_sizes.tolist()

    if is_master():
        logger.info(
            f"Batch sizes for each domain: {batch_sizes} (total={sum(batch_sizes)})"
        )

    # [DDP] 获取 world_size 并调整 step 计算
    if dist.is_initialized():
        world_size = dist.get_world_size()
    else:
        world_size = 1

    # calculate steps per epoch
    accumulation_steps = int(hparams.get("gradient_accumulation_steps", 1))
    if accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    steps_per_epochs = [
        len(env) / batch_size / world_size / accumulation_steps
        for (env, _), batch_size in iterator.train(zip(in_splits, batch_sizes))
    ]
    steps_per_epoch = min(steps_per_epochs)
    
    if is_master():
        prt_steps = ", ".join([f"{step:.2f}" for step in steps_per_epochs])
        logger.info(
            f"steps-per-epoch for each domain: {prt_steps} -> min = {steps_per_epoch:.2f}"
        )

    # setup loaders
    # [#] changing loaders for open-set
    # [DDP] InfiniteDataLoader 内部通常没有 sampler，依赖 worker 随机性
    # 如果 InfiniteDataLoader 是你自定义的，确保它能在不同 rank 产生不同数据
    if test_envs[0] == -1:
        train_loaders = [
            InfiniteDataLoader(
                dataset=training_dataset(env),
                weights=env_weights,
                batch_size=batch_size,
                num_workers=dataset.N_WORKERS,
                seed=misc.seed_hash(args.seed, len(env), "public_aligned_train"),
            )
            for (env, env_weights), batch_size in zip(in_splits, batch_sizes)
        ]
    else:
        train_loaders = [
            InfiniteDataLoader(
                dataset=training_dataset(env),
                weights=env_weights,
                batch_size=batch_size,
                num_workers=dataset.N_WORKERS,
                seed=misc.seed_hash(args.seed, len(env), "public_aligned_train"),
            )
            for (env, env_weights), batch_size in iterator.train(
                zip(in_splits, batch_sizes)
            )
        ]

    # setup eval loaders
    eval_loaders_kwargs = []
    for i, (env, _) in enumerate(in_splits + out_splits + test_splits):
        batchsize = hparams["test_batchsize"]
        
        # [DDP] 验证集使用 DistributedSampler
        if dist.is_initialized():
            sampler = ExactDistributedEvalSampler(env)
        else:
            sampler = None

        loader_kwargs = {
            "dataset": env,
            "batch_size": batchsize,
            "num_workers": dataset.N_WORKERS,
        }
        
        if args.prebuild_loader:
             # 如果 prebuild，直接实例化 DataLoader
            loader_kwargs = FastDataLoader(
                **loader_kwargs, 
                sampler=sampler, 
                shuffle=False # Explicitly set shuffle False when sampler is present
            )
        else:
             # 否则存字典，注意后续实例化时需处理 sampler
            if sampler is not None:
                loader_kwargs["sampler"] = sampler
                loader_kwargs["shuffle"] = False # sampler 和 shuffle 互斥
                
        eval_loaders_kwargs.append(loader_kwargs)

    eval_weights = [None for _, weights in (in_splits + out_splits + test_splits)]
    eval_loader_names = ["env{}_in".format(i) for i in range(len(in_splits))]
    eval_loader_names += ["env{}_out".format(i) for i in range(len(out_splits))]
    eval_loader_names += ["env{}_inTE".format(i) for i in range(len(test_splits))]
    eval_meta = list(zip(eval_loader_names, eval_loaders_kwargs, eval_weights))

    #######################################################
    # setup algorithm (model)
    #######################################################
    if "stage1_steps" not in hparams:
        hparams["stage1_steps"] = int(n_steps * 0.2)
        if is_master(): logger.info(f"Auto-setting stage1_steps to {hparams['stage1_steps']}")

    if "swadstart_steps" not in hparams:
        hparams["swadstart_steps"] = int(n_steps * 0.5)
        if is_master(): logger.info(f"Auto-setting swadstart_steps to {hparams['swadstart_steps']}")

    sd_model = None
    if "Diffusion" in args.algorithm:
        # [DDP] SD_Teacher 需要放到当前 GPU
        sd_model = algorithms.SD_Teacher(
            hparams,
            device=device, # Pass device object or "cuda" string depending on impl
        )
        # Ensure sd_model is on device
        if hasattr(sd_model, "to"):
            sd_model.to(device)

        algorithm = algorithm_class(
            dataset.input_shape,
            dataset.num_classes,
            len(dataset) - len(test_envs),
            hparams,
            sd_model,
        )
    else:
        algorithm = algorithm_class(
            dataset.input_shape,
            dataset.num_classes,
            len(dataset) - len(test_envs),
            hparams,
        )
    
    # [DDP] Move algorithm to device BEFORE loading weights or wrapping DDP
    algorithm.to(device)

    if is_master():
        n_params = sum([p.numel() for p in algorithm.parameters()])
        logger.info("# of params = %d" % n_params)

    train_minibatches_iterator = zip(*train_loaders)
    checkpoint_vals = collections.defaultdict(lambda: [])

    # [#] init. from stage 1 training
    if hparams["pretrained"] is not None and hparams["pretrained"] not in ["True", "False"]:
        # [DDP] Loading pretrained weights
        if is_master(): print(hparams["pretrained"])
        if is_master(): logger.info("Loading pre-trained model ...")
        
        model_path = hparams["pretrained"] + "TE{}_best.pth".format(test_envs[0])
        
        # Load to CPU first or directly to device, map_location is safer
        model_dict = torch.load(model_path, map_location=device, weights_only=False)
        algorithm_dict = model_dict["model_dict"]
        algorithm.load_state_dict(algorithm_dict, strict=True)
    
    # [DDP] 2. Wrap Algorithm with DDP
    if dist.is_initialized():
        algorithm = setup_algorithm_ddp(algorithm, local_rank)

    #######################################################
    # start training loop
    #######################################################
    evaluator = Evaluator(
        test_envs,
        eval_meta,
        n_envs,
        logger,
        evalmode=args.evalmode,
        debug=args.debug,
        target_env=target_env,
        classnames=hparams["class_names"]
    )

    swad = None
    from formal_target import prime_basis
    prime_basis(sd_model, hparams)
    swad_algorithm = None # Init

    if hparams["swad"] and is_master(): # [DDP] SWAD only on Master
        swad_cls = getattr(swad_module, "LossValley")
        swad = swad_cls(evaluator, **hparams.swad_kwargs)

    last_results_keys = None
    records = []
    epochs_path = args.out_dir / "results.jsonl"

    # [#] acc. check for analysis
    if args.check_acc:
        if args.cls_pth:
            res = evaluator.evaluate(algorithm)
        else:
            res = evaluator.evaluate_cls(algorithm)
        # [DDP] 如果 check_acc 只为了跑一次，可以在这里直接返回或退出
        # 注意多卡同步
        if dist.is_initialized(): dist.barrier()
        return res

    # [#] ===========================
    # [#] eval code for sanity check
    # [#] ===========================
    
    if args.open_set and args.check_acc:
        accuracies, summaries = evaluator.evaluate(algorithm)
        results = {
                    "step": -1,
                    "epoch": -1,
                }
        results_keys = (
                list(summaries.keys())
                + sorted(accuracies.keys())
                + list(results.keys())
            )
        # merge results
        results.update(summaries)
        results.update(accuracies)

        # print
        if is_master():
            if results_keys != last_results_keys:
                logger.info(misc.to_row(results_keys))
                last_results_keys = results_keys
            logger.info(misc.to_row([results[key] for key in results_keys]))
            records.append(copy.deepcopy(results))
        
        if dist.is_initialized(): dist.barrier()
        exit()
    
    # [#] ===========================
    
    for step in range(n_steps):
      
        step_start_time = time.time()
        micro_values = collections.defaultdict(list)
        for accumulation_index in range(accumulation_steps):
            # Each micro-step preserves the canonical rank-local domain batch.
            batches_dictlist = next(train_minibatches_iterator)
            batches = misc.merge_dictlist(batches_dictlist)
            batches = {
                key: [tensor.to(device) for tensor in tensorlist]
                for key, tensorlist in batches.items()
            }
            inputs = {
                **batches,
                "step": step,
                "accumulation_index": accumulation_index,
                "accumulation_steps": accumulation_steps,
            }
            if "Diffusion" in args.algorithm:
                if (hparams.get('teacher_budget', 1.0) < 1.0 or hparams.get('dfc_image_target', 'ddg') != 'ddg') and step >= hparams['stage1_steps']:
                    step_vals = algorithm.budget_update(**inputs, sd_model=sd_model)
                else:
                    step_vals = algorithm.update(**inputs, sd_model=sd_model)
            else:
                step_vals = algorithm.update(**inputs)
            if os.environ.get("DDG_MAIN_SMOKE") == "1":
                assert step == 0 and step_vals["stage"] == 2
                assert np.isfinite(step_vals["loss_total"]) and np.isfinite(step_vals["loss_diff"])
                assert step_vals["loss_diff"] > 0
                if dist.is_initialized(): dist.barrier()
                if is_master(): print("AUDITED_STAGE2_STEP", step_vals["loss_diff"], flush=True)
                return {}, []
            for key, val in step_vals.items():
                micro_values[key].append(val)

        for key, values in micro_values.items():
            checkpoint_vals[key].append(float(np.mean(values)))
        checkpoint_vals["step_time"].append(time.time() - step_start_time)

        if swad and is_master():
            if step >= hparams["swadstart_steps"]:
                    # [新增] 懒加载：如果是 Stage 2 的第一步，且还没初始化，则初始化
                    if swad_algorithm is None:
                        logger.info(f"[{step}] Stage 2 Reached. Initializing SWAD Algorithm...")
                        # 注意：这里会调用 swa_utils.py 的 __init__，确保你已经修了上一轮的 DDP bug
                        swad_algorithm = swa_utils.AveragedModel(algorithm, device="cpu")
                    
                    # 正常更新
                    # if step % 2 == 0:
                    swad_algorithm.update_parameters(algorithm, step=step)

        should_stop = torch.tensor(0).to(device) # [DDP] early stop flag

        if step % checkpoint_freq == 0:
            results = {
                "step": step,
                "epoch": step / steps_per_epoch,
            }

            for key, val in checkpoint_vals.items():
                results[key] = np.mean(val)
            if dist.is_initialized():
                metric_keys = list(checkpoint_vals)
                metrics = torch.tensor([results[k] for k in metric_keys], device=device, dtype=torch.float64)
                dist.all_reduce(metrics)
                metrics /= dist.get_world_size()
                results.update(zip(metric_keys, metrics.tolist()))
    
            # Observable peak allocation/reservation across ranks; no RNG/optimizer change.
            peak = torch.tensor([torch.cuda.max_memory_allocated(device),
                                 torch.cuda.max_memory_reserved(device)],device=device,dtype=torch.float64)
            if dist.is_initialized(): dist.all_reduce(peak,op=dist.ReduceOp.MAX)
            results['peak_allocated_bytes_max_rank'] = peak[0].item()
            results['peak_reserved_bytes_max_rank'] = peak[1].item()
            eval_start_time = time.time()
            accuracies, summaries = evaluator.evaluate(algorithm)
            results["eval_time"] = time.time() - eval_start_time

            # results = (epochs, loss, step, step_time)
            results_keys = (
                list(summaries.keys())
                + sorted(accuracies.keys())
                + list(results.keys())
            )
            # merge results
            results.update(summaries)
            results.update(accuracies)

            # [DDP] Master Logging Only
            if is_master():
                # print
                if results_keys != last_results_keys:
                    logger.info(misc.to_row(results_keys))
                    last_results_keys = results_keys
                logger.info(misc.to_row([results[key] for key in results_keys]))
                records.append(copy.deepcopy(results))

                # update results to record
                results.update({"hparams": dict(hparams), "args": vars(args)})

                with open(epochs_path, "a") as f:
                    f.write(
                        json.dumps(results, sort_keys=True, default=json_handler) + "\n"
                    )
                
                # if writer:
                #     writer.add_scalars_with_prefix(summaries, step, f"{testenv_name}/summary/")
                #     writer.add_scalars_with_prefix(accuracies, step, f"{testenv_name}/all/")

                # [#] Model saving
                temp_rec = Q(records)
                if (
                    args.model_save
                    and temp_rec.argmax("train_out")["train_out"]
                    == temp_rec[-1]["train_out"]
                    and step >= args.model_save
                ):
                    ckpt_dir = args.out_dir / "checkpoints"
                    ckpt_dir.mkdir(exist_ok=True)

                    test_env_str = ",".join(map(str, test_envs))
                    filename = "TE{}_best.pth".format(test_env_str)
                    if len(test_envs) > 1 and target_env is not None:
                        train_env_str = ",".join(map(str, train_envs))
                        filename = f"TE{target_env}_TR{train_env_str}_{step}.pth"
                    path = ckpt_dir / filename
                    # 1. 获取原始 state_dict (此时还在 GPU 上，且包含 .module. 前缀)
                    raw_state_dict = algorithm.state_dict()
                    
                    # 2. 清洗 key 并移动到 CPU
                    clean_state_dict = {}
                    for k, v in raw_state_dict.items():
                        # DDP 会在 key 里强行插入 ".module."，我们需要把它去掉
                        # 例如: "featurizer.module.weight" -> "featurizer.weight"
                        if ".module." in k:
                            new_k = k.replace(".module.", ".")
                        else:
                            new_k = k
                        
                        clean_state_dict[new_k] = v.cpu()

                    save_dict = {
                        "args": vars(args),
                        "model_hparams": dict(hparams),
                        "test_envs": test_envs,
                        "model_dict": clean_state_dict, # 使用副本
                    }

                    algorithm.to(device) # Move back
                    if not args.debug:
                        torch.save(save_dict, path)
                    else:
                        logger.debug("DEBUG Mode -> no save (org path: %s)" % path)
   

                # swad
                if swad and step >= hparams["swadstart_steps"]:
                    def prt_results_fn(results, avgmodel):
                        step_str = f" [{avgmodel.start_step}-{avgmodel.end_step}]"
                        row = misc.to_row(
                            [results[key] for key in results_keys if key in results]
                        )
                        logger.info(row + step_str)
                    
                    # [DDP] Use Global train_out for decision
                    swad.update_and_evaluate(
                        swad_algorithm,
                        results["train_out"],
                        results["tr_outloss"],
                        prt_results_fn,
                    )

                    if hasattr(swad, "dead_valley") and swad.dead_valley:
                        logger.info("SWAD valley is dead -> early stop !")
                        should_stop += 1 
                    # if (step % 1000 == 0) and (step > 2500):
                    #     swad_algorithm = swa_utils.AveragedModel(algorithm, device="cpu")
                    # else:
                    swad_algorithm = swa_utils.AveragedModel(algorithm, device="cpu")

            checkpoint_vals = collections.defaultdict(lambda: [])

            # [DDP] Sync early stopping
            if dist.is_initialized():
                if is_master():
                    torch.cuda.synchronize()
                dist.barrier(device_ids=[local_rank])
                dist.all_reduce(should_stop, op=dist.ReduceOp.SUM)
                if should_stop.item() > 0:
                    if is_master(): logger.info("Early stopping triggered globally.")
                    break
                  
        # if step % args.tb_freq == 0:
        # add step values only for tb log
        # writer.add_scalars_with_prefix(step_vals, step, f"{testenv_name}/summary/")

    # find best
    if is_master():
        logger.info("---")
        records = Q(records)
        te_val_best = records.argmax("test_out")["test_in"]
        tr_val_best = records.argmax("train_out")["test_in"]
        last = records[-1]["test_in"]

        in_key = "train_out"
        tr_val_best_indomain = records.argmax("train_out")[in_key]
        last_indomain = records[-1][in_key]

        ret = {
            "training-domain validation": tr_val_best,
        }

        # Evaluate SWAD (Single Card Logic from Template)
        if swad:
            del algorithm
            gc.collect()
            torch.cuda.empty_cache()
            swad_algorithm = swad.get_final_model()
            swad_algorithm.to(device)

            if hparams["freeze_bn"] is False:
                n_steps = 500 if not args.debug else 10
                logger.warning(f"Update SWAD BN statistics for {n_steps} steps (Rank 0)...")
                
                # [DDP] Create Single Card Loader for BN Update
                bn_loaders = []
                for env, _ in in_splits:
                    bn_loaders.append(
                        SingleCardInfiniteDataLoader(
                            dataset=env, 
                            weights=None,
                            batch_size=hparams["batch_size"], 
                            num_workers=dataset.N_WORKERS
                        )
                    )
                bn_iterator = zip(*bn_loaders)
                def bn_iterator_wrapper():
                    while True:
                        batches = next(bn_iterator)
                        yield misc.merge_dictlist(batches)

                swa_utils.update_bn(bn_iterator_wrapper(), swad_algorithm, n_steps, device=device)

            logger.warning("Evaluate SWAD (Single GPU)...")
            
            # [DDP] Re-create loaders as simple FastDataLoaders (no distributed sampler)
            swad_eval_loaders = []
            for i, (env, _) in enumerate(in_splits + out_splits + test_splits):
                batchsize = hparams["test_batchsize"]
                # Standard Loader for single GPU eval
                loader = FastDataLoader(
                    dataset=env,
                    batch_size=batchsize,
                    num_workers=dataset.N_WORKERS,
                    pin_memory=True
                )
                swad_eval_loaders.append(loader)
            
            swad_eval_meta = list(zip(eval_loader_names, swad_eval_loaders, eval_weights))
            
            swad_evaluator = Evaluator(
                test_envs,
                swad_eval_meta,
                n_envs,
                logger,
                evalmode=args.evalmode,
                debug=args.debug,
                target_env=target_env,
                classnames=hparams["class_names"]
            )
            
            accuracies, summaries = swad_evaluator.evaluate(swad_algorithm)
            results = {**summaries, **accuracies}
            start = swad_algorithm.start_step
            end = swad_algorithm.end_step
            step_str = f" [{start}-{end}]  (N={swad_algorithm.n_averaged})"
            row = (
                misc.to_row([results[key] for key in results_keys if key in results])
                + step_str
            )
            logger.info(row)

            ret["SWAD"] = results["test_in"]
            ret["SWAD (inD)"] = results[in_key]
            if getattr(args,"save_final_swad",False) and not args.debug:
                # Persist exactly the selected averaged model; selection is untouched.
                state={}
                for name,value in swad_algorithm.module.state_dict().items():
                    clean=name.replace(".module.",".")
                    if clean.startswith("module."):clean=clean[7:]
                    state[clean]=value.detach().cpu()
                path=Path(args.out_dir)/"checkpoints"/f"TE{test_envs[0]}_swad.pth"
                path.parent.mkdir(parents=True,exist_ok=True)
                torch.save({"args":vars(args),"model_hparams":dict(hparams),"model_dict":state,
                    "test_envs":test_envs,"swad_start":start,"swad_end":end,
                    "swad_n_averaged":int(swad_algorithm.n_averaged)},path)
                logger.info(f"Saved selected final SWAD to {path}")

        for k, acc in ret.items():
            logger.info(f"{k} = {acc:.3%}")

        return ret, records
    
    return None, None

