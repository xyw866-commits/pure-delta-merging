# Modified from the upstream Iso-Merging implementation (danielm1405/iso-merging).
import os
import json
import hydra
from argparse import Namespace
from pprint import pprint

import wandb

from src.utils.distributed import is_main_process


def initialize_wandb(args, disabled=True):
    if disabled:
        # for debugging
        wandb.init(config=args, mode="disabled")
    else:
        wandb.init(config=args)

    if wandb.run is not None:
        INVALID_PATHS = [
            "__old__",
            "checkpoints",
            "logs",
            "outputs",
            "results",
            "wandb",
        ]
        wandb.run.log_code(
            exclude_fn=lambda path: any(
                [
                    path.startswith(os.path.expanduser(os.getcwd() + "/" + i))
                    for i in INVALID_PATHS
                ]
            )
        )
    return wandb


def wandb_log(dictionary: dict):
    if is_main_process():
        wandb.log(dictionary)


def log_results(final_results, args):
    """
    Log the final results to file and wandb, with dynamic parameter printing and saving based on method.name.
    """
    method_name = args.method.name
    selected_alpha = final_results.get("selected_alpha")
    alpha_mode = final_results.get("alpha_mode", "unknown")

    # 动态参数字符串和打印
    if method_name == "pure_delta":
        top_k_ratio = args.method.top_k_ratio
        singular_value = args.method.singular_value
        param_str = f"topk{top_k_ratio}_singular{singular_value}"
        print(
            f"[log_results] {method_name}: top_k_ratio = {top_k_ratio}, singular_value = {singular_value}, "
            f"alpha_mode = {alpha_mode}, selected_alpha = {selected_alpha}"
        )
    elif method_name == "sum":
        method_k = getattr(args.method, "k", 100)
        param_str = f"k{method_k}"
        print(
            f"[log_results] {method_name}: k = {method_k}, "
            f"alpha_mode = {alpha_mode}, selected_alpha = {selected_alpha}"
        )
    else:
        param_str = method_name
        print(
            f"[log_results] {method_name}: "
            f"alpha_mode = {alpha_mode}, selected_alpha = {selected_alpha}"
        )

    # mask_suffix 处理（保持原逻辑）
    if method_name == "tall_mask":
        mask_suffix = f"tall_mask_ties" if args.method.use_ties else f"tall_mask_ta"
    elif method_name == "mag_masking":
        mask_suffix = "mag_mask"
    elif method_name == "consensus":
        mask_suffix = (
            f"k_{args.method.prun_thre_k}_ties"
            if args.method.use_ties
            else f"k_{args.method.prun_thre_k}_ta"
        )
    elif method_name == "TSVM":
        mask_suffix = "svd"
    else:
        mask_suffix = ""

    # 动态 subfolder（原有 + 参数）
    subfolder = args.save_subfolder or ""
    if subfolder:
        subfolder += "_"
    subfolder += param_str

    # 创建保存目录
    save_dir = f"results/{subfolder}"
    os.makedirs(save_dir, exist_ok=True)

    # 文件名生成（根据 num_tasks 是否 <8 处理数据集名）
    if args.num_tasks < 8:
        cleaned_datasets = (
            str(args.DATASETS)
            .translate(str.maketrans("", "", '[]",'))
            .replace(" ", "_")
            .replace("'", "")
        )
        save_file = f"{save_dir}/{args.model}_{args.num_tasks}tasks_{args.method.full_name}_nonlinear_additions_{mask_suffix}_{cleaned_datasets}.json"
    else:
        save_file = f"{save_dir}/{args.model}_{args.num_tasks}tasks_{args.method.full_name}_nonlinear_additions_{mask_suffix}.json"

    # 保存到 results 目录
    with open(save_file, "w") as f:
        json.dump(final_results, f, indent=4)

    # 保存到 hydra 输出目录（保持原逻辑，但文件名动态）
    hydra_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    hydra_filename = f"{args.method.full_name}_{param_str}_nonlinear_additions.json"
    hydra_save_file = os.path.join(hydra_dir, hydra_filename)
    with open(hydra_save_file, "w") as f:
        json.dump(final_results, f, indent=4)

    print("saved results to: ", save_file)
    print("saved results to: ", hydra_save_file)

    # wandb artifact（文件名动态）
    artifact_name = f"final_results_{method_name}_{param_str}"
    artifact = wandb.Artifact(name=artifact_name, type="results")
    artifact.add_file(save_file)
    wandb.log_artifact(artifact)
