# Modified from the upstream Iso-Merging implementation (danielm1405/iso-merging).
import os
from pprint import pprint

import hydra

import wandb
from omegaconf import DictConfig, OmegaConf

from src.eval.aggregation import create_task_vector
from src.eval.eval_utils import perform_eval_with_merged_vector
from src.utils.variables_and_paths import ALL_DATASETS


@hydra.main(config_path="config", config_name="config", version_base="1.3")
def my_app(cfg: DictConfig) -> None:

    if cfg.DATASETS == "":
        cfg.DATASETS = ALL_DATASETS[: cfg.num_tasks]
    else:
        cfg.num_tasks = len(cfg.DATASETS)
    cfg.DATASETS_VAL = [dataset + "Val" for dataset in cfg.DATASETS]
    for key in ("data_location", "model_location", "masks_location"):
        cfg[key] = os.path.expanduser(cfg[key])
    OmegaConf.set_struct(cfg, True)

    # set up experiment for WandB
    print(cfg.method.full_name)
    print()
    # 在 wandb.init 之前添加
    method_name = cfg.method.name
    method_k = cfg.method.get('k', None)
    method_param = (
        f"topk{cfg.method.top_k_ratio}_singular{cfg.method.singular_value}"
        if method_name == "pure_delta"
        else f"k{method_k}" if method_k is not None else method_name
    )
    alpha_mode = (
        "auto"
        if cfg.method.get("auto_alpha_search", True)
        else f"alpha{cfg.method.get('manual_alpha', 1.0):.3f}"
    )

    # 自定义 run name，清晰体现参数
    run_name = f"{method_name}_{method_param}_{alpha_mode}_tasks{cfg.num_tasks or 'unk'}"

    # 可选：加 tags，便于 wandb 过滤
    tags = [
        method_name,
        method_param,
        alpha_mode,
        f"tasks{cfg.num_tasks or 'unk'}"
    ]

    # 原有 wandb.init，添加 name 和 tags
    wandb.init(
        config=OmegaConf.to_container(cfg),
        mode=cfg.wandb.mode,
        project=cfg.wandb.project,
        group=cfg.wandb.group,
        dir="logs/",
        name=run_name,  # 新增：自定义 run name
        tags=tags  # 新增：tags，便于筛选
    )


    #wandb.init(
     #   config=OmegaConf.to_container(cfg),
      #  mode=cfg.wandb.mode,
       # project=cfg.wandb.project,
        #group=cfg.wandb.group,
        #dir="logs/",
    #)

    wandb.config.update({"method.full_name1": cfg.method.full_name})
    if method_k is not None:
        wandb.config.update({"method.keep": method_k})
    print(OmegaConf.to_yaml(cfg))
    OmegaConf.set_struct(cfg, True)

    # create final task vector
    task_vector_dict, eval_masks = create_task_vector(cfg)
    print("*" * 100)
    print("*" * 37, "Created task vector dict", "*" * 37)
    print("*" * 100)
    print("\n" * 3)

    # perform evaluation and log results
    print("*" * 100)
    print("*" * 39, "Starting Evaluation.", "*" * 39)
    print("*" * 100)
    additive_accuracies = perform_eval_with_merged_vector(
        cfg, task_vector_dict, eval_masks
    )
    pprint(additive_accuracies, width=1)
    wandb.log(additive_accuracies)
    wandb.finish(quiet=True)


if __name__ == "__main__":
    my_app()
