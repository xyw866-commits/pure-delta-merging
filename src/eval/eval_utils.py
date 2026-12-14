# Modified from the upstream Iso-Merging implementation (danielm1405/iso-merging).
import json
import os

import torch
import wandb
from omegaconf import open_dict

from src.eval.eval import evaluate_task_vector, evaluate_task_vector_at_coef
from src.utils.tallmask_utils import find_optimal_mask
from src.utils.utils import find_optimal_coef
from src.utils.logging import log_results
from src.utils.variables_and_paths import (
    get_finetuned_path,
    get_zeroshot_path,
    get_single_task_accuracies_path,
)


def perform_eval_with_merged_vector(args, task_vector, eval_masks=None):
    assert task_vector is not None, "Task vector should not be None."
    if eval_masks is not None:
        assert args.method.name in ["tall_mask", "mag_masking"]

    # Mask-based methods use the merged vector at alpha=1.0 rather than
    # selecting alpha through a sweep. Initialize both values so the common
    # result schema remains valid for every method branch.
    optimal_coef = 1.0
    auto_alpha_search = False

    with open_dict(args):
        args.save_dir = os.path.join(args.model_location, args.model)

    ft_accuracies_path = get_single_task_accuracies_path(args.model)
    pretrained_checkpoint = get_zeroshot_path(args.model_location, "MNIST", args.model)

    with open_dict(args):
        with open(ft_accuracies_path) as f:
            args.finetuning_accuracies = json.load(f)
        args.eval_datasets = args.DATASETS_VAL
        args.control_dataset = None

    # evaluate on validation set
    if args.method.name == "tall_mask":
        val_metrics = evaluate_task_vector(
            task_vector,
            pretrained_checkpoint,
            args,
            eval_masks=eval_masks,
        )
        if args.method.load_mask:
            best_masks_for_test = eval_masks
            best_val_metrics = val_metrics
        else:
            # find the best mask individually for each task based on validation accuracy
            best_masks_for_test, best_val_metrics = find_optimal_mask(
                val_metrics, eval_masks, args, save_masks=True
            )
    elif args.method.name == "mag_masking":
        val_metrics = evaluate_task_vector(
            task_vector,
            pretrained_checkpoint,
            args,
            eval_masks=eval_masks,
        )
        best_masks_for_test = eval_masks
        best_val_metrics = val_metrics[1.0]
    else:
        auto_alpha_search = bool(args.method.get("auto_alpha_search", True))
        manual_alpha = float(args.method.get("manual_alpha", 1.0))

        if auto_alpha_search:
            print("[ALPHA MODE] auto_alpha_search=True, performing validation sweep")
            val_metrics = evaluate_task_vector(
                task_vector,
                pretrained_checkpoint,
                args,
                eval_masks=eval_masks,
            )
            optimal_coef = find_optimal_coef(
                val_metrics, metric="avg_normalized_top1", minimize=False
            )
            best_val_metrics = val_metrics[optimal_coef]
            print(f"[EVAL SWEEP] Optimal coef from val sweep: {optimal_coef}")
        else:
            print(f"[ALPHA MODE] auto_alpha_search=False, using manual_alpha={manual_alpha}")
            optimal_coef = manual_alpha
            best_val_metrics = evaluate_task_vector_at_coef(
                task_vector,
                pretrained_checkpoint,
                args,
                manual_alpha,
                eval_masks=None,
            )
            # Keep result format consistent with sweep mode.
            val_metrics = {float(optimal_coef): best_val_metrics}
    print("\n" * 2)


    # Evaluate on the test set with the optimal coefficients / masks
    with open_dict(args):
        args.eval_datasets = args.DATASETS

    if args.method.name in ["tall_mask", "mag_masking"]:
        test_metrics = evaluate_task_vector_at_coef(
            task_vector,
            pretrained_checkpoint,
            args,
            1.0,
            eval_masks=best_masks_for_test,
        )
    else:
        test_metrics = evaluate_task_vector_at_coef(
            task_vector,
            pretrained_checkpoint,
            args,
            float(optimal_coef),
            eval_masks=None,
        )

    print("=" * 100)
    print(f"Test normalized accuracy: {test_metrics['avg_normalized_top1']}")
    print(f"Test absolute accuracy: {test_metrics['avg_top1']}")
    final_results = {
        "test": test_metrics,
        "val": val_metrics,
        "val_best": best_val_metrics,
        "selected_alpha": float(optimal_coef),
        "alpha_mode": "auto" if auto_alpha_search else "manual",
    }

    log_results(final_results, args)

    return final_results
