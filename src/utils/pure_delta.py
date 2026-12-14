"""Pure-Delta task-vector purification and merging."""

import torch


def pure_delta(task_vectors, config):
    """
    PureDelta 方法：每个 delta 净化后手动累加。
    最终缩放统一在 TaskVector.apply_to 中通过 alpha 完成。
    """
    print(f"[PureDelta] 从 config 读取到的 top_k_ratio = {config.method.get('top_k_ratio', '未找到')}")
    device = config.device
    print("Running PureDelta merge...")

    if not task_vectors:
        raise ValueError("No task vectors provided")

    top_k_ratio = config.method.get('top_k_ratio', 0.1)
    singular_value = config.method.get("singular_value", 0.8)
    print(f"[Pure-Delta] singular_value = {singular_value}")

    purification = dict(top_k_ratio=top_k_ratio, device=device, singular_value=singular_value)
    merged_vector = purify_vector(task_vectors[0].vector, **purification)

    for tv in task_vectors[1:]:
        purified = purify_vector(tv.vector, **purification)

        for key in merged_vector:
            if key in purified:
                merged_vector[key] += purified[key]
            else:
                print(f"Warning: key {key} missing in task {tv}, skipping add")

        # 添加新 key（如果后续 task 有独有 key）
        for key in purified:
            if key not in merged_vector:
                merged_vector[key] = purified[key]

    print("PureDelta merge completed.")
    return merged_vector  # 返回 dict，aggregation.py 会包装成 TaskVector

def purify_vector(vector_dict, top_k_ratio=0.1, device="cuda", *, singular_value=0.8):
    """
    对一个 vector dict 里的每个参数进行 PureDelta 净化
    """
    purified = {}
    for key, param in vector_dict.items():
        param = param.to(device)

        # 额外防护：跳过不适合谱净化的参数
        # 包括 bias、norm、text_projection、cls_token、positional_embedding 等
        # 同时只对正方形矩阵 (dim[0] == dim[1]) 做净化，避免 rectangular 矩阵维度问题
        if (
                param.dim() >= 2
                and "bias" not in key.lower()
                and "norm" not in key.lower()
                and "text_projection" not in key
                and "cls_token" not in key
                and "positional_embedding" not in key
                and param.shape[0] == param.shape[1]  # 只对 square 矩阵做 SVD（避免 rectangular 导致 min(m,n) 不同）
        ):
            # SVD 净化
            U, S, Vh = torch.linalg.svd(param, full_matrices=False)
            num_s = len(S)
            k = min(max(1, int(num_s * top_k_ratio)), num_s)

            S_pure = torch.zeros_like(S, device=device)
            S_pure[:k] = singular_value

            # 确保 S_diag 是 2D (k, k)
            S_diag = torch.diag_embed(S_pure[:k])

            # 强制切片保持至少 2D
            U_slice = U[:, :k]
            if U_slice.dim() == 1 or U_slice.shape[1] == 1:
                U_slice = U_slice.unsqueeze(-1) if U_slice.dim() == 1 else U_slice

            Vh_slice = Vh[:k, :]
            if Vh_slice.dim() == 1 or Vh_slice.shape[0] == 1:
                Vh_slice = Vh_slice.unsqueeze(0) if Vh_slice.dim() == 1 else Vh_slice

            # 调试打印（运行一次后可注释掉）
            print(f"Purifying {key}: param shape {param.shape}, k={k}")
            print(f"U_slice: {U_slice.shape} | S_diag: {S_diag.shape} | Vh_slice: {Vh_slice.shape}")

            # 分步 matmul
            left = torch.matmul(U_slice, S_diag)  # (m, k) @ (k, k) → (m, k)
            purified_param = torch.matmul(left, Vh_slice)  # (m, k) @ (k, n) → (m, n)

            purified[key] = purified_param

        else:
            # 跳过净化的参数，直接保留原值
            purified[key] = param
            # 可选打印跳过原因
            # print(f"Skipped {key} (shape: {param.shape})")

    return purified
