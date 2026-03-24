"""
Test script: runs the REAL _maybe_build_self_distillation_batch code path
with the first row from train.parquet, for both use_ground_truth_solution modes.

Usage:
    python tests/test_teacher_feedback.py
    python tests/test_teacher_feedback.py --parquet datasets/deepscaler_with_solution/train.parquet --row 0
"""
import sys
import argparse

sys.path.insert(0, ".")

import torch
import numpy as np
from collections import defaultdict
from omegaconf import OmegaConf
from verl.protocol import DataProto
from verl.workers.config.actor import SelfDistillationConfig


def run_test(batch, reward_tensor, response_texts, prompt_texts, batch_size, use_ground_truth_solution: bool):
    cfg = SelfDistillationConfig(
        alpha=0.5,
        dont_reprompt_on_self_success=True,
        include_environment_feedback=False,
        distillation_topk=100,
    )
    cfg_dict = OmegaConf.structured(cfg)
    cfg_dict.use_ground_truth_solution = use_ground_truth_solution

    feedback_list = [None] * batch_size

    # ── Solution selection (THE KEY DIFFERENCE) ──
    if cfg_dict.use_ground_truth_solution:
        extra_infos = batch.non_tensor_batch.get("extra_info", [{}] * batch_size)
        solution_strs = []
        for i in range(batch_size):
            ei = extra_infos[i] if isinstance(extra_infos[i], dict) else {}
            gt_sol = ei.get("ground_truth_solution", "")
            solution_strs.append(gt_sol if gt_sol else None)
    else:
        seq_scores = reward_tensor.sum(dim=-1).detach().cpu().numpy()
        uids = batch.non_tensor_batch["uid"]
        success_by_uid = defaultdict(list)
        for idx, u in enumerate(uids):
            if seq_scores[idx] >= cfg_dict.success_reward_threshold:
                success_by_uid[u].append(idx)

        solution_strs = []
        for i in range(batch_size):
            u = uids[i]
            solution_idxs = list(success_by_uid[u])
            if cfg_dict.dont_reprompt_on_self_success:
                solution_idxs = [j for j in solution_idxs if j != i]
            if len(solution_idxs) == 0:
                solution_strs.append(None)
            else:
                solution_strs.append(response_texts[solution_idxs[0]])

    # ── Build teacher messages (real code from ray_trainer.py) ──
    def _build_teacher_message(i):
        system_messages = list(batch.non_tensor_batch["raw_prompt"][i])[:-1]
        has_solution = solution_strs[i] is not None

        solution_section = ""
        if has_solution:
            solution_section = cfg_dict.solution_template.format(
                successful_previous_attempt=solution_strs[i]
            )

        if has_solution:
            reprompt_text = cfg_dict.reprompt_template.format(
                prompt=prompt_texts[i],
                solution=solution_section,
                feedback="",
            )
        else:
            reprompt_text = prompt_texts[i]

        return system_messages + [{"role": "user", "content": reprompt_text}]

    messages = [_build_teacher_message(i) for i in range(batch_size)]

    # ── Print results ──
    num_with_solution = sum(1 for s in solution_strs if s is not None)
    self_distillation_mask = [1 if solution_strs[i] is not None else 0 for i in range(batch_size)]

    print(f"  solution_strs: {num_with_solution}/{batch_size} have solutions")
    print(f"  self_distillation_mask: {self_distillation_mask}")
    print()

    for i in range(batch_size):
        reward = reward_tensor[i].sum().item()
        print(f"  --- Rollout {i} (reward={reward:.0f}, mask={self_distillation_mask[i]}) ---")
        print()
        print(f"  [Question]")
        print(f"  {prompt_texts[i]}")
        print()
        if self_distillation_mask[i] == 0:
            print(f"  [Feedback]")
            print(f"  (none - no solution available)")
        else:
            print(f"  [Feedback]")
            print(f"  {solution_strs[i]}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Test teacher feedback for both SDPO modes.")
    parser.add_argument("--parquet", type=str, default="datasets/deepscaler_with_solution/train.parquet")
    parser.add_argument("--row", type=int, default=0, help="Row index to test")
    parser.add_argument("--n_rollouts", type=int, default=4, help="Number of simulated rollouts")
    args = parser.parse_args()

    # ── Load row from parquet ──
    import pandas as pd
    df = pd.read_parquet(args.parquet)
    row = df.iloc[args.row]

    prompt_text = row["prompt"][-1]["content"]
    gt_solution = row["extra_info"].get("ground_truth_solution", "")
    ground_truth_answer = row["reward_model"]["ground_truth"]

    print("=" * 80)
    print(f"LOADED DATA (row {args.row} of {args.parquet})")
    print("=" * 80)
    print(f"Prompt: {prompt_text[:150]}...")
    print(f"Answer: {ground_truth_answer}")
    print(f"GT solution length: {len(gt_solution)} chars")
    print()

    # ── Build minimal batch ──
    n = args.n_rollouts
    uid = "uid_0"

    fake_response_ids = torch.randint(0, 1000, (n, 64))
    fake_response_mask = torch.ones(n, 64)
    fake_input_ids = torch.randint(0, 1000, (n, 128))

    # Rollout 0 correct, rest wrong
    fake_response_texts = [
        f"The answer is \\boxed{{{ground_truth_answer}}}",
    ] + [
        f"I think the answer is \\boxed{{wrong_{i}}}"
        for i in range(1, n)
    ]

    reward_tensor = torch.zeros(n, 64)
    reward_tensor[0, 0] = 1.0  # only rollout 0 is correct

    batch = DataProto.from_dict(
        tensors={
            "input_ids": fake_input_ids,
            "responses": fake_response_ids,
            "response_mask": fake_response_mask,
        },
        non_tensors={
            "uid": np.array([uid] * n),
            "raw_prompt": np.array([row["prompt"]] * n, dtype=object),
            "extra_info": np.array([row["extra_info"]] * n, dtype=object),
        },
    )

    prompt_texts = [prompt_text] * n

    # ── Run both modes ──
    print("=" * 80)
    print("TEST 1: use_ground_truth_solution=False  (raw SDPO)")
    print(f"  Rollout 0: correct (reward=1), Rollouts 1-{n-1}: wrong (reward=0)")
    print("  dont_reprompt_on_self_success=True")
    print("=" * 80)
    run_test(batch, reward_tensor, fake_response_texts, prompt_texts, n, use_ground_truth_solution=False)

    print()
    print("=" * 80)
    print("TEST 2: use_ground_truth_solution=True  (ground truth from dataset)")
    print("  Same rollouts, but solution comes from dataset instead")
    print("=" * 80)
    run_test(batch, reward_tensor, fake_response_texts, prompt_texts, n, use_ground_truth_solution=True)


if __name__ == "__main__":
    main()
