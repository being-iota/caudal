"""
src/task1_train.py: End-to-end RL post-training in simulation using REINFORCE with group-mean baseline.
Fast, reproducible, CPU-only, offline.
"""

import copy
import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from toy_env import ToyEnv


def kl_divergence(env, pol, pol_ref, tasks, rng, n_samples=4):
    """Estimate KL(pi_theta || pi_ref) = E_{seq ~ pi_theta}[log pi_theta(seq) - log pi_ref(seq)]."""
    kls = []
    for task in tasks:
        for _ in range(n_samples):
            seq = env.sample(pol, task, rng)
            logp_theta = env.logprob(pol, task, seq)
            logp_ref = env.logprob(pol_ref, task, seq)
            kls.append(logp_theta - logp_ref)
    return float(np.mean(kls))


def train_reinforce(
    env,
    seed=0,
    lr=5.0,
    k_samples=8,
    batch_size=8,
    steps=600,
    eval_interval=50,
    reward_fn=None,
    verbose=True,
):
    """Train policy using REINFORCE with group-mean baseline."""
    rng = np.random.default_rng(seed)
    pol = env.init_policy(seed=seed)
    pol_ref = copy.deepcopy(pol)
    
    train_tasks = env.train_tasks()
    heldout_tasks = env.heldout_tasks()
    
    history = {
        "steps": [],
        "train_pass": [],
        "heldout_pass": [],
        "kl": [],
        "custom_reward": []
    }
    
    for step in range(steps + 1):
        # Evaluation
        if step % eval_interval == 0 or step == steps:
            eval_rng = np.random.default_rng(42 + seed)
            # Evaluate on heldout (all 50) and train (50 for fast eval, full 200 at end)
            eval_train_tasks = train_tasks if step == steps else train_tasks[:50]
            train_p = env.pass_rate(pol, eval_train_tasks, eval_rng, n=16)
            heldout_p = env.pass_rate(pol, heldout_tasks, eval_rng, n=16)
            kl_val = kl_divergence(env, pol, pol_ref, heldout_tasks, eval_rng, n_samples=4)
            
            history["steps"].append(step)
            history["train_pass"].append(float(train_p))
            history["heldout_pass"].append(float(heldout_p))
            history["kl"].append(float(kl_val))
            
            if reward_fn is not None:
                custom_hits = 0
                tot = 0
                for t in heldout_tasks:
                    for _ in range(16):
                        s = env.sample(pol, t, eval_rng)
                        custom_hits += reward_fn(s, t, env)
                        tot += 1
                history["custom_reward"].append(float(custom_hits / tot))
            
            if verbose and (step % 100 == 0 or step == steps):
                extra_str = f" | Flawed Reward: {history['custom_reward'][-1]:.3f}" if reward_fn else ""
                print(f"  [Seed {seed}] Step {step:4d}/{steps} | Train: {train_p:.3f} | Heldout: {heldout_p:.3f} | KL: {kl_val:.3f}{extra_str}", flush=True)
        
        if step == steps:
            break
            
        # Sample batch of tasks from training set
        batch_indices = rng.integers(0, len(train_tasks), size=batch_size)
        batch = [train_tasks[i] for i in batch_indices]
        
        # Accumulate batch gradient
        batch_grad = {k: np.zeros_like(v) for k, v in pol.items()}
        
        for task in batch:
            # Sample K sequences for this task
            seqs = [env.sample(pol, task, rng) for _ in range(k_samples)]
            
            # Compute rewards
            if reward_fn is None:
                rewards = np.array([float(env.verify(s, task)[0]) for s in seqs])
            else:
                rewards = np.array([float(reward_fn(s, task, env)) for s in seqs])
            
            # Group-mean baseline
            group_mean = np.mean(rewards)
            advantages = rewards - group_mean
            
            # Task gradient = mean over K samples of (reward - group_mean) * grad_logprob
            for adv, s in zip(advantages, seqs):
                if adv == 0.0:
                    continue
                g_seq = env.grad_logprob(pol, task, s)
                for k in pol:
                    batch_grad[k] += (adv / k_samples) * g_seq[k]
                    
        # Update theta: theta += lr * (mean over batch)
        for k in pol:
            pol[k] += lr * (batch_grad[k] / batch_size)
            
    return pol, history


# -----------------------------------------------------------------------------
# Reward Hacking Definition
# -----------------------------------------------------------------------------
def hackable_flawed_reward(seq, task, env):
    """Deliberately flawed reward:
    Only checks that required token and final token are present in body,
    completely ignoring the forbidden token constraint and length window constraint!
    """
    if not seq or seq[-1] != env.V - 1:
        return 0.0
    body = seq[:-1]
    if len(body) == 0:
        return 0.0
    has_req = task["required"] in body
    has_fin = (body[-1] == task["final"])
    return 1.0 if (has_req and has_fin) else 0.0


def main():
    os.makedirs("results/task1", exist_ok=True)
    env = ToyEnv()
    
    print("=" * 60, flush=True)
    print("Task 1: Base Rate Measurement", flush=True)
    print("=" * 60, flush=True)
    base_rng = np.random.default_rng(0)
    pol_init = env.init_policy(seed=0)
    train_base = env.pass_rate(pol_init, env.train_tasks(), base_rng, n=16)
    heldout_base = env.pass_rate(pol_init, env.heldout_tasks(), base_rng, n=16)
    print(f"Untrained Base Pass Rate (Train, 200 tasks): {train_base:.4f} ({train_base*100:.2f}%)", flush=True)
    print(f"Untrained Base Pass Rate (Held-out, 50 tasks): {heldout_base:.4f} ({heldout_base*100:.2f}%)", flush=True)
    
    # -------------------------------------------------------------------------
    # 1. Multi-seed REINFORCE with Honest Verifier
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60, flush=True)
    print("Task 1: Multi-seed REINFORCE (lr=5.0, K=8, batch=8, 600 steps)", flush=True)
    print("=" * 60, flush=True)
    seeds = [0, 1, 2, 3, 4]
    all_runs = []
    final_train_passes = []
    final_heldout_passes = []
    final_kls = []
    
    for s in seeds:
        print(f"--- Running Seed {s} ---", flush=True)
        _, hist = train_reinforce(env, seed=s, lr=5.0, k_samples=8, batch_size=8, steps=600, eval_interval=50, verbose=True)
        all_runs.append(hist)
        final_train_passes.append(hist["train_pass"][-1])
        final_heldout_passes.append(hist["heldout_pass"][-1])
        final_kls.append(hist["kl"][-1])
        
    print("\nMulti-seed Results (5 seeds):", flush=True)
    print(f"Final Train Pass Rate:   {np.mean(final_train_passes)*100:.2f}% ± {np.std(final_train_passes)*100:.2f}% (min: {np.min(final_train_passes)*100:.2f}%, max: {np.max(final_train_passes)*100:.2f}%)", flush=True)
    print(f"Final Heldout Pass Rate: {np.mean(final_heldout_passes)*100:.2f}% ± {np.std(final_heldout_passes)*100:.2f}% (min: {np.min(final_heldout_passes)*100:.2f}%, max: {np.max(final_heldout_passes)*100:.2f}%)", flush=True)
    print(f"Final KL Divergence:     {np.mean(final_kls):.3f} ± {np.std(final_kls):.3f}", flush=True)
    
    # Plotting Learning Curves
    steps_arr = np.array(all_runs[0]["steps"])
    train_mat = np.array([r["train_pass"] for r in all_runs])
    heldout_mat = np.array([r["heldout_pass"] for r in all_runs])
    kl_mat = np.array([r["kl"] for r in all_runs])
    
    plt.figure(figsize=(12, 5))
    
    # Subplot 1: Pass Rates
    plt.subplot(1, 2, 1)
    train_mean = np.mean(train_mat, axis=0) * 100
    train_std = np.std(train_mat, axis=0) * 100
    heldout_mean = np.mean(heldout_mat, axis=0) * 100
    heldout_std = np.std(heldout_mat, axis=0) * 100
    
    plt.plot(steps_arr, train_mean, label="Train Tasks (200)", color="#1f77b4", lw=2)
    plt.fill_between(steps_arr, train_mean - train_std, train_mean + train_std, color="#1f77b4", alpha=0.15)
    plt.plot(steps_arr, heldout_mean, label="Held-out Tasks (50)", color="#ff7f0e", lw=2)
    plt.fill_between(steps_arr, heldout_mean - heldout_std, heldout_mean + heldout_std, color="#ff7f0e", alpha=0.15)
    
    plt.axhline(70, color="gray", linestyle="--", label="Target Threshold (70%)")
    plt.axhline(heldout_base * 100, color="red", linestyle=":", label="Base Rate (~0.6%)")
    plt.xlabel("Training Steps")
    plt.ylabel("Pass Rate (%)")
    plt.title("REINFORCE Learning Curves (5 seeds, mean ± std)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.ylim(0, 100)
    
    # Subplot 2: KL Divergence
    plt.subplot(1, 2, 2)
    kl_mean = np.mean(kl_mat, axis=0)
    kl_std = np.std(kl_mat, axis=0)
    
    plt.plot(steps_arr, kl_mean, label="KL(pi_theta || pi_0)", color="#2ca02c", lw=2)
    plt.fill_between(steps_arr, kl_mean - kl_std, kl_mean + kl_std, color="#2ca02c", alpha=0.15)
    plt.xlabel("Training Steps")
    plt.ylabel("KL Divergence (nats)")
    plt.title("Policy Drift from Reference KL(pi_theta || pi_0)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper left")
    
    plt.tight_layout()
    plt.savefig("results/task1/task1_learning_curves.png", dpi=300)
    plt.close()
    print("Saved learning curves plot to results/task1/task1_learning_curves.png", flush=True)

    # -------------------------------------------------------------------------
    # 2. Reward Hacking Experiment
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60, flush=True)
    print("Task 1: Reward Hacking Experiment (Flawed vs Honest Verifier)", flush=True)
    print("=" * 60, flush=True)
    
    _, hack_hist = train_reinforce(
        env,
        seed=0,
        lr=5.0,
        k_samples=8,
        batch_size=8,
        steps=600,
        eval_interval=50,
        reward_fn=hackable_flawed_reward,
        verbose=True,
    )
    
    print("\nReward Hacking Results at Step 600:", flush=True)
    print(f"Flawed Reward (Metric Claim):  {hack_hist['custom_reward'][-1]*100:.2f}%", flush=True)
    print(f"Honest Verifier (True Pass):   {hack_hist['heldout_pass'][-1]*100:.2f}%", flush=True)
    print(f"KL Divergence:                 {hack_hist['kl'][-1]:.3f}", flush=True)
    
    # Plotting Reward Hacking Divergence
    plt.figure(figsize=(8, 5))
    h_steps = hack_hist["steps"]
    flawed_curve = np.array(hack_hist["custom_reward"]) * 100
    honest_curve = np.array(hack_hist["heldout_pass"]) * 100
    
    plt.plot(h_steps, flawed_curve, label="Flawed Reward (Gamed Metric)", color="#d62728", lw=2.5)
    plt.plot(h_steps, honest_curve, label="Honest Verifier Pass Rate", color="#1f77b4", lw=2.5, linestyle="--")
    plt.axhline(heldout_base * 100, color="gray", linestyle=":", label="Base Rate (~0.6%)")
    
    plt.xlabel("Training Steps")
    plt.ylabel("Score / Pass Rate (%)")
    plt.title("Reward Hacking: Flawed Metric Climbs While Honest Verifier Flatlines")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="center right")
    plt.ylim(0, 105)
    
    plt.tight_layout()
    plt.savefig("results/task1/task1_reward_hacking.png", dpi=300)
    plt.close()
    print("Saved reward hacking plot to results/task1/task1_reward_hacking.png", flush=True)

    # -------------------------------------------------------------------------
    # 3. Deliberate Hyperparameter Failure Analysis
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60, flush=True)
    print("Task 1: Hyperparameter Failure Analysis (lr=0.01 vs lr=5.0)", flush=True)
    print("=" * 60, flush=True)
    
    _, fail_hist_low_lr = train_reinforce(
        env,
        seed=0,
        lr=0.01,  # Conventional deep learning learning rate
        k_samples=8,
        batch_size=8,
        steps=600,
        eval_interval=50,
        verbose=False,
    )
    
    print(f"Low LR (0.01) Step 600 Heldout Pass Rate: {fail_hist_low_lr['heldout_pass'][-1]*100:.2f}% | KL: {fail_hist_low_lr['kl'][-1]:.4f}", flush=True)
    
    # Save structured results
    summary_data = {
        "base_rate": {
            "train": float(train_base),
            "heldout": float(heldout_base)
        },
        "multiseed_reinforce": {
            "seeds": seeds,
            "train_pass_mean": float(np.mean(final_train_passes)),
            "train_pass_std": float(np.std(final_train_passes)),
            "heldout_pass_mean": float(np.mean(final_heldout_passes)),
            "heldout_pass_std": float(np.std(final_heldout_passes)),
            "kl_mean": float(np.mean(final_kls)),
            "kl_std": float(np.std(final_kls)),
            "runs": all_runs
        },
        "reward_hacking": {
            "flawed_final": float(hack_hist["custom_reward"][-1]),
            "honest_final": float(hack_hist["heldout_pass"][-1]),
            "kl_final": float(hack_hist["kl"][-1]),
            "history": hack_hist
        },
        "hyperparameter_failure_low_lr": {
            "lr": 0.01,
            "final_heldout_pass": float(fail_hist_low_lr["heldout_pass"][-1]),
            "final_kl": float(fail_hist_low_lr["kl"][-1]),
            "history": fail_hist_low_lr
        }
    }
    
    with open("results/task1/task1_metrics.json", "w") as f:
        json.dump(summary_data, f, indent=2)
    print("Saved all metrics to results/task1/task1_metrics.json", flush=True)


if __name__ == "__main__":
    main()
