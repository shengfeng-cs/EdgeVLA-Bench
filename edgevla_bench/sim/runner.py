"""Closed-loop MuJoCo (LIBERO) benchmark runner combining quantization, latency, scheduler, and visual perturbations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import torch

from edgevla_bench.sim.aloha_compat import AlohaTaskEnv, FormattedAlohaObs
from edgevla_bench.sim.latency_injector import LatencyInjector, LatencyModelConfig
from edgevla_bench.sim.libero_compat import FormattedLiberoObs, LiberoTaskEnv
from edgevla_bench.sim.perturbations import PRESET_PERTURBATIONS, VisualPerturber
from edgevla_bench.sim.policy_adapter import LoadedPolicyBundle
from edgevla_bench.sim.scheduler import EdgeActionScheduler, SchedulerConfig


@dataclass
class EpisodeResult:
    suite_name: str
    task_id: int
    task_name: str
    task_description: str
    episode_idx: int
    model_repo: str
    quant_plan: str
    latency_profile: str
    scheduler_mode: str
    execution_horizon: int
    perturbation: str
    success: bool
    steps_completed: int
    max_steps: int
    total_reward: float
    peak_vram_mb: float
    control_stats: Dict[str, Any]
    gif_path: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _apply_obs_perturbation(obs: FormattedLiberoObs, perturber: VisualPerturber) -> FormattedLiberoObs:
    if perturber.config.name == "none":
        return obs
    return FormattedLiberoObs(
        agentview_rgb=perturber(obs.agentview_rgb),
        wrist_rgb=perturber(obs.wrist_rgb),
        state=obs.state,
        task_description=obs.task_description,
        raw_obs=obs.raw_obs,
    )


def run_closed_loop_condition(
    bundle: LoadedPolicyBundle,
    suite_name: str = "libero_spatial",
    task_ids: Optional[List[int]] = None,
    episodes_per_task: int = 3,
    latency_config: Optional[LatencyModelConfig] = None,
    scheduler_config: Optional[SchedulerConfig] = None,
    perturbation_name: str = "none",
    max_steps_override: Optional[int] = None,
    seed: int = 42,
    save_gif_dir: Optional[Path] = None,
    gif_stride: int = 4,
) -> Dict[str, Any]:
    """Run closed-loop MuJoCo/LIBERO episodes for a single (model, quant, latency, scheduler, perturbation) condition."""
    if task_ids is None:
        task_ids = [0]
    lat_cfg = latency_config or LatencyModelConfig.fixed(0.0, control_freq_hz=20.0)
    sched_cfg = scheduler_config or SchedulerConfig(mode="sync", execution_horizon=10)
    pert_cfg = PRESET_PERTURBATIONS[perturbation_name]

    episodes: List[EpisodeResult] = []
    if save_gif_dir is not None:
        save_gif_dir.mkdir(parents=True, exist_ok=True)

    for task_id in task_ids:
        env = LiberoTaskEnv(suite_name=suite_name, task_id=task_id)
        max_steps = max_steps_override or env.max_steps
        try:
            for ep_idx in range(episodes_per_task):
                ep_seed = seed + task_id * 100 + ep_idx
                bundle.reset()
                injector = LatencyInjector(lat_cfg, seed=ep_seed)
                scheduler = EdgeActionScheduler(sched_cfg, injector, action_dim=7)
                perturber = VisualPerturber(pert_cfg, seed=ep_seed)
                perturber.reset_episode(ep_seed)

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

                obs = env.reset(episode_idx=ep_idx, seed=ep_seed)
                total_reward = 0.0
                success = False
                frames: List[Image.Image] = []

                for step_i in range(max_steps):
                    model_obs = _apply_obs_perturbation(obs, perturber)
                    if save_gif_dir is not None and (step_i % gif_stride == 0):
                        # Side-by-side agentview + wrist frame (showing perturbed input actually seen by VLA)
                        combo = np.concatenate([model_obs.agentview_rgb, model_obs.wrist_rgb], axis=1)
                        frames.append(Image.fromarray(combo))

                    action = scheduler.step(
                        model_obs,
                        lambda o: bundle.predict_action_chunk(o, convert_for_libero=True),
                    )
                    obs, reward, done, info = env.step(action)
                    total_reward += reward
                    if info.get("success", False):
                        success = True
                        if save_gif_dir is not None:
                            combo = np.concatenate([obs.agentview_rgb, obs.wrist_rgb], axis=1)
                            frames.append(Image.fromarray(combo))
                        break
                    if done:
                        break

                peak_vram_mb = (
                    round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
                    if torch.cuda.is_available()
                    else 0.0
                )
                stats = scheduler.finalize_stats()

                gif_path_str: Optional[str] = None
                if save_gif_dir is not None and frames:
                    tag = "ok" if success else "fail"
                    gif_file = save_gif_dir / (
                        f"{suite_name}_t{task_id}_ep{ep_idx}_{bundle.quant_report.plan_name}_"
                        f"{lat_cfg.name}_{sched_cfg.mode}_{perturbation_name}_{tag}.gif"
                    )
                    frames[0].save(
                        gif_file,
                        save_all=True,
                        append_images=frames[1:],
                        duration=120,
                        loop=0,
                    )
                    gif_path_str = str(gif_file)

                episodes.append(
                    EpisodeResult(
                        suite_name=suite_name,
                        task_id=task_id,
                        task_name=env.task_name,
                        task_description=env.task_description,
                        episode_idx=ep_idx,
                        model_repo=bundle.repo_id,
                        quant_plan=bundle.quant_report.plan_name,
                        latency_profile=lat_cfg.name,
                        scheduler_mode=sched_cfg.mode,
                        execution_horizon=sched_cfg.execution_horizon,
                        perturbation=perturbation_name,
                        success=success,
                        steps_completed=stats.total_sim_steps,
                        max_steps=max_steps,
                        total_reward=round(total_reward, 4),
                        peak_vram_mb=peak_vram_mb,
                        control_stats=stats.to_dict(),
                        gif_path=gif_path_str,
                    )
                )
        finally:
            env.close()

    n = max(1, len(episodes))
    sr = sum(1 for e in episodes if e.success) / n
    succ_steps = [e.steps_completed for e in episodes if e.success]
    summary = {
        "suite_name": suite_name,
        "task_ids": task_ids,
        "episodes_total": len(episodes),
        "success_count": sum(1 for e in episodes if e.success),
        "success_rate": round(sr, 4),
        "mean_steps_all": round(float(np.mean([e.steps_completed for e in episodes])), 1),
        "mean_steps_success": round(float(np.mean(succ_steps)), 1) if succ_steps else None,
        "mean_jerk": round(float(np.mean([e.control_stats["trajectory_jerk"] for e in episodes])), 6),
        "mean_action_tv": round(float(np.mean([e.control_stats["action_tv"] for e in episodes])), 6),
        "mean_stall_steps": round(float(np.mean([e.control_stats["stall_steps"] for e in episodes])), 1),
        "total_underruns": int(sum(e.control_stats["underrun_events"] for e in episodes)),
        "mean_effective_hz": round(float(np.mean([e.control_stats["effective_control_hz"] for e in episodes])), 2),
        "mean_gpu_latency_ms": round(float(np.mean([e.control_stats["real_gpu_mean_ms"] for e in episodes])), 2),
        "p99_gpu_latency_ms": round(float(np.max([e.control_stats["real_gpu_p99_ms"] for e in episodes])), 2),
        "injected_latency_mean_ms": round(
            float(np.mean([e.control_stats["injected_latency"]["mean_ms"] for e in episodes])), 2
        ),
        "injected_latency_p99_ms": round(
            float(np.max([e.control_stats["injected_latency"]["p99_ms"] for e in episodes])), 2
        ),
        "peak_vram_mb": round(float(np.max([e.peak_vram_mb for e in episodes])), 2),
        "model_repo": bundle.repo_id,
        "quant_plan": bundle.quant_report.plan_name,
        "weight_mb": bundle.quant_report.after_mb,
        "compression_ratio": bundle.quant_report.compression_ratio,
        "latency_profile": lat_cfg.name,
        "scheduler_mode": sched_cfg.mode,
        "execution_horizon": sched_cfg.execution_horizon,
        "perturbation": perturbation_name,
        "embodiment": "Franka 7-DoF (20Hz)",
    }
    return {
        "summary": summary,
        "quant_report": bundle.quant_report.to_dict(),
        "episodes": [e.to_dict() for e in episodes],
    }


def run_aloha_closed_loop_condition(
    bundle: LoadedPolicyBundle,
    task_name: str = "transfer_cube",
    episodes: int = 5,
    latency_config: Optional[LatencyModelConfig] = None,
    scheduler_config: Optional[SchedulerConfig] = None,
    perturbation_name: str = "none",
    max_steps_override: Optional[int] = None,
    seed: int = 42,
    save_gif_dir: Optional[Path] = None,
    gif_stride: int = 8,
) -> Dict[str, Any]:
    """Run closed-loop MuJoCo/gym-aloha (Bimanual 14-DoF, 50 Hz) episodes under edge conditions."""
    lat_cfg = latency_config or LatencyModelConfig.fixed(0.0, control_freq_hz=50.0)
    # ALOHA uses absolute 14-DoF joint targets -> always hold current/last pose on stall (`repeat_last`)!
    base_sched = scheduler_config or SchedulerConfig(mode="sync", execution_horizon=25, hold_mode="repeat_last")
    sched_cfg = SchedulerConfig(
        mode=base_sched.mode,
        execution_horizon=base_sched.execution_horizon,
        blend_steps=base_sched.blend_steps,
        hold_mode="repeat_last",
    )
    pert_cfg = PRESET_PERTURBATIONS[perturbation_name]

    if save_gif_dir is not None:
        save_gif_dir.mkdir(parents=True, exist_ok=True)

    env = AlohaTaskEnv(task_name=task_name)
    max_steps = max_steps_override or env.max_steps
    ep_results: List[EpisodeResult] = []
    max_rewards: List[float] = []

    try:
        for ep_idx in range(episodes):
            ep_seed = seed + ep_idx
            bundle.reset()
            injector = LatencyInjector(lat_cfg, seed=ep_seed)
            scheduler = EdgeActionScheduler(sched_cfg, injector, action_dim=14)
            perturber = VisualPerturber(pert_cfg, seed=ep_seed)
            perturber.reset_episode(ep_seed)

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            obs = env.reset(episode_idx=ep_idx, seed=ep_seed)
            scheduler.reset(initial_action=obs.state)
            best_reward = 0.0
            total_reward = 0.0
            success = False
            frames: List[Image.Image] = []

            for step_i in range(max_steps):
                pert_rgb = perturber(obs.top_rgb) if perturber.config.name != "none" else obs.top_rgb
                model_obs = FormattedAlohaObs(
                    top_rgb=pert_rgb,
                    state=obs.state,
                    task_description=obs.task_description,
                    raw_obs=obs.raw_obs,
                )
                if save_gif_dir is not None and (step_i % gif_stride == 0):
                    # Downscale 640x480 -> 320x240 to keep GIFs compact & crisp
                    frames.append(Image.fromarray(pert_rgb).resize((320, 240)))

                action = scheduler.step(
                    model_obs,
                    lambda o: bundle.predict_action_chunk(o, convert_for_libero=False),
                )
                obs, reward, done, info = env.step(action)
                total_reward += reward
                if reward > best_reward:
                    best_reward = reward
                if info.get("success", False):
                    success = True
                    if save_gif_dir is not None:
                        frames.append(Image.fromarray(obs.top_rgb).resize((320, 240)))
                    break
                if done:
                    break

            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            stats = scheduler.finalize_stats()
            max_rewards.append(best_reward)

            gif_path_str: Optional[str] = None
            if save_gif_dir is not None and frames:
                tag = "ok" if success else f"r{int(round(best_reward))}"
                gif_file = save_gif_dir / (
                    f"aloha_{task_name}_ep{ep_idx}_{bundle.quant_report.plan_name}_"
                    f"{lat_cfg.name}_{sched_cfg.mode}_{perturbation_name}_{tag}.gif"
                )
                frames[0].save(
                    gif_file,
                    save_all=True,
                    append_images=frames[1:],
                    duration=80,
                    loop=0,
                )
                gif_path_str = str(gif_file)

            ep_results.append(
                EpisodeResult(
                    suite_name=f"aloha_{task_name}",
                    task_id=0,
                    task_name=f"aloha_{task_name}",
                    task_description=env.task_description,
                    episode_idx=ep_idx,
                    model_repo=bundle.repo_id,
                    quant_plan=bundle.quant_report.plan_name,
                    latency_profile=lat_cfg.name,
                    scheduler_mode=sched_cfg.mode,
                    execution_horizon=sched_cfg.execution_horizon,
                    perturbation=perturbation_name,
                    success=success,
                    steps_completed=stats.total_sim_steps,
                    max_steps=max_steps,
                    total_reward=round(best_reward, 4),
                    peak_vram_mb=peak_vram_mb,
                    control_stats=stats.to_dict(),
                    gif_path=gif_path_str,
                )
            )
    finally:
        env.close()

    n = max(1, len(ep_results))
    sr = sum(1 for e in ep_results if e.success) / n
    succ_steps = [e.steps_completed for e in ep_results if e.success]
    summary = {
        "suite_name": f"aloha_{task_name}",
        "task_ids": [0],
        "episodes_total": len(ep_results),
        "success_count": sum(1 for e in ep_results if e.success),
        "success_rate": round(sr, 4),
        "mean_max_reward": round(float(np.mean(max_rewards)), 3),
        "mean_steps_all": round(float(np.mean([e.steps_completed for e in ep_results])), 1),
        "mean_steps_success": round(float(np.mean(succ_steps)), 1) if succ_steps else None,
        "mean_jerk": round(float(np.mean([e.control_stats["trajectory_jerk"] for e in ep_results])), 6),
        "mean_action_tv": round(float(np.mean([e.control_stats["action_tv"] for e in ep_results])), 6),
        "mean_stall_steps": round(float(np.mean([e.control_stats["stall_steps"] for e in ep_results])), 1),
        "total_underruns": int(sum(e.control_stats["underrun_events"] for e in ep_results)),
        "mean_effective_hz": round(float(np.mean([e.control_stats["effective_control_hz"] for e in ep_results])), 2),
        "mean_gpu_latency_ms": round(float(np.mean([e.control_stats["real_gpu_mean_ms"] for e in ep_results])), 2),
        "p99_gpu_latency_ms": round(float(np.max([e.control_stats["real_gpu_p99_ms"] for e in ep_results])), 2),
        "injected_latency_mean_ms": round(
            float(np.mean([e.control_stats["injected_latency"]["mean_ms"] for e in ep_results])), 2
        ),
        "injected_latency_p99_ms": round(
            float(np.max([e.control_stats["injected_latency"]["p99_ms"] for e in ep_results])), 2
        ),
        "peak_vram_mb": round(float(np.max([e.peak_vram_mb for e in ep_results])), 2),
        "model_repo": bundle.repo_id,
        "quant_plan": bundle.quant_report.plan_name,
        "weight_mb": bundle.quant_report.after_mb,
        "compression_ratio": bundle.quant_report.compression_ratio,
        "latency_profile": lat_cfg.name,
        "scheduler_mode": sched_cfg.mode,
        "execution_horizon": sched_cfg.execution_horizon,
        "perturbation": perturbation_name,
        "embodiment": "ALOHA 14-DoF (50Hz)",
    }
    return {
        "summary": summary,
        "quant_report": bundle.quant_report.to_dict(),
        "episodes": [e.to_dict() for e in ep_results],
    }
