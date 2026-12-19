"""Unit tests for Module 3: Latency injector, Sync/Async/RTC scheduler, and Visual perturbations."""

import numpy as np

from edgevla_bench.sim.latency_injector import LatencyInjector, LatencyModelConfig
from edgevla_bench.sim.libero_compat import convert_lerobot_action_to_libero, quat2axisangle
from edgevla_bench.sim.perturbations import PRESET_PERTURBATIONS, VisualPerturber
from edgevla_bench.sim.scheduler import EdgeActionScheduler, SchedulerConfig


def test_visual_perturber_preserves_shape_and_dtype():
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    for level in ("none", "light", "medium", "heavy"):
        p = VisualPerturber(PRESET_PERTURBATIONS[level], seed=7)
        out = p(img)
        assert out.shape == img.shape
        assert out.dtype == np.uint8
        if level == "none":
            assert np.array_equal(out, img)
        else:
            assert not np.array_equal(out, img)


def test_sync_vs_async_rtc_under_150ms_edge_latency():
    # At 20 Hz (50 ms/step), 150 ms latency = 3 simulation steps per inference call.
    def dummy_chunk(_obs):
        t = np.linspace(0.0, 1.0, 16, dtype=np.float32)[:, None]
        chunk = np.repeat(t * 0.5, 7, axis=1)
        chunk[:, -1] = -1.0
        return chunk

    # Sync: stalls 3 steps every horizon=8
    lat_sync = LatencyInjector(LatencyModelConfig.fixed(150.0, control_freq_hz=20.0), seed=0)
    sched_sync = EdgeActionScheduler(SchedulerConfig(mode="sync", execution_horizon=8), lat_sync)
    for _ in range(40):
        sched_sync.step(None, dummy_chunk)
    s_sync = sched_sync.finalize_stats()
    assert s_sync.stall_steps >= 9

    # Async RTC: overlaps 3-step latency inside remaining 8-step chunk tail -> minimal stalls!
    lat_rtc = LatencyInjector(LatencyModelConfig.fixed(150.0, control_freq_hz=20.0), seed=0)
    sched_rtc = EdgeActionScheduler(SchedulerConfig(mode="async_rtc", execution_horizon=8, blend_steps=4), lat_rtc)
    for _ in range(40):
        sched_rtc.step(None, dummy_chunk)
    s_rtc = sched_rtc.finalize_stats()
    assert s_rtc.stall_steps < s_sync.stall_steps
    assert s_rtc.effective_control_hz > s_sync.effective_control_hz


def test_libero_geometry_and_action_helpers():
    # Identity quaternion [0, 0, 0, 1] -> zero axis angle
    aa = quat2axisangle(np.array([0.0, 0.0, 0.0, 1.0]))
    assert np.allclose(aa, 0.0)

    # Action gripper conversion [0, 1] -> {-1, +1} inverted
    act_open = convert_lerobot_action_to_libero(np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.1]), invert_gripper=True)
    act_close = convert_lerobot_action_to_libero(np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.9]), invert_gripper=True)
    assert act_open[6] == 1.0
    assert act_close[6] == -1.0


def test_aloha_50hz_bimanual_scheduler_repeat_last_hold():
    # ALOHA uses 14-DoF absolute joint angles at 50 Hz (20 ms/step):
    # stalling MUST hold the starting/last joint pose rather than snapping to zero!
    init_pose = np.linspace(0.1, 1.4, 14, dtype=np.float32)

    def dummy_chunk(_obs):
        return np.tile(init_pose + 0.05, (50, 1))

    lat = LatencyInjector(LatencyModelConfig.fixed(60.0, control_freq_hz=50.0), seed=0)  # 3 steps
    sched = EdgeActionScheduler(
        SchedulerConfig(mode="sync", execution_horizon=20, hold_mode="repeat_last"),
        lat,
        action_dim=14,
    )
    sched.reset(initial_action=init_pose)
    a0 = sched.step(None, dummy_chunk)
    assert np.allclose(a0, init_pose), "Step-0 stall on ALOHA must hold initial joint pose, not zeros!"
    for _ in range(30):
        sched.step(None, dummy_chunk)
    stats = sched.finalize_stats()
    assert stats.stall_steps >= 6
    assert stats.effective_control_hz < 50.0
