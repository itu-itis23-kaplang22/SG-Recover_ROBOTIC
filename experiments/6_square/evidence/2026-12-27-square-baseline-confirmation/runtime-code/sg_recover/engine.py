"""Simulator-independent recovery state machine and cumulative step accounting."""

from dataclasses import dataclass, field
from enum import Enum
from time import perf_counter
from typing import Protocol
import numpy as np
from .calibration import Band
from .ranking import choose
from .rewind import Pose, rewind_path


class Method(str, Enum):
    POLICY = 'policy'
    STOP = 'detect_stop'
    BLIND = 'blind_retry'
    RANDOM = 'random_k'
    RANK = 'sg_recover'
    FAILURE = 'failure_aware'
    ABORT = 'early_abort'


class Environment(Protocol):
    """reset sets initial state once. Only step/step_pose advance simulation.

    before_step applies a presampled external schedule indexed by CUMULATIVE
    control steps (also during rewind); it must never use policy randomness.
    observe returns fresh policy input, maintaining two-frame history.
    reset_history discards stale pre-rewind frames and action queues.
    terminated must exclude a simulator-local horizon reset after a rewind.
    """
    def reset(self, seed: int, condition: str): ...
    def observe(self) -> np.ndarray: ...
    def pose(self) -> Pose: ...
    def before_step(self, cumulative_step: int): ...
    def step(self, action: np.ndarray): ...
    def step_pose(self, pose: Pose): ...
    def reset_history(self): ...
    def success(self) -> bool: ...
    def terminated(self) -> bool: ...


class Models(Protocol):
    """Frozen models. sample returns K x H x D in NORMALIZED policy coordinates.

    env.step denormalizes once. RND and distance use identical training scaling.
    Sampling must use only the supplied RNG (or deterministically seeded torch
    generator); detector and selector must be deterministic at inference.
    """
    def sample(self, observation, count: int, rng) -> np.ndarray: ...
    def detect(self, observation) -> float: ...
    def score(self, observation, chunks) -> np.ndarray: ...


@dataclass(frozen=True)
class Config:
    budget: int = 400
    horizon: int = 16
    execute: int = 8
    action_start: int = 1
    candidates: int = 8
    recovery_replans: int = 5
    max_rewinds: int = 2
    checkpoint_age: int = 16
    penalty: float = 1.0
    lift: float = .05
    steps_per_leg: int = 10

    def __post_init__(self):
        integer_values = (self.budget, self.horizon, self.execute, self.candidates,
                          self.recovery_replans, self.checkpoint_age, self.steps_per_leg)
        if (any(not isinstance(x, int) or x < 1 for x in integer_values)
                or not isinstance(self.max_rewinds, int) or self.max_rewinds < 0
                or not isinstance(self.action_start, int) or self.action_start < 0
                or self.action_start + self.execute > self.horizon or not np.isfinite(self.penalty)
                or self.penalty < 0 or not np.isfinite(self.lift) or self.lift <= 0):
            raise ValueError('Invalid execution configuration')


@dataclass
class Checkpoint:
    uid: int
    phase: int
    pose: Pose


@dataclass
class Result:
    method: str
    seed: int
    condition: str
    success: bool = False
    steps: int = 0
    rewind_steps: int = 0
    rewinds: int = 0
    alarms: int = 0
    reason: str = 'budget'
    wall_seconds: float = 0.0
    selection_seconds: list = field(default_factory=list)
    events: list = field(default_factory=list)


def run_episode(env: Environment, models: Models, band: Band,
                method: Method | str, seed: int, condition='nominal', config=None):
    cfg = config or Config()
    method = Method(method)
    if seed < 0:
        raise ValueError('Nonnegative episode seed required')
    # Task phase can only advance by <= cumulative steps, even with rewinds.
    if len(band.mean) < cfg.budget:
        raise ValueError('Calibration band must cover the entire configured task horizon')
    result = Result(method.value, seed, condition)
    start = perf_counter()
    env.reset(seed, condition)
    phase = attempt = 0
    policy_rng = np.random.default_rng(np.random.SeedSequence([seed, attempt, 1]))
    choice_rng = np.random.default_rng(np.random.SeedSequence([seed, attempt, 2]))
    checkpoints = []
    failed = {}  # checkpoint uid -> prior failed attempts -> phase offset -> chunk
    trace = []
    active_checkpoint = None
    recovery_left = 0
    check_scores = []
    checkpoint_uid = 0

    def alive():
        return result.steps < cfg.budget and not env.success() and not env.terminated()

    while alive():
        observation = env.observe()
        score = float(models.detect(observation))
        if not np.isfinite(score):
            raise ValueError('Detector returned a nonfinite score')
        center, threshold = band.at(phase)
        high = score > threshold
        result.events.append(dict(kind='monitor', step=result.steps, phase=phase,
                                  score=score, threshold=threshold, high=high))
        checking = active_checkpoint is not None and len(check_scores) < 2
        if checking:
            check_scores.append(high)
            if method == Method.ABORT and len(check_scores) == 2 and all(check_scores):
                result.alarms += 1
                result.reason = 'early_abort'
                break
        # First post-rewind check cannot trigger another rewind; the second can.
        alarm = high and (not checking or len(check_scores) == 2)
        if alarm and method != Method.POLICY:
            result.alarms += 1
            if method == Method.STOP:
                result.reason = 'detect_stop'
                break
            eligible = [cp for cp in checkpoints if phase - cp.phase >= cfg.checkpoint_age]
            if result.rewinds >= cfg.max_rewinds:
                result.reason = 'retry_limit'
                break
            if not eligible:
                result.reason = 'no_checkpoint'
                break
            cp = eligible[-1]
            failed_attempt = {p - cp.phase: chunk.copy() for p, chunk in trace if p >= cp.phase}
            failed.setdefault(cp.uid, []).append(failed_attempt)
            result.events.append(dict(kind='rewind', step=result.steps,
                                      phase=phase, checkpoint_phase=cp.phase, checkpoint_uid=cp.uid))
            result.rewinds += 1
            # No simulator snapshots, object transforms or time resets here.
            for command in rewind_path(env.pose(), cp.pose, cfg.lift, cfg.steps_per_leg):
                if not alive():
                    break
                env.before_step(result.steps)
                env.step_pose(command)
                result.steps += 1
                result.rewind_steps += 1
            if not alive():
                break
            phase = cp.phase
            checkpoints = [saved for saved in checkpoints if saved.phase <= phase]
            active_checkpoint = cp
            recovery_left = cfg.recovery_replans
            check_scores = []
            trace = []
            attempt += 1
            policy_rng = np.random.default_rng(np.random.SeedSequence([seed, attempt, 1]))
            choice_rng = np.random.default_rng(np.random.SeedSequence([seed, attempt, 2]))
            env.reset_history()
            continue

        if score <= center and method not in (Method.POLICY, Method.STOP):
            checkpoints.append(Checkpoint(checkpoint_uid, phase, env.pose()))
            checkpoint_uid += 1
        in_recovery = recovery_left > 0
        count = cfg.candidates if in_recovery and method in (
            Method.RANDOM, Method.RANK, Method.FAILURE, Method.ABORT) else 1
        selection_start = perf_counter()
        chunks = np.asarray(models.sample(observation, count, policy_rng), dtype=float)
        if chunks.ndim != 3 or chunks.shape[:2] != (count, cfg.horizon):
            raise ValueError('Policy returned incorrect candidate/horizon dimensions')
        mode = 'blind'
        counterparts = []
        if in_recovery:
            mode = {Method.RANDOM: 'random', Method.RANK: 'rank',
                    Method.FAILURE: 'failure_aware', Method.ABORT: 'rank'}.get(method, 'blind')
            if active_checkpoint:
                offset = phase - active_checkpoint.phase
                counterparts = [old[offset] for old in failed.get(active_checkpoint.uid, []) if offset in old]
        # Random and ranked K baselines evaluate the same candidate score batch.
        scores = models.score(observation, chunks) if count > 1 or mode != 'blind' else np.zeros(count)
        index = choose(chunks, scores, mode, choice_rng, counterparts, cfg.penalty)
        result.selection_seconds.append(perf_counter() - selection_start)
        selected = chunks[index]
        trace.append((phase, selected.copy()))
        result.events.append(dict(kind='action', step=result.steps, phase=phase,
                                  candidates=count, selected=index, recovery=in_recovery,
                                  selection_mode=mode, failed_counterparts=len(counterparts),
                                  candidate_scores=scores.tolist(), selected_chunk_normalized=selected.tolist()))
        for action in selected[cfg.action_start:cfg.action_start + cfg.execute]:
            if not alive():
                break
            env.before_step(result.steps)
            env.step(action)
            result.steps += 1
            phase += 1
        recovery_left = max(0, recovery_left - 1)
    result.success = bool(env.success())
    if result.success:
        result.reason = 'success'
    elif env.terminated():
        result.reason = 'environment_terminated'
    result.wall_seconds = perf_counter() - start
    return result
