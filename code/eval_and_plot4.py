#!/usr/bin/env python3
"""Post-training evaluation, After training on 3 seeds for the 5 configurations we should have best models saved.

 To run this file and test over all configurations using the pretrained models use the bash commands:

    # python eval_and_plot4.py   --out-dir runs/study1_planar_no_nifoGOOD
    # python eval_and_plot4.py   --out-dir runs/study2_planar_with_nifoGOOD

 To run it without evaluating again, just for plotting do:

    # python eval_and_plot4.py   --out-dir runs/study1_planar_no_nifoGOOD --plots-only

    <study>/test_eval/   test_episodes.csv     one row per (run, test episode)
                         test_per_run.csv      one row per (exp_name, seed, ckpt_mode)
                         test_summary.csv      mean / std ACROSS training seeds
                         test_summary.json     the same + provenance + units
                         test_trajectories.csv drone (x, y) paths, first few test episodes
                         sample_efficiency.csv per-seed episodes/steps to threshold
    <study>/figures/     learning_curves[_steps].{png,pdf} + learning_curves.csv
                         learning_curves[_steps]_vertical.{png,pdf}  (single column)
                         test_comparison.{png,pdf}
                         test_comparison_vertical.{png,pdf}          (single column)
                         landing_trajectories.{png,pdf}
                         test_table.tex
    <study>/videos/      <exp>_seed<s>_<mode>_test<seed>.mp4   (--record-video)

Test protocol
-------------
* 100 unseen test episodes per run: env seeds TEST_SEED_BASE + i (2,000,000 ..
  2,000,099). They never occur in training (seed + episode < 1e5) or in the
  periodic validation evaluations (EVAL_SEED_BASE = 1,000,000 + i).
* Frozen normaliser: ObsNormalizer statistics come from the checkpoint and are
  only read. Actor in eval mode under torch.no_grad().


Typical use:
    python finalProject/eval_and_plot.py --out-dir study1_planar_no_nifo2
    python finalProject/eval_and_plot.py --out-dir study2_planar_with_nifo --workers 3
    python finalProject/eval_and_plot.py --out-dir study1_planar_no_nifo2 --plots-only
    python finalProject/eval_and_plot.py --out-dir study1_planar_no_nifo2 --record-video
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import importlib
import json
import logging
import math
import os
import re
import sys
import tempfile
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_SEED_BASE = 2_000_000
N_TEST_EPISODES = 100
SUCCESS_THRESHOLD = 0.60          # validation success rate (fraction) for sample efficiency
MISS_THRESHOLD = 1.0              # validation mean miss (m) for sample efficiency
DEFAULT_TRAIN_MODULES = ("dandelion_a2cPLANAR", "dandelion_a2c")
LAYOUT_KEYS = ("obs_dim", "obs_ego_dim", "nifo_feat", "act_dim", "thrust_dim")
STUDY_SUBDIRS = ("test_eval", "figures", "videos")

# Metrics aggregated per run and then across seeds. Rates are in percent.
RUN_METRICS: Tuple[str, ...] = (
    "mean_return_unshaped", "std_return_unshaped", "mean_return", "mean_miss",
    "success_rate", "forced_frac", "collision_frac", "timeout_frac",
    "out_of_bounds_frac", "mean_drop_step", "mean_steps", "mean_min_clearance")
RATE_METRICS = ("success_rate", "forced_frac", "collision_frac", "timeout_frac",
                "out_of_bounds_frac")
UNITS = {"mean_return_unshaped": "return", "std_return_unshaped": "return",
         "mean_return": "return", "mean_miss": "m", "success_rate": "%",
         "forced_frac": "%", "collision_frac": "%", "timeout_frac": "%",
         "out_of_bounds_frac": "%", "mean_drop_step": "decision steps",
         "mean_steps": "decision steps", "mean_min_clearance": "m"}

EPISODE_COLUMNS: Tuple[str, ...] = (
    "exp_name", "seed", "ckpt_mode", "ckpt_kind", "ckpt_episode", "test_index",
    "test_seed", "spawn_radius", "spawn_x", "spawn_y", "steps", "return",
    "return_prog", "return_unshaped", "terminal_reward", "prox_cost_sum",
    "speed_pen_sum", "miss", "spread", "land_x", "land_y", "release_x", "release_y",
    "release_err", "success", "forced", "collision", "timeout", "out_of_bounds",
    "drop_step", "nifo_live", "min_clearance")
PER_RUN_COLUMNS: Tuple[str, ...] = (
    "exp_name", "seed", "ckpt_mode", "ckpt_kind", "ckpt_path", "ckpt_episode",
    "ckpt_md5", "train_status", "train_episodes_completed", "c_progress",
    "gae_lambda", "curriculum", "nifos", "nifos_active", "full_spawn_ring",
    "success_radius", "n_test") + RUN_METRICS + ("eval_wall_sec", "train_module",
                                                  "evaluated_at")
TRAJ_COLUMNS = ("exp_name", "seed", "ckpt_mode", "test_index", "step", "x", "y")

# Display names and fixed colour/marker slots. Colour follows the ENTITY (the
# experiment), never its rank or which subset is plotted. Slots 1-5 of the
# validated categorical palette (light mode; adjacent-pair CVD dE >= 11.8).
DISPLAY_NAMES = {
    "sparse_baseline": "Sparse MC + curriculum",
    "shaped_gae": "Shaped GAE + curriculum",
    "ablation_no_curr_sparse": "Sparse MC, no curriculum",
    "ablation_no_curr_shaped": "Shaped GAE, no curriculum",
    "ablation_shaped_mc": "Shaped MC + curriculum",
}
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
           "#008a17", "#6a4ce2", "#ec4647")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
TEXT_INK, TEXT_MUTED, GRID_INK = "#191919", "#666666", "#e6e6e6"


# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------

def warn(msg: str) -> None:
    print(f"[warn] {msg}")


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_safe(x):
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return _json_safe(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


def _read_csv(path: str) -> List[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: str, rows: Sequence[dict], columns: Sequence[str]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})
    os.replace(tmp, path)


def _f(x) -> float:
    """CSV cell -> float (blank / 'nan' / None -> NaN)."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def display_name(exp: str) -> str:
    return DISPLAY_NAMES.get(exp, exp.replace("_", " "))


def import_train_module(name: Optional[str]):
    """Import the training script as a module (never modified, only imported)."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    names = [name] if name else list(DEFAULT_TRAIN_MODULES)
    errors = []
    for n in names:
        if not name and not os.path.isfile(os.path.join(HERE, n + ".py")):
            continue
        try:
            return importlib.import_module(n)
        except Exception as exc:                       # noqa: BLE001 (report and try next)
            errors.append(f"{n}: {exc!r}")
    raise ImportError("could not import a training module ("
                      + (", ".join(errors) or f"none of {names} found next to {HERE}")
                      + "). Pass --train-module.")


def experiment_order(tm, names: Sequence[str]) -> List[str]:
    """Registry order first (stable colours), then anything else alphabetically."""
    reg = list(getattr(tm, "EXPERIMENTS", {}))
    return [n for n in reg if n in names] + sorted(n for n in names if n not in reg)


def style_of(tm, exp: str) -> Tuple[str, str]:
    """Fixed (colour, marker) per experiment name."""
    reg = list(getattr(tm, "EXPERIMENTS", {}))
    if exp in reg:
        k = reg.index(exp)
    else:                                   # deterministic slot for unregistered names
        k = len(reg) + int(hashlib.md5(exp.encode()).hexdigest(), 16) % 3
    return PALETTE[k % len(PALETTE)], MARKERS[k % len(MARKERS)]


# ----------------------------------------------------------------------------
# 1. Run discovery and checkpoint resolution
# ----------------------------------------------------------------------------

class Run:
    """One (exp_name, seed) training run found in the study folder."""

    def __init__(self, exp_name: str, seed: int, run_dir: str, paths: Dict[str, str]):
        self.exp_name, self.seed, self.run_dir, self.paths = exp_name, seed, run_dir, paths
        self.config: dict = {}
        self.status = "unknown"
        self.ckpt_path: Optional[str] = None
        self.ckpt_kind = ""
        self.ckpt_episode: Optional[int] = None

    @property
    def hp(self) -> dict:
        return self.config.get("hyperparameters", {})

    @property
    def rt(self) -> dict:
        return self.config.get("runtime", {})

    def __repr__(self) -> str:
        return f"{self.exp_name}/seed_{self.seed}"


_BEST_RE = re.compile(r"_checkpoint_(\d+)ep\.pt$")


def resolve_out_dir(tm, out_dir: Optional[str]) -> str:
    cands = [out_dir] if out_dir else [tm.DEFAULT_OUT_DIR]
    if out_dir and not os.path.isabs(out_dir):
        cands.append(os.path.join(tm.DEFAULT_OUT_DIR, out_dir))
    for c in cands:
        if os.path.isdir(c):
            return os.path.abspath(c)
    raise FileNotFoundError(f"study folder not found: tried {cands}")


def list_studies(root: str) -> List[str]:
    out = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isdir(p) and any(os.path.isdir(os.path.join(p, e, s))
                                    for e in os.listdir(p) if os.path.isdir(os.path.join(p, e))
                                    for s in os.listdir(os.path.join(p, e))
                                    if s.startswith("seed_")):
            out.append(d)
    return out


def resolve_checkpoint(tm, run: Run, ckpt_mode: str) -> None:
    """Fill run.ckpt_path / ckpt_kind / ckpt_episode (None if nothing usable)."""
    final = run.paths["ckpt"]
    if ckpt_mode == "final":
        if os.path.isfile(final):
            run.ckpt_path, run.ckpt_kind = final, "final"
            run.ckpt_episode = run.rt.get("episodes_completed")
        return
    rel = run.rt.get("best_checkpoint_path")
    if rel:
        p = os.path.join(run.run_dir, rel)
        if os.path.isfile(p):
            run.ckpt_path, run.ckpt_kind = p, "best"
            run.ckpt_episode = run.rt.get("best_episode")
            return
        warn(f"{run}: config names best checkpoint {rel} but it is missing; falling back")
    best_dir = run.paths["best_dir"]
    found = []
    if os.path.isdir(best_dir):
        for f in os.listdir(best_dir):
            m = _BEST_RE.search(f)
            if m and f.startswith(tm.run_prefix(run.exp_name, run.seed)):
                found.append((int(m.group(1)), os.path.join(best_dir, f)))
    if found:
        # Every file in best_models/ was saved on a strict improvement, so the
        # highest episode is the best evaluation of the run.
        ep, p = max(found)
        run.ckpt_path, run.ckpt_kind, run.ckpt_episode = p, "best(newest in best_models)", ep
        return
    if os.path.isfile(final):
        warn(f"{run}: no best-model checkpoint; using the final checkpoint")
        run.ckpt_path, run.ckpt_kind = final, "final(fallback)"
        run.ckpt_episode = run.rt.get("episodes_completed")


def discover_runs(tm, study: str, exp_filter: Optional[Sequence[str]],
                  seed_filter: Optional[Sequence[int]], ckpt_mode: str,
                  include_incomplete: bool, need_ckpt: bool = True) -> List[Run]:
    manifest_path = os.path.join(study, "manifest.csv")
    manifest = {}
    if os.path.isfile(manifest_path):
        for r in _read_csv(manifest_path):
            manifest[(r.get("exp_name"), int(_f(r.get("seed"))))] = r
    else:
        warn(f"no manifest.csv in {study}: the suite did not finish any run through the "
             "launcher (partial or interrupted suite); discovering runs from folders")

    runs: List[Run] = []
    for exp in sorted(os.listdir(study)):
        exp_dir = os.path.join(study, exp)
        if (not os.path.isdir(exp_dir) or exp in STUDY_SUBDIRS
                or (exp_filter and exp not in exp_filter)):
            continue
        for sd in sorted(os.listdir(exp_dir)):
            m = re.fullmatch(r"seed_(\d+)", sd)
            if not m:
                continue
            seed = int(m.group(1))
            if seed_filter and seed not in seed_filter:
                continue
            run = Run(exp, seed, os.path.join(exp_dir, sd), tm.run_paths(study, exp, seed))
            if not os.path.isfile(run.paths["config"]):
                warn(f"{run}: no {os.path.basename(run.paths['config'])}; skipped")
                continue
            with open(run.paths["config"]) as fh:
                run.config = json.load(fh)
            if run.config.get("exp_name") != exp or int(run.config.get("seed", -1)) != seed:
                raise ValueError(f"{run}: config.json says {run.config.get('exp_name')} seed "
                                 f"{run.config.get('seed')}; refusing a mislabelled run")
            run.status = run.rt.get("status", "unknown")
            done = run.rt.get("episodes_completed")
            total = run.hp.get("episodes")
            if run.status != "complete":
                if not include_incomplete:
                    warn(f"{run}: training status {run.status!r} ({done}/{total} episodes); "
                         "skipped (pass --include-incomplete to evaluate it anyway)")
                    continue
                warn(f"{run}: training status {run.status!r} ({done}/{total} episodes); "
                     "INCLUDED because of --include-incomplete")
            elif manifest and (exp, seed) not in manifest:
                warn(f"{run}: complete but missing from manifest.csv")
            if need_ckpt:
                resolve_checkpoint(tm, run, ckpt_mode)
                if run.ckpt_path is None:
                    warn(f"{run}: no usable {ckpt_mode} checkpoint; skipped")
                    continue
            runs.append(run)
    for (exp, seed) in manifest:
        if (not exp_filter or exp in exp_filter) and (not seed_filter or seed in seed_filter):
            if not any(r.exp_name == exp and r.seed == seed for r in runs) and \
                    not os.path.isdir(tm.run_dir_for(study, exp, seed)):
                warn(f"manifest lists {exp} seed {seed} but its folder is missing")
    order = experiment_order(tm, sorted({r.exp_name for r in runs}))
    runs.sort(key=lambda r: (order.index(r.exp_name), r.seed))
    check_study_consistency(runs)
    return runs


TASK_KEYS = ("metric", "nifos", "success_radius")


def check_study_consistency(runs: Sequence[Run]) -> None:
    """A study must hold ONE task. Different rings/NIFOs/horizons -> loud warning."""
    def task(r: Run):
        return (tuple(r.rt.get("full_spawn_ring") or r.hp.get("spawn_ring") or ()),
                json.dumps([r.hp.get(k) for k in TASK_KEYS]),
                r.rt.get("env", {}).get("max_episode_steps"))
    kinds = {}
    for r in runs:
        kinds.setdefault(task(r), []).append(str(r))
    if len(kinds) > 1:
        warn("runs in this study were trained on DIFFERENT task conditions "
             "(spawn ring / NIFOs / metric / horizon); comparisons across them are not "
             "like-for-like:\n    " + "\n    ".join(f"{k}: {v}" for k, v in kinds.items()))


# ----------------------------------------------------------------------------
# 2. Policy + environment reconstruction and the 100-seed test
# ----------------------------------------------------------------------------

def load_checkpoint(tm, run: Run):
    import torch
    try:
        ck = torch.load(run.ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(run.ckpt_path, map_location="cpu")
    want = {"obs_dim": tm.OBS_DIM, "obs_ego_dim": tm.OBS_EGO_DIM, "nifo_feat": tm.NIFO_FEAT,
            "act_dim": tm.ACT_DIM, "thrust_dim": tm.THRUST_DIM}
    have = {k: ck.get(k) for k in LAYOUT_KEYS}
    bad = {k: (have[k], want[k]) for k in LAYOUT_KEYS if have[k] is None or int(have[k]) != want[k]}
    if bad:
        raise ValueError(f"{run}: checkpoint {run.ckpt_path} has an incompatible or unknown "
                         f"layout (checkpoint, expected) = {bad}. Expected the planar layout "
                         f"obs {tm.OBS_DIM} = {tm.OBS_EGO_DIM} ego + {tm.MAX_NIFOS}x"
                         f"{tm.NIFO_FEAT} NIFO, action {tm.ACT_DIM}.")
    cfg_bad = {k: (run.rt.get(k), want[k]) for k in LAYOUT_KEYS
               if run.rt.get(k) is not None and int(run.rt[k]) != want[k]}
    if cfg_bad:
        raise ValueError(f"{run}: config.json layout {cfg_bad} does not match this module")
    if ck.get("exp_name", run.exp_name) != run.exp_name or int(ck.get("seed", run.seed)) != run.seed:
        raise ValueError(f"{run}: checkpoint belongs to {ck.get('exp_name')} seed "
                         f"{ck.get('seed')}")
    if "config" in ck and _json_safe(ck["config"]) != _json_safe(run.hp):
        warn(f"{run}: hyperparameters inside the checkpoint differ from config.json")

    actor = tm.Actor(tm.OBS_DIM, hidden=int(run.hp.get("hidden", 128)))
    actor.load_state_dict(ck["actor"], strict=True)
    actor.eval()
    obs_norm = tm.ObsNormalizer()
    obs_norm.rms.mean = np.asarray(ck["obs_mean"], dtype=np.float64).reshape(tm.OBS_EGO_DIM).copy()
    obs_norm.rms.var = np.asarray(ck["obs_var"], dtype=np.float64).reshape(tm.OBS_EGO_DIM).copy()
    obs_norm.rms.count = float(ck.get("obs_count", 1e6))
    obs_norm.update = None            # frozen: any attempt to update would fail loudly
    return actor, obs_norm, ck


# config runtime.env key -> (DandelionEnv kwarg, env attribute)
_ENV_FROM_RUNTIME = {
    "max_episode_steps": ("max_episode_steps", "max_episode_steps"),
    "max_accel": ("max_accel", "max_accel"), "v_max": ("v_max", "v_max"),
    "c_v": ("c_v", "c_v"), "c_time": ("c_time", "c_time"), "w_coeff": ("w_coeff", "w_coeff"),
    "forced_release_penalty": ("forced_release_penalty", "forced_release_penalty"),
    "spawn_z": ("spawn_z", "spawn_z"), "spawn_z_noise": ("spawn_z_noise", "spawn_z_noise"),
    "xy_bound": ("xy_bound", "xy_bound"),
}


def env_kwargs_for(tm, run: Run) -> Tuple[dict, List[str]]:
    """DandelionEnv kwargs that reproduce the run's TRAINING task on the full ring."""
    h, e = run.hp, run.rt.get("env", {})
    notes = []
    ring = run.rt.get("full_spawn_ring") or h.get("spawn_ring")
    if not ring:
        ring = tm.FULL_SPAWN_RING
        notes.append(f"no full_spawn_ring recorded; using module FULL_SPAWN_RING {ring}")
    kw = dict(metric=h.get("metric", "bullseye"), nifos=h.get("nifos"),
              collision_penalty=h.get("collision_penalty", 25.0), c_prox=h.get("c_prox", 0.1),
              safety_margin=h.get("safety_margin", 1.0),
              nifo_obs_frame=h.get("nifo_obs_frame", "relative"),
              nifo_physical_contact=bool(h.get("nifo_physical_contact", False)),
              c_progress=float(h.get("c_progress", 0.0)),
              spawn_ring=(float(ring[0]), float(ring[1])))
    for key, (kwarg, _) in _ENV_FROM_RUNTIME.items():
        if key in e:
            kw[kwarg] = e[key]
        else:
            notes.append(f"runtime.env.{key} not recorded; module default used")
    if "altitude_corridor" in e and "spawn_z" in e:
        kw["altitude_band"] = float(e["spawn_z"]) - float(e["altitude_corridor"][0])
    if "altitude_hold" in e:
        kw["alt_kp"], kw["alt_kd"] = e["altitude_hold"]["kp"], e["altitude_hold"]["kd"]
    return kw, notes


def scene_xml_for(tm, kw: dict) -> Tuple[str, bool]:
    """Reuse the shared scene XML read-only when it matches; otherwise build a
    private copy in a temp dir, so a training suite reading the shared file is
    never touched."""
    want = tm.scene_params(spawn_z=kw.get("spawn_z", tm.DRONE_SPAWN_Z))
    shared = tm.SHARED_XML_PATH
    if os.path.isfile(shared) and tm.read_scene_params(shared) == want:
        return shared, True
    d = os.path.join(tempfile.gettempdir(), f"eval_and_plot_{os.getpid()}")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "scene.xml"), False


def build_env(tm, run: Run, env_cls=None):
    kw, notes = env_kwargs_for(tm, run)
    for n in notes:
        warn(f"{run}: {n}")
    xml, reuse = scene_xml_for(tm, kw)
    env = (env_cls or tm.DandelionEnv)(xml_path=xml, reuse_xml=reuse, **kw)
    # Verify the rebuilt env against what training recorded.
    e = run.rt.get("env", {})
    diffs = []
    for key, (_, attr) in _ENV_FROM_RUNTIME.items():
        if key in e and not np.isclose(float(getattr(env, attr)), float(e[key])):
            diffs.append(f"{attr}: env {getattr(env, attr)} vs config {e[key]}")
    if "dt" in e and not np.isclose(env.dt, float(e["dt"])):
        diffs.append(f"dt: env {env.dt} vs config {e['dt']}")
    if "altitude_corridor" in e and not np.allclose([env.z_min, env.z_max], e["altitude_corridor"]):
        diffs.append(f"altitude corridor {[env.z_min, env.z_max]} vs {e['altitude_corridor']}")
    if diffs:
        env.close()
        raise ValueError(f"{run}: rebuilt test env differs from training: {diffs}")
    env.set_spawn_ring(*env.full_spawn_ring)
    env.set_nifos_enabled(True)            # no-op when the experiment has no NIFOs
    return env


def run_test_episode(tm, env, actor, obs_norm, test_seed: int, keep_traj: bool,
                     frame_cb=None) -> Tuple[dict, List[Tuple[float, float]]]:
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(test_seed))
        obs, rinfo = env.reset(seed=int(test_seed))
        traj = [tuple(map(float, obs[tm.OBS_POS]))] if keep_traj else []
        ret = prog = prox = speed = 0.0
        min_clear = float("inf")
        n = 0
        done = trunc = False
        info: dict = {}
        if frame_cb:
            frame_cb("flight")
        with torch.no_grad():
            while not (done or trunc):
                a, _, _, _ = actor.act(torch.as_tensor(obs_norm(obs)).unsqueeze(0),
                                       deterministic=True)
                obs, r, done, trunc, info = env.step(a.squeeze(0).numpy())
                n += 1
                ret += r
                prog += float(info.get("progress_reward", 0.0))
                prox += float(info.get("prox_penalty", 0.0))
                speed += float(info.get("speed_penalty", 0.0))
                min_clear = min(min_clear, float(info.get("min_clearance", float("inf"))))
                if keep_traj:
                    traj.append(tuple(map(float, obs[tm.OBS_POS])))
                if frame_cb:
                    frame_cb("flight")
    comps = info.get("metric_components", {})
    land = np.asarray(info.get("landing_centroid", [np.nan, np.nan]), float)
    rel = np.asarray(info.get("release_xy", [np.nan, np.nan]), float)
    forced = bool(info.get("forced_release", False))
    crashed = bool(info.get("collision", False))
    return {
        "test_seed": int(test_seed), "spawn_radius": float(rinfo["spawn_radius"]),
        "spawn_x": float(rinfo["spawn_xy"][0]), "spawn_y": float(rinfo["spawn_xy"][1]),
        "steps": n, "return": ret, "return_prog": prog, "return_unshaped": ret - prog,
        "terminal_reward": float(info.get("terminal_reward", float("nan"))),
        "prox_cost_sum": prox, "speed_pen_sum": speed,
        "miss": float(comps.get("mean_dist", float("nan"))),
        "spread": float(comps.get("spread", float("nan"))),
        "land_x": float(land[0]), "land_y": float(land[1]),
        "release_x": float(rel[0]), "release_y": float(rel[1]),
        "release_err": float(np.linalg.norm(rel)) if np.isfinite(rel).all() else float("nan"),
        "success": int(bool(env.metric.success(comps, float(env_success_radius(env))))
                       and not forced and not crashed),
        "forced": int(forced), "collision": int(crashed),
        "timeout": int(bool(info.get("timeout", False))),
        "out_of_bounds": int(bool(info.get("out_of_bounds", False))),
        "drop_step": int(info.get("drop_step", -1)), "nifo_live": int(env.n_live_nifos),
        "min_clearance": min_clear if math.isfinite(min_clear) else float("nan"),
    }, traj


def env_success_radius(env) -> float:
    return getattr(env, "_eval_success_radius", 1.0)


def summarize_run(rows: Sequence[dict], nifos_active: bool) -> Dict[str, float]:
    def col(k):
        return np.asarray([_f(r[k]) for r in rows], dtype=np.float64)
    unsh = col("return_unshaped")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {
            "mean_return_unshaped": float(np.mean(unsh)),
            "std_return_unshaped": float(np.std(unsh)),
            "mean_return": float(np.mean(col("return"))),
            "mean_miss": float(np.nanmean(col("miss"))),
            "success_rate": 100.0 * float(np.mean(col("success"))),
            "forced_frac": 100.0 * float(np.mean(col("forced"))),
            "collision_frac": (100.0 * float(np.mean(col("collision"))) if nifos_active
                               else float("nan")),
            "timeout_frac": 100.0 * float(np.mean(col("timeout"))),
            "out_of_bounds_frac": 100.0 * float(np.mean(col("out_of_bounds"))),
            "mean_drop_step": float(np.mean(col("drop_step"))),
            "mean_steps": float(np.mean(col("steps"))),
            "mean_min_clearance": float(np.nanmean(col("min_clearance"))),
        }
    return out


def evaluate_run_job(job: dict) -> dict:
    """Evaluate one run on the test seeds. Top-level so worker processes can run it."""
    import torch
    torch.set_num_threads(1)              # deterministic and fastest for a 13->128->128 MLP
    tm = import_train_module(job["train_module"])
    run = Run(job["exp_name"], job["seed"], job["run_dir"],
              tm.run_paths(job["study"], job["exp_name"], job["seed"]))
    with open(run.paths["config"]) as fh:
        run.config = json.load(fh)
    run.status = run.rt.get("status", "unknown")
    run.ckpt_path, run.ckpt_kind, run.ckpt_episode = (job["ckpt_path"], job["ckpt_kind"],
                                                      job["ckpt_episode"])
    t0 = time.time()
    actor, obs_norm, _ = load_checkpoint(tm, run)
    env = build_env(tm, run)
    env._eval_success_radius = float(run.hp.get("success_radius", 1.0))
    nifos_active = bool(env.nifo_behaviors)
    episodes, trajs = [], []
    try:
        for i in range(job["n_test"]):
            row, traj = run_test_episode(tm, env, actor, obs_norm, TEST_SEED_BASE + i,
                                         keep_traj=i < job["traj_episodes"])
            row.update(exp_name=run.exp_name, seed=run.seed, ckpt_mode=job["ckpt_mode"],
                       ckpt_kind=run.ckpt_kind, ckpt_episode=run.ckpt_episode, test_index=i)
            episodes.append(row)
            trajs += [{"exp_name": run.exp_name, "seed": run.seed,
                       "ckpt_mode": job["ckpt_mode"], "test_index": i, "step": k,
                       "x": x, "y": y} for k, (x, y) in enumerate(traj)]
    finally:
        env.close()
    per_run = {
        "exp_name": run.exp_name, "seed": run.seed, "ckpt_mode": job["ckpt_mode"],
        "ckpt_kind": run.ckpt_kind,
        "ckpt_path": os.path.relpath(run.ckpt_path, job["study"]),
        "ckpt_episode": run.ckpt_episode, "ckpt_md5": _md5(run.ckpt_path),
        "train_status": run.status,
        "train_episodes_completed": run.rt.get("episodes_completed"),
        "c_progress": run.hp.get("c_progress"), "gae_lambda": run.hp.get("gae_lambda"),
        "curriculum": run.hp.get("curriculum"), "nifos": json.dumps(run.hp.get("nifos")),
        "nifos_active": int(nifos_active),
        "full_spawn_ring": json.dumps(list(env.full_spawn_ring)),
        "success_radius": env._eval_success_radius, "n_test": len(episodes),
        **summarize_run(episodes, nifos_active),
        "eval_wall_sec": round(time.time() - t0, 2), "train_module": tm.__name__,
        "evaluated_at": _now(),
    }
    return {"per_run": per_run, "episodes": episodes, "trajectories": trajs}


def evaluate_runs(tm, study: str, runs: Sequence[Run], ckpt_mode: str, n_test: int,
                  traj_episodes: int, workers: int) -> None:
    jobs = [{"train_module": tm.__name__, "study": study, "exp_name": r.exp_name,
             "seed": r.seed, "run_dir": r.run_dir, "ckpt_path": r.ckpt_path,
             "ckpt_kind": r.ckpt_kind, "ckpt_episode": r.ckpt_episode,
             "ckpt_mode": ckpt_mode, "n_test": n_test, "traj_episodes": traj_episodes}
            for r in runs]
    print(f"[test] {len(jobs)} run(s) x {n_test} test episodes (seeds {TEST_SEED_BASE}.."
          f"{TEST_SEED_BASE + n_test - 1}), checkpoint mode {ckpt_mode}, workers {workers}")
    results = []
    t0 = time.time()
    if workers <= 1:
        for j in jobs:
            res = evaluate_run_job(j)
            results.append(res)
            _print_run(res["per_run"])
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            for fut in as_completed([pool.submit(evaluate_run_job, j) for j in jobs]):
                res = fut.result()
                results.append(res)
                _print_run(res["per_run"])
    print(f"[test] done in {time.time() - t0:.1f} s")
    merge_test_outputs(study, results)


def _print_run(p: dict) -> None:
    col = "  n/a " if not math.isfinite(_f(p["collision_frac"])) else f"{_f(p['collision_frac']):5.1f}%"
    print(f"  {p['exp_name']:26s} seed {p['seed']} [{p['ckpt_kind']} @ ep {p['ckpt_episode']}] "
          f"| unshaped ret {_f(p['mean_return_unshaped']):8.2f} | miss {_f(p['mean_miss']):5.2f} m "
          f"| succ {_f(p['success_rate']):5.1f}% | crash {col} | forced "
          f"{_f(p['forced_frac']):5.1f}% | {p['eval_wall_sec']} s")


def merge_test_outputs(study: str, results: Sequence[dict]) -> None:
    """Replace rows of the re-evaluated (exp, seed, ckpt_mode) keys; keep the rest."""
    out = os.path.join(study, "test_eval")
    os.makedirs(out, exist_ok=True)
    keys = {(r["per_run"]["exp_name"], str(r["per_run"]["seed"]), r["per_run"]["ckpt_mode"])
            for r in results}

    def merged(name, new_rows, columns):
        path = os.path.join(out, name)
        old = _read_csv(path) if os.path.isfile(path) else []
        keep = [r for r in old if (r["exp_name"], str(r["seed"]), r["ckpt_mode"]) not in keys]
        _write_csv(path, keep + list(new_rows), columns)

    merged("test_per_run.csv", [r["per_run"] for r in results], PER_RUN_COLUMNS)
    merged("test_episodes.csv", [e for r in results for e in r["episodes"]], EPISODE_COLUMNS)
    merged("test_trajectories.csv", [t for r in results for t in r["trajectories"]],
           TRAJ_COLUMNS)


# ----------------------------------------------------------------------------
# 3. Aggregation across seeds (test) and validation sample efficiency
# ----------------------------------------------------------------------------

def mean_std(vals: Sequence[float]) -> Tuple[float, float, int]:
    v = np.asarray([x for x in vals if math.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else float("nan")), int(v.size)


def load_eval_curves(runs: Sequence[Run]) -> Dict[str, Dict[int, List[dict]]]:
    """exp -> seed -> validation rows (from <prefix>eval.csv)."""
    out: Dict[str, Dict[int, List[dict]]] = {}
    for r in runs:
        p = r.paths["eval"]
        if not os.path.isfile(p):
            warn(f"{r}: no {os.path.basename(p)}; no learning curve for this seed")
            continue
        rows = _read_csv(p)
        if rows:
            out.setdefault(r.exp_name, {})[r.seed] = rows
    return out


def first_crossing(xs: Sequence[float], ys: Sequence[float], thr: float,
                   above: bool) -> float:
    for x, y in zip(xs, ys):
        if math.isfinite(y) and ((y >= thr) if above else (y <= thr)):
            return float(x)
    return float("nan")


def sample_efficiency(curves) -> List[dict]:
    rows = []
    for exp, seeds in curves.items():
        for seed, ev in seeds.items():
            ep = [_f(r["episode"]) for r in ev]
            st = [_f(r["total_steps"]) for r in ev]
            succ = [_f(r["success_rate"]) for r in ev]
            miss = [_f(r["mean_miss"]) for r in ev]
            rows.append({
                "exp_name": exp, "seed": seed,
                "episodes_to_success60": first_crossing(ep, succ, SUCCESS_THRESHOLD, True),
                "steps_to_success60": first_crossing(st, succ, SUCCESS_THRESHOLD, True),
                "episodes_to_miss1m": first_crossing(ep, miss, MISS_THRESHOLD, False),
                "steps_to_miss1m": first_crossing(st, miss, MISS_THRESHOLD, False),
                "last_eval_episode": ep[-1] if ep else float("nan"),
            })
    return rows


SE_KEYS = ("episodes_to_success60", "steps_to_success60", "episodes_to_miss1m",
           "steps_to_miss1m")


def build_summary(per_run: Sequence[dict], se_rows: Sequence[dict], ckpt_mode: str,
                  order: Sequence[str]) -> List[dict]:
    out = []
    for exp in order:
        rows = [r for r in per_run if r["exp_name"] == exp and r["ckpt_mode"] == ckpt_mode]
        if not rows:
            continue
        s = {"exp_name": exp, "display_name": display_name(exp), "ckpt_mode": ckpt_mode,
             "n_seeds": len(rows), "seeds": " ".join(str(r["seed"]) for r in rows),
             "n_test_per_seed": rows[0]["n_test"],
             "nifos_active": int(any(int(_f(r["nifos_active"])) for r in rows))}
        for m in RUN_METRICS:
            mu, sd, _ = mean_std([_f(r[m]) for r in rows])
            s[f"{m}_mean"], s[f"{m}_std"] = mu, sd
        se = [r for r in se_rows if r["exp_name"] == exp
              and str(r["seed"]) in s["seeds"].split()]
        for k in SE_KEYS:
            mu, sd, n = mean_std([_f(r[k]) for r in se])
            s[f"{k}_mean"], s[f"{k}_std"], s[f"{k}_reached"] = mu, sd, f"{n}/{len(se)}"
        out.append(s)
    return out


def summary_columns() -> List[str]:
    cols = ["exp_name", "display_name", "ckpt_mode", "n_seeds", "seeds", "n_test_per_seed",
            "nifos_active"]
    for m in RUN_METRICS:
        cols += [f"{m}_mean", f"{m}_std"]
    for k in SE_KEYS:
        cols += [f"{k}_mean", f"{k}_std", f"{k}_reached"]
    return cols


# ----------------------------------------------------------------------------
# 4. ICML figures
# ----------------------------------------------------------------------------

def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Nimbus Roman No9 L",
                       "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.6,
        "axes.labelcolor": TEXT_INK, "text.color": TEXT_INK,
        "xtick.color": TEXT_MUTED, "ytick.color": TEXT_MUTED,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRID_INK, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 1.4,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,     # TrueType, no Type-3 fonts (ICML)
    })
    return plt


def _save(fig, figdir: str, stem: str) -> List[str]:
    paths = []
    for ext in ("png", "pdf"):
        p = os.path.join(figdir, f"{stem}.{ext}")
        fig.savefig(p)
        paths.append(p)
    return paths


def _fig_legend(fig, handles, labels, ncol, **kw):
    """Legend above the panels. matplotlib >= 3.7 places it outside the axes
    under constrained layout; older versions fall back to an anchored legend
    (bbox_inches='tight' keeps it in the saved file)."""
    try:
        return fig.legend(handles, labels, loc="outside upper center", ncol=ncol, **kw)
    except (ValueError, TypeError):
        return fig.legend(handles, labels, loc="lower center", ncol=ncol,
                          bbox_to_anchor=(0.5, 1.0), **kw)


def curve_stats(seed_rows: Dict[int, List[dict]], metric: str, xkey: str,
                scale: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Across-seed mean/std of a validation metric.

    Episodes are aligned exactly (shared eval_every). Env steps differ per seed,
    so each seed is interpolated onto a common grid that runs from the latest
    first evaluation to the LONGEST seed's last evaluation. Past a seed's own
    last evaluation np.interp holds its final score (last observation carried
    forward), so a seed that finished early stays in the mean at its final
    value instead of dropping out (no survivorship bias), and a late breakout
    by the longer seeds is not cut off.

    Returns (xs, mean, std, n_observed): n_observed counts the seeds actually
    evaluated at or beyond each x (the rest are carried forward)."""
    if xkey == "episode":
        by_x: Dict[float, List[float]] = {}
        for rows in seed_rows.values():
            for r in rows:
                by_x.setdefault(_f(r["episode"]), []).append(scale * _f(r[metric]))
        xs = np.asarray(sorted(by_x))
        stats = [mean_std(by_x[x]) for x in xs]
    else:
        series = []
        for rows in seed_rows.values():
            x = np.asarray([_f(r["total_steps"]) for r in rows])
            y = np.asarray([scale * _f(r[metric]) for r in rows])
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 1:
                series.append((x[ok], y[ok]))
        if not series:
            return (np.array([]),) * 4
        lo = max(s[0][0] for s in series)
        hi = max(s[0][-1] for s in series)          # longest seed; LOCF for shorter ones
        if hi <= lo:
            xs = np.asarray([hi])
        else:
            xs = np.linspace(lo, hi, 60)
        stats = [mean_std([float(np.interp(x, sx, sy)) for sx, sy in series]) for x in xs]
        n_obs = np.asarray([sum(1 for sx, _ in series if sx[-1] >= x) for x in xs])
        return (xs, np.asarray([s[0] for s in stats]), np.asarray([s[1] for s in stats]),
                n_obs)
    mu = np.asarray([s[0] for s in stats])
    sd = np.asarray([s[1] for s in stats])
    n = np.asarray([s[2] for s in stats])
    return xs, mu, sd, n


def seed_series(seed_rows: Dict[int, List[dict]], metric: str, xkey: str,
                scale: float) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """Each training seed's own validation curve (no interpolation, no carry-forward)."""
    out = []
    for seed, rows in sorted(seed_rows.items()):
        x = np.asarray([_f(r[xkey]) for r in rows])
        y = np.asarray([scale * _f(r[metric]) for r in rows])
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.any():
            out.append((seed, x[ok], y[ok]))
    return out


def step_carry_forward(curves) -> Dict[str, Tuple[float, float]]:
    """exp -> (shortest seed's last eval step, longest seed's last eval step), for
    configurations whose seeds ended at different env-step counts."""
    out = {}
    for exp, seeds in curves.items():
        ends = [max(_f(r["total_steps"]) for r in rows) for rows in seeds.values() if rows]
        ends = [e for e in ends if math.isfinite(e)]
        if len(ends) > 1 and min(ends) < max(ends):
            out[exp] = (min(ends), max(ends))
    return out


_RATE_LIKE = ("success_rate", "forced_frac", "collision_frac", "timeout_frac",
              "out_of_bounds_frac")


def _clip_band(metric: str, lo, hi):
    """+-1 std bands/bars must stay inside the metric's range: rates in [0, 100] %,
    distances >= 0."""
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if metric in _RATE_LIKE:
        return np.clip(lo, 0.0, 100.0), np.clip(hi, 0.0, 100.0)
    if metric == "mean_miss":
        return np.maximum(lo, 0.0), hi
    return lo, hi


def _yerr(metric: str, mu: float, sd: float):
    sd = 0.0 if not math.isfinite(sd) else sd
    lo, hi = _clip_band(metric, [mu - sd], [mu + sd])
    return [[mu - lo[0]], [hi[0] - mu]]


def fig_learning_curves(plt, tm, curves, order, figdir, xkey: str, nifo_study: bool,
                        study_name: str, vertical: bool = False) -> Tuple[List[str], List[dict]]:
    """vertical=False: one row of panels (full text width, as before).
    vertical=True: single-column version (*_vertical) with identical panels:
    a 2x2 grid with NIFOs (return | miss over success | collisions), or three
    stacked panels without; only the bottom row carries the x-axis label."""
    panels = [("mean_return_unshaped", 1.0, "Unshaped return"),
              ("mean_miss", 1.0, "Miss distance (m)"),
              ("success_rate", 100.0, "Success (%)")]
    if nifo_study:
        panels.append(("collision_frac", 100.0, "NIFO collisions (%)"))
    if not vertical:
        fig, axes = plt.subplots(1, len(panels), figsize=(6.75, 1.95), constrained_layout=True)
        bottom = set(range(len(panels)))
    elif len(panels) == 4:
        fig, grid = plt.subplots(2, 2, figsize=(3.4, 3.6), sharex=True,
                                 constrained_layout=True)
        axes = list(grid.flatten())
        bottom = {2, 3}
    else:
        fig, grid = plt.subplots(len(panels), 1, figsize=(3.4, 1.5 * len(panels) + 0.45),
                                 sharex=True, constrained_layout=True)
        axes = list(np.atleast_1d(grid))
        bottom = {len(panels) - 1}
    handles, labels, rows = [], [], []
    for exp in order:
        if exp not in curves:
            continue
        color, marker = style_of(tm, exp)
        for ax, (metric, scale, _) in zip(axes, panels):
            xs, mu, sd, n = curve_stats(curves[exp], metric, xkey, scale)
            if xs.size == 0:
                continue
            n_total = len(curves[exp])
            for x, m_, s_, k in zip(xs, mu, sd, n):
                rows.append({"exp_name": exp, "x_axis": xkey, "x": x, "metric": metric,
                             "mean": m_, "std": s_, "n_seeds": k,
                             "n_carried_forward": (n_total - int(k)
                                                   if xkey == "total_steps" else 0)})
            if xkey == "total_steps":
                # Each seed's own curve, faintly, ending at its own last evaluation:
                # shows bimodal seeds and where the mean is carried forward.
                for _, sx, sy in seed_series(curves[exp], metric, xkey, scale):
                    ax.plot(sx, sy, color=color, alpha=0.25, lw=0.6, zorder=2)
            band = np.isfinite(sd)
            if band.any():
                lo_b, hi_b = _clip_band(metric, mu - sd, mu + sd)
                ax.fill_between(xs[band], lo_b[band], hi_b[band], color=color,
                                alpha=0.16, linewidth=0, zorder=1)
            ln, = ax.plot(xs, mu, color=color, marker=marker, markersize=3.2,
                          markevery=max(1, len(xs) // 8), zorder=3,
                          markeredgecolor="white", markeredgewidth=0.4)
            # Sample-efficiency markers on the mean curve.
            if metric in ("success_rate", "mean_miss"):
                thr = SUCCESS_THRESHOLD * 100 if metric == "success_rate" else MISS_THRESHOLD
                xc = first_crossing(xs, mu, thr, above=metric == "success_rate")
                if math.isfinite(xc):
                    yc = float(np.interp(xc, xs, mu))
                    ax.plot([xc], [yc], marker="*", markersize=8, color=color,
                            markeredgecolor=TEXT_INK, markeredgewidth=0.5, zorder=5)
            if metric == "mean_return_unshaped":
                handles.append(ln)
                labels.append(display_name(exp))
    xlabel = "Training episodes" if xkey == "episode" else "Environment steps"
    for i, (ax, (metric, _, title)) in enumerate(zip(axes, panels)):
        ax.set_title(title, loc="left", fontsize=8, pad=3)
        if i in bottom:
            ax.set_xlabel(xlabel)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 4), useMathText=True)
        if metric == "success_rate":
            ax.axhline(SUCCESS_THRESHOLD * 100, color=TEXT_MUTED, lw=0.7, ls=(0, (3, 2)), zorder=2)
            ax.set_ylim(-3, 103)
        if metric == "mean_miss":
            ax.axhline(MISS_THRESHOLD, color=TEXT_MUTED, lw=0.7, ls=(0, (3, 2)), zorder=2)
            ax.set_ylim(bottom=0)
        if metric == "collision_frac":
            ax.set_ylim(bottom=-2)
    if handles:
        _fig_legend(fig, handles, labels, min(len(labels), 2 if vertical else 5),
                    handlelength=1.8, columnspacing=1.2)
    stem = "learning_curves" if xkey == "episode" else "learning_curves_steps"
    if vertical:
        stem += "_vertical"
    paths = _save(fig, figdir, stem)
    plt.close(fig)
    return paths, rows


def fig_test_comparison(plt, tm, per_run, summary, order, figdir, nifo_study,
                        vertical: bool = False) -> List[str]:
    """vertical=True: single-column version (test_comparison_vertical) with the
    same panels: return | miss on top, outcome rates across the bottom row."""
    rate_keys = [("success_rate", "Success"), ("forced_frac", "Forced drop"),
                 ("timeout_frac", "Timeout")]
    if nifo_study:
        rate_keys.insert(1, ("collision_frac", "Collision"))
    if vertical:
        fig = plt.figure(figsize=(3.4, 3.5), constrained_layout=True)
        gs = fig.add_gridspec(2, 2)
        axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
                fig.add_subplot(gs[1, :])]
    else:
        fig = plt.figure(figsize=(6.75, 2.0), constrained_layout=True)
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 2.3])
        axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    exps = [e for e in order if any(s["exp_name"] == e for s in summary)]
    k = len(exps)
    rng = np.random.default_rng(0)
    handles = []
    for j, exp in enumerate(exps):
        s = next(s for s in summary if s["exp_name"] == exp)
        color, marker = style_of(tm, exp)
        pts = [r for r in per_run if r["exp_name"] == exp]
        for ax, metric in ((axes[0], "mean_return_unshaped"), (axes[1], "mean_miss")):
            seeds = [_f(r[metric]) for r in pts]
            ax.scatter(j + rng.uniform(-0.12, 0.12, len(seeds)), seeds, s=9, color=color,
                       alpha=0.45, linewidths=0, zorder=2)
            h = ax.errorbar([j], [s[f"{metric}_mean"]],
                            yerr=_yerr(metric, s[f"{metric}_mean"], s[f"{metric}_std"]), fmt=marker,
                            color=color, markersize=5, capsize=2.5, elinewidth=1.0,
                            markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        handles.append(h)
        width = 0.8 / k
        for g, (metric, _) in enumerate(rate_keys):
            x = g - 0.4 + width * (j + 0.5)
            seeds = [_f(r[metric]) for r in pts]
            axes[2].scatter(x + rng.uniform(-width * 0.2, width * 0.2, len(seeds)), seeds,
                            s=7, color=color, alpha=0.45, linewidths=0, zorder=2)
            axes[2].errorbar([x], [s[f"{metric}_mean"]],
                             yerr=_yerr(metric, s[f"{metric}_mean"], s[f"{metric}_std"]), fmt=marker,
                             color=color, markersize=4.5, capsize=2, elinewidth=1.0,
                             markeredgecolor="white", markeredgewidth=0.5, zorder=3)
    for ax, title in ((axes[0], "Unshaped test return"), (axes[1], "Test miss distance (m)")):
        ax.set_title(title, loc="left", pad=3)
        ax.set_xticks([])
        ax.set_xlim(-0.6, k - 0.4)
        ax.grid(axis="x", visible=False)
    axes[1].axhline(MISS_THRESHOLD, color=TEXT_MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    axes[1].set_ylim(bottom=0)
    axes[2].set_title("Test outcome rates (%)", loc="left", pad=3)
    axes[2].set_xticks(range(len(rate_keys)), [lab for _, lab in rate_keys])
    axes[2].set_xlim(-0.55, len(rate_keys) - 0.45)
    axes[2].set_ylim(-3, 103)
    axes[2].grid(axis="x", visible=False)
    for g in range(1, len(rate_keys)):
        axes[2].axvline(g - 0.5, color=GRID_INK, lw=0.6, zorder=0)
    _fig_legend(fig, handles, [display_name(e) for e in exps], min(k, 2 if vertical else 5),
                handlelength=1.2, columnspacing=1.2)
    paths = _save(fig, figdir, "test_comparison_vertical" if vertical else "test_comparison")
    plt.close(fig)
    return paths


def fig_landing(plt, tm, episodes, trajs, summary, order, figdir, ring, success_radius,
                nifo_study) -> List[str]:
    exps = [e for e in order if any(s["exp_name"] == e for s in summary)]
    k = len(exps)
    panel = min(6.75 / max(k, 1), 2.2)            # square panels, full text width
    fig, axes = plt.subplots(2, k, figsize=(6.75 if k > 2 else panel * k + 0.4,
                                            2 * panel + 0.45),
                             squeeze=False, constrained_layout=True)
    r_hi = float(ring[1])
    theta = np.linspace(0, 2 * np.pi, 361)
    # Common zoom limit for the landing row: covers 98% of all landings.
    # Common arena limit for the path row: the spawn ring, widened to show any path
    # that leaves it (capped at 25 m, the arena wall).
    ext = [max(abs(_f(t["x"])), abs(_f(t["y"]))) for t in trajs]
    ext = [v for v in ext if math.isfinite(v)]
    arena = min(max(r_hi + 0.6, 1.05 * max(ext)) if ext else r_hi + 0.6, 25.0)
    allr = np.asarray([math.hypot(_f(e["land_x"]), _f(e["land_y"])) for e in episodes])
    allr = allr[np.isfinite(allr)]
    lim = 2.5 * success_radius if allr.size == 0 else float(
        np.clip(np.quantile(allr, 0.98) * 1.15, 2.0 * success_radius, r_hi + 0.5))
    for j, exp in enumerate(exps):
        color, _ = style_of(tm, exp)
        s = next(s for s in summary if s["exp_name"] == exp)
        ep = [e for e in episodes if e["exp_name"] == exp]
        top, bot = axes[0, j], axes[1, j]
        # -- trajectories (full arena view) --
        for rr in ring:
            top.plot(rr * np.cos(theta), rr * np.sin(theta), color=TEXT_MUTED, lw=0.5,
                     ls=(0, (2, 2)), zorder=1)
        top.plot(success_radius * np.cos(theta), success_radius * np.sin(theta),
                 color=TEXT_INK, lw=0.6, zorder=2)
        tr = [t for t in trajs if t["exp_name"] == exp]
        keys = sorted({(int(t["seed"]), int(t["test_index"])) for t in tr})
        for key in keys:
            pts = [t for t in tr if (int(t["seed"]), int(t["test_index"])) == key]
            pts.sort(key=lambda t: int(t["step"]))
            xs = [_f(t["x"]) for t in pts]
            ys = [_f(t["y"]) for t in pts]
            top.plot(xs, ys, color=color, lw=0.7, alpha=0.75, zorder=3)
            top.plot(xs[:1], ys[:1], marker="o", ms=2.2, color=color, zorder=4)
        top.plot([0], [0], marker="+", ms=6, color=TEXT_INK, mew=0.9, zorder=5)
        top.set_xlim(-arena, arena)
        top.set_ylim(-arena, arena)
        top.set_title(display_name(exp), loc="left", pad=3, fontsize=7.5)
        # -- landings (zoom on the bullseye) --
        bot.plot(success_radius * np.cos(theta), success_radius * np.sin(theta),
                 color=TEXT_INK, lw=0.7, zorder=2)
        lx = np.asarray([_f(e["land_x"]) for e in ep])
        ly = np.asarray([_f(e["land_y"]) for e in ep])
        ok = np.asarray([int(_f(e["success"])) == 1 for e in ep])
        crash = np.asarray([int(_f(e["collision"])) == 1 for e in ep])
        fin = np.isfinite(lx) & np.isfinite(ly)
        # Off-axis = outside the SQUARE axis box that np.clip(..., -lim, lim) draws.
        out = fin & ((np.abs(lx) > lim) | (np.abs(ly) > lim))
        cx, cy = np.clip(lx, -lim, lim), np.clip(ly, -lim, lim)
        bot.scatter(cx[fin & ok], cy[fin & ok], s=8, color=color, alpha=0.7, linewidths=0,
                    zorder=3)
        bot.scatter(cx[fin & ~ok & ~crash], cy[fin & ~ok & ~crash], s=8, facecolors="none",
                    edgecolors=color, linewidths=0.6, alpha=0.8, zorder=3)
        if crash.any():
            bot.scatter(cx[fin & crash], cy[fin & crash], s=12, marker="x", color=TEXT_INK,
                        linewidths=0.6, zorder=4)
        bot.plot([0], [0], marker="+", ms=6, color=TEXT_INK, mew=0.9, zorder=5)
        bot.set_xlim(-lim, lim)
        bot.set_ylim(-lim, lim)
        sd = s["success_rate_std"]
        txt = (f"succ {s['success_rate_mean']:.0f}"
               + (f"$\\pm${sd:.0f}" if math.isfinite(sd) else "") + "%\n"
               f"miss {s['mean_miss_mean']:.2f} m" + (f"\n{int(out.sum())} off-axis" if out.any() else ""))
        bot.text(0.03, 0.97, txt, transform=bot.transAxes, va="top", ha="left", fontsize=6.5,
                 color=TEXT_INK, linespacing=1.15)
        for ax in (top, bot):
            ax.set_aspect("equal")
            ax.tick_params(labelsize=6)
        if j == 0:
            top.set_ylabel("y (m)")
            bot.set_ylabel("y (m)")
        bot.set_xlabel("x (m)")
    # Compact key in the first landing panel; the full description goes in the
    # LaTeX caption (figures/captions.tex).
    from matplotlib.lines import Line2D
    key = [Line2D([], [], ls="", marker="o", ms=3.5, color=TEXT_MUTED, label="success"),
           Line2D([], [], ls="", marker="o", ms=3.5, mfc="none", color=TEXT_MUTED, label="miss")]
    if nifo_study:
        key.append(Line2D([], [], ls="", marker="x", ms=3.5, color=TEXT_INK, label="NIFO crash"))
    axes[1, 0].legend(handles=key, loc="lower left", fontsize=6, handletextpad=0.2,
                      borderaxespad=0.2, labelspacing=0.2)
    paths = _save(fig, figdir, "landing_trajectories")
    plt.close(fig)
    return paths


# ----------------------------------------------------------------------------
# 5. LaTeX table
# ----------------------------------------------------------------------------

def _tex(s: str) -> str:
    return (s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#"))


def write_latex_table(path: str, summary: Sequence[dict], study_name: str, ckpt_mode: str,
                      n_test: int, nifo_study: bool) -> None:
    cols = [("mean_return_unshaped", r"Return $\uparrow$", 1, max),
            ("mean_miss", r"Miss (m) $\downarrow$", 2, min),
            ("success_rate", r"Success (\%) $\uparrow$", 1, max)]
    if nifo_study:
        cols.append(("collision_frac", r"Collision (\%) $\downarrow$", 1, min))
    cols += [("forced_frac", r"Forced (\%) $\downarrow$", 1, min),
             ("timeout_frac", r"Timeout (\%) $\downarrow$", 1, min),
             ("episodes_to_success60", r"Ep.\ to 60\% $\downarrow$", 0, min)]
    def reached_frac(s) -> float:
        k, n = str(s.get("episodes_to_success60_reached", "0/0")).split("/")
        return int(k) / int(n) if int(n) else 0.0

    # best[key] = experiments whose cell is bolded.
    best: Dict[str, set] = {}
    for key, _, _, pick in cols:
        fin = [s for s in summary if math.isfinite(s[f"{key}_mean"])]
        if not fin:
            best[key] = set()
        elif key == "episodes_to_success60":
            # Reliability first: the highest fraction of seeds that reached 60%,
            # then the fewest episodes among those. A config whose mean is over
            # 2/3 seeds is never bolded over one that got there on 3/3.
            top = max(reached_frac(s) for s in fin)
            tier = [s for s in fin if np.isclose(reached_frac(s), top)]
            lo = min(s[f"{key}_mean"] for s in tier)
            best[key] = {s["exp_name"] for s in tier if np.isclose(s[f"{key}_mean"], lo)}
        else:
            v = pick(s[f"{key}_mean"] for s in fin)
            best[key] = {s["exp_name"] for s in fin if np.isclose(s[f"{key}_mean"], v)}

    def cell(s, key, dec):
        mu, sd = s[f"{key}_mean"], s[f"{key}_std"]
        if not math.isfinite(mu):
            return ("--" + (f" ({s['episodes_to_success60_reached']})"
                            if key == "episodes_to_success60" else ""))
        body = f"{mu:.{dec}f}" + (f" \\pm {sd:.{dec}f}" if math.isfinite(sd) else "")
        if s["exp_name"] in best[key] and len(summary) > 1:
            body = r"\mathbf{" + body + "}"
        out = f"${body}$"
        if key == "episodes_to_success60":
            out += f" ({s['episodes_to_success60_reached']})"
        return out

    lines = [
        f"% Generated by eval_and_plot.py on {_now()} for study '{study_name}'.",
        f"% {n_test} unseen test episodes per training seed (env seeds "
        f"{TEST_SEED_BASE}--{TEST_SEED_BASE + n_test - 1}), checkpoint mode '{ckpt_mode}',",
        "% deterministic thrust, seeded release gate, full spawn ring. Cells: mean $\\pm$ std "
        "across training seeds",
        "% (sample std, ddof=1). Ep. to 60%: validation episodes until success >= 60%, mean "
        "over seeds that reached it (k/n);",
        "% bold = highest k/n first, then fewest episodes. Other columns: bold = best mean.",
        "% Requires \\usepackage{booktabs}.",
        r"\begin{tabular}{l c " + "c " * len(cols) + "}",
        r"\toprule",
        "Configuration & Seeds & " + " & ".join(h for _, h, _, _ in cols) + r" \\",
        r"\midrule",
    ]
    for s in summary:
        lines.append(_tex(s["display_name"]) + f" & {s['n_seeds']} & "
                     + " & ".join(cell(s, k, d) for k, _, d, _ in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def _steps_txt(v: float) -> str:
    return f"{v / 1e6:.2f}M" if v >= 1e5 else f"{v / 1e3:.1f}k"


def write_captions(path: str, summary, study_name, ckpt_mode, n_test, ring, success_radius,
                   nifo_study, n_runs, carry: Optional[Dict[str, Tuple[float, float]]] = None
                   ) -> str:
    """Suggested LaTeX captions that state the protocol each figure depends on."""
    seeds = sorted({int(x) for s in summary for x in s["seeds"].split()})
    task = (f"spawn ring {ring[0]:g}--{ring[1]:g}\\,m, "
            + ("with NIFOs" if nifo_study else "no NIFOs"))
    cap = {
        "learning_curves": (
            f"Validation learning curves ({task}). Lines: mean across {len(seeds)} training "
            "seeds; bands: $\\pm 1$ std. Each point is a periodic evaluation on held-out "
            "validation episodes on the full spawn ring. Dashed lines mark the 60\\% success "
            "and 1\\,m miss thresholds; stars mark the first evaluation at which the "
            "across-seed mean reaches them."),
        "learning_curves_steps": (
            f"Validation learning curves against environment steps ({task}). Thick lines: "
            f"mean across {len(seeds)} training seeds; bands: $\\pm 1$ std; thin faint "
            "lines: individual seeds, each ending at its own last evaluation. Seeds need "
            "different numbers of steps for the same number of episodes, so every seed is "
            "interpolated onto a common step grid that extends to the longest seed; past a "
            "seed's last evaluation its final score is carried forward (last observation "
            "carried forward), keeping every seed in the mean."
            + (" Carry-forward applies " + "; ".join(
                f"for {_tex(display_name(e))} beyond {_steps_txt(lo)} steps (longest seed: "
                f"{_steps_txt(hi)})" for e, (lo, hi) in carry.items()) + "."
               if carry else "")),
        "test_comparison": (
            f"Test performance on {n_test} unseen episodes per training seed (env seeds "
            f"{TEST_SEED_BASE}--{TEST_SEED_BASE + n_test - 1}; {ckpt_mode} checkpoint). "
            "Markers and error bars: mean $\\pm$ std across training seeds; faint dots: "
            "individual seeds. Return excludes the progress-shaping term, so sparse and "
            "shaped runs are on the same scale."),
        "landing_trajectories": (
            "Top: drone paths in the first test episodes of each seed; dashed circles bound "
            "the spawn ring. Bottom: landing centroid of the 10 sensors in every test episode "
            f"(filled: success; hollow: miss{'; crosses: NIFO collisions' if nifo_study else ''}); "
            f"the circle is the {success_radius:g}\\,m success radius and $+$ the bullseye."),
    }
    lines = [f"% Suggested captions for study '{study_name}' ({n_runs} runs, generated {_now()})."]
    for k, v in cap.items():
        lines += [f"% --- {k}.pdf", f"\\caption{{{v}}}", f"\\label{{fig:{study_name}_{k}}}", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    return path


# ----------------------------------------------------------------------------
# 6. Optional deterministic test video
# ----------------------------------------------------------------------------

def make_recording_env_class(tm):
    """DandelionEnv that can render during the fast-forwarded payload descent.

    _run_descent() integrates the falling sensors inside a single env.step().
    To film it without copying that loop, mujoco.mj_step is wrapped for the
    duration of the call: the real step runs unchanged, then a frame hook fires.
    The physics, and therefore the episode, are identical to the test rollout.
    """
    class RecordingDandelionEnv(tm.DandelionEnv):
        frame_hook = None

        def _run_descent(self):
            hook = self.frame_hook
            if hook is None:
                return super()._run_descent()
            mj = tm.mujoco
            real = mj.mj_step

            def stepping(m, d, nstep=1):
                real(m, d, nstep=nstep)
                hook("descent")

            mj.mj_step = stepping
            try:
                return super()._run_descent()
            finally:
                mj.mj_step = real
    return RecordingDandelionEnv


def _video_writer(path: str, fps: float):
    try:
        import imageio.v2 as iio
        w = iio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=8)
        return (lambda fr: w.append_data(fr)), w.close, path
    except Exception as exc:                                 # noqa: BLE001
        warn(f"imageio/ffmpeg unavailable ({exc!r}); trying OpenCV")
    try:
        import cv2
        state = {}

        def put(fr):
            if "w" not in state:
                h, wd = fr.shape[:2]
                state["w"] = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (wd, h))
            state["w"].write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        return put, (lambda: state["w"].release() if "w" in state else None), path
    except Exception as exc:                                 # noqa: BLE001
        raise RuntimeError("no video backend: pip install imageio imageio-ffmpeg "
                           f"(or opencv-python) [{exc!r}]") from exc


def record_videos(tm, study: str, run: Run, ckpt_mode: str, n_episodes: int,
                  width: int, height: int, fps: Optional[float]) -> List[str]:
    import mujoco
    import torch
    torch.set_num_threads(1)
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:                                      # captions are optional
        Image = None
    actor, obs_norm, _ = load_checkpoint(tm, run)
    env = build_env(tm, run, env_cls=make_recording_env_class(tm))
    env._eval_success_radius = float(run.hp.get("success_radius", 1.0))
    vw, vh = width // 2, height
    env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, vw)
    env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, vh)
    try:
        renderer = mujoco.Renderer(env.model, height=vh, width=vw)
    except Exception as exc:
        env.close()
        raise RuntimeError(f"offscreen rendering failed ({exc!r}). On a headless machine "
                           "run with MUJOCO_GL=egl (GPU) or MUJOCO_GL=osmesa.") from exc
    # Visual-only settings: shadows/reflections off (shadow maps of the infinite
    # floor plane produce large dark artefacts at this camera distance).
    for flag in ("mjRND_SHADOW", "mjRND_REFLECTION"):
        if hasattr(mujoco.mjtRndFlag, flag):
            renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = 0
    success_r = env._eval_success_radius
    r_spawn = float(env.full_spawn_ring[1])

    def add_success_disc():
        """Translucent disc marking the success radius on the floor (drawn into the
        render scene only; it is not part of the MuJoCo model)."""
        scn = renderer.scene
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], int(mujoco.mjtGeom.mjGEOM_CYLINDER),
                            np.array([success_r, 0.002, 0.0]),   # cylinder: radius, half-height
                            np.array([0.0, 0.0, 0.004]), np.eye(3).flatten(),
                            np.array([0.1, 0.75, 0.35, 0.35], dtype=np.float32))
        scn.ngeom += 1

    fps = fps or round(1.0 / env.dt)
    vdir = os.path.join(study, "videos")
    os.makedirs(vdir, exist_ok=True)
    font = None
    if Image is not None:
        for f in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
            try:
                font = ImageFont.truetype(f, 15)
                break
            except OSError:
                continue
        font = font or ImageFont.load_default()
    chase, target = mujoco.MjvCamera(), mujoco.MjvCamera()
    for c in (chase, target):
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
    target.lookat[:] = [0.0, 0.0, 0.0]
    target.distance, target.elevation, target.azimuth = max(3.0, 2.6 * success_r), -89.0, 90.0
    written = []
    try:
        for i in range(n_episodes):
            test_seed = TEST_SEED_BASE + i
            path = os.path.join(vdir, f"{run.exp_name}_seed{run.seed}_{ckpt_mode}_test{test_seed}.mp4")
            put, close, path = _video_writer(path, fps)
            state = {"t_desc": 0.0, "az": None}

            def frame(phase, _state=state):
                d = env.data
                p = d.xpos[env.drone_body_id]
                if _state["az"] is None:     # look from behind the spawn toward the target
                    _state["az"] = math.degrees(math.atan2(-p[1], -p[0]))
                # Overview from behind the spawn point: drone and target both in frame.
                chase.lookat[:] = [0.45 * p[0], 0.45 * p[1], 0.5 * float(p[2])]
                chase.distance = max(10.0, 1.2 * r_spawn + 6.0)
                chase.azimuth, chase.elevation = _state["az"], -30.0
                renderer.update_scene(d, camera=chase)
                add_success_disc()
                left = renderer.render().copy()
                renderer.update_scene(d, camera=target)
                add_success_disc()
                right = renderer.render().copy()
                img = np.concatenate([left, right], axis=1)
                if phase == "descent":
                    _state["t_desc"] += env.model.opt.timestep * max(env.frame_skip,
                                                                     tm.DESCENT_NSTEP)
                t_now = env.step_count * env.dt + _state["t_desc"]
                if Image is not None:
                    im = Image.fromarray(img)
                    dr = ImageDraw.Draw(im)
                    dr.text((10, 8), f"{display_name(run.exp_name)} | seed {run.seed} | "
                            f"{ckpt_mode} ckpt (ep {run.ckpt_episode}) | test seed {test_seed}",
                            fill=(255, 255, 255), font=font)
                    lab = (f"flight, step {env.step_count}" if env.d_carried == 1.0
                           else "payload descent" if phase == "descent" else "landed")
                    dr.text((10, 28), f"t = {t_now:5.2f} s | {lab}", fill=(255, 255, 255),
                            font=font)
                    dr.text((vw + 10, 8), f"bullseye, top-down (green: {success_r:g} m success radius)",
                            fill=(255, 255, 255), font=font)
                    img = np.asarray(im)
                put(img)
                _state["last"] = img

            env.frame_hook = frame
            row, _ = run_test_episode(tm, env, actor, obs_norm, test_seed, keep_traj=False,
                                      frame_cb=frame)
            env.frame_hook = None
            last = state.get("last")
            if last is not None and Image is not None:
                im = Image.fromarray(last)
                dr = ImageDraw.Draw(im)
                verdict = ("SUCCESS" if row["success"] else
                           "NIFO CRASH" if row["collision"] else
                           "FORCED DROP" if row["forced"] else "MISS")
                dr.text((10, vh - 28), f"{verdict}: miss {row['miss']:.2f} m, unshaped return "
                        f"{row['return_unshaped']:.1f}", fill=(255, 230, 120), font=font)
                last = np.asarray(im)
            for _ in range(int(1.5 * fps)):
                put(last)
            close()
            written.append(path)
            print(f"[video] {path}  ({'success' if row['success'] else 'fail'}, miss "
                  f"{row['miss']:.2f} m)")
    finally:
        renderer.close()
        env.close()
    return written


# ----------------------------------------------------------------------------
# 7. Main
# ----------------------------------------------------------------------------

def make_figures_and_tables(tm, study: str, runs: Sequence[Run], ckpt_mode: str,
                            n_test: int) -> dict:
    plt = setup_matplotlib()
    study_name = os.path.basename(study.rstrip(os.sep))
    figdir = os.path.join(study, "figures")
    tdir = os.path.join(study, "test_eval")
    os.makedirs(figdir, exist_ok=True)
    os.makedirs(tdir, exist_ok=True)
    selected = {(r.exp_name, str(r.seed)) for r in runs}
    order = experiment_order(tm, sorted({r.exp_name for r in runs}))
    nifo_study = any(bool(tm.resolve_nifos(r.hp.get("nifos"))) for r in runs)
    produced = []

    curves = load_eval_curves(runs)
    se_rows = sample_efficiency(curves)
    _write_csv(os.path.join(tdir, "sample_efficiency.csv"), se_rows,
               ("exp_name", "seed") + SE_KEYS + ("last_eval_episode",))
    lc_rows = []
    for xkey in ("episode", "total_steps"):
        p, rows = fig_learning_curves(plt, tm, curves, order, figdir, xkey, nifo_study,
                                      study_name)
        produced += p
        lc_rows += rows
        # Single-column (vertical) version; same data, the CSV rows are not duplicated.
        produced += fig_learning_curves(plt, tm, curves, order, figdir, xkey, nifo_study,
                                        study_name, vertical=True)[0]
    _write_csv(os.path.join(figdir, "learning_curves.csv"), lc_rows,
               ("exp_name", "x_axis", "x", "metric", "mean", "std", "n_seeds",
                "n_carried_forward"))

    pr_path = os.path.join(tdir, "test_per_run.csv")
    if not os.path.isfile(pr_path):
        warn("no test_eval/test_per_run.csv yet: only learning curves were made "
             "(run without --plots-only to evaluate on the test seeds)")
        return {"figures": produced, "summary": []}
    per_run = [r for r in _read_csv(pr_path)
               if r["ckpt_mode"] == ckpt_mode and (r["exp_name"], r["seed"]) in selected]
    # Stale-result guard: the checkpoint on disk must be the one that was tested.
    by_key = {(r.exp_name, str(r.seed)): r for r in runs}
    for r in per_run:
        run = by_key[(r["exp_name"], r["seed"])]
        p = os.path.join(study, r["ckpt_path"])
        if not os.path.isfile(p):
            warn(f"{run}: tested checkpoint {r['ckpt_path']} no longer exists")
        elif _md5(p) != r["ckpt_md5"]:
            warn(f"{run}: {r['ckpt_path']} changed since it was tested; re-run the test")
        if run.ckpt_path and os.path.relpath(run.ckpt_path, study) != r["ckpt_path"]:
            warn(f"{run}: current {ckpt_mode} checkpoint is "
                 f"{os.path.relpath(run.ckpt_path, study)} but the stored test used "
                 f"{r['ckpt_path']}; re-run the test")
    missing = sorted(selected - {(r["exp_name"], r["seed"]) for r in per_run})
    if missing:
        warn(f"no {ckpt_mode} test results for {missing}; they are left out of the "
             "test figures and table")
    if not per_run:
        return {"figures": produced, "summary": []}
    keys = {(r["exp_name"], r["seed"]) for r in per_run}
    episodes = [e for e in _read_csv(os.path.join(tdir, "test_episodes.csv"))
                if e["ckpt_mode"] == ckpt_mode and (e["exp_name"], e["seed"]) in keys]
    tpath = os.path.join(tdir, "test_trajectories.csv")
    trajs = [t for t in (_read_csv(tpath) if os.path.isfile(tpath) else [])
             if t["ckpt_mode"] == ckpt_mode and (t["exp_name"], t["seed"]) in keys]

    summary = build_summary(per_run, se_rows, ckpt_mode, order)
    _write_csv(os.path.join(tdir, "test_summary.csv"), summary, summary_columns())
    n_test_used = int(_f(per_run[0]["n_test"]))
    ring = json.loads(per_run[0]["full_spawn_ring"])
    success_radius = _f(per_run[0]["success_radius"])
    with open(os.path.join(tdir, "test_summary.json"), "w") as fh:
        json.dump(_json_safe({
            "study": study_name, "study_dir": study, "generated_at": _now(),
            "train_module": tm.__name__, "ckpt_mode": ckpt_mode,
            "test_seed_base": TEST_SEED_BASE, "n_test_episodes_per_seed": n_test_used,
            "test_seeds": [TEST_SEED_BASE, TEST_SEED_BASE + n_test_used - 1],
            "protocol": "full spawn ring; NIFOs as configured for each experiment; "
                        "deterministic thrust; Bernoulli gate sampled from a torch RNG "
                        "seeded with the test seed; frozen observation normaliser",
            "aggregation": "per-run metric over its test episodes, then mean and sample "
                           "std (ddof=1) across training seeds",
            "full_spawn_ring": ring, "success_radius": success_radius,
            "nifo_study": nifo_study, "units": UNITS,
            "thresholds": {"success_rate": SUCCESS_THRESHOLD, "mean_miss_m": MISS_THRESHOLD},
            "configs": summary,
            "runs": per_run,
        }), fh, indent=2)
    produced += fig_test_comparison(plt, tm, per_run, summary, order, figdir, nifo_study)
    produced += fig_test_comparison(plt, tm, per_run, summary, order, figdir, nifo_study,
                                    vertical=True)
    produced += fig_landing(plt, tm, episodes, trajs, summary, order, figdir, ring,
                            success_radius, nifo_study)
    carry = {e: v for e, v in step_carry_forward(curves).items()
             if any(s["exp_name"] == e for s in summary)}
    produced.append(write_captions(os.path.join(figdir, "captions.tex"), summary, study_name,
                                   ckpt_mode, n_test_used, ring, success_radius, nifo_study,
                                   len(per_run), carry))
    tex = os.path.join(figdir, "test_table.tex")
    write_latex_table(tex, summary, study_name, ckpt_mode, n_test_used, nifo_study)
    produced.append(tex)
    return {"figures": produced, "summary": summary}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description="100-seed test evaluation, cross-seed aggregation, ICML figures and "
                    "LaTeX table for ONE study (--out-dir).")
    p.add_argument("--out-dir", type=str, default=None,
                   help="study folder, or its name under the training DEFAULT_OUT_DIR "
                        "(e.g. study1_planar_no_nifo2)")
    p.add_argument("--exp-name", nargs="+", default=None, help="only these experiments")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="only these seeds")
    p.add_argument("--ckpt-mode", choices=("best", "final"), default="best")
    p.add_argument("--test-episodes", type=int, default=N_TEST_EPISODES,
                   help=f"unseen test seeds per run (default {N_TEST_EPISODES})")
    p.add_argument("--traj-episodes", type=int, default=5,
                   help="test episodes per run whose (x, y) path is stored for the figure")
    p.add_argument("--workers", type=int, default=1, help="parallel runs (results identical)")
    p.add_argument("--include-incomplete", action="store_true",
                   help="also evaluate runs whose training did not complete")
    p.add_argument("--plots-only", action="store_true",
                   help="regenerate figures/tables from existing eval.csv and test_*.csv")
    p.add_argument("--train-module", type=str, default=None,
                   help=f"training module to import (default: first of {DEFAULT_TRAIN_MODULES} "
                        "found next to this script)")
    v = p.add_argument_group("video")
    v.add_argument("--record-video", action="store_true")
    v.add_argument("--video-exp", type=str, default=None,
                   help="experiment to film (default: highest test success)")
    v.add_argument("--video-seed", type=int, default=None,
                   help="training seed to film (default: that experiment's best seed)")
    v.add_argument("--video-episodes", type=int, default=2)
    v.add_argument("--video-size", type=int, nargs=2, default=(1280, 480), metavar=("W", "H"))
    v.add_argument("--video-fps", type=float, default=None, help="default: real time (1/dt)")
    args = p.parse_args(argv)

    if args.record_video and not os.environ.get("MUJOCO_GL"):
        os.environ["MUJOCO_GL"] = "glfw" if os.environ.get("DISPLAY") else "egl"
    tm = import_train_module(args.train_module)
    study = resolve_out_dir(tm, args.out_dir)
    if os.path.isdir(tm.DEFAULT_OUT_DIR) and os.path.samefile(study, tm.DEFAULT_OUT_DIR):
        raise SystemExit(f"[error] {study} is the runs root, not a study. Pass --out-dir "
                         f"with one of: {list_studies(study)}")
    print(f"[study] {study} | training module {tm.__name__} | checkpoint mode {args.ckpt_mode}")
    runs = discover_runs(tm, study, args.exp_name, args.seeds, args.ckpt_mode,
                         args.include_incomplete, need_ckpt=not args.plots_only)
    if not runs:
        raise SystemExit(f"[error] no evaluable runs in {study} (see the warnings above; "
                         "--include-incomplete evaluates unfinished runs)")
    print(f"[study] {len(runs)} run(s): " + ", ".join(map(str, runs)))
    if not args.plots_only:
        evaluate_runs(tm, study, runs, args.ckpt_mode, args.test_episodes,
                      args.traj_episodes, args.workers)
    out = make_figures_and_tables(tm, study, runs, args.ckpt_mode, args.test_episodes)
    for s in out["summary"]:
        col = (f"{s['collision_frac_mean']:.1f}" if math.isfinite(s["collision_frac_mean"])
               else "n/a")
        print(f"[summary] {s['display_name']:28s} n={s['n_seeds']} | unshaped ret "
              f"{s['mean_return_unshaped_mean']:8.2f} +- {s['mean_return_unshaped_std']:.2f} | "
              f"miss {s['mean_miss_mean']:.2f} +- {s['mean_miss_std']:.2f} m | succ "
              f"{s['success_rate_mean']:.1f} +- {s['success_rate_std']:.1f}% | crash {col}%")
    for f in out["figures"]:
        print(f"[out] {f}")

    if args.record_video:
        exp, seed = args.video_exp, args.video_seed
        summ = out["summary"]
        if exp is None:
            exp = (max(summ, key=lambda s: (s["success_rate_mean"], s["mean_return_unshaped_mean"]))
                   ["exp_name"] if summ else runs[0].exp_name)
        cands = [r for r in runs if r.exp_name == exp]
        if not cands:
            raise SystemExit(f"[error] --video-exp {exp!r} not among evaluated runs")
        if seed is None:
            pr = os.path.join(study, "test_eval", "test_per_run.csv")
            rows = [r for r in (_read_csv(pr) if os.path.isfile(pr) else [])
                    if r["exp_name"] == exp and r["ckpt_mode"] == args.ckpt_mode]
            seed = (int(max(rows, key=lambda r: (_f(r["success_rate"]),
                                                  _f(r["mean_return_unshaped"])))["seed"])
                    if rows else cands[0].seed)
        run = next((r for r in cands if r.seed == seed), None)
        if run is None:
            raise SystemExit(f"[error] no run {exp} seed {seed}")
        if run.ckpt_path is None:
            resolve_checkpoint(tm, run, args.ckpt_mode)
        record_videos(tm, study, run, args.ckpt_mode, args.video_episodes,
                      args.video_size[0], args.video_size[1], args.video_fps)


if __name__ == "__main__":
    main()
