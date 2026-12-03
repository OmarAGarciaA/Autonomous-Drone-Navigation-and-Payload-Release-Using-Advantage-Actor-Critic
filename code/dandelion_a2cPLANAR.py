#!/usr/bin/env python3

# ================================================================================================
# Final Project for the ME 561 Learning-Based Control for Robotics

# Autonomous Drone Navigation and Payload Release Using Advantage Actor-Critic
# Objective: fly to a bullseye through airspace shared with Non-Identified Flying Objects (NIFOs), then release a 10-sensor payload to land as close as possible to the target.

# Two separate networks: one Actor and one Critic. The Critic is refit for
# several epochs on minibatches; the Actor takes one gradient step per batch.
# The drone starts on a 0.5-1.5 m ring around the bullseye and the curriculum
# widens the ring up to the full 7.0-8.0 m ring. The reward is sparse and
# delayed: the only goal-carrying signal is the terminal metric evaluated on
# where the sensors actually land.

# Author : Omar Alejandro Garcia Alcantara
# git: OmarAGarciaA
# email: omargalc@unm.edu
# ================================================================================================

from __future__ import annotations

import argparse
import csv
import datetime
import inspect
import json
import os
import warnings
import time
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

import mujoco
import gymnasium as gym
from gymnasium import spaces

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Normal


# ----------------------------------------------------------------------------
# 0. Asset paths required for running the algorithm
# ----------------------------------------------------------------------------

DRONE_ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skydioX2.xml")
DANDELION_ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dandelion-3D.xml")
# Relative asset paths are looked up in the CWD, then next to this script, then
# next to DRONE_ASSET 
NIFO_ASSET = "nifo.xml"

DRONE_SPAWN_Z = 10.0

# -- Spawn curriculum: -------------
# Rings are (r_min, r_max) in metres from the bullseye.
DEFAULT_STAGES: Tuple[Tuple[float, float], ...] = (
    (0.5, 1.5), (1.0, 2.0), (1.5, 2.5), (2.0, 3.0), (2.5, 3.5),
    (3.0, 4.0), (3.5, 4.5), (4.0, 5.0),(4.5, 5.5),(5.0, 6.0), (5.5,6.5), (6.0,7.0),(6.5,7.5),(7.0,8.0),
)
FULL_SPAWN_RING: Tuple[float, float] = (float(DEFAULT_STAGES[-1][0]),
                                        float(DEFAULT_STAGES[-1][1]))

# -- Altitude: onboard hold + safety corridor ---------------------------------
# The task is planar in the xy plane. The RL agent commands only horizontal acceleration; an
# onboard PD controller holds the drone in the z = spawn_z plane. NIFOs fly at exactly
# spawn_z.

ALTITUDE_BAND = 0.5
SPAWN_Z_NOISE = 0.0            
ALT_HOLD_KP = 25.0             
ALT_HOLD_KD = 10.0                                        

MOUNT_DROP = 0.05
MOUNT_RADIUS = 0.12

try:
    PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:                      # interactive session without __file__
    PROJECT_DIR = os.getcwd()
DEFAULT_OUT_DIR = os.path.join(PROJECT_DIR, "runs")
# The ONE shared scene file. run_experiments() regenerates it once before a
# suite starts; every run in the suite then loads it read-only (reuse_xml=True).
SHARED_XML_PATH = os.path.join(PROJECT_DIR, "rl_dandelion_env.xml")

# -- NIFOs -------------------------------------------------------------------
MAX_NIFOS = 1
DRONE_RADIUS = 0.35
NIFO_RADIUS = 0.25        
NIFO_PARK = np.array([0.0, 0.0, -50.0])

# NIFO OBSERVATION SPACE
#   [0]    present    1 if the slot holds a live NIFO, else 0
#   [1:3]  position   (dx, dy): NIFO minus drone (or world, see nifo_obs_frame)
#                     / NIFO_POS_SCALE
#   [3:5]  velocity   (dvx, dvy): NIFO minus drone (or world) / NIFO_VEL_SCALE
#   [5]    clearance  3D surface-to-surface gap clipped to [0, NIFO_CLEAR_CAP], / cap

NIFO_FEAT = 6
NF_PRESENT, NF_POS, NF_VEL, NF_CLEAR = 0, slice(1, 3), slice(3, 5), 5
NIFO_POS_SCALE = 10.0
NIFO_VEL_SCALE = 3.0
NIFO_CLEAR_CAP = 5.0

# UAV OBSERVATION SPACE
#   [0:2] drone position (x, y)   [2:4] drone velocity (vx, vy)
#   [4]   d_carried               [5]   time_left        [6] dist_xy

OBS_POS = slice(0, 2)
OBS_VEL = slice(2, 4)
OBS_CARRIED = 4
OBS_TIME_LEFT = 5
OBS_DIST_XY = 6
OBS_EGO_DIM = 7
OBS_NIFO = slice(OBS_EGO_DIM, OBS_EGO_DIM + NIFO_FEAT * MAX_NIFOS)
OBS_DIM = OBS_EGO_DIM + NIFO_FEAT * MAX_NIFOS


def obs_nifo_slot(k: int) -> slice:
    """Slice of the observation holding NIFO slot k (0 = nearest)."""
    s = OBS_EGO_DIM + k * NIFO_FEAT
    return slice(s, s + NIFO_FEAT)

# ACTION SPACE: 2 continuous horizontal acceleration commands (a_x, a_y)
# + 1 release gate. 
THRUST_DIM = 2
ACT_DIM = 3
N_MOTORS = 3

DESCENT_NSTEP = 20


def _require_mujoco_version(minimum: Tuple[int, int] = (3, 2)) -> None:
    raw = getattr(mujoco, "__version__", "0.0")
    try:
        parts = tuple(int(p) for p in raw.split(".")[:2])
    except ValueError:
        return
    if parts < minimum:
        raise RuntimeError(
            f"mujoco {raw} is too old: <attach> and <asset><model/></asset> need "
            f">= {minimum[0]}.{minimum[1]}. Run: pip install -U mujoco")


def _resolve_asset(path: str) -> str:
    if not path or os.path.isabs(path):
        return path
    try:
        here = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        here = os.getcwd()
    for base in (os.getcwd(), here, os.path.dirname(DRONE_ASSET)):
        cand = os.path.join(base, path)
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return path


def mount_layout(num_dandelions: int, radius: float = MOUNT_RADIUS,
                 drop: float = MOUNT_DROP) -> Tuple[np.ndarray, np.ndarray]:
    theta = 2.0 * np.pi * np.arange(num_dandelions) / max(num_dandelions, 1)
    offsets = np.stack([radius * np.cos(theta), radius * np.sin(theta),
                        np.full(num_dandelions, -drop)], axis=1)
    return offsets, theta


def yaw_to_quat(yaw) -> np.ndarray:
    yaw = np.atleast_1d(np.asarray(yaw, dtype=np.float64))
    half = 0.5 * yaw
    q = np.zeros((yaw.size, 4), dtype=np.float64)
    q[:, 0] = np.cos(half)
    q[:, 3] = np.sin(half)
    return q


# ----------------------------------------------------------------------------
#  MJCF generation: Write the Mujoco scenary
# ----------------------------------------------------------------------------

SCENE_PARAMS_TAG = "dandelion_scene_params:"

def scene_params(num_dandelions: int = 10, spawn_z: float = DRONE_SPAWN_Z,
                 mount_radius: float = MOUNT_RADIUS, exclude_sensor_contacts: bool = True,
                 num_nifos: int = MAX_NIFOS, drone_asset: str = DRONE_ASSET,
                 dandelion_asset: str = DANDELION_ASSET,
                 nifo_asset: str = NIFO_ASSET) -> Dict[str, object]:
    """The structural constants a scene XML is built from (asset paths resolved)."""
    nifo_res = _resolve_asset(nifo_asset)
    return {"num_dandelions": int(num_dandelions), "spawn_z": float(spawn_z),
            "mount_radius": float(mount_radius),
            "exclude_sensor_contacts": bool(exclude_sensor_contacts),
            "num_nifos": int(num_nifos),
            "drone_asset": os.path.abspath(drone_asset),
            "dandelion_asset": os.path.abspath(dandelion_asset),
            "nifo_asset": os.path.abspath(nifo_res) if num_nifos > 0 else nifo_res}


def read_scene_params(path: str) -> Optional[Dict[str, object]]:
    """Scene parameters recorded in an XML written by generate_xml, or None."""
    with open(path) as fh:
        head = fh.read(4096)
    i = head.find(SCENE_PARAMS_TAG)
    if i < 0:
        return None
    j = head.find("-->", i)
    try:
        return json.loads(head[i + len(SCENE_PARAMS_TAG):j].strip())
    except ValueError:
        return None

def prepare_shared_xml(path: str = SHARED_XML_PATH, **scene) -> str:
    """(Re)generate the shared scene XML. Call once, before a suite starts."""
    out = generate_xml(out_path=path, **scene_params(**scene))
    print(f"[xml] generated shared scene {out}")
    return out

def generate_xml(num_dandelions: int, out_path: str = SHARED_XML_PATH,
                 drone_asset: str = DRONE_ASSET, dandelion_asset: str = DANDELION_ASSET,
                 spawn_z: float = DRONE_SPAWN_Z, mount_radius: float = MOUNT_RADIUS,
                 exclude_sensor_contacts: bool = True,
                 num_nifos: int = MAX_NIFOS, nifo_asset: str = NIFO_ASSET) -> str:
    nifo_asset = _resolve_asset(nifo_asset)
    required = [("Drone", drone_asset), ("Dandelion", dandelion_asset)]
    if num_nifos > 0:
        required.append(("NIFO", nifo_asset))
    for label, path in required:
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(
                f"Missing required XML asset.\n{label} asset: {path}\n"
                "Set DRONE_ASSET / DANDELION_ASSET / NIFO_ASSET at the top of this file.")
    drone_asset = os.path.abspath(drone_asset)
    dandelion_asset = os.path.abspath(dandelion_asset)
    nifo_asset = os.path.abspath(nifo_asset) if num_nifos > 0 else nifo_asset

    offsets, yaws = mount_layout(num_dandelions, mount_radius)
    quats = yaw_to_quat(yaws)

    bodies, welds, excludes = [], [], []
    for i in range(1, num_dandelions + 1):
        ox, oy, oz = offsets[i - 1]
        qw, qx, qy, qz = quats[i - 1]
        qstr = f"{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}"
        # The wrapper body owns the freejoint; <attach> cannot inject a joint into
        # the sub-model's root. The explicit <inertial> is required because MuJoCo
        # rejects a body carrying DOFs with no mass of its own.
        bodies.append(
            f'    <body name="dandelion_{i}_root" '
            f'pos="{ox:.4f} {oy:.4f} {spawn_z + oz:.4f}" quat="{qstr}">\n'
            '      <inertial pos="0 0 0" mass="1e-9" diaginertia="1e-12 1e-12 1e-12"/>\n'
            f'      <freejoint name="dandelion_{i}_freejoint"/>\n'
            f'      <attach model="dandelion-3D" body="dandelion-3D" prefix="dandelion_{i}_"/>\n'
            '    </body>')
        # relpose = pose of body2 in body1's frame, carrying mount position AND yaw.
        # The MJCF default ("0 0 0 1 0 0 0") is identity and would collapse all
        # sensors onto the drone's body origin.
        welds.append(
            f'    <weld name="dropper_weld_{i}" body1="drone_skydioX2" '
            f'body2="dandelion_{i}_dandelion-3D" '
            f'relpose="{ox:.4f} {oy:.4f} {oz:.4f} {qstr}" '
            'solref="0.01 1" solimp="0.9 0.99 0.001" active="true"/>')
        excludes.append(
            f'    <exclude body1="drone_skydioX2" body2="dandelion_{i}_dandelion-3D"/>')
        if exclude_sensor_contacts:
            for j in range(i + 1, num_dandelions + 1):
                excludes.append(
                    f'    <exclude body1="dandelion_{i}_dandelion-3D" '
                    f'body2="dandelion_{j}_dandelion-3D"/>')

    nifo_bodies = []
    px, py, pz = NIFO_PARK
    for k in range(1, num_nifos + 1):
        nifo_bodies.append(
            f'    <body name="nifo_{k}" mocap="true" pos="{px:.3f} {py:.3f} {pz:.3f}">\n'
            f'      <attach model="nifo" body="nifo_core" prefix="nifo_{k}_"/>\n'
            '    </body>')
        for i in range(1, num_dandelions + 1):
            excludes.append(
                f'    <exclude body1="dandelion_{i}_dandelion-3D" '
                f'body2="nifo_{k}_nifo_core"/>')

    nl = "\n"
    nifo_model = f'    <model name="nifo" file="{nifo_asset}"/>' if num_nifos > 0 else ""
    params = scene_params(num_dandelions, spawn_z, mount_radius, exclude_sensor_contacts,
                          num_nifos, drone_asset, dandelion_asset, nifo_asset)
    xml_content = f"""<!-- {SCENE_PARAMS_TAG} {json.dumps(params)} -->
<mujoco model="RL_Dandelion_Drone_Environment">
  <compiler angle="radian" autolimits="true"/>
  <option gravity="0 0 -9.8" density="1.204" viscosity="1.53e-5" integrator="implicitfast" timestep="0.005"/>
  <visual>
    <headlight ambient="0.45 0.45 0.45"/>
    <map znear="0.01"/>
  </visual>

  <asset>
    <model name="skydioX2" file="{drone_asset}"/>
    <model name="dandelion-3D" file="{dandelion_asset}"/>
{nifo_model}
  </asset>

  <worldbody>
    <light pos="0 0 15" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" rgba="0.3 0.35 0.35 1"/>
    <site name="bullseye" pos="0 0 0.01" size="0.05" rgba="1 0.2 0.2 1"/>

    <body name="drone" pos="0 0 {spawn_z}">
      <attach model="skydioX2" body="skydioX2" prefix="drone_"/>
    </body>

{nl.join(bodies)}

{nl.join(nifo_bodies)}
  </worldbody>

  <equality>
{nl.join(welds)}
  </equality>

  <contact>
{nl.join(excludes)}
  </contact>
</mujoco>
"""
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = f"{out_path}.tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write(xml_content)
    os.replace(tmp, out_path)        
    return out_path


# ----------------------------------------------------------------------------
# 2. Different types of landing position metrics. Default is Bullseye
# ----------------------------------------------------------------------------

class DispersionMetric:
    name = "base"
    default_coeff = 100.0

    def __call__(self, final_xy: np.ndarray) -> Tuple[float, Dict[str, float]]:
        raise NotImplementedError

    def success(self, components: Dict[str, float], radius: float) -> bool:
        return False

    def __repr__(self) -> str:
        return f"<{self.name} metric, default_coeff={self.default_coeff}>"


class BullseyeMetric(DispersionMetric):
    """STEP 1. Mean Euclidean distance from target to each landing point.

    Mean-of-distances, not distance-of-centroid: a ring of sensors at radius 1 has
    its centroid exactly on the bullseye, and that must not score as a hit.
    """

    name = "bullseye"
    default_coeff = 10.0

    def __init__(self, target=(0.0, 0.0), tolerance: float = 0.0):
        self.target = np.asarray(target, dtype=np.float64).reshape(2)
        self.tolerance = float(tolerance)

    def __call__(self, final_xy: np.ndarray) -> Tuple[float, Dict[str, float]]:
        P = np.asarray(final_xy, dtype=np.float64).reshape(-1, 2)
        if P.shape[0] == 0:
            return 0.0, {}
        d = np.linalg.norm(P - self.target, axis=1)
        centroid = P.mean(axis=0)
        return max(0.0, float(d.mean()) - self.tolerance), {
            "mean_dist": float(d.mean()),
            "centroid_dist": float(np.linalg.norm(centroid - self.target)),
            "spread": float(np.mean(np.linalg.norm(P - centroid, axis=1))),
        }

    def success(self, components: Dict[str, float], radius: float) -> bool:
        return float(components.get("mean_dist", np.inf)) <= radius

class MarginalWassersteinMetric(DispersionMetric):
    """STEP 2 (not used yet). Sum of the 1D W1 distances of the X and Y marginals."""

    name = "marginal"
    default_coeff = 50.0

    def __init__(self, target_min: float = -1.0, target_max: float = 1.0):
        self.target_min = float(target_min)
        self.target_max = float(target_max)

    def __call__(self, final_xy: np.ndarray) -> Tuple[float, Dict[str, float]]:
        P = np.asarray(final_xy, dtype=np.float64).reshape(-1, 2)
        n = P.shape[0]
        if n == 0:
            return 0.0, {}
        target = np.linspace(self.target_min, self.target_max, n)
        wd_x = float(np.mean(np.abs(np.sort(P[:, 0]) - target)))
        wd_y = float(np.mean(np.abs(np.sort(P[:, 1]) - target)))
        centroid = P.mean(axis=0)
        return wd_x + wd_y, {
            "wd_x": wd_x, "wd_y": wd_y,
            "mean_dist": float(np.mean(np.linalg.norm(P, axis=1))),
            "centroid_dist": float(np.linalg.norm(centroid)),
        }

    def success(self, components: Dict[str, float], radius: float) -> bool:
        return (components.get("wd_x", np.inf) + components.get("wd_y", np.inf)) <= radius

class QuadrantCumulativeMetric(DispersionMetric):
    """The original document metric. Direction-dependent and piecewise constant."""

    name = "quadrant"
    default_coeff = 100.0
    _P_DESIRED = np.full(4, 0.25)
    _CUMSUM_DESIRED = np.cumsum(np.full(4, 0.25))

    def __call__(self, final_xy: np.ndarray) -> Tuple[float, Dict[str, float]]:
        P = np.asarray(final_xy, dtype=np.float64).reshape(-1, 2)
        n = P.shape[0]
        if n == 0:
            return 0.0, {}
        x, y = P[:, 0], P[:, 1]
        inside = (np.abs(x) <= 1.0) & (np.abs(y) <= 1.0)
        q = np.where(x >= 0.0, np.where(y >= 0.0, 0, 3), np.where(y >= 0.0, 1, 2))
        p_actual = np.bincount(q[inside], minlength=4).astype(np.float64) / n
        value = float(np.sum(np.abs(np.cumsum(p_actual) - self._CUMSUM_DESIRED)
                             * np.abs(p_actual - self._P_DESIRED)))
        return value, {"in_box_frac": float(inside.mean()),
                       "mean_dist": float(np.mean(np.linalg.norm(P, axis=1)))}

METRICS: Dict[str, DispersionMetric] = {
    "bullseye": BullseyeMetric(),
    "marginal": MarginalWassersteinMetric(),
    "quadrant": QuadrantCumulativeMetric(),
}

def resolve_metric(metric) -> DispersionMetric:
    if isinstance(metric, DispersionMetric):
        return metric
    if metric in METRICS:
        return METRICS[metric]
    raise ValueError(f"unknown metric {metric!r}; choose from {sorted(METRICS)}")

def document_wasserstein_distance(final_xy_positions: np.ndarray) -> float:
    return METRICS["quadrant"](final_xy_positions)[0]

def calculate_marginal_wasserstein_distance(final_xy_positions, target_min=-1.0,
                                            target_max=1.0):
    total, parts = MarginalWassersteinMetric(target_min, target_max)(final_xy_positions)
    return total, parts["wd_x"], parts["wd_y"]


# ----------------------------------------------------------------------------
#  NIFO kinematics : Try to intercep UAV original linear path from spawn to bullseye. (NO CHASING)
# ----------------------------------------------------------------------------

class NIFOBehavior:
    name = "base"

    def reset(self, env: "DandelionEnv", rng: np.random.Generator,
              drone_pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def step(self, pos: np.ndarray, vel: np.ndarray, dt: float,
             env: "DandelionEnv") -> Tuple[np.ndarray, np.ndarray]:
        return pos, vel

    def __repr__(self) -> str:
        return f"<{self.name} NIFO>"


def corridor_point(drone_pos: np.ndarray, rng: np.random.Generator,
                   frac: Tuple[float, float] = (0.35, 0.65),
                   z: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """A point a fraction f of the way (in xy) from the drone to the bullseye
    (the origin), i.e. squarely on the straight-line path.

    z pins the point's altitude; callers pass env.spawn_z, the centre of the
    altitude corridor, so the NIFO sits at 10.0 m whatever the drone's spawn
    noise. z=None keeps the drone's own altitude.
    """
    f = float(rng.uniform(*frac))
    p = np.asarray(drone_pos, dtype=np.float64).copy()
    p[:2] *= (1.0 - f)
    if z is not None:
        p[2] = float(z)
    return p, f


def _reflect(pos: np.ndarray, vel: np.ndarray, lo: np.ndarray,
             hi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """NIFO is able to bounce in the walls.
    """
    pos = pos.copy()
    vel = vel.copy()
    over = pos > hi
    pos[over] = 2.0 * hi[over] - pos[over]
    vel[over] = -np.abs(vel[over])
    under = pos < lo
    pos[under] = 2.0 * lo[under] - pos[under]
    vel[under] = np.abs(vel[under])
    return np.clip(pos, lo, hi), vel


class StaticNIFO(NIFOBehavior):
    """Hovers in place: position=(x, y, z) pins it to a fixed point.
    """

    name = "static"

    def __init__(self, position: Optional[Sequence[float]] = None,
                 path_frac: Tuple[float, float] = (0.35, 0.65)):
        self.position = (None if position is None
                         else np.asarray(position, dtype=np.float64).reshape(3))
        self.path_frac = (float(path_frac[0]), float(path_frac[1]))

    def reset(self, env, rng, drone_pos):
        if self.position is not None:
            p = self.position.copy()
        else:
            p, _ = corridor_point(drone_pos, rng, self.path_frac, z=env.spawn_z)
        return p, np.zeros(3)

    def __repr__(self) -> str:
        where = "path" if self.position is None else np.array2string(self.position, precision=2)
        return f"<static NIFO @ {where}>"


class BouncingNIFO(NIFOBehavior):
    """Constant speed along a straight line, bouncing off the arena wall. This is the bouncing NIFO
    """

    name = "bounce"

    def __init__(self, speed: float = 1.5, direction: Optional[Sequence[float]] = None,
                 start: Union[str, Sequence[float]] = "intercept",
                 path_frac: Tuple[float, float] = (0.35, 0.65)):
        self.speed = float(speed)
        if self.speed < 0.0:
            raise ValueError("BouncingNIFO speed must be >= 0")
        if direction is None:
            self.direction = None
        else:
            d = np.asarray(direction, dtype=np.float64).reshape(3)
            n = float(np.linalg.norm(d))
            if n < 1e-9:
                raise ValueError("BouncingNIFO direction must be non-zero")
            self.direction = d / n
        if isinstance(start, str):
            if start not in ("intercept", "arena"):
                raise ValueError(f"BouncingNIFO start must be (x,y,z), 'intercept' or "
                                 f"'arena', got {start!r}")
            self.start: Union[str, np.ndarray] = start
        else:
            self.start = np.asarray(start, dtype=np.float64).reshape(3)
        self.path_frac = (float(path_frac[0]), float(path_frac[1]))

    def _heading(self, rng: np.random.Generator) -> np.ndarray:
        if self.direction is not None:
            return self.direction.copy()
        a = float(rng.uniform(-np.pi, np.pi))
        return np.array([np.cos(a), np.sin(a), 0.0])

    def reset(self, env, rng, drone_pos):
        lo, hi = env.nifo_box
        vel = self.speed * self._heading(rng)
        if isinstance(self.start, np.ndarray):
            pos = self.start.copy()
        elif self.start == "arena":
            pos = np.array([rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1]),
                            env.spawn_z])
        else:
            meet, f = corridor_point(drone_pos, rng, self.path_frac, z=env.spawn_z)
            t_meet = f * float(np.linalg.norm(drone_pos[:2])) / max(env.cruise_speed, 1e-6)
            t_meet = self._back_off(meet - drone_pos, vel, t_meet,
                                    env.r_sum + env.nifo_spawn_clearance + 0.05)
            pos = meet - vel * t_meet
        return np.clip(pos, lo, hi), vel

    @staticmethod
    def _back_off(q: np.ndarray, w: np.ndarray, t_meet: float, need: float) -> float:
        """Shift the NIFO's lead time so it does not START on top of the drone.
        """
        w2 = float(w @ w)
        if w2 < 1e-12 or float(np.linalg.norm(q - w * t_meet)) >= need:
            return t_meet
        qw = float(q @ w)
        disc = qw * qw - w2 * (float(q @ q) - need * need)
        if disc <= 0.0:                      # never inside the ball; cannot happen here
            return t_meet
        r = float(np.sqrt(disc))
        t_lo, t_hi = (qw - r) / w2, (qw + r) / w2
        cands = [t for t in (t_lo, t_hi) if t >= 0.0]
        return min(cands, key=lambda t: abs(t - t_meet)) if cands else t_meet

    def step(self, pos, vel, dt, env):
        lo, hi = env.nifo_box
        return _reflect(pos + vel * dt, vel, lo, hi)

    def __repr__(self) -> str:
        head = "rand-xy" if self.direction is None else np.array2string(self.direction, precision=2)
        start = self.start if isinstance(self.start, str) else np.array2string(self.start, precision=2)
        return f"<bounce NIFO {self.speed:g} m/s, heading {head}, start {start}>"


DEFAULT_NIFO_SPECS: Tuple[str, ...] = ("bounce:1.5",)


def parse_nifo_spec(spec: str) -> Optional[NIFOBehavior]:
    """CLI grammar. Fields are separated by ':', vector components by ','.

        none                                      no NIFO in this slot
        static                                    on the spawn->target line, each episode
        static:X,Y,Z                              pinned at (X, Y, Z)
        bounce[:SPEED[:HEADING[:START]]]
            HEADING = DX,DY,DZ | rand             rand (default) = random horizontal
            START   = X,Y,Z | intercept | arena   default intercept

    Examples:  static:0,4,10   bounce:2   bounce:2:1,0,0:0,-8,10   bounce:1.5:rand:arena
    """
    s = spec.strip().lower()
    parts = s.split(":")
    kind = parts[0]

    def vec(txt: str, what: str) -> List[float]:
        try:
            v = [float(t) for t in txt.split(",")]
        except ValueError:
            v = []
        if len(v) != 3:
            raise ValueError(f"NIFO spec {spec!r}: {what} must be three numbers X,Y,Z, "
                             f"got {txt!r}")
        return v

    if kind in ("", "none", "off"):
        return None
    if kind == "static":
        if len(parts) > 2:
            raise ValueError(f"NIFO spec {spec!r}: use 'static' or 'static:X,Y,Z'")
        return StaticNIFO(vec(parts[1], "position") if len(parts) == 2 else None)
    if kind == "bounce":
        if len(parts) > 4:
            raise ValueError(f"NIFO spec {spec!r}: too many fields")
        try:
            speed = float(parts[1]) if len(parts) > 1 and parts[1] else 1.5
        except ValueError:
            raise ValueError(f"NIFO spec {spec!r}: speed must be a number") from None
        heading = None
        if len(parts) > 2 and parts[2] not in ("", "rand", "random"):
            heading = vec(parts[2], "heading")
        start: Union[str, List[float]] = "intercept"
        if len(parts) > 3 and parts[3]:
            start = parts[3] if parts[3] in ("intercept", "arena") else vec(parts[3], "start")
        return BouncingNIFO(speed, heading, start)
    raise ValueError(f"NIFO spec {spec!r}: unknown kind {kind!r}; use none | static | bounce")


def resolve_nifos(nifos) -> List[NIFOBehavior]:
    """Accepts None (defaults), a spec string, a NIFOBehavior, or a list of either."""
    if nifos is None:
        nifos = DEFAULT_NIFO_SPECS
    if isinstance(nifos, (str, NIFOBehavior)):
        nifos = [nifos]
    out: List[NIFOBehavior] = []
    for n in nifos:
        b = parse_nifo_spec(n) if isinstance(n, str) else n
        if b is None:
            continue
        if not isinstance(b, NIFOBehavior):
            raise TypeError(f"expected a NIFOBehavior or spec string, got {type(b).__name__}")
        out.append(b)
    if len(out) > MAX_NIFOS:
        raise ValueError(f"{len(out)} NIFOs requested but MAX_NIFOS = {MAX_NIFOS}. Raise "
                         "MAX_NIFOS at the top of the file (this widens the observation).")
    return out


def swept_min_distance(rel0: np.ndarray, rel1: np.ndarray) -> np.ndarray:
    """Closest approach over one step, per NIFO.
    """
    seg = rel1 - rel0
    l2 = np.einsum("ij,ij->i", seg, seg)
    t = np.clip(-np.einsum("ij,ij->i", rel0, seg) / np.maximum(l2, 1e-12), 0.0, 1.0)
    return np.linalg.norm(rel0 + t[:, None] * seg, axis=1)


# ----------------------------------------------------------------------------
# 3. Environment
# ----------------------------------------------------------------------------

class DandelionEnv(gym.Env):
    """Spawn on a ring, fly to the bullseye past the NIFOs, release once. Sparse reward.

    Observation (7 + 6 * MAX_NIFOS,) = (13,) with MAX_NIFOS = 1. Planar: the
    altitude is held at spawn_z onboard, so z and v_z are not observed.
        [0:2]   drone position (x, y)
        [2:4]   drone linear velocity (vx, vy)
        [4]     d_carried (1 while the payload is attached)
        [5]     time_left: fraction of the horizon remaining, in [0, 1]
        [6]     dist_xy: horizontal distance to the target
        [7:]    NIFO block, NIFO_FEAT = 6 per slot, nearest first:
                present, position (dx, dy), velocity (dvx, dvy), clearance.
                Position/velocity are NIFO-minus-drone by default
                (nifo_obs_frame="relative") or world-frame ("world");
                clearance is the 3D surface gap used by the collision test.

        Index 5 is load-bearing. The episode has a hard horizon and a terminal
        penalty attached to running out of it, so the value of a state genuinely
        depends on how much time is left. Without it V(s) is aliased across early
        and late visits to the same point, and that error lands directly in every
        advantage.

        Relative NIFO coordinates are the default because the spawn curriculum
        keeps moving where the drone flies. In world coordinates "a NIFO 1 m to
        my left" is a different input at every point of the arena and has to be
        re-learned as the ring widens; relative to the drone it is one input.

    Action (3,)
        [0:2]  horizontal acceleration command (a_x, a_y) in [-1, 1]^2, scaled
               by max_accel
        [2]    release gate; > 0 releases. Sampled as a Bernoulli by the policy.
        The z motor is driven by the onboard altitude hold: gravity compensation
        plus PD feedback on (z - spawn_z, v_z), gains alt_kp / alt_kd.

    Rewards: 
        per step : -c_time                                     (default 0.0)
                   -c_v * max(0, |v| - v_max)                  (flight-envelope guard)
                   -c_prox * sum_k max(0, 1 - clear_k / safety_margin)^2
                                                               (NIFO proximity guard)
                   +c_progress * (rho_t - rho_{t+1})           (progress shaping,
                                                                default 0.0 = off)
        terminal : -w_coeff * metric(landing positions)
                   -collision_penalty       if the drone hit a NIFO
                   -forced_release_penalty  if the drop had to be forced otherwise

        rho_t / rho_{t+1} are the drone's horizontal distance to the bullseye. With
        c_progress = 0 the term is never added, so the reward is the sparse setup. 
        Over an episode the term telescopes to
        R_prog = c_progress * (rho_0 - rho_T): potential-based shaping with
        Phi(s) = -c_progress * rho (gamma = 1). The terminal potential is not
        zeroed, so it also pays c_progress per metre for ending close to the target.

    A NIFO collision ends the episode. If the payload is still on board it is
    released at the crash point and scored like any other landing, so a crash is
    always dominated by dropping at the same place one step earlier.

    With c_progress = 0 there is no distance shaping: the only term that points
    at the bullseye is the terminal metric; the NIFO terms point only away from
    NIFOs. info["progress_reward"] reports the shaping term of each step so the
    unshaped task return can always be recovered.
    """

    metadata = {"render_modes": ["human"], "render_fps": 40}

    def __init__(
        self,
        num_dandelions: int = 10,
        frame_skip: int = 5,
        max_episode_steps: int = 550,#200,
        max_accel: float = 5.0,
        v_max: float = 3.0,
        c_v: float = 0.1,
        c_time: float = 0.0,
        c_progress: float = 0.0,
        metric="bullseye",
        w_coeff: Optional[float] = None,
        forced_release_penalty: float = 5.0,#10.0,#15.0
        spawn_ring: Tuple[float, float] = FULL_SPAWN_RING,
        spawn_z: float = DRONE_SPAWN_Z,
        spawn_z_noise: float = SPAWN_Z_NOISE,
        min_release_altitude: float = 0.0,
        descent_timeout: float = 60.0,
        mount_radius: float = MOUNT_RADIUS,
        randomize_mount_yaw: bool = False,
        exclude_sensor_contacts: bool = True,
        xy_bound: float = 25.0,
        altitude_band: float = ALTITUDE_BAND,
        alt_kp: float = ALT_HOLD_KP,
        alt_kd: float = ALT_HOLD_KD,
        nifos=None,
        drone_radius: float = DRONE_RADIUS,
        collision_penalty: float = 25.0,#50.0,#150.0
        c_prox: float = 0.1,
        safety_margin: float = 1.0,
        nifo_spawn_clearance: float = 1.0,
        nifo_z_limits: Optional[Tuple[float, float]] = None,
        nifo_obs_frame: str = "relative",
        nifo_physical_contact: bool = False,
        render_mode: Optional[str] = None,
        xml_path: str = SHARED_XML_PATH,
        reuse_xml: bool = False,
    ):
        super().__init__()
        _require_mujoco_version()

        self.num_dandelions = int(num_dandelions)
        self.spawn_z = float(spawn_z)
        self.spawn_z_noise = float(spawn_z_noise)
        self.spawn_ring = (float(spawn_ring[0]), float(spawn_ring[1]))
        self.full_spawn_ring = self.spawn_ring
        self.mount_radius = float(mount_radius)
        self.randomize_mount_yaw = bool(randomize_mount_yaw)
        self.min_release_altitude = float(min_release_altitude)
        self.descent_timeout = float(descent_timeout)

        want_scene = scene_params(self.num_dandelions, spawn_z=self.spawn_z,
                                  mount_radius=self.mount_radius,
                                  exclude_sensor_contacts=exclude_sensor_contacts,
                                  num_nifos=MAX_NIFOS)
        if reuse_xml:
            # Read-only: a run inside a suite never writes the shared scene.
            path = os.path.abspath(xml_path)
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"reuse_xml=True but the shared scene XML does not exist: {path}\n"
                    "Generate it first with prepare_shared_xml() (run_experiments() "
                    "does this automatically), or pass reuse_xml=False.")
            have_scene = read_scene_params(path)
            if have_scene != want_scene:
                diff = sorted(k for k in set(want_scene) | set(have_scene or {})
                              if (have_scene or {}).get(k) != want_scene.get(k))
                raise ValueError(
                    f"shared scene XML {path} was built for a different scene "
                    f"(mismatched: {diff or 'no scene header'}). Regenerate it with "
                    "prepare_shared_xml() or pass reuse_xml=False.")
        else:
            path = generate_xml(out_path=xml_path, **want_scene)
        self.xml_path = path
        self.model = mujoco.MjModel.from_xml_path(path)
        self.data = mujoco.MjData(self.model)
        if not hasattr(self.data, "eq_active"):
            raise RuntimeError("mjData.eq_active not found - requires mujoco >= 3.0.")

        self.frame_skip = int(frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.dt = self.model.opt.timestep * self.frame_skip

        self.metric = resolve_metric(metric)
        self.w_coeff = float(self.metric.default_coeff if w_coeff is None else w_coeff)
        self.forced_release_penalty = float(forced_release_penalty)
        self.max_accel = float(max_accel)
        self.v_max = float(v_max)
        self.cruise_speed = 0.9 * self.v_max
        self.c_v = float(c_v)
        self.c_time = float(c_time)
        self.c_progress = float(c_progress)
        if self.c_progress < 0.0:
            raise ValueError("c_progress must be >= 0")
        self.xy_bound = float(xy_bound)
        self.altitude_band = float(altitude_band)
        if not 0.0 <= self.spawn_z_noise < self.altitude_band:
            raise ValueError(f"spawn_z_noise ({self.spawn_z_noise:g}) must be in "
                             f"[0, altitude_band = {self.altitude_band:g}) or the drone "
                             "can spawn outside the altitude corridor")
        self.z_min = self.spawn_z - self.altitude_band
        self.z_max = self.spawn_z + self.altitude_band
        # Onboard altitude hold (owns the z motor; the agent never commands it).
        self.alt_kp = float(alt_kp)
        self.alt_kd = float(alt_kd)
        if self.alt_kp <= 0.0 or self.alt_kd <= 0.0:
            raise ValueError("alt_kp and alt_kd must be > 0")
        self._gravity = float(-self.model.opt.gravity[2])

        def _id(objtype, name: str, what: str) -> int:
            i = mujoco.mj_name2id(self.model, objtype, name)
            if i < 0:
                raise ValueError(f"{what} '{name}' not found in the compiled model.")
            return i

        weld_ids, leaf_ids, root_ids, jnt_ids = [], [], [], []
        for i in range(1, self.num_dandelions + 1):
            weld_ids.append(_id(mujoco.mjtObj.mjOBJ_EQUALITY, f"dropper_weld_{i}", "weld"))
            jnt_ids.append(_id(mujoco.mjtObj.mjOBJ_JOINT, f"dandelion_{i}_freejoint", "joint"))
            leaf_ids.append(_id(mujoco.mjtObj.mjOBJ_BODY, f"dandelion_{i}_dandelion-3D", "body"))
            root_ids.append(_id(mujoco.mjtObj.mjOBJ_BODY, f"dandelion_{i}_root", "body"))

        self.weld_ids_np = np.asarray(weld_ids, dtype=np.int32)
        self.body_ids_np = np.asarray(leaf_ids, dtype=np.int32)
        self.root_ids_np = np.asarray(root_ids, dtype=np.int32)

        jnt_ids = np.asarray(jnt_ids, dtype=np.int32)
        self.dand_qpos_idx = (self.model.jnt_qposadr[jnt_ids][:, None] + np.arange(7)[None, :])
        self.dand_qvel_idx = (self.model.jnt_dofadr[jnt_ids][:, None] + np.arange(6)[None, :])

        drone_jnts = np.asarray(
            [_id(mujoco.mjtObj.mjOBJ_JOINT, f"drone_slide_{a}", "joint") for a in "xyz"],
            dtype=np.int32)
        self.drone_qpos_adr = self.model.jnt_qposadr[drone_jnts]
        self.drone_qvel_adr = self.model.jnt_dofadr[drone_jnts]
        self.drone_body_id = _id(mujoco.mjtObj.mjOBJ_BODY, "drone_skydioX2", "body")

        self.act_ids = np.asarray(
            [_id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"drone_thrust_{a}", "actuator") for a in "xyz"],
            dtype=np.int32)
        self._validate_actuators()
        self.act_gear = np.asarray(self.model.actuator_gear[self.act_ids, 0], dtype=np.float64)
        if np.any(np.abs(self.act_gear) < 1e-12):
            raise RuntimeError("drone_thrust_* actuators have zero gear.")
        self.act_ctrlrange = np.asarray(self.model.actuator_ctrlrange[self.act_ids],
                                        dtype=np.float64)
        self.ctrl_saturated = False

        self.drone_mass = float(self.model.body_subtreemass[
            _id(mujoco.mjtObj.mjOBJ_BODY, "drone", "body")])
        self.payload_mass = float(np.sum(self.model.body_subtreemass[self.root_ids_np]))

        self.mount_offsets, self.mount_yaws = mount_layout(self.num_dandelions,
                                                           self.mount_radius)
        self._relpose_col = self._locate_relpose_columns()

        # -- NIFO slots -------------------------------------------------------
        if nifo_obs_frame not in ("relative", "world"):
            raise ValueError("nifo_obs_frame must be 'relative' or 'world'")
        self.nifo_obs_frame = nifo_obs_frame
        self.nifo_behaviors: List[NIFOBehavior] = resolve_nifos(nifos)
        self.nifos_enabled = True
        self.nifo_physical_contact = bool(nifo_physical_contact)
        self.collision_penalty = float(collision_penalty)
        self.c_prox = float(c_prox)
        self.safety_margin = float(safety_margin)
        self.nifo_spawn_clearance = float(nifo_spawn_clearance)

        self.nifo_mocap_ids = np.zeros(MAX_NIFOS, dtype=np.int32)
        self._nifo_geoms: List[np.ndarray] = []
        radii = []
        for k in range(1, MAX_NIFOS + 1):
            wrap = _id(mujoco.mjtObj.mjOBJ_BODY, f"nifo_{k}", "body")
            core = _id(mujoco.mjtObj.mjOBJ_BODY, f"nifo_{k}_nifo_core", "body")
            mid = int(self.model.body_mocapid[wrap])
            if mid < 0:
                raise RuntimeError(f"body 'nifo_{k}' is not a mocap body.")
            self.nifo_mocap_ids[k - 1] = mid
            geoms = np.flatnonzero(self.model.geom_bodyid == core).astype(np.int32)
            if geoms.size == 0:
                raise RuntimeError("nifo.xml: body 'nifo_core' has no geoms.")
            # Radius = bounding radius of the colliding geoms, so a future visual
            # mesh with contype=conaffinity=0 does not inflate the hitbox.
            coll = geoms[(self.model.geom_contype[geoms]
                          | self.model.geom_conaffinity[geoms]) != 0]
            radii.append(float(np.max(self.model.geom_rbound[coll if coll.size else geoms])))
            self._nifo_geoms.append(geoms)
        self._nifo_contype0 = [self.model.geom_contype[g].copy() for g in self._nifo_geoms]
        self._nifo_conaff0 = [self.model.geom_conaffinity[g].copy() for g in self._nifo_geoms]
        self.nifo_radius = max(radii) if radii else NIFO_RADIUS
        if radii and abs(self.nifo_radius - NIFO_RADIUS) > 1e-6:
            print(f"[warn] nifo.xml radius {self.nifo_radius:g} m differs from "
                  f"NIFO_RADIUS {NIFO_RADIUS:g} m; using the value from the asset.")
        self.drone_radius = float(drone_radius)
        self.r_sum = self.drone_radius + self.nifo_radius

        # NIFO walls default to the drone's altitude corridor, which contains
        # spawn_z (where path/intercept/arena NIFOs are placed).
        zlo, zhi = (nifo_z_limits if nifo_z_limits is not None
                    else (self.z_min, self.z_max))
        if not zlo <= self.spawn_z <= zhi:
            raise ValueError(f"nifo_z_limits {(zlo, zhi)} must contain spawn_z "
                             f"{self.spawn_z:g}")
        self.nifo_box = (np.array([-self.xy_bound, -self.xy_bound, float(zlo)]),
                         np.array([self.xy_bound, self.xy_bound, float(zhi)]))
        self.nifo_pos = np.tile(NIFO_PARK, (MAX_NIFOS, 1)).astype(np.float64)
        self.nifo_vel = np.zeros((MAX_NIFOS, 3), dtype=np.float64)
        self._nifo_feat = np.zeros((MAX_NIFOS, NIFO_FEAT), dtype=np.float32)
        # Slots flying THIS episode. Normally the first n_enabled_nifos; a slot
        # is parked for one episode only if no spawn clear of it could be drawn.
        self._live_idx = np.zeros(0, dtype=np.int64)
        self._sync_nifo_contacts()
        self._max_spawn_tries = 50
        self.nifo_spawn_parks = 0

        mujoco.mj_forward(self.model, self.data)
        self._drone_home = self.data.xpos[self.drone_body_id].copy()

        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,),
                                            dtype=np.float32)

        self.d_carried = 1.0
        self.step_count = 0
        self.drop_step = -1
        self.spawn_xy = np.zeros(2)
        self.release_xy = np.full(2, np.nan)
        self._obs_buf = np.zeros(OBS_DIM, dtype=np.float32)
        self._ctrl_buf = np.zeros(N_MOTORS, dtype=np.float64)   # x, y, z motors

        self.render_mode = render_mode
        self._viewer = None

    # -- curriculum triggers -----------------------------------------------------
    def set_spawn_ring(self, lo: float, hi: float) -> None:
        """Change the initial-state distribution. Takes effect on next reset().

        This moves where episodes start, not what they are worth. The reward
        function is untouched, so nothing here counts as shaping.
        """
        self.spawn_ring = (float(lo), float(hi))

    def set_nifos_enabled(self, enabled: bool) -> None:
        """Switch every NIFO on or off. Takes effect on next reset()."""
        self.nifos_enabled = bool(enabled)

    def set_nifos(self, nifos) -> None:
        """Swap the NIFO behaviours (e.g. faster NIFOs later in training).
        Takes effect on next reset()."""
        self.nifo_behaviors = resolve_nifos(nifos)

    @property
    def n_enabled_nifos(self) -> int:
        """NIFOs that will be drawn at the next reset()."""
        return len(self.nifo_behaviors) if self.nifos_enabled else 0

    @property
    def n_live_nifos(self) -> int:
        """NIFOs flying in the current episode."""
        return int(self._live_idx.size)

    def live_nifos(self) -> Tuple[np.ndarray, np.ndarray]:
        """(positions, velocities) of the live NIFOs, shape (n, 3) each."""
        i = self._live_idx
        return self.nifo_pos[i].copy(), self.nifo_vel[i].copy()

    def _sync_nifo_contacts(self) -> None:
        """Parked slots never collide. Live slots collide physically only if
        nifo_physical_contact is set; otherwise a NIFO is a pure kinematic
        obstacle and the collision is the analytic event in step()."""
        live = set(self._live_idx.tolist())
        for k, g in enumerate(self._nifo_geoms):
            on = self.nifo_physical_contact and k in live
            self.model.geom_contype[g] = self._nifo_contype0[k] if on else 0
            self.model.geom_conaffinity[g] = self._nifo_conaff0[k] if on else 0

    def _locate_relpose_columns(self) -> Optional[int]:
        """Find relpose inside mjModel.eq_data by matching what generate_xml wrote."""
        if not self.randomize_mount_yaw:
            return None
        expected = np.concatenate([self.mount_offsets[0],
                                   yaw_to_quat(self.mount_yaws[:1])[0]])
        row = np.asarray(self.model.eq_data[self.weld_ids_np[0]], dtype=np.float64)
        for j in range(0, row.size - 6):
            if np.allclose(row[j:j + 7], expected, atol=1e-4):
                return j
        print("[warn] could not locate relpose in mjModel.eq_data; disabling "
              "randomize_mount_yaw.")
        self.randomize_mount_yaw = False
        return None

    def _validate_actuators(self) -> None:
        for a, axis in zip(self.act_ids, "xyz"):
            if int(self.model.actuator_biastype[a]) != int(mujoco.mjtBias.mjBIAS_NONE):
                raise RuntimeError(
                    f"Actuator 'drone_thrust_{axis}' is not a force motor. It looks "
                    "like a <position>/<velocity> servo, which reads ctrl as a "
                    "setpoint. Replace the <actuator> block in skydioX2.xml with "
                    '<motor name="thrust_x" joint="slide_x" gear="1" ctrlrange="-200 200"/> etc.')
        if self.model.nu != 3:
            print(f"[warn] nu={self.model.nu}; this env drives only drone_thrust_x/y/z.")

    # -- observation ----------------------------------------------------------
    def _nifo_obs(self, pos_d: np.ndarray, vel_d: np.ndarray) -> np.ndarray:
        """Planar NIFO features. pos_d / vel_d are the drone's 3D state; the
        clearance (and the nearest-first ordering) use the full 3D distance,
        exactly as the collision test does, while only the horizontal (x, y)
        components of position and velocity enter the observation."""
        f = self._nifo_feat
        f[:] = 0.0
        f[:, NF_CLEAR] = 1.0
        i = self._live_idx
        n = i.size
        if n:
            rel_p = self.nifo_pos[i] - pos_d
            clear = np.linalg.norm(rel_p, axis=1) - self.r_sum
            order = np.argsort(clear, kind="stable")
            if self.nifo_obs_frame == "relative":
                p, v = rel_p[:, :2], (self.nifo_vel[i] - vel_d)[:, :2]
            else:
                p, v = self.nifo_pos[i][:, :2], self.nifo_vel[i][:, :2]
            f[:n, NF_PRESENT] = 1.0
            f[:n, NF_POS] = p[order] / NIFO_POS_SCALE
            f[:n, NF_VEL] = v[order] / NIFO_VEL_SCALE
            f[:n, NF_CLEAR] = np.clip(clear[order], 0.0, NIFO_CLEAR_CAP) / NIFO_CLEAR_CAP
        return f.reshape(-1)

    def _get_obs(self) -> np.ndarray:
        pos = self.data.xpos[self.drone_body_id]           # 3D
        vel = self.data.qvel[self.drone_qvel_adr]          # 3D (slide x, y, z)
        self._obs_buf[OBS_POS] = pos[:2]                   # planar: x, y
        self._obs_buf[OBS_VEL] = vel[:2]                   # planar: vx, vy
        self._obs_buf[OBS_CARRIED] = self.d_carried
        self._obs_buf[OBS_TIME_LEFT] = 1.0 - self.step_count / self.max_episode_steps
        self._obs_buf[OBS_DIST_XY] = float(np.linalg.norm(pos[:2]))
        self._obs_buf[OBS_NIFO] = self._nifo_obs(pos, vel)
        return self._obs_buf.copy()

    # -- NIFO state -----------------------------------------------------------
    def _reset_nifos(self, drone_pos: np.ndarray) -> np.ndarray:
        """Draw every enabled NIFO's initial state; return each one's clearance
        to the drone at drone_pos (surface to surface)."""
        self.nifo_pos[:] = NIFO_PARK
        self.nifo_vel[:] = 0.0
        n = self.n_enabled_nifos
        for k in range(n):
            p, v = self.nifo_behaviors[k].reset(self, self.np_random, drone_pos)
            self.nifo_pos[k] = p
            self.nifo_vel[k] = v
        return np.linalg.norm(self.nifo_pos[:n] - drone_pos, axis=1) - self.r_sum

    def _advance_nifos(self) -> None:
        for k in self._live_idx:
            p, v = self.nifo_behaviors[k].step(self.nifo_pos[k].copy(),
                                               self.nifo_vel[k].copy(), self.dt, self)
            self.nifo_pos[k] = p
            self.nifo_vel[k] = v
        self.data.mocap_pos[self.nifo_mocap_ids] = self.nifo_pos

    def _proximity_cost(self, clear: np.ndarray) -> float:
        if self.safety_margin <= 0.0 or clear.size == 0:
            return 0.0
        return float(np.sum(np.clip(1.0 - clear / self.safety_margin, 0.0, 1.0) ** 2))

    # -- reset ---------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.eq_active[:] = 1

        # Redraw the drone spawn together with the NIFOs until no NIFO starts
        # inside nifo_spawn_clearance
        for _ in range(self._max_spawn_tries):
            angle = self.np_random.uniform(-np.pi, np.pi)
            radius = self.np_random.uniform(*self.spawn_ring)
            offset = np.array([radius * np.cos(angle), radius * np.sin(angle),
                               self.np_random.uniform(-self.spawn_z_noise,
                                                      self.spawn_z_noise)])
            clear = self._reset_nifos(self._drone_home + offset)
            if np.all(clear >= self.nifo_spawn_clearance):
                break
        live = np.arange(clear.size)
        bad = live[clear < self.nifo_spawn_clearance]
        if bad.size:
            # No clear start exists for this configuration (e.g. a path-placed
            # static NIFO on a ring so small the path is shorter than the
            # clearance). Park only the offending NIFOs, for this episode only:
            # they read as absent (present = 0), which is the truth.
            self.nifo_pos[bad] = NIFO_PARK
            self.nifo_vel[bad] = 0.0
            live = np.setdiff1d(live, bad)
            if self.nifo_spawn_parks == 0:
                print(f"[warn] no NIFO-clear spawn in {self._max_spawn_tries} tries at ring "
                      f"{self.spawn_ring[0]:.1f}-{self.spawn_ring[1]:.1f} m; parking NIFO "
                      f"slot(s) {bad.tolist()} for such episodes (counted in "
                      "env.nifo_spawn_parks).")
            self.nifo_spawn_parks += 1
        self._live_idx = live
        self._sync_nifo_contacts()
        self.spawn_xy = offset[:2].copy()

        self.data.qpos[self.drone_qpos_adr] = offset
        self.data.qvel[self.drone_qvel_adr] = 0.0

        yaws = self.mount_yaws
        if self.randomize_mount_yaw:
            yaws = self.np_random.uniform(-np.pi, np.pi, size=self.num_dandelions)
            j = self._relpose_col
            self.model.eq_data[self.weld_ids_np, j + 3:j + 7] = yaw_to_quat(yaws)

        target = (np.array([0.0, 0.0, self.spawn_z]) + offset)[None, :] + self.mount_offsets
        self.data.qpos[self.dand_qpos_idx[:, 0:3]] = target
        self.data.qpos[self.dand_qpos_idx[:, 3:7]] = yaw_to_quat(yaws)
        self.data.qvel[self.dand_qvel_idx] = 0.0

        self.data.mocap_pos[self.nifo_mocap_ids] = self.nifo_pos
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.d_carried = 1.0
        self.step_count = 0
        self.drop_step = -1
        self.release_xy = np.full(2, np.nan)

        if self.render_mode == "human":
            self._render_frame()
        return self._get_obs(), {"spawn_xy": self.spawn_xy.copy(),
                                 "spawn_radius": float(radius),
                                 "nifo_pos": self.nifo_pos[self._live_idx].copy()}

    # -- descent fast-forward -------------------------------------------------
    def _run_descent(self) -> float:
        """Simulate to touchdown without recording decision steps.

        Once the welds break no action changes where the sensors land, so every
        descent step is an uncontrollable transition. Recording them would pad the
        trajectory with hundreds of zero-information actions. The physics is still
        integrated exactly; those steps are simply not decision points.

        NIFOs are frozen during the descent. Sensors are excluded from NIFO
        contact, and the drone's mission is over, so their motion here could not
        change the reward.
        """
        self._ctrl_buf[:] = 0.0
        self._ctrl_buf[2] = self._gravity * self.drone_mass
        self._ctrl_buf /= self.act_gear
        self.data.ctrl[self.act_ids] = self._ctrl_buf

        max_sim_steps = int(self.descent_timeout / self.model.opt.timestep)
        nstep = max(self.frame_skip, DESCENT_NSTEP)
        n = 0
        while n < max_sim_steps:
            mujoco.mj_step(self.model, self.data, nstep=nstep)
            n += nstep
            if np.all(self.data.xpos[self.body_ids_np, 2] < 0.1):
                break
        return n * self.model.opt.timestep

    def _release(self, pos_xy: np.ndarray) -> None:
        self.data.eq_active[self.weld_ids_np] = 0
        self.d_carried = 0.0
        self.drop_step = self.step_count
        self.release_xy = np.asarray(pos_xy, dtype=np.float64).copy()

    # -- step ----------------------------------------------------------------
    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        pos_before = self.data.xpos[self.drone_body_id].copy()
        live = self._live_idx
        n_live = int(live.size)
        nifo_before = self.nifo_pos[live].copy()

        released_now = False
        if (action[THRUST_DIM] > 0.0 and self.d_carried == 1.0
                and pos_before[2] >= self.min_release_altitude):
            self._release(pos_before[:2])
            released_now = True

        carried_mass = self.drone_mass + self.d_carried * self.payload_mass
        # Horizontal motors: the agent's (a_x, a_y), exactly as before per axis.
        self._ctrl_buf[0:THRUST_DIM] = action[0:THRUST_DIM] * self.max_accel * carried_mass
        # Vertical motor: onboard altitude hold. Gravity compensation plus a
        # critically damped PD law on the altitude error and vertical speed,
        # evaluated once per decision step (held for frame_skip physics steps).
        z_err = float(pos_before[2]) - self.spawn_z
        vz = float(self.data.qvel[self.drone_qvel_adr[2]])
        a_z = float(np.clip(-self.alt_kp * z_err - self.alt_kd * vz,
                            -self.max_accel, self.max_accel))
        self._ctrl_buf[2] = (self._gravity + a_z) * carried_mass
        self._ctrl_buf /= self.act_gear
        if not self.ctrl_saturated and np.any(
                (self._ctrl_buf < self.act_ctrlrange[:, 0])
                | (self._ctrl_buf > self.act_ctrlrange[:, 1])):
            self.ctrl_saturated = True
            print("[warn] drone_thrust_* ctrl hit ctrlrange; MuJoCo is clamping.")
        self.data.ctrl[self.act_ids] = self._ctrl_buf

        # NIFOs move first, so mjData already holds their end-of-step pose when
        # the physics runs (this is what the viewer and, if enabled, the contact
        # solver see).
        self._advance_nifos()
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.step_count += 1

        pos = self.data.xpos[self.drone_body_id].copy()
        vel = self.data.qvel[self.drone_qvel_adr].copy()
        speed = float(np.linalg.norm(vel))
        dist = float(np.linalg.norm(pos[:2]))

        reward = -self.c_time
        speed_pen = self.c_v * max(0.0, speed - self.v_max)
        reward -= speed_pen

        prog = 0.0
        if self.c_progress != 0.0:
            rho_before = float(np.linalg.norm(pos_before[:2]))
            prog = self.c_progress * (rho_before - dist)
            reward += prog

        collided, hit, min_clear, prox, prox_pen = False, -1, float("inf"), 0.0, 0.0
        if n_live:
            clear = (swept_min_distance(pos_before - nifo_before,
                                        pos - self.nifo_pos[live]) - self.r_sum)
            k = int(np.argmin(clear))
            min_clear = float(clear[k])
            collided = min_clear < 0.0
            hit = int(live[k]) if collided else -1
            prox = self._proximity_cost(clear)
            prox_pen = self.c_prox * prox
            reward -= prox_pen

        out_of_bounds = bool(abs(pos[0]) > self.xy_bound or abs(pos[1]) > self.xy_bound
                             or pos[2] < self.z_min or pos[2] > self.z_max)
        time_up = self.step_count >= self.max_episode_steps

        forced = False
        if self.d_carried == 1.0 and (time_up or out_of_bounds or collided):
            # Force the drop
            self._release(pos[:2])
            forced = True

        descent_time = 0.0
        if released_now or forced:
            descent_time = self._run_descent()

        terminated = bool(released_now or forced or collided)
        truncated = False
        # The horizon ran out with the payload still on board (forced drop not
        # caused by a crash).
        timeout = bool(forced and time_up and not collided)

        info = {
            "d_carried": self.d_carried,
            "drop_step": self.drop_step,
            "speed": speed,
            "released_now": released_now,
            "forced_release": bool(forced and not collided),
            "collision": collided,
            "collided_nifo": hit,
            "min_clearance": min_clear,
            "prox_cost": prox,
            # Penalty magnitudes actually subtracted from this step's reward.
            "prox_penalty": prox_pen,
            "speed_penalty": speed_pen,
            # Progress-shaping reward added this step (0.0 when c_progress == 0).
            "progress_reward": prog,
            "nifos_live": n_live,
            "out_of_bounds": out_of_bounds,
            "timeout": timeout,
            "descent_time": descent_time,
            "release_xy": self.release_xy.copy(),
            "spawn_xy": self.spawn_xy.copy(),
            "dist_to_target": dist,
        }

        if terminated:
            final_xy = self.data.xpos[self.body_ids_np, 0:2].copy()
            value, components = self.metric(final_xy)
            terminal = -self.w_coeff * value
            if collided:
                terminal -= self.collision_penalty
            elif forced:
                terminal -= self.forced_release_penalty
            reward += terminal
            info["metric_name"] = self.metric.name
            info["metric_value"] = value
            info["wasserstein"] = value
            info["terminal_reward"] = terminal
            info["landing_centroid"] = final_xy.mean(axis=0)
            info["metric_components"] = components
            for k_, v_ in components.items():
                info[f"metric_{k_}"] = v_

        if self.render_mode == "human":
            self._render_frame()
        return self._get_obs(), float(reward), terminated, truncated, info

    def describe(self) -> str:
        nifos = ", ".join(repr(b) for b in self.nifo_behaviors) or "none"
        return (f"STEP 1 ({self.metric.name}) + NIFOs | nq={self.model.nq} nv={self.model.nv} "
                f"neq={self.model.neq} nu={self.model.nu} nmocap={self.model.nmocap} "
                f"| drone {self.drone_mass:.4f} kg + payload {self.payload_mass:.4f} kg "
                f"| dt={self.dt:.3f}s | horizon {self.max_episode_steps} steps "
                f"({self.max_episode_steps * self.dt:.1f}s) | spawn ring "
                f"{self.spawn_ring[0]:.1f}-{self.spawn_ring[1]:.1f} m @ {self.spawn_z:.1f} m "
                f"(+-{self.spawn_z_noise:g}) | altitude hold PD kp {self.alt_kp:g} "
                f"kd {self.alt_kd:g} at z {self.spawn_z:g} m, corridor check "
                f"[{self.z_min:.2f}, {self.z_max:.2f}] m "
                f"| metric coeff {self.w_coeff:g} | c_time {self.c_time:g} "
                f"| forced-release penalty {self.forced_release_penalty:g} "
                f"\n  reward: c_progress {self.c_progress:g} "
                f"({'SHAPED: +c*(rho_t - rho_t+1) per step' if self.c_progress else 'sparse, no progress shaping'}) "
                f"| scene {os.path.basename(self.xml_path)}"
                f"\n  NIFOs {len(self.nifo_behaviors)}/{MAX_NIFOS} slots: {nifos} "
                f"| r_drone {self.drone_radius:g} + r_nifo {self.nifo_radius:g} m "
                f"| NIFO z {self.nifo_box[0][2]:.2f}-{self.nifo_box[1][2]:.2f} m "
                f"(path/intercept/arena at {self.spawn_z:g}) "
                f"| collision penalty {self.collision_penalty:g} "
                f"| c_prox {self.c_prox:g} within {self.safety_margin:g} m "
                f"| obs frame {self.nifo_obs_frame} "
                f"| physical contact {'on' if self.nifo_physical_contact else 'off'} "
                f"| obs {OBS_DIM} (ego {OBS_EGO_DIM} + {MAX_NIFOS}x{NIFO_FEAT} NIFO) "
                f"act {ACT_DIM} ({THRUST_DIM} planar thrust + gate)")

    def _render_frame(self):
        if self._viewer is None:
            import mujoco.viewer
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        if self._viewer.is_running():
            self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

# ----------------------------------------------------------------------------
#  Scripted reference controller - Something to chec wether the task is physically possible or impossible
# ----------------------------------------------------------------------------

def scripted_action(obs: np.ndarray, env: DandelionEnv,
                    release_radius: float = 0.25,
                    release_speed: float = 0.6,
                    avoid_margin: float = 1.5,
                    lookahead: float = 0.5) -> np.ndarray:
    """Hand-written proportional navigation with a potential-field dodge.

    This is not part of training. It exists to measure the floor - the miss
    distance a competent controller achieves in THIS simulator. If the learning
    curve never approaches it, the problem is the algorithm. If this controller
    is itself bad, the problem is the environment, and no amount of RL will help.
    """
    pos = np.asarray(obs[OBS_POS], dtype=np.float64)        # (x, y)
    vel = np.asarray(obs[OBS_VEL], dtype=np.float64)        # (vx, vy)
    d = float(np.linalg.norm(pos))
    goal = -pos / max(d, 1e-6)

    v_des = goal * min(env.cruise_speed, 1.5 * d)

    threatened = False
    for p_n, v_n in zip(*env.live_nifos()):
        rel = pos - (p_n[:2] + v_n[:2] * lookahead)          # horizontal only
        dist = float(np.linalg.norm(rel))
        clear = dist - env.r_sum
        if clear >= avoid_margin:
            continue
        threatened = True
        away = rel / max(dist, 1e-6)
        w = float(np.clip(1.0 - clear / avoid_margin, 0.0, 1.0))
        side = np.array([-away[1], away[0]])
        if float(side @ goal) < 0.0:
            side = -side
        v_des = v_des + env.v_max * w * (away + side)

    sp = float(np.linalg.norm(v_des))
    if sp > env.v_max:
        v_des = v_des * (env.v_max / sp)

    a = np.zeros(ACT_DIM)
    a[0:THRUST_DIM] = np.clip((v_des - vel) * 1.5 / env.max_accel, -1.0, 1.0)
    a[THRUST_DIM] = 1.0 if (d < release_radius and not threatened
                            and np.linalg.norm(vel) < release_speed) else -1.0
    return a

def run_baseline(n_episodes: int = 20, seed: int = 0, metric: str = "bullseye",
                 verbose: bool = True, env: Optional[DandelionEnv] = None,
                 nifos=None) -> Dict[str, float]:
    owns_env = env is None
    if owns_env:
        # Force the human viewer to open and spawn on the full (4.0-5.0 m) ring
        env = DandelionEnv(metric=metric, nifos=nifos, render_mode="human")
        env.set_spawn_ring(*env.full_spawn_ring)
        env.set_nifos_enabled(True)
    if verbose:
        print(env.describe())
        print(f"\nScripted proportional-navigation baseline over {n_episodes} episodes")
        print("  (this measures whether the TASK is solvable, not whether RL works)\n")

    misses, drifts, rets, steps, clears = [], [], [], [], []
    forced = crashes = 0
    for ep in range(n_episodes):
        obs, rinfo = env.reset(seed=seed + 10_000 + ep)
        done = trunc = False
        ret, n = 0.0, 0
        min_clear = float("inf")
        info: dict = {}
        while not (done or trunc):
            obs, r, done, trunc, info = env.step(scripted_action(obs, env))
            if owns_env: 
                time.sleep(env.dt) # Real-time speed
            ret += r
            n += 1
            min_clear = min(min_clear, info.get("min_clearance", float("inf")))
        miss = info.get("metric_mean_dist", float("nan"))
        rel = np.asarray(info.get("release_xy", [np.nan, np.nan]), float)
        land = np.asarray(info.get("landing_centroid", [np.nan, np.nan]), float)
        misses.append(miss)
        drifts.append(float(np.linalg.norm(land - rel)))
        rets.append(ret)
        steps.append(n)
        clears.append(min_clear if np.isfinite(min_clear) else np.nan)
        forced += int(bool(info.get("forced_release", False)))
        crashes += int(bool(info.get("collision", False)))
        if verbose:
            tag = ("  [CRASH]" if info.get("collision")
                   else "  [forced]" if info.get("forced_release") else "")
            print(f"  ep {ep:2d} | spawn r={rinfo['spawn_radius']:.2f} "
                  f"| released at {np.linalg.norm(rel):5.3f} m "
                  f"| drift {drifts[-1]:5.3f} m | miss {miss:6.3f} m "
                  f"| min clear {min_clear:6.2f} m | steps {n:3d}{tag}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clear_mean = float(np.nanmean(clears)) if np.any(np.isfinite(clears)) else float("nan")
    out = {
        "miss_mean": float(np.nanmean(misses)), "miss_std": float(np.nanstd(misses)),
        "miss_median": float(np.nanmedian(misses)),
        "drift_mean": float(np.nanmean(drifts)),
        "return_mean": float(np.mean(rets)), "steps_mean": float(np.mean(steps)),
        "forced_frac": forced / max(n_episodes, 1),
        "collision_frac": crashes / max(n_episodes, 1),
        "min_clearance_mean": clear_mean,
    }
    if verbose:
        print(f"\n  MISS  {out['miss_mean']:.3f} +/- {out['miss_std']:.3f} m "
              f"(median {out['miss_median']:.3f})")
        print(f"  drift during descent: {out['drift_mean']:.3f} m  <- the true floor")
        print(f"  mean return {out['return_mean']:.2f} over {out['steps_mean']:.0f} steps, "
              f"forced releases {100*out['forced_frac']:.0f}%, "
              f"NIFO collisions {100*out['collision_frac']:.0f}%")
        if out["miss_mean"] > 2.0:
            print("\n  [!] The scripted controller cannot hit the target either. That is an "
                  "\n      ENVIRONMENT problem, not an RL problem. Check actuator authority, "
                  "\n      joint damping, horizon length, and descent drift before training.")
        else:
            print(f"\n  [ok] The task is solvable. A learning curve that plateaus well above "
                  f"\n       {out['miss_mean']:.2f} m is an algorithm/reward problem.")
        if out["collision_frac"] > 0.2:
            print("  [!] The scripted dodge crashes often. Before blaming the learner, check "
                  "\n      the NIFO speed against max_accel / v_max: a NIFO the reference "
                  "\n      controller cannot avoid is not a fair training target.")
    if owns_env:
        env.close()
    return out


# ----------------------------------------------------------------------------
#  Networks: Two separate Networks, one for Actor, one for Critic. Same sizes
# ----------------------------------------------------------------------------

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0
TANH_EPS = 1e-6

def mlp(in_dim: int, hidden: int, out_dim: int, out_gain: float) -> nn.Sequential:
    net = nn.Sequential(
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(net[-1].weight, gain=out_gain)
    return net

class Actor(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 128,
                 init_log_std: float = -0.5, trigger_prior: float = 0.01):
        super().__init__()
        self.body = mlp(obs_dim, hidden, THRUST_DIM + 1, out_gain=0.01)
        self.log_std = nn.Parameter(torch.full((THRUST_DIM,), float(init_log_std)))
        # Start the gate at the prior release rate. At logit 0 the per-step
        # release probability is 0.5 and the expected drop step is 2, i.e. an
        # untrained policy dumps the payload at spawn before it can ever see a
        # state near the target.
        p0 = float(np.clip(trigger_prior, 1e-4, 0.5))
        with torch.no_grad():
            self.body[-1].bias[THRUST_DIM] = float(np.log(p0 / (1.0 - p0)))

    def forward(self, obs: torch.Tensor):
        out = self.body(obs)
        mu = out[..., :THRUST_DIM]
        logit = out[..., THRUST_DIM]
        std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp().expand_as(mu)
        return mu, std, logit

    @staticmethod
    def thrust_log_prob(dist: Normal, u: torch.Tensor) -> torch.Tensor:
        return (dist.log_prob(u).sum(-1)
                - torch.log(1.0 - torch.tanh(u).pow(2) + TANH_EPS).sum(-1))

    def distributions(self, obs: torch.Tensor) -> Tuple[Normal, Bernoulli, torch.Tensor]:
        mu, std, logit = self(obs)
        return Normal(mu, std), Bernoulli(logits=logit), logit

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        """Returns (env_action, u_pretanh, trigger, log_prob)."""
        normal, bern, _ = self.distributions(obs)
        u = normal.mean if deterministic else normal.sample()
        trig = bern.sample()
        logp = self.thrust_log_prob(normal, u) + bern.log_prob(trig)
        thrust = torch.tanh(u)
        env_action = torch.cat([thrust, (2.0 * trig - 1.0).unsqueeze(-1)], dim=-1)
        return env_action, u, trig, logp

class Critic(nn.Module):
    """Predicts the NORMALISED return. See ValueScaler."""

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 128):
        super().__init__()
        self.body = mlp(obs_dim, hidden, 1, out_gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.body(obs).squeeze(-1)


# ----------------------------------------------------------------------------
#  Normalisers, advantage estimation, and the A2C update
# ----------------------------------------------------------------------------
class RunningMeanStd:
    def __init__(self, shape=(), eps: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(eps)

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        x = x.reshape(-1) if self.mean.ndim == 0 else x.reshape(-1, self.mean.shape[0])
        if x.shape[0] == 0:
            return
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        self.var = (self.var * self.count + bv * bc
                    + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.var, 1e-6))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.std, -10.0, 10.0)


class ObsNormalizer:

    def __init__(self, ego_dim: int = OBS_EGO_DIM):
        self.ego_dim = int(ego_dim)
        self.rms = RunningMeanStd((self.ego_dim,))

    def update(self, raw: np.ndarray) -> None:
        raw = np.asarray(raw, dtype=np.float64).reshape(-1, OBS_DIM)
        self.rms.update(raw[:, :self.ego_dim])

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        out = np.asarray(obs, dtype=np.float64).copy()
        out[..., :self.ego_dim] = self.rms.normalize(out[..., :self.ego_dim])
        return out.astype(np.float32)


class ValueScaler:
    """Keeps the critic's regression target O(1) without touching the reward.
    """

    def __init__(self):
        self.rms = RunningMeanStd(())

    def denorm(self, v_norm: np.ndarray) -> np.ndarray:
        return v_norm * float(self.rms.std) + float(self.rms.mean)

    def update_and_norm(self, targets: np.ndarray) -> np.ndarray:
        self.rms.update(targets)
        return (targets - float(self.rms.mean)) / float(self.rms.std)


def _load_padded(net: nn.Module, state: Dict[str, torch.Tensor], tag: str) -> List[str]:
    """Copy matching tensors; widen a narrower input layer by zero-padding columns."""
    own = net.state_dict()
    padded = []
    with torch.no_grad():
        for k, src in state.items():
            if k not in own:
                raise KeyError(f"{tag}: checkpoint parameter {k!r} has no counterpart")
            dst = own[k]
            src = src.to(dst.device, dst.dtype)
            if dst.shape == src.shape:
                dst.copy_(src)
            elif (dst.ndim == 2 and src.ndim == 2 and dst.shape[0] == src.shape[0]
                  and src.shape[1] < dst.shape[1]):
                dst.zero_()
                dst[:, :src.shape[1]].copy_(src)
                padded.append(f"{tag}.{k} {tuple(src.shape)}->{tuple(dst.shape)}")
            else:
                raise ValueError(f"{tag}: cannot map {k} {tuple(src.shape)} -> "
                                 f"{tuple(dst.shape)} (different --hidden?)")
    return padded


def warm_start(path: str, actor: Actor, critic: Critic, obs_norm: ObsNormalizer,
               vscale: ValueScaler) -> None:
    """Load a NIFO-free (7-input) or NIFO checkpoint into freshly built networks if I need to warm start.
    Never USED! Might need a fix...
    """
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch < 1.13 has no weights_only argument
        ck = torch.load(path, map_location="cpu")
    want = {"obs_ego_dim": OBS_EGO_DIM, "nifo_feat": NIFO_FEAT, "thrust_dim": THRUST_DIM}
    # Checkpoints written before THRUST_DIM was recorded had 3 thrust dims.
    have = {"obs_ego_dim": ck.get("obs_ego_dim"), "nifo_feat": ck.get("nifo_feat"),
            "thrust_dim": ck.get("thrust_dim", 3 if "obs_ego_dim" in ck else None)}
    bad = {k: (have[k], want[k]) for k in want
           if have[k] is not None and int(have[k]) != want[k]}
    if bad:
        raise ValueError(
            f"{path}: incompatible checkpoint layout (checkpoint, current) = {bad}. "
            f"This file is the planar version (obs {OBS_DIM} = {OBS_EGO_DIM} ego + "
            f"{MAX_NIFOS}x{NIFO_FEAT} NIFO, action {ACT_DIM}); checkpoints trained "
            "with the 3D observation/action cannot be warm-started.")
    padded = []
    for net, key in ((actor, "actor"), (critic, "critic")):
        if key in ck:
            padded += _load_padded(net, ck[key], key)
    if "obs_mean" in ck:
        m = np.asarray(ck["obs_mean"], dtype=np.float64).reshape(-1)
        v = np.asarray(ck["obs_var"], dtype=np.float64).reshape(-1)
        d = min(m.size, obs_norm.ego_dim)
        obs_norm.rms.mean[:d] = m[:d]
        obs_norm.rms.var[:d] = v[:d]
        obs_norm.rms.count = float(ck.get("obs_count", 1e6))
    if "vscale_mean" in ck:
        vscale.rms.mean = np.float64(ck["vscale_mean"])
        vscale.rms.var = np.float64(ck["vscale_var"])
        vscale.rms.count = float(ck.get("vscale_count", 1e4))
    print(f"warm start from {path}: actor+critic loaded"
          + (f", zero-padded {'; '.join(padded)}" if padded else "")
          + ("" if "vscale_mean" in ck else " (no value-scaler stats; the critic "
             "re-anchors within a few updates)"))


def compute_gae(rewards: Sequence[float], values: Sequence[float], gamma: float,
                lam: float, last_value: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    running = 0.0
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else last_value
        delta = rewards[t] + gamma * next_v - values[t]
        running = delta + gamma * lam * running
        adv[t] = running
    return adv, adv + np.asarray(values, dtype=np.float64)


def normalize_advantages(advantage: torch.Tensor) -> torch.Tensor:
    if advantage.numel() < 2:
        return torch.zeros_like(advantage)
    std = advantage.std(unbiased=False)
    if not torch.isfinite(std) or std < 1e-8:
        return advantage - advantage.mean()
    return (advantage - advantage.mean()) / (std + 1e-8)


def bernoulli_kl_to_prior(logit: torch.Tensor, log_p0: float, log_1mp0: float) -> torch.Tensor:
    """KL( Bern(sigmoid(logit)) || Bern(p0) ), computed from logits."""
    log_p = F.logsigmoid(logit)
    log_1mp = F.logsigmoid(-logit)
    p = torch.sigmoid(logit)
    return p * (log_p - log_p0) + (1.0 - p) * (log_1mp - log_1mp0)


def a2c_update(actor: Actor, critic: Critic, opt_a: torch.optim.Optimizer,
               opt_c: torch.optim.Optimizer, batch: Dict[str, torch.Tensor],
               ent_coef: float, trigger_kl_coef: float, log_p0: float,
               max_grad_norm: float, critic_epochs: int,
               critic_minibatch: int) -> Dict[str, float]:
    """One vanilla A2C actor step, 4 epochs on the critic.

    Actor objective (single gradient):
        -E[ log pi(a|s) * A_hat ] - ent_coef * H[thrust] + kl_coef * KL(gate||prior)

    On the Bernoulli incentive to NOT drop early: The KL term replaces an entropy bonus on the release gate. Maximising the
    entropy of a per-step Bernoulli drives p toward 0.5, i.e. an expected drop at
    step 2 -- it actively rewards the failure mode. 
    """
    obs = batch["obs"]
    u = batch["u"]
    trig = batch["trig"]
    adv = normalize_advantages(batch["adv"])
    vtarg_n = batch["vtarg_n"]

    normal, bern, logit = actor.distributions(obs)
    logp = actor.thrust_log_prob(normal, u) + bern.log_prob(trig)
    entropy = normal.entropy().sum(-1).mean()
    kl = bernoulli_kl_to_prior(logit, log_p0, float(np.log1p(-np.exp(log_p0)))).mean()

    actor_loss = -(logp * adv).mean()
    loss = actor_loss - ent_coef * entropy + trigger_kl_coef * kl

    opt_a.zero_grad(set_to_none=True)
    skipped = 0
    if torch.isfinite(loss):
        loss.backward()
        gn = nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
        if torch.isfinite(gn):
            opt_a.step()
        else:
            skipped = 1
            print("[warn] non-finite actor gradient, step skipped")
    else:
        skipped = 1
        print("[warn] non-finite actor loss, step skipped")

    N = obs.shape[0]
    mb = min(critic_minibatch, N)
    v_loss = 0.0
    for _ in range(max(1, critic_epochs)):
        perm = torch.randperm(N, device=obs.device)
        for s in range(0, N, mb):
            idx = perm[s:s + mb]
            v = critic(obs[idx])
            closs = F.mse_loss(v, vtarg_n[idx])
            opt_c.zero_grad(set_to_none=True)
            if torch.isfinite(closs):
                closs.backward()
                gnc = nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                if torch.isfinite(gnc):
                    opt_c.step()
            v_loss = float(closs.detach())

    with torch.no_grad():
        pred = batch["v_pred_n"]
        var_t = torch.var(vtarg_n, unbiased=False)
        ev = float(1.0 - torch.var(vtarg_n - pred, unbiased=False) / (var_t + 1e-8))
        release_p = float(torch.sigmoid(logit).mean())

    return {"actor_loss": float(actor_loss.detach()), "critic_loss": v_loss,
            "entropy": float(entropy.detach()), "trigger_kl": float(kl.detach()),
            "release_p": release_p, "explained_var": ev, "skipped": float(skipped),
            "batch_size": float(N)}


# ----------------------------------------------------------------------------
#  Spawn curriculum: After 60% of succesful episodes, increase curriculum spawn to next ring


class SpawnCurriculum:
    def __init__(self, stages: Sequence[Tuple[float, float]] = DEFAULT_STAGES,
                 success_radius: float = 1.0, window: int = 100,
                 promote_rate: float = 0.6, enabled: bool = True):
        self.stages = [tuple(map(float, s)) for s in stages]
        self.success_radius = float(success_radius)
        self.window = int(window)
        self.promote_rate = float(promote_rate)
        self.enabled = bool(enabled)
        self.stage = 0 if enabled else len(self.stages) - 1
        self.hist: deque = deque(maxlen=self.window)

    @property
    def ring(self) -> Tuple[float, float]:
        return self.stages[self.stage]

    def record(self, success: bool) -> None:
        self.hist.append(1.0 if success else 0.0)

    def rate(self) -> float:
        return float(np.mean(self.hist)) if self.hist else 0.0

    def maybe_promote(self) -> bool:
        if not self.enabled or self.stage >= len(self.stages) - 1:
            return False
        if len(self.hist) < self.window or self.rate() < self.promote_rate:
            return False
        self.stage += 1
        self.hist.clear()
        return True

def moving_average(x, w: int = 50):
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        return x
    w = max(1, min(w, x.size))
    return np.convolve(x, np.ones(w) / w, mode="valid")


# ----------------------------------------------------------------------------
#  Plotly diagnostics
# ----------------------------------------------------------------------------

def plot_training(log: Dict[str, list], ref: Dict[str, float],
                  out_html: str = "step1_nifo_training.html",
                  out_png: Optional[str] = None, smooth: int = 100) -> Optional[str]:
    """Eight-panel Plotly diagnostic. Returns the path written, or None."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("[warn] plotly not installed (pip install plotly); skipping plots. "
              "The CSV still has everything.")
        return None

    ep = np.asarray(log["episode"], dtype=np.float64)
    if ep.size == 0:
        return None

    def sm(key):
        # Smooth over finite entries only. min_clearance is NaN until NIFOs switch
        # on; filling those with the mean would draw a fake flat line.
        y = np.asarray(log[key], dtype=np.float64)
        ok = np.isfinite(y)
        xv, yv = ep[ok], y[ok]
        if yv.size == 0:
            return xv, yv
        w = max(1, min(smooth, yv.size))
        return xv[w - 1:], np.convolve(yv, np.ones(w) / w, mode="valid")

    fig = make_subplots(
        rows=4, cols=2,
        subplot_titles=("episode return", "miss distance (m)",
                        "release step vs horizon", "forced-release fraction",
                        "landing positions (last 2000 eps)",
                        "gate probability / entropy / explained var",
                        "NIFO collision fraction",
                        "closest approach to a NIFO (surface clearance, m)"),
        specs=[[{}, {}], [{"secondary_y": True}, {"secondary_y": True}], [{}, {}],
               [{}, {}]])

    x, y = sm("return")
    fig.add_trace(go.Scatter(x=ep, y=log["return"], name="return", mode="markers",
                             marker=dict(size=2, opacity=0.15, color="#888"),
                             showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=y, name=f"return (ma{smooth})",
                             line=dict(color="#1f77b4", width=2)), row=1, col=1)
    if "baseline_return" in ref:
        fig.add_hline(y=ref["baseline_return"], line=dict(dash="dash", color="#2ca02c"),
                      annotation_text="scripted", row=1, col=1)

    x, y = sm("mean_dist")
    fig.add_trace(go.Scatter(x=ep, y=log["mean_dist"], mode="markers",
                             marker=dict(size=2, opacity=0.15, color="#888"),
                             showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=x, y=y, name=f"miss (ma{smooth})",
                             line=dict(color="#d62728", width=2)), row=1, col=2)
    if "baseline_miss" in ref:
        fig.add_hline(y=ref["baseline_miss"], line=dict(dash="dash", color="#2ca02c"),
                      annotation_text="scripted floor", row=1, col=2)
    if "success_radius" in ref:
        fig.add_hline(y=ref["success_radius"], line=dict(dash="dot", color="#9467bd"),
                      annotation_text="success radius", row=1, col=2)

    x, y = sm("drop_step")
    fig.add_trace(go.Scatter(x=x, y=y, name="drop step",
                             line=dict(color="#ff7f0e")), row=2, col=1)
    if "max_episode_steps" in ref:
        fig.add_hline(y=ref["max_episode_steps"], line=dict(dash="dash", color="#444"),
                      annotation_text="horizon", row=2, col=1)
    fig.add_trace(go.Scatter(x=ep, y=log["spawn_hi"], name="spawn ring max",
                             line=dict(color="#17becf", dash="dot")),
                  row=2, col=1, secondary_y=True)

    x, y = sm("forced")
    fig.add_trace(go.Scatter(x=x, y=y, name="forced frac",
                             line=dict(color="#8c564b")), row=2, col=2)
    x, y = sm("release_err")
    fig.add_trace(go.Scatter(x=x, y=y, name="release radius (m)",
                             line=dict(color="#e377c2")),
                  row=2, col=2, secondary_y=True)

    land = np.asarray(log["landing_xy"], dtype=np.float64).reshape(-1, 2)[-2000:]
    c = np.arange(land.shape[0])
    fig.add_trace(go.Scatter(x=land[:, 0], y=land[:, 1], mode="markers", name="landings",
                             marker=dict(size=4, color=c, colorscale="Viridis",
                                         opacity=0.6, showscale=False)), row=3, col=1)
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", name="bullseye",
                             marker=dict(size=14, color="red", symbol="x")), row=3, col=1)
    # The landing scatter is the one panel whose x axis is not time; its labels
    # are re-applied after the global update below, which would otherwise win.

    for key, color in (("release_p", "#1f77b4"), ("entropy", "#ff7f0e"),
                       ("explained_var", "#2ca02c")):
        x, y = sm(key)
        fig.add_trace(go.Scatter(x=x, y=y, name=key, line=dict(color=color)), row=3, col=2)

    x, y = sm("collision")
    fig.add_trace(go.Scatter(x=x, y=y, name="collision frac",
                             line=dict(color="#9467bd", width=2)), row=4, col=1)
    if "baseline_collision" in ref:
        fig.add_hline(y=ref["baseline_collision"], line=dict(dash="dash", color="#2ca02c"),
                      annotation_text="scripted", row=4, col=1)
    if "nifo_on_episode" in ref:
        fig.add_vline(x=ref["nifo_on_episode"], line=dict(dash="dot", color="#444"),
                      annotation_text="NIFOs on", row=4, col=1)

    fig.add_trace(go.Scatter(x=ep, y=log["min_clearance"], mode="markers",
                             marker=dict(size=2, opacity=0.15, color="#888"),
                             showlegend=False), row=4, col=2)
    x, y = sm("min_clearance")
    fig.add_trace(go.Scatter(x=x, y=y, name="min clearance",
                             line=dict(color="#bcbd22", width=2)), row=4, col=2)
    fig.add_hline(y=0.0, line=dict(dash="dash", color="#d62728"),
                  annotation_text="contact", row=4, col=2)
    if "safety_margin" in ref:
        fig.add_hline(y=ref["safety_margin"], line=dict(dash="dot", color="#9467bd"),
                      annotation_text="safety margin", row=4, col=2)

    fig.update_xaxes(title_text="episode")
    fig.update_xaxes(title_text="x (m)", row=3, col=1)
    fig.update_yaxes(title_text="y (m)", row=3, col=1, scaleanchor="x5", scaleratio=1)
    fig.update_layout(height=1450, width=1500, template="plotly_white",
                      title_text=(f"{ref.get('exp_name', '')} seed {ref.get('seed', '')} | "
                                  "bullseye + NIFO avoidance - vanilla A2C | "
                                  f"c_progress {ref.get('c_progress', 0.0):g} "
                                  f"| metric coeff {ref.get('w_coeff', float('nan')):g}"
                                  f" | collision penalty {ref.get('collision_penalty', float('nan')):g}"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.03))

    fig.write_html(out_html, include_plotlyjs="cdn")
    written = os.path.abspath(out_html)
    if out_png:
        try:
            fig.write_image(out_png, scale=2)
            print(f"wrote {os.path.abspath(out_png)}")
        except Exception as exc:  # kaleido missing or headless
            print(f"[warn] could not write {out_png} ({exc}); HTML written instead.")
    return written


# ----------------------------------------------------------------------------
#  Training: 
# ----------------------------------------------------------------------------
METRICS_COLUMNS: Tuple[str, ...] = (
    # identity (lets downstream code pd.concat every run's CSV directly)
    "exp_name", "seed",
    # timing & indexing
    "episode", "steps", "total_steps", "n_updates", "elapsed_sec",
    # rewards & cost breakdown
    "return", "return_prog", "return_unshaped",
    "terminal_reward", "prox_cost_sum", "speed_pen_sum",
    # delivery accuracy & endpoint positions
    "mean_dist", "spread", "land_x", "land_y", "release_x", "release_y", "release_err",
    # outcomes & failure modes
    "success", "forced", "out_of_bounds", "timeout", "collision", "drop_step",
    # curriculum & NIFOs
    "stage", "spawn_radius", "spawn_lo", "spawn_hi", "nifo_live", "min_clearance",
    # A2C diagnostics
    "actor_loss", "critic_loss", "entropy", "release_p", "explained_var",
)
EVAL_COLUMNS: Tuple[str, ...] = (
    "exp_name", "seed", "episode", "total_steps", "eval_episodes",
    "mean_return_unshaped", "std_return_unshaped", "mean_return", "mean_return_prog",
    "mean_miss", "success_rate", "forced_frac", "collision_frac", "timeout_frac",
    "eval_spawn_lo", "eval_spawn_hi", "mean_spawn_radius", "nifo_live_frac",
    "train_stage", "train_spawn_lo", "train_spawn_hi", "train_nifos_enabled",
    "is_best", "checkpoint_path",
)
RUN_FILE_SUFFIXES = {"csv": "metrics.csv", "ckpt": "checkpoint.pt", "config": "config.json",
                     "html": "diag.html", "png": "diag.png", "eval": "eval.csv"}
BEST_MODELS_DIR = "best_models"

EVAL_SEED_BASE = 1_000_000

IDENTITY_KEYS: Tuple[str, ...] = ("exp_name", "seed", "out_dir")
RUN_OPTION_KEYS: Tuple[str, ...] = ("baseline_episodes", "log_every", "device", "render",
                                    "write_png", "save_checkpoint", "xml_path", "reuse_xml")
LAUNCHER_MANAGED_KEYS = IDENTITY_KEYS + ("xml_path", "reuse_xml")


def run_prefix(exp_name: str, seed: int) -> str:
    return f"{exp_name}_seed{int(seed)}_"


def run_dir_for(out_dir: str, exp_name: str, seed: int) -> str:
    """<out_dir>/<exp_name>/seed_<seed>/"""
    return os.path.join(out_dir, exp_name, f"seed_{int(seed)}")


def run_paths(out_dir: str, exp_name: str, seed: int) -> Dict[str, str]:
    """Every file a run writes, all prefixed with <exp_name>_seed<seed>_."""
    d = run_dir_for(out_dir, exp_name, seed)
    pre = run_prefix(exp_name, seed)
    paths = {k: os.path.join(d, pre + v) for k, v in RUN_FILE_SUFFIXES.items()}
    paths["run_dir"] = d
    paths["best_dir"] = os.path.join(d, BEST_MODELS_DIR)
    return paths


def best_checkpoint_path(out_dir: str, exp_name: str, seed: int, episode: int) -> str:
    return os.path.join(run_dir_for(out_dir, exp_name, seed), BEST_MODELS_DIR,
                        f"{run_prefix(exp_name, seed)}checkpoint_{int(episode)}ep.pt")


def _validate_exp_name(name: str) -> None:
    if not name or any(c in name for c in "/\\:*?\"<>| ") or name in (".", ".."):
        raise ValueError(f"invalid exp_name {name!r}: use letters, digits, '_' or '-'")


def _json_safe(x):
    """numpy scalars/arrays and tuples -> JSON types; NaN/inf -> null."""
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
        return x if np.isfinite(x) else None
    if x is None or isinstance(x, (int, str)):
        return x
    return repr(x)

def _now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

def train(
    # -- identity ---------------------------------------------------------------
    exp_name: str = "sparse_baseline",
    seed: int = 0,
    out_dir: str = DEFAULT_OUT_DIR,
    # -- reward shaping ---------------------------------------------------------
    c_progress: float = 0.0,
    # -- A2C --------------------------------------------------------------------
    episodes: int = 20000,
    gamma: float = 1.0,
    gae_lambda: float = 1.0,
    lr: float = 5e-4,
    critic_lr: float = 1e-3,
    ent_coef: float = 1e-3,
    ent_anneal_frac: float = 0.5,
    trigger_kl_coef: float = 0.05,
    trigger_kl_anneal_frac: float = 0.4,
    critic_epochs: int = 4,
    critic_minibatch: int = 512,
    max_grad_norm: float = 0.5,
    episodes_per_update: int = 8,
    hidden: int = 128,
    init_log_std: float = -0.5,
    metric: str = "bullseye",
    # -- curriculum -------------------------------------------------------------
    curriculum: bool = True,
    success_radius: float = 1.0,
    promote_rate: float = 0.6,
    curriculum_window: int = 100,
    spawn_ring: Tuple[float, float] = FULL_SPAWN_RING,
    # -- periodic full-task evaluation ------------------------------------------
    eval_every: int = 500,
    eval_episodes: int = 50,
    # -- NIFOs ------------------------------------------------------------------
    nifos=DEFAULT_NIFO_SPECS,
    nifo_from_stage: int = 3,
    collision_penalty: float = 25.0,
    c_prox: float = 0.1,
    safety_margin: float = 1.0,
    nifo_obs_frame: str = "relative",
    nifo_physical_contact: bool = False,
    init_from: Optional[str] = None,
    # -- run options (not hyperparameters; ignored by the resume guard) ---------
    baseline_episodes: int = 10,
    log_every: int = 100,
    device: str = "cpu",
    render: bool = False,
    write_png: bool = False,
    save_checkpoint: bool = True,
    xml_path: str = SHARED_XML_PATH,
    reuse_xml: bool = False,
) -> Dict[str, object]:

    loc = dict(locals())
    hparams = {k: loc[k] for k in HPARAM_KEYS}
    run_options = {k: loc[k] for k in RUN_OPTION_KEYS}
    hparams_json = _json_safe(hparams)
    run_options_json = _json_safe(run_options)
    _validate_exp_name(exp_name)
    seed = int(seed)
    t0 = time.time()
    ts_start = _now_iso()

    if gamma < 1.0:
        print(f"[warn] gamma={gamma} < 1. The reward is terminal and negative, so "
              "discounting literally pays the agent to stall. gamma=1.0 is correct here.")

    P = run_paths(out_dir, exp_name, seed)
    os.makedirs(P["best_dir"], exist_ok=True)
    stale = [f for f in os.listdir(P["best_dir"]) if f.endswith(".pt")]
    for f in stale:                       # a fresh run must not inherit old "bests"
        os.remove(os.path.join(P["best_dir"], f))
    if stale:
        print(f"[clean] removed {len(stale)} best-model checkpoint(s) left by a previous "
              f"run of {exp_name} seed {seed}")
    print(f"=== {exp_name} | seed {seed} | c_progress {c_progress:g} | gae_lambda "
          f"{gae_lambda:g} | curriculum {'on' if curriculum else 'off'} ===")
    print(f"run dir: {os.path.abspath(P['run_dir'])}")

    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device(device)

    env = DandelionEnv(metric=metric, nifos=nifos, collision_penalty=collision_penalty,
                       c_prox=c_prox, safety_margin=safety_margin,
                       nifo_obs_frame=nifo_obs_frame,
                       nifo_physical_contact=nifo_physical_contact,
                       c_progress=c_progress, spawn_ring=spawn_ring,
                       xml_path=xml_path, reuse_xml=reuse_xml,
                       render_mode="human" if render else None)
    try:
        print(env.describe())

        curr = SpawnCurriculum(success_radius=success_radius, window=curriculum_window,
                               promote_rate=promote_rate, enabled=curriculum)
        curr.stages[-1] = env.full_spawn_ring       # --spawn-ring moves the last stage
        if any(hi > env.full_spawn_ring[1] for _, hi in curr.stages[:-1]):
            print(f"[warn] spawn_ring {env.full_spawn_ring} is smaller than earlier "
                  f"curriculum stages {curr.stages[:-1]}: the ladder is no longer "
                  "monotonic. Edit DEFAULT_STAGES instead to change the curriculum.")
        env.set_spawn_ring(*curr.ring)
        print(f"curriculum: {'ON' if curriculum else 'OFF'} | stages {curr.stages} "
              f"| promote at {100*promote_rate:.0f}% of episodes under "
              f"{success_radius:.2f} m (and no NIFO crash) over {curriculum_window} episodes")
        if eval_every:
            print(f"evaluation: every {eval_every} episodes, {eval_episodes} held-out "
                  f"episodes on the full {env.full_spawn_ring[0]:.1f}-"
                  f"{env.full_spawn_ring[1]:.1f} m ring, NIFOs "
                  f"{'on' if env.nifo_behaviors else 'none'}, deterministic thrust; "
                  "best = highest mean unshaped return")

        nifo_from_stage = int(np.clip(nifo_from_stage, 0, len(curr.stages) - 1))
        ref = {"w_coeff": env.w_coeff, "success_radius": success_radius,
               "max_episode_steps": env.max_episode_steps,
               "collision_penalty": env.collision_penalty,
               "safety_margin": env.safety_margin,
               "exp_name": exp_name, "seed": seed, "c_progress": env.c_progress}
        if baseline_episodes > 0:
            saved_ring = env.spawn_ring
            env.set_spawn_ring(*env.full_spawn_ring)
            env.set_nifos_enabled(True)
            b = run_baseline(baseline_episodes, seed=seed, verbose=False, env=env)
            env.set_spawn_ring(*saved_ring)
            ref["baseline_miss"] = b["miss_mean"]
            ref["baseline_return"] = b["return_mean"]
            ref["baseline_collision"] = b["collision_frac"]
            print(f"scripted baseline (full ring, NIFOs on): miss {b['miss_mean']:.3f} m "
                  f"(drift floor {b['drift_mean']:.3f} m), return {b['return_mean']:.2f}, "
                  f"NIFO collisions {100*b['collision_frac']:.0f}%")
            if b["miss_mean"] > 2.0:
                print("[!] the scripted controller cannot hit the target either - fix the "
                      "environment before training. Run --baseline 20 for details.")

        def sync_nifos(ep: int) -> None:
            if not env.nifo_behaviors:          # --nifo none: nothing to switch
                return
            on = curr.stage >= nifo_from_stage
            if on != env.nifos_enabled:
                env.set_nifos_enabled(on)
                if on:
                    ref.setdefault("nifo_on_episode", ep)
                print(f"  [nifo] ep {ep}: NIFOs {'ON' if on else 'held back until stage '}"
                      f"{'' if on else nifo_from_stage}")

        sync_nifos(0)
        if env.n_enabled_nifos:
            ref["nifo_on_episode"] = 0

        p0 = 1.0 / (0.5 * env.max_episode_steps)
        log_p0 = float(np.log(p0))

        actor = Actor(OBS_DIM, hidden=hidden, init_log_std=init_log_std,
                      trigger_prior=p0).to(dev)
        critic = Critic(OBS_DIM, hidden=hidden).to(dev)
        obs_norm = ObsNormalizer()
        vscale = ValueScaler()
        if init_from:
            warm_start(init_from, actor, critic, obs_norm, vscale)
        opt_a = torch.optim.Adam(actor.parameters(), lr=lr, eps=1e-5)
        opt_c = torch.optim.Adam(critic.parameters(), lr=critic_lr, eps=1e-5)

        log: Dict[str, list] = {k: [] for k in METRICS_COLUMNS}
        log["landing_xy"] = []
        recent = {k: deque(maxlen=200)
                  for k in ("ret", "unsh", "miss", "forced", "drop_step", "succ", "coll")}
        buf: Dict[str, List[np.ndarray]] = {k: [] for k in ("obs", "u", "trig", "adv",
                                                             "vtarg")}
        n_in_batch = 0
        n_updates = 0
        total_steps = 0
        episodes_done = 0
        total_updates = max(1, episodes // max(1, episodes_per_update))
        stats = {"actor_loss": float("nan"), "entropy": float("nan"),
                 "release_p": float("nan"), "explained_var": float("nan"),
                 "critic_loss": float("nan")}
        best = {"checkpoint_path": None, "episode": None, "eval_return_unshaped": None}
        best_score = -float("inf")
        n_evals = 0

        def final_miss_200() -> Optional[float]:
            tail = np.asarray(log["mean_dist"][-200:], dtype=np.float64)
            tail = tail[np.isfinite(tail)]
            return float(tail.mean()) if tail.size else None

        def rel(path: Optional[str]) -> Optional[str]:
            return None if path is None else os.path.relpath(path, P["run_dir"])

        def ckpt_payload(**extra) -> dict:
            return {"actor": actor.state_dict(), "critic": critic.state_dict(),
                    "obs_mean": obs_norm.rms.mean, "obs_var": obs_norm.rms.var,
                    "obs_count": obs_norm.rms.count,
                    "vscale_mean": float(vscale.rms.mean),
                    "vscale_var": float(vscale.rms.var),
                    "vscale_count": float(vscale.rms.count),
                    "metric": metric, "obs_dim": OBS_DIM, "obs_ego_dim": OBS_EGO_DIM,
                    "max_nifos": MAX_NIFOS, "nifo_feat": NIFO_FEAT,
                    "act_dim": ACT_DIM, "thrust_dim": THRUST_DIM,
                    "nifo_obs_frame": nifo_obs_frame,
                    "exp_name": exp_name, "seed": seed, "c_progress": float(c_progress),
                    "config": hparams_json, "run_options": run_options_json,
                    "episodes_completed": episodes_done, "total_steps": total_steps,
                    **extra}

        def write_config(status: str) -> None:
            cfg = {
                "exp_name": exp_name,
                "seed": seed,
                # Compared by run_experiments' resume guard. Nothing else is.
                "hyperparameters": hparams_json,
                "run_options": run_options_json,
                # Runtime metadata: never part of the guard.
                "runtime": {
                    "status": status,
                    "timestamp_start": ts_start,
                    "timestamp": _now_iso(),
                    "elapsed_sec": time.time() - t0,
                    "nifo_on_episode": ref.get("nifo_on_episode"),
                    "episodes_completed": episodes_done,
                    "total_steps": total_steps,
                    "n_updates": n_updates,
                    "final_stage": curr.stage,
                    "final_miss_200": final_miss_200(),
                    "n_evals": n_evals,
                    "best_checkpoint_path": rel(best["checkpoint_path"]),
                    "best_episode": best["episode"],
                    "best_eval_return_unshaped": best["eval_return_unshaped"],
                    "full_spawn_ring": list(env.full_spawn_ring),
                    "curriculum_stages": [list(s) for s in curr.stages],
                    "eval_seed_base": EVAL_SEED_BASE,
                    "obs_dim": OBS_DIM, "act_dim": ACT_DIM,
                    "obs_ego_dim": OBS_EGO_DIM, "nifo_feat": NIFO_FEAT,
                    "thrust_dim": THRUST_DIM,
                    "env": {"max_episode_steps": env.max_episode_steps, "dt": env.dt,
                            "w_coeff": env.w_coeff, "c_v": env.c_v, "v_max": env.v_max,
                            "c_time": env.c_time, "max_accel": env.max_accel,
                            "forced_release_penalty": env.forced_release_penalty,
                            "c_progress": env.c_progress,
                            "spawn_z": env.spawn_z, "spawn_z_noise": env.spawn_z_noise,
                            "altitude_corridor": [env.z_min, env.z_max],
                            "altitude_hold": {"kp": env.alt_kp, "kd": env.alt_kd,
                                              "z_ref": env.spawn_z},
                            "nifo_box_z": [float(env.nifo_box[0][2]),
                                           float(env.nifo_box[1][2])],
                            "xy_bound": env.xy_bound},
                    "default_stages": [list(s) for s in DEFAULT_STAGES],
                    "scene_xml": env.xml_path,
                    "files": {k: os.path.basename(P[k]) for k in RUN_FILE_SUFFIXES},
                    "metrics_columns": list(METRICS_COLUMNS),
                    "versions": {"mujoco": mujoco.__version__, "torch": torch.__version__,
                                 "numpy": np.__version__},
                },
            }
            tmp = P["config"] + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(_json_safe(cfg), fh, indent=2)
            os.replace(tmp, P["config"])

        write_config("running")

        csv_fh = open(P["csv"], "w", newline="")
        writer = csv.DictWriter(csv_fh, fieldnames=list(METRICS_COLUMNS))
        writer.writeheader()
        eval_fh = open(P["eval"], "w", newline="")
        eval_writer = csv.DictWriter(eval_fh, fieldnames=list(EVAL_COLUMNS))
        eval_writer.writeheader()
        csv_fh.flush(); eval_fh.flush()
        status = "error"

        try:
            try:
                for ep in range(1, episodes + 1):
                    # Stage/ring this episode is PLAYED at (a promotion below only
                    # affects the next episode).
                    stage_played = curr.stage
                    ring_played = curr.ring
                    obs, rinfo = env.reset(seed=seed + ep)
                    o_l, u_l, t_l, r_l, v_l, raw_l = [], [], [], [], [], []
                    done = trunc = False
                    ep_ret = 0.0
                    ep_prog = 0.0
                    ep_prox_pen = 0.0
                    ep_speed_pen = 0.0
                    ep_min_clear = float("inf")
                    info: dict = {}

                    while not (done or trunc):
                        raw_l.append(obs)
                        nobs = obs_norm(obs)
                        o_l.append(nobs)
                        obs_t = torch.as_tensor(nobs, device=dev).unsqueeze(0)
                        with torch.no_grad():
                            env_action, u, trig, _ = actor.act(obs_t)
                            v_norm = float(critic(obs_t).item())
                        v_l.append(float(vscale.denorm(np.array(v_norm))))
                        obs, reward, done, trunc, info = env.step(
                            env_action.squeeze(0).cpu().numpy())
                        u_l.append(u.squeeze(0).cpu().numpy())
                        t_l.append(float(trig.item()))
                        r_l.append(reward)
                        ep_ret += reward
                        ep_prog += float(info.get("progress_reward", 0.0))
                        ep_prox_pen += float(info.get("prox_penalty", 0.0))
                        ep_speed_pen += float(info.get("speed_penalty", 0.0))
                        ep_min_clear = min(ep_min_clear,
                                           info.get("min_clearance", float("inf")))

                    total_steps += len(r_l)
                    adv, vtarg = compute_gae(r_l, v_l, gamma, gae_lambda, last_value=0.0)

                    buf["obs"].append(np.asarray(o_l, dtype=np.float32))
                    buf["u"].append(np.asarray(u_l, dtype=np.float32))
                    buf["trig"].append(np.asarray(t_l, dtype=np.float32))
                    buf["adv"].append(adv.astype(np.float32))
                    buf["vtarg"].append(vtarg.astype(np.float32))
                    n_in_batch += 1
                    obs_norm.update(np.asarray(raw_l, dtype=np.float64))

                    if n_in_batch >= episodes_per_update:
                        frac = n_updates / total_updates
                        ec = ent_coef * max(0.0, 1.0 - frac / max(ent_anneal_frac, 1e-6))
                        kc = trigger_kl_coef * max(
                            0.0, 1.0 - frac / max(trigger_kl_anneal_frac, 1e-6))

                        obs_b = torch.as_tensor(np.concatenate(buf["obs"]), device=dev)
                        vtarg_raw = np.concatenate(buf["vtarg"]).astype(np.float64)
                        vtarg_n = vscale.update_and_norm(vtarg_raw).astype(np.float32)
                        with torch.no_grad():
                            v_pred_n = critic(obs_b)
                        batch = {
                            "obs": obs_b,
                            "u": torch.as_tensor(np.concatenate(buf["u"]), device=dev),
                            "trig": torch.as_tensor(np.concatenate(buf["trig"]), device=dev),
                            "adv": torch.as_tensor(np.concatenate(buf["adv"]), device=dev),
                            "vtarg_n": torch.as_tensor(vtarg_n, device=dev),
                            "v_pred_n": v_pred_n,
                        }
                        stats = a2c_update(actor, critic, opt_a, opt_c, batch, ec, kc,
                                           log_p0, max_grad_norm, critic_epochs,
                                           critic_minibatch)
                        n_updates += 1
                        buf = {k: [] for k in buf}
                        n_in_batch = 0

                    comps = info.get("metric_components", {})
                    miss = float(comps.get("mean_dist", float("nan")))
                    land = np.asarray(info.get("landing_centroid", [np.nan, np.nan]), float)
                    rel_xy = np.asarray(info.get("release_xy", [np.nan, np.nan]), float)
                    was_forced = 1.0 if info.get("forced_release", False) else 0.0
                    crashed = 1.0 if info.get("collision", False) else 0.0
                    success = (bool(env.metric.success(comps, success_radius))
                               and not was_forced and not crashed)

                    curr.record(success)
                    if curr.maybe_promote():
                        env.set_spawn_ring(*curr.ring)
                        print(f"  [curriculum] ep {ep}: stage {curr.stage} -> spawn ring "
                              f"{curr.ring[0]:.1f}-{curr.ring[1]:.1f} m")
                        sync_nifos(ep)

                    n_live = int(info.get("nifos_live", 0))
                    ep_unshaped = ep_ret - ep_prog
                    row = {
                        "exp_name": exp_name,
                        "seed": seed,
                        "episode": ep,
                        "steps": len(r_l),
                        "total_steps": total_steps,
                        "n_updates": n_updates,
                        "elapsed_sec": round(time.time() - t0, 3),
                        "return": ep_ret,
                        "return_prog": ep_prog,
                        "return_unshaped": ep_unshaped,
                        "terminal_reward": float(info.get("terminal_reward", float("nan"))),
                        "prox_cost_sum": ep_prox_pen,
                        "speed_pen_sum": ep_speed_pen,
                        "mean_dist": miss,
                        "spread": float(comps.get("spread", float("nan"))),
                        "land_x": float(land[0]),
                        "land_y": float(land[1]),
                        "release_x": float(rel_xy[0]),
                        "release_y": float(rel_xy[1]),
                        "release_err": (float(np.linalg.norm(rel_xy))
                                        if np.isfinite(rel_xy).all() else float("nan")),
                        "success": int(success),
                        "forced": int(was_forced),
                        "out_of_bounds": int(bool(info.get("out_of_bounds", False))),
                        "timeout": int(bool(info.get("timeout", False))),
                        "collision": crashed if n_live else float("nan"),
                        "drop_step": int(info.get("drop_step", -1)),
                        "stage": stage_played,
                        "spawn_radius": float(rinfo["spawn_radius"]),
                        "spawn_lo": ring_played[0],
                        "spawn_hi": ring_played[1],
                        "nifo_live": n_live,
                        "min_clearance": (ep_min_clear if np.isfinite(ep_min_clear)
                                          else float("nan")),
                        "actor_loss": stats["actor_loss"],
                        "critic_loss": stats["critic_loss"],
                        "entropy": stats["entropy"],
                        "release_p": stats["release_p"],
                        "explained_var": stats["explained_var"],
                    }
                    writer.writerow(row)
                    for k in METRICS_COLUMNS:
                        log[k].append(row[k])
                    log["landing_xy"].append(land.tolist())
                    episodes_done = ep

                    recent["ret"].append(ep_ret); recent["unsh"].append(ep_unshaped)
                    recent["miss"].append(miss)
                    recent["forced"].append(was_forced); recent["succ"].append(float(success))
                    recent["drop_step"].append(info.get("drop_step", -1))
                    recent["coll"].append(crashed)

                    if ep % log_every == 0:
                        csv_fh.flush()
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            m = float(np.nanmean(recent["miss"]))
                        print(f"ep {ep:6d} | upd {n_updates:5d} | stage {curr.stage} "
                              f"({curr.ring[0]:.1f}-{curr.ring[1]:.1f} m) "
                              f"| ret {np.mean(recent['ret']):8.2f} "
                              f"(unshaped {np.mean(recent['unsh']):8.2f}) | miss {m:6.3f} m "
                              f"| succ {100*np.mean(recent['succ']):5.1f}% "
                              f"| forced {100*np.mean(recent['forced']):5.1f}% "
                              f"| crash {100*np.mean(recent['coll']):5.1f}% "
                              f"| drop {np.mean(recent['drop_step']):6.1f} "
                              f"| p_rel {stats['release_p']:.3f} | H {stats['entropy']:5.2f} "
                              f"| EV {stats['explained_var']:6.3f}")

                    if eval_every and ep % eval_every == 0:
                        ring_before, nifo_before = env.spawn_ring, env.nifos_enabled
                        res = evaluate(env, actor, obs_norm, dev, eval_episodes,
                                       seed_base=EVAL_SEED_BASE,
                                       success_radius=success_radius)
                        if (env.spawn_ring != ring_before
                                or env.nifos_enabled != nifo_before):
                            raise RuntimeError("evaluate() did not restore the training "
                                               "spawn ring / NIFO state")
                        n_evals += 1
                        score = res["mean_return_unshaped"]
                        is_best = bool(np.isfinite(score) and score > best_score)
                        ck_path = None
                        if is_best:
                            best_score = score
                            ck_path = best_checkpoint_path(out_dir, exp_name, seed, ep)
                            torch.save(ckpt_payload(eval_episode=ep, eval_score=score,
                                                    eval_metric="mean_return_unshaped",
                                                    eval_stats=_json_safe(res)), ck_path)
                            best = {"checkpoint_path": ck_path, "episode": ep,
                                    "eval_return_unshaped": score}
                            write_config("running")
                        eval_writer.writerow({
                            "exp_name": exp_name, "seed": seed, "episode": ep,
                            "total_steps": total_steps, "eval_episodes": eval_episodes,
                            **{k: res[k] for k in (
                                "mean_return_unshaped", "std_return_unshaped",
                                "mean_return", "mean_return_prog", "mean_miss",
                                "success_rate", "forced_frac", "collision_frac",
                                "timeout_frac", "mean_spawn_radius", "nifo_live_frac")},
                            "eval_spawn_lo": res["spawn_ring"][0],
                            "eval_spawn_hi": res["spawn_ring"][1],
                            "train_stage": curr.stage,
                            "train_spawn_lo": env.spawn_ring[0],
                            "train_spawn_hi": env.spawn_ring[1],
                            "train_nifos_enabled": int(env.nifos_enabled),
                            "is_best": int(is_best),
                            "checkpoint_path": rel(ck_path) or "",
                        })
                        eval_fh.flush()
                        print(f"           [eval ep {ep}] full ring "
                              f"{res['spawn_ring'][0]:.1f}-{res['spawn_ring'][1]:.1f} m, "
                              f"NIFOs live {100*res['nifo_live_frac']:.0f}% | unshaped ret "
                              f"{score:8.2f} | miss {res['mean_miss']:.3f} m | succ "
                              f"{100*res['success_rate']:.0f}% | crash "
                              f"{100*res['collision_frac']:.0f}%"
                              + (f"  ** new best -> {os.path.basename(ck_path)}"
                                 if is_best else ""))
                status = "complete"

            except KeyboardInterrupt:
                status = "interrupted"
                print("\n[interrupted] writing logs and plots for what was collected so far")
        finally:
            # Runs on normal exit, Ctrl-C and exceptions alike: no row is ever lost.
            for fh in (csv_fh, eval_fh):
                fh.flush()
                fh.close()
            write_config(status)

        html = plot_training(log, ref, out_html=P["html"],
                             out_png=P["png"] if write_png else None)
        if save_checkpoint:
            torch.save(ckpt_payload(status=status, best=_json_safe(
                {**best, "checkpoint_path": rel(best["checkpoint_path"])})), P["ckpt"])
            print(f"wrote {os.path.abspath(P['ckpt'])}")
        write_config(status)   # final elapsed_sec, after plotting and checkpointing
        print(f"wrote {os.path.abspath(P['csv'])}")
        print(f"wrote {os.path.abspath(P['config'])}")
        if html:
            print(f"wrote {html}")

        return {
            "exp_name": exp_name, "seed": seed,
            "c_progress": float(c_progress), "gae_lambda": float(gae_lambda),
            "curriculum": bool(curriculum), "episodes": int(episodes),
            "final_stage": int(curr.stage), "final_miss_200": final_miss_200(),
            "elapsed_sec": time.time() - t0,
            "checkpoint_path": os.path.abspath(P["ckpt"]) if save_checkpoint else None,
            "csv_path": os.path.abspath(P["csv"]),
            "config_path": os.path.abspath(P["config"]),
            "best_checkpoint_path": (os.path.abspath(best["checkpoint_path"])
                                     if best["checkpoint_path"] else None),
            "best_episode": best["episode"],
            "best_eval_return_unshaped": best["eval_return_unshaped"],
            "status": status, "finished_at": _now_iso(),
            "actor": actor, "critic": critic,
        }
    finally:
        env.close()


@torch.no_grad()
def evaluate(env: DandelionEnv, actor: Actor, obs_norm: ObsNormalizer,
             dev: torch.device, n_episodes: int, seed_base: int = EVAL_SEED_BASE,
             success_radius: float = 1.0, full_task: bool = True) -> Dict[str, object]:
    """Held-out evaluation of the current policy. No gradient. This is only for evaluation
    """
    saved_ring, saved_nifos = env.spawn_ring, env.nifos_enabled
    rets, unsh, progs, misses, radii, live = [], [], [], [], [], []
    succ = forced = crash = tout = 0
    devices = [dev.index or 0] if dev.type == "cuda" else []
    try:
        if full_task:
            env.set_spawn_ring(*env.full_spawn_ring)
            env.set_nifos_enabled(True)
        ring = env.spawn_ring
        with torch.random.fork_rng(devices=devices):
            for i in range(n_episodes):
                obs, rinfo = env.reset(seed=int(seed_base) + i)
                radii.append(float(rinfo["spawn_radius"]))
                live.append(float(env.n_live_nifos > 0))
                done = trunc = False
                ret = prog = 0.0
                info: dict = {}
                while not (done or trunc):
                    a, _, _, _ = actor.act(
                        torch.as_tensor(obs_norm(obs), device=dev).unsqueeze(0),
                        deterministic=True)
                    obs, r, done, trunc, info = env.step(a.squeeze(0).cpu().numpy())
                    ret += r
                    prog += float(info.get("progress_reward", 0.0))
                comps = info.get("metric_components", {})
                f_ = bool(info.get("forced_release", False))
                c_ = bool(info.get("collision", False))
                rets.append(ret); progs.append(prog); unsh.append(ret - prog)
                misses.append(float(comps.get("mean_dist", np.nan)))
                forced += int(f_); crash += int(c_)
                tout += int(bool(info.get("timeout", False)))
                succ += int(bool(env.metric.success(comps, success_radius))
                            and not f_ and not c_)
    finally:
        env.set_spawn_ring(*saved_ring)
        env.set_nifos_enabled(saved_nifos)
    n = max(n_episodes, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {"mean_return_unshaped": float(np.mean(unsh)),
                "std_return_unshaped": float(np.std(unsh)),
                "mean_return": float(np.mean(rets)),
                "mean_return_prog": float(np.mean(progs)),
                "mean_miss": float(np.nanmean(misses)),
                "success_rate": succ / n, "forced_frac": forced / n,
                "collision_frac": crash / n, "timeout_frac": tout / n,
                "mean_spawn_radius": float(np.mean(radii)),
                "nifo_live_frac": float(np.mean(live)),
                "spawn_ring": [float(ring[0]), float(ring[1])]}


# ----------------------------------------------------------------------------
#  Experiment registry and multi-seed launcher: Train on multiple seeds for robustness
# ----------------------------------------------------------------------------

def _train_defaults() -> Dict[str, object]:
    return {k: p.default for k, p in inspect.signature(train).parameters.items()}


HPARAM_KEYS: Tuple[str, ...] = tuple(
    k for k in inspect.signature(train).parameters
    if k not in IDENTITY_KEYS and k not in RUN_OPTION_KEYS)

BASE_CONFIG: Dict[str, object] = dict(
    # reward
    c_progress=0.0,
    # A2C
    episodes=20000, gamma=1.0, gae_lambda=1.0, lr=5e-4, critic_lr=1e-3,
    ent_coef=1e-3, ent_anneal_frac=0.5, trigger_kl_coef=0.05, trigger_kl_anneal_frac=0.4,
    critic_epochs=4, critic_minibatch=512, max_grad_norm=0.5, episodes_per_update=8,
    hidden=128, init_log_std=-0.5, metric="bullseye",
    # curriculum
    curriculum=True, success_radius=1.0, promote_rate=0.6, curriculum_window=100,
    spawn_ring=FULL_SPAWN_RING,          # = DEFAULT_STAGES[-1]
    # periodic full-task evaluation
    eval_every=500, eval_episodes=50,
    # NIFOs
    nifos=DEFAULT_NIFO_SPECS, nifo_from_stage=3, collision_penalty=25.0, c_prox=0.1,
    safety_margin=1.0, nifo_obs_frame="relative", nifo_physical_contact=False,
    init_from=None,
)

EXPERIMENTS: Dict[str, Dict[str, object]] = {
    "sparse_baseline":          dict(c_progress=0.0, gae_lambda=1.0,  curriculum=True),
    "shaped_gae":               dict(c_progress=2.0, gae_lambda=0.95, curriculum=True),
    "ablation_no_curr_sparse":  dict(c_progress=0.0, gae_lambda=1.0,  curriculum=False),
    "ablation_no_curr_shaped":  dict(c_progress=2.0, gae_lambda=0.95, curriculum=False),
    "ablation_shaped_mc":       dict(c_progress=2.0, gae_lambda=1.0,  curriculum=True),
}

# Short end-to-end check of the whole pipeline (python dandelion_a2c.py --smoke-suite).
SMOKE_OVERRIDES: Dict[str, object] = dict(
    episodes=8, episodes_per_update=2, eval_every=4, eval_episodes=3,
    baseline_episodes=0, log_every=4)

MANIFEST_COLUMNS: Tuple[str, ...] = (
    "exp_name", "seed", "c_progress", "gae_lambda", "curriculum", "episodes",
    "final_stage", "final_miss_200", "elapsed_sec", "checkpoint_path", "csv_path",
    "best_checkpoint_path", "best_episode", "best_eval_return_unshaped",
    "status", "finished_at",
)


def _check_base_config() -> None:
    """BASE_CONFIG must name every hyperparameter, with train()'s own defaults,
    so a standalone train() call and a registry run of sparse_baseline agree."""
    defaults = _train_defaults()
    missing = [k for k in HPARAM_KEYS if k not in BASE_CONFIG]
    extra = [k for k in BASE_CONFIG if k not in HPARAM_KEYS]
    drift = [k for k in HPARAM_KEYS if k in BASE_CONFIG
             and _json_safe(BASE_CONFIG[k]) != _json_safe(defaults[k])]
    if missing or extra or drift:
        raise RuntimeError(f"BASE_CONFIG out of sync with train(): missing {missing}, "
                           f"unknown {extra}, default drift {drift}")


_check_base_config()


class ConfigMismatchError(ValueError):
    """A completed run exists under this (exp_name, seed) with other hyperparameters."""


def resolve_run_config(exp_name: str, experiments: Optional[Dict[str, dict]] = None,
                       overrides: Optional[dict] = None) -> Tuple[dict, dict]:
    """BASE_CONFIG < experiments[exp_name] < overrides  ->  (hyperparameters, run_options).

    Unknown keys (typos) and launcher-managed keys raise instead of being ignored.
    """
    registry = EXPERIMENTS if experiments is None else experiments
    if exp_name not in registry:
        raise KeyError(f"unknown experiment {exp_name!r}; registered: {sorted(registry)}")
    _validate_exp_name(exp_name)
    spec, over = dict(registry[exp_name]), dict(overrides or {})
    for where, d in (("experiment " + repr(exp_name), spec), ("overrides", over)):
        bad = [k for k in d if k in LAUNCHER_MANAGED_KEYS]
        if bad:
            raise ValueError(f"{where} may not set {bad}: the launcher sets them")
        unknown = [k for k in d if k not in HPARAM_KEYS and k not in RUN_OPTION_KEYS]
        if unknown:
            raise KeyError(f"{where} has unknown setting(s) {unknown}; valid "
                           f"hyperparameters: {list(HPARAM_KEYS)}; run options: "
                           f"{[k for k in RUN_OPTION_KEYS if k not in LAUNCHER_MANAGED_KEYS]}")
    merged = {**BASE_CONFIG, **spec, **over}
    defaults = _train_defaults()
    hparams = {k: merged[k] for k in HPARAM_KEYS}
    run_opts = {k: merged.get(k, defaults[k]) for k in RUN_OPTION_KEYS
                if k not in LAUNCHER_MANAGED_KEYS}
    if hparams.get("nifos") is not None:
        resolve_nifos(hparams["nifos"])           # fail fast on a bad NIFO spec
    return hparams, run_opts


def _config_diff(saved: dict, requested: dict) -> List[str]:
    keys = sorted(set(saved) | set(requested))
    return [f"{k}: saved={saved.get(k, '<absent>')!r} requested={requested.get(k, '<absent>')!r}"
            for k in keys if saved.get(k, "<absent>") != requested.get(k, "<absent>")]


def _preflight(out_dir: str, exp_name: str, seed: int, hparams: dict,
               overwrite: bool) -> Tuple[str, str]:
    """Decide what to do with one run, without side effects.

    Returns (action, message), action in {"run", "skip", "mismatch"}.
    """
    P = run_paths(out_dir, exp_name, seed)
    tag = f"{exp_name} seed {seed}"
    if not os.path.exists(P["ckpt"]):
        return "run", f"[run] {tag}"
    if overwrite:
        return "run", f"[overwrite] {tag}: existing outputs will be replaced"
    if not os.path.exists(P["config"]):
        return "mismatch", (f"{tag}: {P['ckpt']} exists but {P['config']} is missing, so "
                            "its configuration cannot be verified")
    with open(P["config"]) as fh:
        saved = json.load(fh)
    diff = _config_diff(saved.get("hyperparameters", {}), _json_safe(hparams))
    if diff:
        return "mismatch", f"{tag}:\n      " + "\n      ".join(diff)
    status = saved.get("runtime", {}).get("status")
    if status == "complete":
        return "skip", f"[skip] {tag}: already completed with identical hyperparameters"
    return "run", f"[rerun] {tag}: previous run ended with status {status!r}; starting over"


def _append_manifest(path: str, summary: dict, out_dir: str) -> None:
    """Append one row. Called ONLY from the launcher's parent process."""
    row = {k: summary.get(k) for k in MANIFEST_COLUMNS}
    for k in ("checkpoint_path", "csv_path", "best_checkpoint_path"):
        if row[k]:
            row[k] = os.path.relpath(row[k], out_dir)
    row = {k: ("" if v is None else v) for k, v in row.items()}
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    if exists:
        with open(path, newline="") as fh:
            header = next(csv.reader(fh), [])
        if header != list(MANIFEST_COLUMNS):
            raise RuntimeError(f"{path} has a different header than MANIFEST_COLUMNS; "
                               "move it aside before appending")
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS))
        if not exists:
            w.writeheader()
        w.writerow(row)


def _run_job(job: dict) -> dict:
    """One training run. Top-level so it can be pickled into a worker process."""
    if job.get("torch_threads"):
        torch.set_num_threads(int(job["torch_threads"]))
    summary = train(exp_name=job["exp_name"], seed=job["seed"], out_dir=job["out_dir"],
                    xml_path=job["xml_path"], reuse_xml=True,
                    **job["hparams"], **job["run_options"])
    summary.pop("actor", None)
    summary.pop("critic", None)
    return summary


def run_experiments(only: Optional[Sequence[str]] = None,
                    seeds: Sequence[int] = (0, 1, 2),
                    out_dir: str = DEFAULT_OUT_DIR,
                    overrides: Optional[dict] = None,
                    experiments: Optional[Dict[str, dict]] = None,
                    workers: int = 1,
                    overwrite: bool = False,
                    xml_path: str = SHARED_XML_PATH) -> List[dict]:
    """HOW TO run experiments across seeds:

        run_experiments(only=["sparse_baseline"], seeds=(0, 1, 2))   # one experiment
        run_experiments(seeds=(0, 1, 2))                             # whole suite
        run_experiments(only=["shaped_gae"], seeds=(0,),             # quick check
                        overrides=SMOKE_OVERRIDES, out_dir=".../_smoke_suite")
        run_experiments(experiments={"my_exp": dict(c_progress=1.0)}, seeds=(0,))

    1. Preflight, before anything runs: resolve every run's config and compare
       with what is on disk. A completed run with identical hyperparameters is
       skipped; one with different hyperparameters raises ConfigMismatchError
       (pass overwrite=True, or use a new exp_name). Nothing is written if any
       run would mismatch.
    2. Regenerate the shared scene XML once (only if something will run).
    3. Train the remaining runs: sequentially (workers=1), or in a process pool
       (workers > 1; spawn context, one torch thread per worker). Only this
       parent process appends to <out_dir>/manifest.csv.

    Returns one summary dict per run (status "skipped" for skipped runs).
    """
    registry = EXPERIMENTS if experiments is None else dict(experiments)
    names = list(registry) if only is None else list(only)
    if isinstance(only, str):
        names = [only]
    seeds = [int(s) for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds in {seeds}")
    if not names or not seeds:
        raise ValueError("nothing to run: empty experiment or seed list")

    jobs: List[dict] = []
    results: List[dict] = []
    mismatches: List[str] = []
    print(f"[suite] {len(names)} experiment(s) x {len(seeds)} seed(s) -> "
          f"{os.path.abspath(out_dir)}")
    for name in names:
        hparams, run_opts = resolve_run_config(name, registry, overrides)
        for seed in seeds:
            action, msg = _preflight(out_dir, name, seed, hparams, overwrite)
            if action == "mismatch":
                mismatches.append(msg)
                continue
            print(f"  {msg}")
            if action == "skip":
                results.append({"exp_name": name, "seed": seed, "status": "skipped"})
                continue
            jobs.append({"exp_name": name, "seed": seed, "out_dir": out_dir,
                         "xml_path": xml_path, "hparams": hparams,
                         "run_options": run_opts,
                         "torch_threads": 1 if workers > 1 else None})
    if mismatches:
        raise ConfigMismatchError(
            "refusing to mix configurations under an existing experiment name "
            "(nothing was run):\n  " + "\n  ".join(mismatches)
            + "\nUse a new exp_name, restore the original settings, or pass overwrite=True.")
    if not jobs:
        print("[suite] nothing to run: every requested run is already complete")
        return results

    prepare_shared_xml(xml_path)          # once, before any run starts
    os.makedirs(out_dir, exist_ok=True)
    manifest = os.path.join(out_dir, "manifest.csv")
    t0 = time.time()
    if workers <= 1:
        for job in jobs:
            s = _run_job(job)
            _append_manifest(manifest, s, out_dir)
            results.append(s)
            if s["status"] == "interrupted":
                print("[suite] run interrupted; stopping the suite")
                break
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=int(workers),
                                 mp_context=mp.get_context("spawn")) as pool:
            futs = {pool.submit(_run_job, job): job for job in jobs}
            for fut in as_completed(futs):
                s = fut.result()
                _append_manifest(manifest, s, out_dir)
                results.append(s)
                print(f"[suite] finished {s['exp_name']} seed {s['seed']} ({s['status']})")
    print(f"[suite] {len(jobs)} run(s) in {time.time() - t0:.1f} s | manifest {manifest}")
    return results


# ----------------------------------------------------------------------------
#  CLI
# ----------------------------------------------------------------------------

def main():
    S = argparse.SUPPRESS
    p = argparse.ArgumentParser(
        description="Bullseye delivery + NIFO avoidance, vanilla A2C. Runs registered "
                    "experiments (EXPERIMENTS) across seeds; hyperparameter flags are "
                    "overrides on top of BASE_CONFIG + the experiment, and only flags you "
                    "actually pass are applied.")
    # -- what to run --
    g = p.add_argument_group("suite")
    g.add_argument("--exp-name", nargs="+", default=["sparse_baseline"], metavar="NAME",
                   help=f"registered experiment(s): {', '.join(EXPERIMENTS)}")
    g.add_argument("--all", action="store_true", help="run every registered experiment")
    g.add_argument("--seeds", nargs="+", type=int, default=None, metavar="S",
                   help="seeds to run (default: 0)")
    g.add_argument("--seed", type=int, default=None, help="shorthand for --seeds SEED")
    g.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR,
                   help="root folder for runs and manifest.csv (default: finalProject/runs)")
    g.add_argument("--workers", type=int, default=1, help="parallel runs (default 1)")
    g.add_argument("--overwrite", action="store_true",
                   help="re-train runs that already completed")
    g.add_argument("--list-experiments", action="store_true")
    # -- hyperparameter overrides (default: not passed -> not applied) --
    h = p.add_argument_group("hyperparameter overrides")
    h.add_argument("--c-progress", type=float, default=S,
                   help="progress-shaping coefficient c_d >= 0 (0 = sparse)")
    h.add_argument("--episodes", type=int, default=S)
    h.add_argument("--gamma", type=float, default=S)
    h.add_argument("--gae-lambda", type=float, default=S)
    h.add_argument("--lr", type=float, default=S, help="actor lr")
    h.add_argument("--critic-lr", type=float, default=S)
    h.add_argument("--ent-coef", type=float, default=S,
                   help="entropy bonus on the THRUST dims only")
    h.add_argument("--trigger-kl-coef", type=float, default=S,
                   help="pull the release gate toward a low-rate prior; annealed to 0")
    h.add_argument("--critic-epochs", type=int, default=S)
    h.add_argument("--episodes-per-update", type=int, default=S)
    h.add_argument("--hidden", type=int, default=S)
    h.add_argument("--metric", choices=sorted(METRICS), default=S)
    h.add_argument("--no-curriculum", dest="curriculum", action="store_const", const=False,
                   default=S, help="spawn on the full ring from episode 1")
    h.add_argument("--success-radius", type=float, default=S)
    h.add_argument("--promote-rate", type=float, default=S)
    h.add_argument("--spawn-ring", type=float, nargs=2, default=S, metavar=("LO", "HI"))
    h.add_argument("--eval-every", type=int, default=S,
                   help="full-task evaluation period in episodes (0 = off)")
    h.add_argument("--eval-episodes", type=int, default=S)
    h.add_argument("--nifo", dest="nifos", action="append", default=S, metavar="SPEC",
                   help="NIFO behaviour; repeat the flag for several (at most MAX_NIFOS). "
                        "none | static | static:X,Y,Z | "
                        "bounce[:SPEED[:DX,DY,DZ|rand[:X,Y,Z|intercept|arena]]]. "
                        "Default: bounce:1.5 (random horizontal heading, intercept start).")
    h.add_argument("--nifo-from-stage", type=int, default=S,
                   help="curriculum stage at which NIFOs switch on")
    h.add_argument("--collision-penalty", type=float, default=S)
    h.add_argument("--c-prox", type=float, default=S,
                   help="per-step proximity cost at contact; 0 disables it")
    h.add_argument("--safety-margin", type=float, default=S)
    h.add_argument("--nifo-obs-frame", choices=("relative", "world"), default=S)
    h.add_argument("--nifo-physical-contact", action="store_const", const=True, default=S)
    h.add_argument("--init-from", type=str, default=S, metavar="CKPT",
                   help="warm-start from a checkpoint (input layer is zero-padded)")
    # -- run options --
    r = p.add_argument_group("run options (not compared by the resume guard)")
    r.add_argument("--log-every", type=int, default=S)
    r.add_argument("--baseline-episodes", type=int, default=S,
                   help="scripted-controller episodes at the start of each run")
    r.add_argument("--device", type=str, default=S)
    r.add_argument("--png", dest="write_png", action="store_const", const=True, default=S,
                   help="also write <prefix>diag.png (needs kaleido)")
    r.add_argument("--render", action="store_const", const=True, default=S)
    # -- utilities --
    u = p.add_argument_group("utilities")
    u.add_argument("--baseline", type=int, nargs="?", const=20, default=None, metavar="N",
                   help="run the scripted controller for N episodes (viewer) and exit")
    u.add_argument("--smoke-test", action="store_true",
                   help="scripted baseline in the viewer + one 8-episode run (_smoke_test)")
    u.add_argument("--smoke-suite", action="store_true",
                   help="sparse_baseline + shaped_gae, seeds 0 1, SMOKE_OVERRIDES, into "
                        "<out-dir>/_smoke_suite")
    args = p.parse_args()
    try:
        _main(p, args)
    except ConfigMismatchError as exc:
        p.exit(2, f"\n[error] {exc}\n")


def _main(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    ns = vars(args)

    overrides = {k: ns[k] for k in HPARAM_KEYS + RUN_OPTION_KEYS if k in ns}
    if "spawn_ring" in overrides:
        overrides["spawn_ring"] = tuple(overrides["spawn_ring"])
    if "nifos" in overrides:
        try:
            resolve_nifos(overrides["nifos"])
        except (ValueError, TypeError) as exc:
            p.error(str(exc))
    seeds = args.seeds if args.seeds is not None else (
        [args.seed] if args.seed is not None else [0])

    if args.list_experiments:
        print("BASE_CONFIG:")
        for k, v in BASE_CONFIG.items():
            print(f"  {k:24s} {v!r}")
        print("EXPERIMENTS (overrides of BASE_CONFIG):")
        for k, v in EXPERIMENTS.items():
            print(f"  {k:26s} {v}")
        return
    if args.baseline is not None:
        run_baseline(args.baseline, seed=seeds[0],
                     metric=overrides.get("metric", BASE_CONFIG["metric"]),
                     nifos=overrides.get("nifos", BASE_CONFIG["nifos"]))
        return
    if args.smoke_test:
        nifo_specs = overrides.get("nifos", BASE_CONFIG["nifos"])
        run_baseline(3, seed=seeds[0], metric=overrides.get("metric", "bullseye"),
                     nifos=nifo_specs)
        kw = {**dict(episodes=8, episodes_per_update=2, baseline_episodes=0, log_every=4,
                     nifo_from_stage=0, eval_every=4, eval_episodes=2), **overrides}
        train(exp_name="_smoke_test", seed=seeds[0], out_dir=args.out_dir, **kw)
        print("\n[smoke test ok]")
        return
    if args.smoke_suite:
        run_experiments(only=["sparse_baseline", "shaped_gae"],
                        seeds=args.seeds or (0, 1),
                        out_dir=os.path.join(args.out_dir, "_smoke_suite"),
                        overrides={**SMOKE_OVERRIDES, **overrides},
                        workers=args.workers, overwrite=args.overwrite)
        print("\n[smoke suite ok]")
        return

    names = list(EXPERIMENTS) if args.all else args.exp_name
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        p.error(f"unknown experiment(s) {unknown}; registered: {list(EXPERIMENTS)}. "
                "Add new ones to EXPERIMENTS (or call run_experiments(experiments=...)).")
    run_experiments(only=names, seeds=seeds, out_dir=args.out_dir, overrides=overrides,
                    workers=args.workers, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
