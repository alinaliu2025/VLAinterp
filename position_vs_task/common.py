"""Shared by the position-vs-task scripts: config, grid, and scene setup."""

import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)          # experiments.py and singleVLA.py live there

MIDDLE = 4                        # pos_id of the grid center
SLOTS = ["1", "2", "3", "4", "5", "6", "7", "image"]


def load_config(path=os.path.join(HERE, "config.yaml")):
    with open(path) as f:
        return yaml.safe_load(f)


def grid_positions(cfg):
    """[(x, y)] for pos_id 0..8."""
    (cx, cy), d = cfg["grid"]["center"], cfg["grid"]["spacing"]
    return [(cx + i * d, cy + j * d) for i in (-1, 0, 1) for j in (-1, 0, 1)]


def is_normal(cfg, x, y):
    (x0, x1), (y0, y1) = cfg["normal_box"]["x"], cfg["normal_box"]["y"]
    eps = 1e-9
    return x0 - eps <= x <= x1 + eps and y0 - eps <= y <= y1 + eps


def load_tasks(cfg):
    """({short name: LIBERO task}, saved states of the scene task)."""
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[cfg["suite"]]()
    index = {suite.get_task(i).name: i for i in range(suite.n_tasks)}
    tasks = {k: suite.get_task(index[name]) for k, name in cfg["tasks"].items()}
    states = suite.get_task_init_states(index[cfg["tasks"][cfg["scene_task"]]])
    return tasks, states


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

def body_positions(env):
    """World position of every object and fixture except the table."""
    inner, sim = env.env, env.env.sim
    things = {**inner.objects_dict, **inner.fixtures_dict}
    return {name: sim.data.body_xpos[sim.model.body_name2id(o.root_body)].copy()
            for name, o in things.items() if name != "main_table"}


def bowl_tilt_deg(env, bowl):
    sim = env.env.sim
    body = sim.model.body_name2id(env.env.objects_dict[bowl].root_body)
    up = sim.data.body_xmat[body].reshape(3, 3)[2, 2]
    return float(np.degrees(np.arccos(np.clip(up, -1, 1))))


def bowl_contacts(env, bowl):
    """Names of the bodies the bowl is touching, other than itself and the table."""
    sim = env.env.sim
    m = sim.model
    root = lambda geom: m.body_rootid[m.geom_bodyid[geom]]
    me = m.body_rootid[m.body_name2id(env.env.objects_dict[bowl].root_body)]
    out = set()
    for c in sim.data.contact[:sim.data.ncon]:
        pair = {root(c.geom1), root(c.geom2)}
        if me in pair and len(pair) == 2:
            out.add(m.body_id2name((pair - {me}).pop()))
    return {n for n in out if n not in (None, "world", "table", "main_table")}


def set_scene(env, cfg, state, xy):
    """
    Load a saved state, move only the bowl's x and y, and let things settle.

    The cabinet, stove and wine rack are NOT part of the saved state: LIBERO
    draws their positions at every reset. Re-seeding right before the reset
    gives the same draw every time, for every position and task.

    Returns (obs, names of anything the bowl touched while settling).
    """
    from experiments import DUMMY_ACTION
    env.seed(0)
    env.reset()
    env.set_init_state(state)

    sim = env.env.sim
    joint = env.env.objects_dict[cfg["bowl"]].joints[-1]
    qpos = sim.data.get_joint_qpos(joint).copy()
    qpos[:2] = xy                                   # keep height and rotation
    sim.data.set_joint_qpos(joint, qpos)
    sim.data.set_joint_qvel(joint, np.zeros(6))
    sim.forward()

    touched = bowl_contacts(env, cfg["bowl"])
    for _ in range(cfg["settle_steps"]):
        obs, _, _, _ = env.step(DUMMY_ACTION)
        touched |= bowl_contacts(env, cfg["bowl"])
    return obs, touched
