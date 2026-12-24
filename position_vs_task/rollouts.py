"""
Step 5: when the bowl moves, does the arm follow it? (GPU, after the gate)

    python position_vs_task/rollouts.py --out_dir runs/run10
    python position_vs_task/rollouts.py --out_dir runs/run10 --analyze   (CPU)

9 positions x 3 tasks x 3 scenes = 81 attempts. Finished attempts are skipped
on resubmission. Writes rollouts.csv and follow_rate.csv.

"First closes" is the first step whose executed gripper command is close, the
same definition as experiments.py --mode failures.
"""

import argparse
import csv
import os

import numpy as np

import common
from experiments import (SEED, SanityCheckError, get_libero_image, make_env, model_input_image,
                         postprocess_action, set_seed_everywhere)

FIELDS = ["task", "pos_id", "scene", "success", "num_steps", "bowl_x", "bowl_y",
          "close_step", "close_x", "close_y", "close_to_bowl_cm"]


def read_rows(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def attempt(env, cfg, state, xy, policy):
    """One robot attempt. Returns (row values, frames)."""
    obs, _ = common.set_scene(env, cfg, state, xy)
    bowl_key = cfg["bowl"] + "_pos"
    row = {"bowl_x": obs[bowl_key][0], "bowl_y": obs[bowl_key][1],
           "close_step": "", "close_x": "", "close_y": "", "close_to_bowl_cm": ""}
    frames, done, step = [], False, 0
    while step < cfg["rollouts"]["max_steps"] and not done:
        img = get_libero_image(obs)
        frames.append(img)
        action = postprocess_action(policy(img))
        if row["close_step"] == "" and action[-1] > 0:       # +1 = close
            hand, bowl = obs["robot0_eef_pos"], obs[bowl_key]
            row.update(close_step=step, close_x=hand[0], close_y=hand[1],
                       close_to_bowl_cm=100 * np.linalg.norm(hand[:2] - bowl[:2]))
        step += 1
        try:
            obs, _, done, _ = env.step(action.tolist())
        except Exception as e:             # official eval: simulator error = fail
            print(f"[warn] env.step raised {type(e).__name__}: {e}; counting as fail")
            break
    row.update(success=int(done), num_steps=step)
    return row, frames


def check_same_scene(envs, cfg, state, xy):
    """The three tasks' environments must build the same scene from one state."""
    ref = None
    for name, env in envs.items():
        common.set_scene(env, cfg, state, xy)
        here = common.body_positions(env)
        ref = ref or here
        worst = max(100 * np.linalg.norm(here[n] - ref[n]) for n in ref)
        if set(here) != set(ref) or worst > cfg["max_other_shift_cm"]:
            raise SanityCheckError(f"{name}: scene differs from the first task by {worst:.2f} cm")
    print("[ok] all three tasks build the same scene")


def run(args, cfg):
    import torch
    from singleVLA import BASE_REPO, build_prompt, load_model

    path = os.path.join(args.out_dir, "rollouts.csv")
    os.makedirs(os.path.join(args.out_dir, "videos"), exist_ok=True)
    done = {(r["task"], int(r["pos_id"]), int(r["scene"])) for r in read_rows(path)}
    tasks, states = common.load_tasks(cfg)
    grid = common.grid_positions(cfg)
    envs = {k: make_env(t) for k, t in tasks.items()}
    check_same_scene(envs, cfg, states[cfg["rollouts"]["scenes"][0]], grid[common.MIDDLE])

    set_seed_everywhere(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model, dtype = load_model(cfg["model_id"], BASE_REPO, device)
    key = cfg["suite"] if cfg["suite"] in model.norm_stats else cfg["suite"] + "_no_noops"

    # Middle position first: if success is low there, stop and fix the setup.
    order = [common.MIDDLE] + [p for p in range(9) if p != common.MIDDLE]
    for p in order:
        for s in cfg["rollouts"]["scenes"]:
            for name, task in tasks.items():
                if (name, p, s) in done:
                    continue
                prompt = build_prompt(task.language)

                def policy(img):
                    inputs = processor(prompt, model_input_image(img)).to(device, dtype=dtype)
                    with torch.no_grad():
                        return model.predict_action(**inputs, unnorm_key=key, do_sample=False)

                row, frames = attempt(envs[name], cfg, states[s], grid[p], policy)
                if args.save_video:
                    import imageio
                    tag = "success" if row["success"] else "fail"
                    imageio.mimsave(os.path.join(args.out_dir, "videos", f"{name}_p{p}_s{s}_{tag}.mp4"),
                                    frames, fps=30)
                new = not os.path.isfile(path)
                with open(path, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow({"task": name, "pos_id": p, "scene": s, **row})
                closed = "never" if row["close_step"] == "" else row["close_step"]
                print(f"[attempt] {name} pos {p} scene {s}: "
                      f"{'SUCCESS' if row['success'] else 'fail'} in {row['num_steps']} steps, "
                      f"first close at step {closed}", flush=True)
    for env in envs.values():
        env.close()


def follow_rate(bowl, hand, group):
    """Slope of hand on bowl position, with a separate intercept per group."""
    center = lambda a: a - np.array([a[group == g].mean() for g in group])
    b, h = center(bowl), center(hand)
    return float((b * h).sum() / (b ** 2).sum()) if (b ** 2).sum() > 0 else np.nan


def analyze(args):
    rows = read_rows(os.path.join(args.out_dir, "rollouts.csv"))
    if not rows:
        raise SystemExit("rollouts.csv is missing or empty")
    ok = np.array([r["success"] == "1" for r in rows])
    middle = np.array([int(r["pos_id"]) == common.MIDDLE for r in rows])
    closed = [r for r in rows if r["close_step"] != ""]
    print(f"[success] middle position {ok[middle].sum()}/{middle.sum()}, "
          f"shifted {ok[~middle].sum()}/{(~middle).sum()}")
    print(f"[missing] gripper never closed in {len(rows) - len(closed)}/{len(rows)} attempts")

    out = []
    for name in ["all"] + list(dict.fromkeys(r["task"] for r in rows)):
        sel = [r for r in closed if name in ("all", r["task"])]
        rec = {"task": name, "attempts_used": len(sel)}
        for k in "xy":
            get = lambda c: np.array([float(r[c]) for r in sel])
            rec[f"follow_rate_{k}"] = (follow_rate(get(f"bowl_{k}"), get(f"close_{k}"),
                                                   np.array([r["task"] for r in sel]))
                                       if sel else np.nan)
        out.append(rec)
        print(f"[follow] {name:8s} x {rec['follow_rate_x']:.2f}  y {rec['follow_rate_y']:.2f}  "
              f"({len(sel)} attempts)")
    with open(os.path.join(args.out_dir, "follow_rate.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--save_video", action="store_true")
    args = ap.parse_args()
    if not args.analyze:
        run(args, common.load_config())
    analyze(args)


if __name__ == "__main__":
    main()
