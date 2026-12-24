"""
Step 1: the same scenes with the bowl in 9 places.

    python position_vs_task/make_images.py --out_dir runs/run9
    python position_vs_task/make_images.py --out_dir runs/run8 --scenes 0

Writes images/*.png (exactly what the model sees: rotated, resized to 224,
center-cropped), images.csv and contact_sheet.png. Exits with an error if any
check fails. Whether the bowl is fully visible has to be checked by eye on the
contact sheet.
"""

import argparse
import csv
import os

import numpy as np

import common
from experiments import get_libero_image, make_env, model_input_image, parse_range


def contact_sheet(images, scenes, path):
    """Rows are scenes, columns are positions."""
    from PIL import Image, ImageDraw
    size, top = 224, 16
    sheet = Image.new("RGB", (9 * size, len(scenes) * (size + top)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, s in enumerate(scenes):
        for p in range(9):
            xy = (p * size, r * (size + top))
            draw.text((xy[0] + 4, xy[1] + 2), f"scene {s}  pos {p}", fill="black")
            sheet.paste(images[s, p], (xy[0], xy[1] + top))
    sheet.save(path)


def main():
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--scenes", help="e.g. 0 or 0-9 (default: config.yaml)")
    args = ap.parse_args()

    cfg = common.load_config()
    scenes = parse_range(args.scenes) if args.scenes else cfg["scenes"]
    grid = common.grid_positions(cfg)
    tasks, states = common.load_tasks(cfg)
    os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)

    env = make_env(tasks[cfg["scene_task"]])
    images, bodies, rows, problems = {}, {}, [], []
    for s in scenes:
        for p, (x, y) in enumerate(grid):
            obs, touched = common.set_scene(env, cfg, states[s], (x, y))
            image_id = f"s{s}_p{p}"
            img = model_input_image(get_libero_image(obs))
            path = os.path.join(args.out_dir, "images", image_id + ".png")
            img.save(path)
            if not np.array_equal(np.array(Image.open(path)), np.array(img)):
                problems.append(f"{image_id}: PNG does not reload to the same pixels")

            images[s, p] = img
            bodies[s, p] = common.body_positions(env)
            bx, by = bodies[s, p][cfg["bowl"]][:2]
            err = 100 * np.hypot(bx - x, by - y)
            tilt = common.bowl_tilt_deg(env, cfg["bowl"])
            if touched:
                problems.append(f"{image_id}: bowl touches {sorted(touched)}")
            if err > cfg["max_target_error_cm"]:
                problems.append(f"{image_id}: bowl settled {err:.2f} cm from its target")
            if tilt > cfg["max_tilt_deg"]:
                problems.append(f"{image_id}: bowl is tilted {tilt:.1f} degrees")
            rows.append(dict(
                image_id=image_id, scene=s, pos_id=p, x_target=round(x, 6), y_target=round(y, 6),
                x_actual=round(bx, 6), y_actual=round(by, 6),
                normal_or_shifted="normal" if common.is_normal(cfg, x, y) else "shifted",
                target_error_cm=round(err, 4), tilt_deg=round(tilt, 3)))
        for row in rows[-9:]:
            here, ref = bodies[s, row["pos_id"]], bodies[s, common.MIDDLE]
            shift = {n: 100 * np.linalg.norm(here[n] - ref[n]) for n in ref if n != cfg["bowl"]}
            worst = max(shift, key=shift.get)
            row["max_other_shift_cm"] = round(shift[worst], 4)
            if shift[worst] > cfg["max_other_shift_cm"]:
                problems.append(f"{row['image_id']}: {worst} moved {shift[worst]:.2f} cm")
        print(f"[ok] scene {s} rendered", flush=True)
    env.close()

    with open(os.path.join(args.out_dir, "images.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    contact_sheet(images, scenes, os.path.join(args.out_dir, "contact_sheet.png"))

    for name in ("target_error_cm", "tilt_deg", "max_other_shift_cm"):
        print(f"[check] largest {name}: {max(r[name] for r in rows)}")
    if problems:
        print("\n".join("[FAIL] " + p for p in problems))
        raise SystemExit("Checks failed. For collisions, set grid.spacing to 0.02 in "
                         "config.yaml and rerun.")
    print(f"[done] {len(rows)} images. Now look at {args.out_dir}/contact_sheet.png")


if __name__ == "__main__":
    main()
