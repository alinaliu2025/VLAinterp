"""
Step 2: run OpenVLA on every image with each of the 3 instructions (GPU).

    python position_vs_task/run_model.py --out_dir runs/run11

Reads images.csv and images/ from --out_dir. Writes:
    hidden.npy    [task, position, scene, layer, slot, 4096] float16
                  layer i is the output of decoder layer i + 1
                  slots 0-6 are the states that predict action tokens 1-7,
                  slot 7 is the average over the 256 image tokens
    actions.csv   the 7 decoded action values and token ids per run
    meta.json     task order, scenes, prompts

Hugging Face returns the last layer AFTER the final norm, unlike layers 1-31.
The raw layer 32 output is captured from the input of the norm instead, so all
32 layers are on the same footing.
"""

import argparse
import csv
import json
import os

import numpy as np

import common
from experiments import (ACTION_NAMES, N_IMAGE_PATCHES, SEED, SanityCheckError,
                         generate_with_hidden, set_seed_everywhere,
                         verify_against_predict_action, verify_patch_positions)

N_VERIFY = 5       # images on which to compare with predict_action and rerun


def pack_layers(hidden, img, raw, norm):
    """
    hidden [7, L+1, d] and img [L+1, 256, d] come from generate_with_hidden (entry
    0 is the embeddings, entry L is post-norm). raw holds the final norm's input
    for each of the 7 passes. Returns [L, 8, d] with raw layer outputs throughout.
    """
    import torch
    if len(raw) != hidden.shape[0]:
        raise SanityCheckError(f"final norm ran {len(raw)} times, expected {hidden.shape[0]}")
    last = torch.stack([r[0, -1] for r in raw])                      # [7, d]
    if not torch.allclose(norm(last).float(), hidden[:, -1].float(), atol=1e-2, rtol=1e-2):
        raise SanityCheckError("norm(raw last layer) does not match the returned last state")
    slots = torch.cat([hidden[:, 1:-1], last[:, None]], dim=1)       # [7, L, d]
    patches = torch.cat([img[1:-1], raw[0][:, 1:1 + N_IMAGE_PATCHES]])  # [L, 256, d]
    image = patches.float().mean(dim=1)                              # [L, d]
    return torch.cat([slots.float().transpose(0, 1), image[:, None]], dim=1)


def main():
    import torch
    from PIL import Image
    from singleVLA import BASE_REPO, build_prompt, get_final_norm_and_head, load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    cfg = common.load_config()

    with open(os.path.join(args.out_dir, "images.csv"), newline="") as f:
        table = {(int(r["scene"]), int(r["pos_id"])): r for r in csv.DictReader(f)}
    scenes = sorted({s for s, _ in table})
    assert len(table) == 9 * len(scenes), "images.csv is not a full grid"

    tasks, _ = common.load_tasks(cfg)
    prompts = {k: build_prompt(t.language) for k, t in tasks.items()}
    for k, p in prompts.items():
        print(f"[prompt] {k}: {p!r}")

    set_seed_everywhere(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model, dtype = load_model(cfg["model_id"], BASE_REPO, device)
    key = cfg["suite"] if cfg["suite"] in model.norm_stats else cfg["suite"] + "_no_noops"
    assert key in model.norm_stats, f"{key} not in {list(model.norm_stats)}"
    norm, _ = get_final_norm_and_head(model)
    raw = []
    norm.register_forward_pre_hook(lambda module, inputs: raw.append(inputs[0].detach()))

    def run(inputs):
        raw.clear()
        with torch.no_grad():
            action, tokens, hidden, img = generate_with_hidden(
                model, inputs, key, image_hidden=True)
            states = list(raw)
            return action, tokens, hidden, img, pack_layers(hidden, img, states, norm)

    cells = [(s, p) for s in scenes for p in range(9)]
    verify = {cells[i] for i in np.linspace(0, len(cells) - 1, N_VERIFY).astype(int)}
    out, first_embedding, rows = None, None, []
    for j, (s, p) in enumerate(cells):
        rec = table[s, p]
        image = Image.open(os.path.join(args.out_dir, "images", rec["image_id"] + ".png"))
        for t, name in enumerate(tasks):
            inputs = processor(prompts[name], image).to(device, dtype=dtype)
            action, tokens, hidden, img, packed = run(inputs)

            # Slot 1 is always the same prompt token, so its input embedding
            # must be identical in every run. If not, the indexing is wrong.
            embedding = hidden[0, 0].clone()
            if first_embedding is None:
                first_embedding = embedding
            if not torch.equal(embedding, first_embedding):
                raise SanityCheckError(f"{rec['image_id']}/{name}: slot 1 embedding differs")
            if (s, p) in verify:
                verify_against_predict_action(model, inputs, key, action)
                verify_patch_positions(model, inputs, img)
                if not np.array_equal(run(inputs)[1], tokens):
                    raise SanityCheckError(f"{rec['image_id']}/{name}: rerun gave another action")

            arr = packed.to(torch.float16).cpu().numpy()
            if not np.isfinite(arr).all():
                raise SanityCheckError(f"{rec['image_id']}/{name}: NaN or infinite hidden state")
            if out is None:
                out = np.empty((len(tasks), 9, len(scenes)) + arr.shape, dtype=np.float16)
            out[t, p, scenes.index(s)] = arr
            rows.append({"task": name, "pos_id": p, "scene": s, "image_id": rec["image_id"],
                         "x_actual": rec["x_actual"], "y_actual": rec["y_actual"],
                         **{f"action_{n}": float(a) for n, a in zip(ACTION_NAMES, action)},
                         **{f"token_{i + 1}": int(k) for i, k in enumerate(tokens)}})
        if (j + 1) % 9 == 0:
            print(f"[ok] {3 * (j + 1)}/{3 * len(cells)} runs", flush=True)

    tmp = os.path.join(args.out_dir, "hidden.tmp.npy")
    np.save(tmp, out)
    os.replace(tmp, os.path.join(args.out_dir, "hidden.npy"))
    with open(os.path.join(args.out_dir, "actions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump({"model_id": cfg["model_id"], "tasks": list(tasks), "scenes": scenes,
                   "prompts": prompts, "dtype": str(dtype), "shape": out.shape}, f, indent=2)
    print(f"[done] hidden.npy {out.shape}; predict_action and rerun checks passed on "
          f"{len(verify)} images x {len(tasks)} instructions")


if __name__ == "__main__":
    main()
