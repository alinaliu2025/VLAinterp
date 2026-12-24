# Position vs task

Does OpenVLA keep the bowl's position while it works out which task it is doing?
The same images (10 scenes, bowl in 9 places) are shown with 3 instructions, and
every layer is measured for how strongly it depends on each.

Settings are in `config.yaml`. Outputs go to numbered run folders, as in
[`runs/RUNS.md`](../runs/RUNS.md).

| step | script | where |
|---|---|---|
| 1 | `make_images.py`: 90 images, `images.csv`, contact sheet | OSC |
| 2 | `run_model.py`: 270 runs, `hidden.npy`, `actions.csv` | OSC, GPU |
| 3 | `analyze.py`: `strength.csv`, `probe.csv` | CPU |
| 4 | `plot.py`: three figures (needs `predictions.md` filled in) | CPU |
| 5 | `rollouts.py`: 81 attempts, `follow_rate.csv` | OSC, GPU |

`test_analyze.py` checks step 3 on fake data and runs anywhere.

## Order of work (on OSC, from the repo root)

```bash
source env.sh
huggingface-cli download openvla/openvla-7b-finetuned-libero-goal   # about 15 GB, once
sbatch runs/run8/run8.sbatch      # small run: 1 scene, 27 model runs
sbatch runs/run11/run11.sbatch    # full run, after checking run8
python position_vs_task/plot.py --out_dir runs/run11
sbatch runs/run10/run10.sbatch    # rollouts, after showing the main figure
```

## Details that are easy to get wrong

- **One task supplies every scene.** The three tasks share a layout, but their
  saved states are different draws.
- **The furniture is re-drawn at every reset** and is not in the saved state, so
  `set_scene` re-seeds before each reset.
- **Layer 32 is taken before the final norm.** Hugging Face returns it after the
  norm, unlike layers 1 to 31.
- **The image average has no task strength.** Image tokens come before the
  instruction, so they are identical for all three. Those cells are left empty.
- **The scenes are chosen to avoid collisions.** They are the first 10 saved
  states where the bowl touches nothing at any position, so layouts with the plate
  close to the bowl are left out. The choice never looks at model output.
- **The scenes also differ in the arm's starting pose**, not only in where the
  other objects are. Both count as scene variation.
