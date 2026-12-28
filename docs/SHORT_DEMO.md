# Short final-model presentation demo

Reserve approximately 20–30 seconds of the seven-minute presentation for a silent task demonstration. Both presenters still need to speak. This clip is a selected qualitative example; show aggregate results elsewhere. Do not use a nominal successful task video as proof of recovery benefit.

After experiments finish, choose a completed successful episode recorded with the final selected checkpoint. Square currently has verified fresh-start results (10/10 versus the starting model's 0/10); this is a small-sample policy result, not a Square recovery benchmark. The final model decision may change after remaining results. Keep the original full episode, all unsuccessful episodes and the complete saved model output.

The export script adds English captions with task, method, seed, measured outcome, source time and playback speed. It keeps the complete episode at uniform speed, capped at 25 seconds by default, and preserves the first and last frame. It adds no music and synthesizes no robot action or missing footage. `demo-manifest.json` retains source/output hashes and exact source-frame indices. Original videos and weights are never modified.

## Export

Install `imageio`, `imageio-ffmpeg`, `Pillow` and `numpy` if not already available. Use the actual video, adjacent outcome record and selected checkpoint paths. Example for the verified Square model (step 13,888):

```bash
python scripts/export_short_demo.py \
  --task square \
  --video /path/to/full-output/confirmation/seed-44000.mp4 \
  --episode /path/to/full-output/confirmation/seed-44000.json \
  --checkpoint /path/to/full-output/artifacts/square/best.pt \
  --expected-checkpoint-sha256 11378d5761638113de3daa9717df797f836f9c00aa526a64ce64b74455a853f9 \
  --max-seconds 25 \
  --output /path/to/new/presentation-demo
```

Paths are examples: identify the actual confirmation folder in the full saved output. The intermediate Square ZIP omitted videos due to an old export filter; obtain them using `docs/SQUARE_REPORT_EXPORT.md`. Never retrain solely to export an existing video.

**Identity limitation:** Square's original per-seed JSON did not bind its video to a checkpoint hash. Before presenting, verify the parent evaluation request/selection manifest associates the confirmation directory with the chosen weights. The script checks supplied checkpoint bytes and the adjacent completed outcome, and explicitly records that this alone cannot independently prove which model generated the video. Can comparison videos additionally require their recorded episode video hash. Do not call a model “best” based only on the selected clip.

The output includes `presentation-demo.mp4`, `demo-manifest.json` and `README.md`. Watch the exported clip before adding it to slides. A synthetic local encoder test is not an exported robot demonstration. No actual final robot clip has been selected/exported by this change.
