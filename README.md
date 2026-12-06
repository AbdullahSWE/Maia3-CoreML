# Maia3-CoreML

Unofficial Core ML (fp16) conversion of [Maia-3](https://github.com/CSSLab/maia3) — a human-like chess move prediction engine by CSSLab (University of Toronto). Not affiliated with the Maia-3 authors.

## Models

| Variant | Parameters | Size (fp16) | Legal top-1 agreement vs. original |
|---|---|---|---|
| `maia3-3m-ablation-fp16.mlpackage` | 3,152,964 | ~6 MB | 100.00% (128/128) |
| `maia3-5m-fp16.mlpackage` | 5,230,084 | ~10 MB | 99.22% (127/128) |
| `maia3-23m-fp16.mlpackage` | 22,936,580 | ~46 MB | 99.22% (127/128) |
| `maia3-79m-fp16.mlpackage` | 78,899,716 | ~158 MB | 98.44% (126/128)* |

\* The 79M model's one disagreement was a near-tie (probability gap of 0.00076) and passed probability-level validation. Flagged here for transparency rather than claimed as equivalent to the others.

All four were converted with `coremltools==9.0` from the official `maia3` PyTorch checkpoints and validated against 128 positions, checking move-probability distribution, WDL head output, and ponder (thinking-time) head output.

## What the model outputs

Each model outputs:
- **Move logits** — a score for each of 4,352 possible UCI moves
- **WDL (win/draw/loss)** — predicted outcome probabilities
- **Ponder** — an auxiliary thinking-time-related prediction

`maia3_moves.json` is the index → UCI move lookup table (shared across all four models — load it once).

Confirm the exact Core ML input/output feature names for your build with:
```python
import coremltools as ct
m = ct.models.MLModel("maia3-5m-fp16.mlpackage")
print(m.input_description)
print(m.output_description)
```

## Usage (Swift)

See `Example.swift` for a minimal load + predict + decode example.

**Important:** Maia-3 internally treats the side to move as White. When predicting for Black, mirror the rank digits of the output move (`9 - rank`) before using it. See `Example.swift` for the mirroring function. This logic has not been independently verified against the official Maia-3 source beyond what's shown in that script — test it against known positions before relying on it.

## License

AGPL-3.0, matching the original Maia-3 license. See `LICENSE`.

## Citation

```
@inproceedings{monroe2026chessformer,
title={Chessformer: A Unified Architecture for Chess Modeling},
author={Daniel Monroe and George Eilender and Philip Chalmers and Zhenwei Tang and Ashton Anderson},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=2ltBRzEHyd}
}
```

Original repo: https://github.com/CSSLab/maia3
