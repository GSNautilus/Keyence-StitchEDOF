# Keyence-StitchEDOF

Keyence-StitchEDOF takes a tiled Z-stack from a Keyence microscope and produces one
in-focus image of the whole sample. It collapses each tile's Z-stack into a single sharp image,
then aligns and stitches the tiles. It runs on the CPU, or faster on a GPU.

![Stitched extended-depth-of-field image](media/portfolio.png)

*A stitched extended-depth-of-field image made with Keyence-StitchEDOF.*

## Use

Keyence-StitchEDOF makes the whole-section, in-focus images used for dendritic-spine counts in Golgi-Cox–stained tissue in the Mayer-Pröschel lab at the University of Rochester Medical Center. Lab members use it on their own Keyence datasets, and it is part of the image analysis in manuscripts now in preparation.

## How it works

`stitchedof.py` performs two steps for tiled Keyence datasets:
1. Per-tile extended depth-of-field (EDOF) collapse from Z-stacks. Each pixel is taken from the Z-plane where a combined intensity and local-variance score is highest.
2. Global tile stitching into one output TIFF. Tiles are aligned by phase correlation, and overlaps are blended with a linear ramp.

| One Z-plane (of 150, 0.5 µm apart) | One tile after the EDOF step |
|---|---|
| ![A single Z-plane](media/single_z_plane.png) | ![An EDOF tile](media/edof_tile.png) |

The two example images above are from different fields of view.

The script expects an input folder containing:
- Tile TIFF files named like `..._00001_Z001.tif` or `..._00001_Z001_CH4.tif`
- Exactly one `.gci` file (used to read row/column grid size)

## Requirements

- Python packages: `numpy`, `tifffile`, `scipy`, `tqdm`, `torch`
- CUDA-enabled PyTorch is optional; when a GPU is available it is used for both the EDOF step and phase-correlation stitching.

PyTorch install:
- https://pytorch.org/get-started/locally/

## Usage

```bash
python stitchedof.py <input_dir> [output]
```

- `input_dir`: required directory containing TIFF tiles and one `.gci`
- `output`: optional output TIFF path or filename
  - If omitted, default output is: `<input_dir>/<input_dir_name>_stitched.tif`

Examples:

```bash
python stitchedof.py data
python stitchedof.py data custom_output.tif
python stitchedof.py data /tmp/out/final.tif --workers 4 --overlap 0.3
python stitchedof.py data --tilestitch
```

## Options

- `--patch_size N` EDOF local-statistics window size (default: `7`)
- `--alpha A` EDOF score mixing factor in `[0,1]` (default: `0.7`)
- `--workers N` multiprocessing workers for EDOF tiles (default: CPU count)
- `--edofsave BOOL` save per-tile EDOF TIFFs (`true/false`, default: `false`)
- `--overlap F` fractional tile overlap for alignment/blending (default: `0.3`)
- `--tilestitch` use legacy single-tile row anchoring instead of default full-row overlap stitching

## Notes

- Default stitching mode is row-based (`ROWSTITCH`), which aligns rows using full overlap strips.
- `--tilestitch` switches to legacy behavior using one anchor tile pair per row.
- Runtime console output reports stitching mode and device (`CPU` or `CUDA`).
