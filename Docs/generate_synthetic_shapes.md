# `generate_synthetic_shapes.py` — Technical Notes

Developer-facing reference for the synthetic shape generator that samples from a pre-built ShapeWorks statistical shape model (SSM). This document explains what the script does, *why* it works the way it does, and where the implementation has sharp edges.

For user-facing instructions (installation, input preparation, running, output layout) see the top-level [`README.md`](../README.md). This page assumes you have already read that — specifically how multi-stage incremental models are built ([`multi_stage_incremental_axolotl.md`](./multi_stage_incremental_axolotl.md)) and how fixed domains can validate synthetic shapes ([`axolotl_fixed_domains.md`](./axolotl_fixed_domains.md)).

- [1. Purpose and scope](#1-purpose-and-scope)
- [2. The generative model — sampling from the PCA basis](#2-the-generative-model--sampling-from-the-pca-basis)
- [3. Z-score clipping and its implications](#3-z-score-clipping-and-its-implications)
- [4. Pipeline walkthrough](#4-pipeline-walkthrough)
- [5. Outputs and how to read them](#5-outputs-and-how-to-read-them)
- [6. Known issues and TODO inventory](#6-known-issues-and-todo-inventory)
- [7. References](#7-references)

---

## 1. Purpose and scope

`generate_synthetic_shapes.py` constructs synthetic shapes by sampling random variations from the learned PCA eigenbasis of an existing ShapeWorks model. It consumes a `Model_YYYYMMDD_HHMM/` directory produced by `multi_stage_incremental_axolotl.py`, samples z-scores for a subset of principal component modes, and uses those scores to build corresponding particle sets and warping the mean mesh into new shapes.

This script serves two roles in the pipeline:

1. **Synthetic shape generation** — produce test or validation shapes with known PC scores
2. **Input for fixed domains validation** — see [`axolotl_fixed_domains.md`](./axolotl_fixed_domains.md) §4.4, which explains how projecting these synthetic shapes onto the source model's eigenvectors provides a ground-truth comparison to verify correspondence quality

Usage:

```bash
python generate_synthetic_shapes.py <model_dir> [--num_shapes N] [--num_eigenvectors M] [--z_score_limit L] [--seed S]
```

| Argument | Required | Meaning |
|---|---|---|
| `model_dir` | Yes | Path to a ShapeWorks model directory containing the SSM (e.g., `Model_20260413_1502/`) |
| `--num_shapes` | No | Number of synthetic shapes to generate; default: 50 |
| `--num_eigenvectors` | No | Number of principal component modes to sample; default: 2 (i.e., the first two PCs) |
| `--z_score_limit` | No | Maximum absolute Z-score per mode, clipped after sampling; default: 3.0 |
| `--seed` | No | Random seed for reproducibility; default: None (falls back to time-based seed) |

The script has exactly one job: take a trained SSM and produce synthetic shapes from it. There are no optimization steps, no iterative refinement, no correspondence discovery — just forward sampling plus mesh warping. All the statistical heavy lifting was already done by `multi_stage_incremental_axolotl.py` when the model was built.

## 2. The generative model — sampling from the PCA basis

### 2.1 Input contract

The script loads four files from the model directory, each with a fixed path and naming convention:

| File | Path (relative to `model_dir`) | Source |
|---|---|---|
| `eigenvectors.csv` | `eigenvectors.csv` | `sw.ParticleShapeStatistics.PCA()` (§7 of [`multi_stage_incremental_axolotl.md`](./multi_stage_incremental_axolotl.md)) |
| `eigenvalues.csv` | `eigenvalues.csv` | Same PCA run |
| `overall_world_mean_shape.particles` | `multi_stage_incremental_axolotl_particles/overall_world_mean_shape.particles` | Model particles directory |
| `overall_mean.stl` | `overall_mean.stl` | Mean mesh from the multi-stage pipeline |

If any of these files are missing, the script raises a `FileNotFoundError` immediately (`:28-35`) and exits. No partial validation or graceful degradation — either you have a complete model directory or nothing works.

### 2.2 How displacement is constructed

The generative formula is straightforward linear combination:

$$\mathbf{x}_{\text{synthetic}} = \boldsymbol{\mu} + \sum_{j=0}^{k-1} z_j \sqrt{\lambda_j} \, \mathbf{v}_j$$

where:
- $\boldsymbol{\mu}$ is the flattened world mean particle set (shape: $3P$, one value per coordinate) — `mean_particles`, loaded from `.particles` file (`:40`)
- $\lambda_j$ is the $j$-th eigenvalue — `eigenvalues`, loaded from CSV (`:42`)
- $\mathbf{v}_j$ is the $j$-th eigenvector reshaped to $(P, 3)$ coordinates — `eigenvectors_subset` (`:62`)
- $z_j$ are the sampled standard normal scores, clipped to ±z_score_limit — `z_scores` (`:81`)
- $\sqrt{\lambda_j}$ is the scaling factor for each mode — `sqrt_eigenvalues[j]` (`:64`)

**Why $\sqrt{\lambda_j}$?** Eigenvalues represent variance along each principal component. Multiplying by $\sqrt{\lambda_j}$ converts the z-score (which is dimensionless, in units of standard deviation) back to the original particle-coordinate units. This is standard PCA interpretation — a z-score of 1 corresponds to one standard deviation ($\sqrt{\lambda}$) along that mode.

**Eigenvector reshaping.** The CSV stores eigenvectors as flattened 3D vectors, with each row representing one coordinate component across all shapes. For a model with $P=256$ particles, each eigenvector vector has shape $(768,)$ (flattened). The script reshapes this to $(P, 3, \text{num\_eigenvectors})` at `:56`:

```python
eigenvectors = eigenvectors_flat.reshape(num_particles, 3, -1)
```

This rearranges the flat vector so that each mode is a set of 3D particle displacements. The dimension check at `:46-47` confirms `eigenvectors_flat.shape[0] == num_particles * 3`; if this fails, the CSV was loaded from an incompatible model or has structural issues (wrong row count, missing delimiter).

### 2.3 Mesh warping

After constructing synthetic particle positions (`synthetic_particles = mean_particles + displacement`, `:86`), the script warps the mean mesh into a new surface geometry using ShapeWorks' built-in morphing mechanism:

```python
warper = sw.MeshWarper()
warper.generateWarp(mean_mesh, mean_particles)   # :75
warped_mesh = warper.buildMesh(synthetic_particles)  # :87
```

`generateWarp` sets up a correspondence between the mean mesh vertices and the reference particle positions. `buildMesh` then moves those vertices to match the new particle configuration, producing a topologically consistent deformation. The mean mesh provides the template topology; the particle set drives where each vertex ends up.

**Important caveat.** MeshWarper assumes the input particles form a valid correspondence — i.e., they lie reasonably close to the mean surface and maintain the manifold structure of the original mesh. If sampled z-scores push particles far from the mean (especially after clipping at ±3 standard deviations), the warping can produce degenerate or self-intersecting meshes. There is no quality check in the script itself (`:87-92`); malformed meshes are written to disk unconditionally.

## 3. Z-score clipping and its implications

### 3.1 Sampling and clipping

Each generated shape draws `num_eigenvectors` z-scores from a standard normal distribution, then clips them to the user-specified range:

```python
z_scores = np.random.normal(0, 1, num_eigenvectors)    # :80
z_scores = np.clip(z_scores, -z_score_limit, z_score_limit)  # :81
```

Default parameters: `num_eigenvectors=2`, `z_score_limit=3.0` (`main()` at `:159-161`). Only the first two PC modes are used by default — shapes vary along a 2D subspace of the full PCA space. This keeps the synthetic shapes anatomically plausible; using more modes (especially high-index ones with small eigenvalues) can produce erratic surface deformations that look pathological.

### 3.2 Why clipping matters

The default clip at ±3.0 means ~99.7% of sampled z-scores are accepted unaltered, but the tails are truncated. This has two practical consequences:

**Bias toward the mean.** Every generated shape is pulled inward from extreme PCA directions. The marginal effect depends on the mode's variance — a high-eigenvalue mode (like p0, which dominates 85% of total variance in this dataset) will still produce large displacements even after clipping, because $3 \times \sqrt{\lambda_0} \approx 3 \times 754 \approx 2262$ coordinate units of movement. Lower-eigenvalue modes change much less.

**Truncated tails suppress rare morphologies.** If the training set genuinely contains extreme outliers (e.g., a growth defect producing a very long limb bud), those shapes will have high PC scores that get clipped to ±3 before generation. The synthetic corpus will therefore cover only the central 99% of observed variation, never reproducing extremes.

### 3.3 Reproducibility

The default behavior is **non-reproducible**: if no seed is provided, a time-based one is created from `datetime.now().strftime("%H%M%S")` (`:7-10`). Running the script twice in different seconds produces different shapes. To reproduce an exact set, pass `--seed <int>` — the random seed is set via `np.random.seed(seed)` and affects all subsequent `np.random.normal` calls sequentially.

**Why time-based by default?** The intent is convenience for quick exploration; you don't need to specify a seed just to generate test shapes. For archival or reproducible workflows (e.g., saving synthetic shapes for later fixed domains validation), always use `--seed`.

## 4. Pipeline walkthrough

```
model_dir              → SSM directory (Model_YYYYMMDD_HHMM/)
    ↓                  → load eigenvectors, eigenvalues, mean particles, mean mesh
output_dir             → Synthetic_YYYYMMDD_HHMM/
particles/             → s0.particles ... s{n}.particles
meshes/                → s0.stl       ... s{n}.stl
pc_scores.csv          → shape labels + z-scores per mode
README.md              → Auto-generated documentation
```

### Step 1 — Input validation (`:28-35`)

Check that all four required files exist. Raise `FileNotFoundError` with the missing file path if any are absent. This is explicit and actionable — the error message tells you exactly which file is missing and where it was expected.

### Step 2 — Load data (`:37-59`)

Load eigenvectors (CSV, comma-delimited, skip row label), eigenvalues (CSV, same format), mean particles (space-delimited .particles file), and the mean mesh (STL via `sw.Mesh`). The eigenvector dimension is verified against the mean particle count at `:46-47`; mismatch raises a `ValueError` with an explanatory message.

Reshape the flat eigenvectors to `(num_particles, 3, num_eigenvectors)` (`:56`) and slice the first `num_eigenvectors` modes (`:62`). The eigenvalue array is similarly truncated (`:64`). Take square roots of the selected eigenvalues for scaling (`:64`).

### Step 3 — Create output directories (`:63-65`)

Create a timestamped output directory (`Synthetic_YYYYMMDD_HHMM/` at `:63`) with two subdirectories: `particles/` and `meshes/`. These are created via `os.makedirs(exist_ok=True)` so they won't fail if the script is run twice in the same minute (though the second run will overwrite files from the first).

### Step 4 — Set up MeshWarper (`:74-76`)

Instantiate `sw.MeshWarper()`, generate the warp mapping from the mean mesh to its reference particles. This happens once outside the generation loop since the warping template doesn't change between shapes.

### Step 5 — Generate shapes in a loop (`:78-109`)

For each shape index `i` from 0 to `num_shapes - 1`:

1. **Sample z-scores:** draw `num_eigenvectors` values from N(0,1), clip to ±z_score_limit (`:80-81`). Append to `z_scores_list` for later CSV output (`:82`).
2. **Compute displacement:** for each mode j, add $z_j \sqrt{\lambda_j} \mathbf{v}_j$ to the zero-initialized displacement vector (`:83-86`). This is the core generative step — the formula from §2.1 computed in Python.
3. **Construct synthetic particles:** `mean_particles + displacement` (`:86`). Note: this is element-wise addition on the flattened coordinate array; no reshaping is needed because both sides share the same $(3P)$ shape.
4. **Write particle file:** `np.savetxt(s{i}.particles, synthetic_particles)` (`:89`). The format matches ShapeWorks' standard particle layout.
5. **Build and write mesh:** `warper.buildMesh(synthetic_particles)`, then `.write(mesh_filename)` with STL output (`:87-92`). No error handling — if `buildMesh` produces a degenerate result, it is written as-is.

Progress prints every 10 shapes or on the last shape (`:95-98`).

### Step 6 — Write pc_scores.csv and README.md (`:111-135`)

Construct a CSV with one row per shape: shape label (e.g., `s0`, `s1`) followed by rounded z-scores. Z-scores are rounded to 3 decimal places (`:116`). The header is comma-separated mode labels: `shape,p0,p1,...` (where pN corresponds to the N-th PC mode used). Saved at `pc_scores_path`.

Generate a README.md with the generation parameters, output structure, and notes about z-score clipping and mesh warping. Written at `readme_path`.

## 5. Outputs and how to read them

### Timestamped output directory

Each run creates `Synthetic_YYYYMMDD_HHMM/` under the current working directory (`:63`). There is no user-controlled output path — this is a deliberate constraint; the script assumes you are running it from your project root or a dedicated working directory and that file discovery by name/path is local.

### File layout

```
Synthetic_YYYYMMDD_HHMM/
├── pc_scores.csv              # Z-scores per shape (shape label, p0, p1, ...)
├── particles/                 # ShapeWorks particle files (.particles format)
│   ├── s0.particles
│   ├── s1.particles
│   └── ...
├── meshes/                    # STL mesh files
│   ├── s0.stl
│   ├── s1.stl
│   └── ...
└── README.md                  # Auto-generated documentation with generation params
```

### Key files

| File | Description | How to read it |
|---|---|---|
| `pc_scores.csv` | One row per synthetic shape: label + z-score for each PC mode | Z-scores are clipped to ±z_score_limit and rounded to 3 decimals; shape labels (s0, s1, ...) map directly to particle/mesh file pairs |
| `particles/s{i}.particles` | Corresponding particle set in ShapeWorks format | Standard whitespace-delimited XYZ columns; can be opened in ShapeWorksStudio or read with `np.loadtxt()` |
| `meshes/s{i}.stl` | Warped mesh surface geometry | STL format; produced by MeshWarper from synthetic particles; topologically consistent with the mean mesh |
| `README.md` | Generation parameters and directory structure | Lists model_dir, num_shapes, num_eigenvectors, z_score_limit, seed; useful for quick parameter recall |

### Sanity check on generated shapes

If you plan to run `axolotl_fixed_domains.py` on these synthetic shapes (the primary validation workflow), verify that:
- The number of PC scores per shape in `pc_scores.csv` matches `num_eigenvectors`
- All z-scores are within ±z_score_limit (they should be, by construction)
- Particle files load without errors in ShapeWorksStudio — if they do not, the underlying model directory was loaded incorrectly or has structural issues

## 6. Known issues and TODO inventory

**No mesh quality validation.**
- `warper.buildMesh(synthetic_particles)` (`:87`) can produce degenerate meshes when z-scores push particles far from the mean surface. The script writes these to disk without checking for flipped faces, self-intersections, or collapsed elements. No triangle count check, no normal consistency test, no mesh repair attempt. If `num_eigenvectors` is large or `z_score_limit` exceeds ~3, degenerate outputs become likely. Consider adding a basic mesh quality filter (e.g., checking for zero-volume tetrahedra in the dual) before writing `.stl`.

**Z-score range has no geometric interpretability.**
- A z-score of 3.0 on mode p0 (the dominant PC, with eigenvalue ~568,552) produces a displacement magnitude of $3 \times \sqrt{568552} \approx 2262$ coordinate units — potentially extreme anatomical change. The same z-score on mode p2 (eigenvalue ~13,169) moves particles only ~360 units. The script applies clipping uniformly without weighting by eigenvalue magnitude or giving the user any geometric preview of what "±3" means for each specific mode. Document output carefully when using non-default `num_eigenvectors`; verify that sampled shapes look reasonable before trusting downstream analyses.

**No per-mode z-score scaling guidance.**
- The script treats all selected modes equally: each draws from N(0,1) independently. In practice, if the user wants to sample along a specific direction in PC space (e.g., "generate shapes varying only along the dominant growth axis"), they can set `num_eigenvectors=1`. But there is no built-in guidance about how many modes to use or which modes produce meaningful variation. A heuristic (e.g., recommending cumulative variance threshold) would help users choose sensible parameters.

**Fixed output directory naming convention.**
- Output directory uses only the current minute's timestamp (`Synthetic_YYYYMMDD_HHMM/`, `:63`). No user override parameter exists. If two separate runs occur within the same minute, the second will overwrite the first — silently discarding both meshes and particle files. The script has no append mode or conflict detection; it assumes single-run-at-a-time usage.

**Particle CSV dimension check is fragile.**
- At `:46-47`, the check `eigenvectors_flat.shape[0] != num_particles * 3` catches mismatched dimensions but only reports the expected vs. actual count. It does not explain what caused the mismatch (wrong model version, corrupted file, different particle count). If this error fires, verify that you are passing a model directory produced by `multi_stage_incremental_axolotl.py` with the same particle count.

**Cosmetic.**
- README.md generation uses an inline f-string (`:107-135`), duplicating the directory tree structure as code inside a Python string literal. This makes it fragile — if the actual output layout changes (e.g., adding a `transforms/` subdirectory), the README text must be edited in-code rather than via a template file or auto-discovery logic.
- The progress bar (`:95-98`) is manual print statements instead of any library; consider using `tqdm` if generating large batches (>100 shapes).

**Unused import.**
- `import argparse` at `:2` is only used in the `main()` block at the bottom. If someone refactors to call `generate_synthetic_shapes()` directly (e.g., from a test script or notebook), this import is unnecessary noise. Not harmful, just dead code if called programmatically.

## 7. References

- [`multi_stage_incremental_axolotl.md`](./multi_stage_incremental_axolotl.md) — explains the SSM construction pipeline; §5 describes Step 5 outputs (eigenvectors/eigenvalues/mean particles format) that this script consumes
- [`axolotl_fixed_domains.md`](./axolotl_fixed_domains.md) — §4.4 explains the synthetic shape validation path where this script's output is projected onto source eigenvectors to verify correspondence quality
- ShapeWorks, [MeshWarper](https://sciinstitute.github.io/ShapeWorks/latest/api/python.html#meshwarper) — documentation for `sw.MeshWarper.buildMesh()` mesh morphing mechanism
