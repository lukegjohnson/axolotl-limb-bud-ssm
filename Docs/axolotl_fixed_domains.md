# `axolotl_fixed_domains.py` — Technical Notes

Developer-facing reference for the fixed domains workflow that applies an existing multi-stage incremental shape model to new axolotl limb bud shapes. This document explains what the script does, *why* each strategy is there, and where the implementation has sharp edges.

For user-facing instructions (installation, input preparation, running, output layout) see the top-level [`README.md`](../README.md). This page assumes you have already read that — specifically the section on building multi-stage incremental models (§5 of [`multi_stage_incremental_axolotl.md`](./multi_stage_incremental_axolotl.md)).

- [1. Purpose and scope](#1-purpose-and-scope)
- [2. Why fixed domains are needed](#2-why-fixed-domains-are-needed)
- [3. Stage matching via surface distance](#3-stage-matching-via-surface-distance)
- [4. PCA projection onto source model eigenvectors](#4-pca-projection-onto-source-model-eigenvectors)
- [5. Pipeline walkthrough](#5-pipeline-walkthrough)
- [6. Outputs and how to read them](#6-outputs-and-how-to-read-them)
- [7. Known issues and TODO inventory](#7-known-issues-and-todo-inventory)
- [8. References](#8-references)

---

## 1. Purpose and scope

`axolotl_fixed_domains.py` takes an existing multi-stage incremental shape model (a `Model_YYYYMMDD_HHMM/` directory produced by `multi_stage_incremental_axolotl.py`) and uses that model's established particle correspondence to fit particle sets to the new shapes. The new shapes live in a separate input directory (`Data_fd/` by convention).

The result is a combined ShapeWorks project (`FD.swproj`) containing both the original source shapes — with their particles **locked** in place — and the new shapes with optimized corresponding particles consistent with the source model. PCA scores are computed from this extended model, and all shapes are also projected onto the source model's eigenvectors for cross-model comparability (see §4).

Usage:

```bash
python axolotl_fixed_domains.py <source_model_dir> <data_dir> [--output_dir DIR] [--no_launch]
```

| Argument | Required | Meaning |
|---|---|---|
| `source_model_dir` | Yes | Path to the multi-stage incremental model directory (e.g., `Model_20260413_1502/`) |
| `data_dir` | Yes | Directory containing new STL meshes to fit (e.g., `Data_fd/`) |
| `--output_dir` | No | Output directory; defaults to timestamped `Output_fd/limb_bud_fixed_domains_YYYYMMDD_HHMM/` |
| `--no_launch` | No | Skip launching ShapeWorksStudio after optimization |

Two required positional arguments and two optional flags. This simplicity is deliberate — the script has exactly one job, no parameter tuning, no decision points exposed to the user beyond output location and whether to inspect interactively. That's by design: fixed domains is a deployment tool, not a research sandbox.

The pipeline runs in three phases (see §5):
1. **Stage matching** — each new shape finds its closest existing developmental stage mean mesh using bidirectional PointToCell surface distance
2. **Project setup + optimization** — source shapes are copied as fixed domains; new shapes are initialized from their matched landmark particles and optimized against them
3. **Results saving** — PCA scores from the combined model, projection onto source eigenvectors, README generation

## 2. Why fixed domains are needed

This is the framing for everything the script does. Refer to §2 of [`multi_stage_incremental_axolotl.md`](./multi_stage_incremental_axolotl.md) for the correspondence problem in general — this section focuses on the specific constraint that the fixed domains workflow imposes.

When you extend an existing shape model with new shapes, you have two conflicting objectives:

- **Preserve** the established correspondence on source shapes (otherwise downstream analyses — PCA scores, group comparisons, synthetic shape generation — are all invalidated)
- **Establish** correspondence on the new shapes so they participate meaningfully in the model

ShapeWorks' fixed domains mechanism solves this by declaring certain shapes "fixed" — their particle positions are locked during optimization and never updated. Only non-fixed shapes (the new ones) optimize against surface constraints, essentially learning to place their particles on the source shape geometry without altering the source themselves.

**The critical constraint.** Fixed domains requires that *source* shapes already have valid particle sets when they enter the pipeline (`utils.py:1018-1027` — `setup_project` raises an explicit error if world or local particles are missing). This is why the script always loads from an existing model rather than building correspondence from scratch. The source shapes must arrive pre-correspondenced, which is exactly what `multi_stage_incremental_axolotl.py` produces.

The downstream implication: **the extended model's PCA eigenbasis is a superset operation**. Adding new shapes increases the sample size (N−1 components for N total shapes), but the eigenvectors themselves are recomputed from scratch on the combined particle matrix — they are not inherited or aligned with the source basis. This is why §4 projects everything back onto source eigenvectors.

## 3. Stage matching via surface distance

### 3.1 The problem

New shapes arriving from `data_dir` do not come pre-labeled with correspondence information. They are bare STL meshes — no particles, no landmarks. Yet `setup_project` needs particle files to initialize each new shape's optimization. Where does that initialization come from?

The answer: **the closest existing stage mean mesh**, chosen by surface distance. The script compares each new shape against all five developmental stage mean meshes (Stage_44 through Stage_47 and any intermediate), picks the nearest, and returns that stage's world mean particle file as a per-shape landmark (`find_closest_stage_mean_mesh`, `:15-68`).

### 3.2 Why bidirectional PointToCell distance

The matching metric is the symmetric average of forward and backward PointToCell distances (`:49-50`):

```python
distances_forward, _ = mean_mesh.distance(target_mesh)
distances_backward, _ = target_mesh.distance(mean_mesh)
mean_distance = (np.mean(distances_forward) + np.mean(distances_backward)) / 2
```

Three reasons this matters:

**Forward only penalizes the source model.** PointToCell computes per-point distances from every vertex of mesh A to its closest point on the surface of mesh B. Forward-only (`mean_mesh → target_mesh`) measures how far the *stage mean mesh's* surface deviates from the new shape. Any noise, irregularities, or sampling artifacts in the stage mean mesh would inflate the score regardless of whether the new shape itself is well-matched anatomically.

**Backward only misses extensions.** The inverse (`target_mesh → mean_mesh`) measures how far the new shape extends beyond the stage mean surface. A new shape with additional surface detail not present in the reference (e.g., a more developed limb tip) would appear distant even though its overall morphology is similar. Forward distance would correctly show proximity; backward distance would not.

**The symmetric average is unbiased.** `(mean_fwd + mean_bwd) / 2` gives a distance measure that penalizes genuine geometric mismatch without being skewed by which direction the comparison runs. This is ShapeWorks' own default distance mode (`mesh.distance()`, no explicit mode selection), and the script adopts it because it produces sensible rankings — at least for shapes within the known developmental range.

### 3.3 Particle files as landmarks

Once the closest stage is identified (`:51-60`), the function returns that stage's world particle file:

```python
particles_dir = os.path.join(source_project_dir, "multi_stage_incremental_axolotl_particles")
world_particles_path = os.path.join(particles_dir, f"{closest_stage}_world_mean_shape.particles")
```

These particles are then passed to `setup_project` as `landmark_files`, one per new shape, with `per_shape_landmarks=True`. This means each new shape gets its own matching landmark rather than all shapes being initialized from a single mean — two anatomically similar new shapes could land on different stages and receive correspondingly different initial particle distributions. (See `utils.py:1058-1071` for the per-shape landmark copy logic, which avoids long absolute path issues on Windows.)

**Important caveat.** The stage boundaries in the source model were originally defined manually and are somewhat fuzzy. The matching logic has no confidence threshold — it always returns *some* stage, even if a new shape genuinely falls outside the training set range (e.g., Stage 48 or an uncharacterized condition). Such shapes will still be matched to whichever of the five stages is geometrically nearest, and optimization may produce poor results. Document outputs carefully when working with shapes from unfamiliar conditions; check whether the assigned stage makes anatomical sense before trusting the correspondence.

## 4. PCA projection onto source model eigenvectors

This is the core reason `save_results()` exists, and it deserves careful reading because two different PCA analyses are produced with different purposes that are easy to conflate.

### 4.1 What gets computed

The function produces **two** separate PCA score files plus copies of the source model's eigenvectors and eigenvalues:

| File | Basis | Shapes included | Components |
|---|---|---|---|
| `pca_scores.csv` | Combined (source + new) extended model | All N shapes | N−1 |
| `source_pca_scores.csv` | Source model eigenvectors only | All N shapes | P (from source) |
| `source_eigenvectors.csv` | Copied from source model | — | 768 × P |
| `source_eigenvalues.csv` | Copied from source model | — | P |

The extended PCA (`pca_scores.csv`) is straightforward: compute PCA on the full combined particle matrix with `domainsPerShape=1` (`:204-205`). Component count = N−1 where N is the total number of shapes in the extended project. This shows what the *extended* model looks like.

The source projection (`source_pca_scores.csv`) is more subtle — and also the reason this workflow is useful. Three reasons exist:

### 4.2 Reason 1 — Cross-model comparison via common reference

When you run fixed domains with different batches of new shapes (e.g., add Group A shapes in one session, then Group B in another), each run produces its own PCA basis because the extended model's eigenbasis is recomputed from scratch on the combined particle matrix. The eigenvectors change between runs, which means **the PC scores are directly incomparable** — score 2.5 in one run does not mean the same thing as score 2.5 in another.

Projecting all shapes onto the source model's fixed eigenvectors eliminates this problem. Regardless of how many new shapes you add or in what order, the reference basis stays constant. You can then compare projected scores across runs knowing they share the same coordinate system.

*Assumption to record:* this approach assumes the extended model stays sufficiently close to the source that the projection is meaningful. If the extended model drifts far from the source (see §4.3), the projections become approximations rather than exact representations. This is acceptable when new shapes are a small fraction of the original cohort, but degrades as batch size grows.

### 4.3 Reason 2 — Model shift evaluation

Comparing `pca_scores.csv` against `source_pca_scores.csv` reveals how much the fixed domains optimization changed the model relative to its starting point. You can quantify this by:

- **Average particle error:** compute the mean Euclidean distance between particles in the extended model and their source-projected positions
- **Shape statistics differences:** compare group means, variance patterns, or individual shape trajectories before vs. after extension

For small additions (e.g., 5–10 new shapes on a 36-shape source), shifts are expected to be minimal. For large batches (approaching or exceeding the original count), the extended model's basis will diverge meaningfully from the source, and this comparison becomes essential for evaluating whether the extension is reasonable or has introduced artefacts.

**Recommendation:** keep the number of additional shapes small relative to the source cohort size. Exact thresholds have not been empirically tested — they depend on dataset complexity, particle count, and optimization convergence — but the rule of thumb is that new batches should be a minority (roughly ≤ 25%) of the original shape count for the projection-based analysis to remain reliable.

### 4.4 Reason 3 — Synthetic shape validation

Synthetic shapes generated from the source model (via `generate_synthetic_shapes.py`) carry known ground truth PC scores because they are constructed by adding PCA-mode perturbations to the mean shape and then reconstructing meshes. When you run fixed domains on these synthetic shapes, the expected comparison is **projected score vs. ground truth** — not extended-model score, because the extended basis is different from what generated the ground truths.

This is the primary validation path for the fixed domains workflow: if projected scores match ground truths closely (within reconstruction error), the pipeline successfully recovered known correspondence on new shapes. If they diverge systematically, there is a correspondence problem in the optimization (typically surface matching failures or stage mis-matching).

> **Note**: don't worry too much about small numbers of mismatched scores. If the training shapes aren't exactly normally distributed, then the synthetic shape generation may select PC scores that don't represent "real" limb buds and aren't close to a growth stage reference. This can often be seen if more than 2 synthetic PCs are large (more than about $\pm$ 2s.d.). 

### 4.5 How projection works

The projection itself is computed at `:219-237`:

```python
source_eigenvectors = pd.read_csv(source_eigenvectors_path).values
source_mean = np.loadtxt(source_mean_path)

for i in range(len(world_point_files)):
    world_particles = np.loadtxt(world_point_files[i])
    centered = world_particles.flatten() - source_mean.flatten()
    scores = centered @ source_eigenvectors
```

Note: this is a linear projection (`(x − μ)ᵀW`, where W = source eigenvector matrix). It does not re-run PCA or compute residuals — it simply answers "where would these particle positions lie in the source model's coordinate system?" For source shapes, the scores should approximately match their original PC scores (exactness depends on whether particles changed during fixed domains optimization; they shouldn't have, since those shapes are fixed).

## 5. Pipeline walkthrough

```
Data_fd/*.stl              → new unlabelled shapes for fitting
Source model               → Stage_*_mean.stl + per-stage particles
    ↓ find_closest_stage_mean_mesh    [bidirectional PointToCell distance]
landmark_files = [...]     → per-new-shape particle initialization files
setup_project(...)         → copy source as fixed, add new with landmarks
FD.swproj                  → combined fixed domains project
shapeworks optimize        → optimize only on non-fixed (new) shapes
save_results               → PCA, projection, README
ShapeWorksStudio           → optional manual inspection
```

### Phase 1 — Stage matching (`:116-129`)

For each mesh in `data_dir`, call `get_landmark_files_for_shapes` which iterates over `mesh_files` and calls `find_closest_stage_mean_mesh` per shape (`:85-90`). Each new shape independently finds its closest stage mean mesh. Print output at `:42-63` shows all five distances plus the winner; inspect this to verify anatomical plausibility of each assignment.

The landmark files are stored in a list (`landmark_files`, `:128`), one path per new shape, and passed to `setup_project` with `per_shape_landmarks=True`. This is critical — without that flag, `setup_project` would compute a single mean from all landmarks and use it for every shape, collapsing the stage-specific initialization into a bland average that no new shape actually resembles.

### Phase 2 — Project setup + optimization (`:131-147`)

Call `setup_project` with six key arguments (`utils.py:907`, called at `:132-141`):

| Argument | Value | Role |
|---|---|---|
| `existing_project` | Source model's `.swproj` | Copy source shapes into the new project |
| `copy_files` | True | Copy mesh/particle files into output dir (independent project) |
| `fixed_domains` | True | Mark all copied source shapes as fixed (`:905`) |
| `landmark_files` | Per-shape stage particles | Initialize new shapes (see §3.3) |
| `per_shape_landmarks` | True | Each shape gets its own landmark, not a group mean |
| `project_name` | `'FD.swproj'` | Consistent naming for downstream scripts |

The function copies every source subject from the multi-stage project into the new one (`utils.py:947-1033`). For each copied subject, it copies meshes, transforms, and particles. The world particle files are crucial: without them `setup_project` raises an error because fixed domains requires existing particle sets (`utils.py:1018-1027`). Source subjects are marked as fixed with `new_subject.set_fixed(True)` at `utils.py:1031`.

New shapes (from `seg_files` / `mesh_files`) are added on top, initialized from their per-shape landmark files. The optimization step (`run_optimization`, `:144`) runs `shapeworks optimize` with `--progress`, which only optimizes non-fixed shapes — the source particles remain locked in place.

### Phase 3 — Results saving (`:178-265`)

After successful optimization, call `save_results(output_dir, source_model_dir, data_fd_dir)`. This function orchestrates four sub-steps:

1. **Load project and collect particle files** (`:181-201`) — iterates over subjects to get world/local particle paths and shape names
2. **Compute PCA on combined model** (`:203-220`) — `ParticleShapeStatistics.PCA()` → write `pca_scores.csv`
3. **Project all shapes onto source eigenvectors** (`:222-257`) — linear projection → write `source_pca_scores.csv`, copy source eigen/vectors files
4. **Write README.md** (`:259-264`) — generates a Markdown file describing the output directory structure and lists new shape indices

### Optional inspection

ShapeWorksStudio launches after optimization unless `--no_launch` is passed (`:148`). This mirrors the manual inspection gate in the multi-stage pipeline (§6 of the existing doc). The Studio window lets you verify that new shapes were correctly fitted onto their matched stages and that surface correspondence looks reasonable before trusting downstream analyses.

## 6. Outputs and how to read them

### Timestamped output directory

Each run creates a fresh directory via timestamp: `Output_fd/limb_bud_fixed_domains_YYYYMMDD_HHMM/`. This is an intentional contrast with the multi-stage pipeline (which reuses `Working/` with marker files) — fixed domains runs are standalone, one-shot operations that don't benefit from incremental resume. The timestamped approach prevents accidental overwrites when running multiple batches.

### File layout

```
Output_fd/limb_bud_fixed_domains_YYYYMMDD_HHMM/
├── FD.swproj                              # ShapeWorks combined project
├── FD_particles/                          # Particle files (*_local.particles, *_world.particles)
├── meshes/                                 # Mesh files (STL) from both source and new data
├── pca_scores.csv                         # PCA scores from combined model (N−1 components)
├── source_pca_scores.csv                  # All shapes projected onto source eigenvectors
├── source_eigenvectors.csv                 # Copied from source model (768 × P)
├── source_eigenvalues.csv                  # Copied from source model (P,)
└── README.md                               # Auto-generated with shape index table
```

### Key files

| File | Description | How to read it |
|---|---|---|
| `FD.swproj` | Combined project file | Loads in ShapeWorksStudio; source shapes are fixed domains, new shapes optimized against them |
| `pca_scores.csv` | PCA scores (extended model) | Component count = N−1 where N = total combined shapes. Interpret with caution — the basis differs from the source model's. |
| `source_pca_scores.csv` | All shapes projected onto source eigenvectors | Use for cross-model comparison (§4.2). Shape indices 0 through (N_source − 1) are source shapes; beyond that are new. |
| `README.md` | Auto-generated output description | Lists new shape names with their index positions; helpful when run is not timestamped or has been renamed |

### Sanity check on source shape projections

For source shapes (indices 0 through N_source − 1), `source_pca_scores.csv` scores should **approximately** match the original source model's PC scores. Exactness depends on whether particle positions changed during fixed domains optimization — they shouldn't have, since those shapes are fixed — so any significant discrepancy suggests a mismatch between the copied particles and the expected reference. Check this if you see unexpected patterns in downstream analyses.

## 7. Known issues and TODO inventory

**Hardcoded file glob assumptions.**
- `Stage_*_mean.stl` (`:125`) and `*_world_mean_shape.particles` (`:143`) assume the source model follows the multi-stage incremental naming convention exactly. If a non-multi-stage model is used as input (one with different particle directory structure or mean mesh names), these globs will raise `FileNotFoundError`. The error is explicit but unhelpful — "No Stage_*_mean.stl files found" doesn't tell you *why* it failed, only that your input didn't match expectations.

**Silent stage mis-match for out-of-range shapes.**
- The matching logic always returns a result — there is no threshold or confidence measure (`:51-56`). A shape from outside the training set range will be matched to the geometrically nearest of five stages with no warning. Document outputs carefully when working with unfamiliar conditions; verify anatomical plausibility of each assignment before trusting downstream correspondence.

**Bidirectional distance is computationally expensive at scale.**
- For each new shape (N_new) against each stage mean mesh (M = 5), both forward and backward PointToCell distances are computed. This yields O(2 × M × N_new) mesh comparison calls. Acceptable for small batches (dozens of shapes), but worth noting if processing hundreds — the dominant cost is in `find_closest_stage_mean_mesh`, called once per new shape (`:85-90`).

**Particle file paths are assumed to be in a specific subdirectory.**
- The function hardcodes `multi_stage_incremental_axolotl_particles/` as the particle directory prefix (`:143`). This matches the multi-stage pipeline's output but would fail for any model built from a different workflow. No validation of this assumption exists at runtime.

**No residual error reporting.**
- `save_results` computes distances and projected scores but never reports the actual reconstruction error between optimized particles and source shape surfaces. The closest analogue is the printed distance values in `find_closest_stage_mean_mesh` (`:40-56`), which show raw surface distances but not particle-level fidelity after optimization. A post-optimization quality metric (e.g., mean particle-to-mesh distance for new shapes) would be a useful addition.

**Cosmetic.**
- The README.md template string formatting uses f-strings with literal newline escapes in the code block (`:230-248`). It works but is fragile — changing the directory structure description would require editing inside an f-string, which complicates multi-line formatting. A template file or dict-based substitution would be more maintainable.

## 8. References

- ShapeWorks, [Optimization Parameters](https://sciinstitute.github.io/ShapeWorks/latest/workflow/parameters.html) — parameter reference relevant to the `shapeworks optimize` call.
- [`multi_stage_incremental_axolotl.md`](./multi_stage_incremental_axolotl.md) — prerequisite reading: explains the source model construction pipeline, particle conventions, and the correspondence problem that makes fixed domains necessary (§2 there, §2 here).
- Johnson, L. G., Mozingo, J. D., Atkins, P. R., Schwab, S., Morris, A., Elhabian, S. Y., Wilson, D. R., Kim, H. K. W., & Anderson, A. E. (2024). A framework for three-dimensional statistical shape modeling of the proximal femur in Legg–Calvé–Perthes disease. *International Journal of Computer Assisted Radiology and Surgery*, 20(3), 569–578. [doi.org/10.1007/s11548-024-03272-2](https://doi.org/10.1007/s11548-024-03272-2)
