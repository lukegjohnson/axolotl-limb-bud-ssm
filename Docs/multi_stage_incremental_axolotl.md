# `multi_stage_incremental_axolotl.py` — Technical Notes

Developer-facing reference for the main SSM-building pipeline. This document explains what the script does, *why* each strategy is there, and where the implementation has sharp edges.

For user-facing instructions (installation, input preparation, running, output layout) see the top-level [`README.md`](../README.md). This page assumes you have already read that.

- [1. Purpose and scope](#1-purpose-and-scope)
- [2. The correspondence problem](#2-the-correspondence-problem)
- [3. Strategy 1 — Entropy-based particle splitting](#3-strategy-1--entropy-based-particle-splitting)
- [4. Strategy 2 — Incremental optimization](#4-strategy-2--incremental-optimization)
- [5. Strategy 3 — Iterative removal of flipped particles](#5-strategy-3--iterative-removal-of-flipped-particles)
- [6. Pipeline walkthrough](#6-pipeline-walkthrough)
- [7. Step 5 outputs and how to read them](#7-step-5-outputs-and-how-to-read-them)
- [8. Known issues and TODO inventory](#8-known-issues-and-todo-inventory)
- [9. References](#9-references)

---

## 1. Purpose and scope

`multi_stage_incremental_axolotl.py` builds a statistical shape model of axolotl limb buds from pre-smoothed, pre-aligned STL meshes in `Data/`. The cohort spans five developmental stages (44, 45, 45.5, 46, 47) across eight genotype/time-series prefixes — 36 shapes in the example configuration.

Everything is driven by `multi_stage_incremental_axolotl_params.json` (use [`Example/multi_stage_incremental_axolotl_params.json`](../Example/multi_stage_incremental_axolotl_params.json) as the reference copy):

| Key | Meaning |
|---|---|
| `base_shapes` | Shape IDs used for the initial optimization |
| `extend_shapes` | Nested dict of `batch_N` → shape ID lists, added incrementally |
| `group_names` | Developmental-stage label attached to each batch (used for group-specific mean meshes) |
| `base_optimize_params` | ShapeWorks optimization parameters for Step 2 |
| `extend_optimize_params` | ShapeWorks optimization parameters for Step 3 |

Shape IDs are matched to files by **substring containment**, not exact filename (`multi_stage_incremental_axolotl.py:80`). This is deliberate — several real filenames contain spaces (`Shh_Grem1_Fgf8_time_series_Stage 46_FinalMesh.stl`) and would be awkward to quote. The trade-off is that an ID must be unique enough not to be a substring of a *different* shape's filename, and it means some entries in the example JSON carry a trailing `.stl` (see `Hoxd10_11_13_*`) purely to disambiguate.

The pipeline runs five steps:

1. Load data and sort into batches
2. Base optimization on initial shapes
3. Incremental optimization (extend with new batches)
4. Postprocessing (remove flipped particles)
5. Save final model with reference/mean meshes and PCA files

Each step is guarded by a marker file in `Working/status/` (`:143`, `:189`, `:253`, `:334`). Deleting a marker re-runs that step and everything after it. Step 1 has no marker and always re-runs, which is why it clears `Working/meshes/` unconditionally (`:71-74`) — the index-to-shape assignment is the foundation every later step depends on.

## 2. The correspondence problem

This is the framing for everything the script does.

A ShapeWorks model stores `M` corresponding 3D points on each of `N` shapes. Particle *index* `i` means "the same anatomical location across all shapes." Shape statistics treat each index as one observed variable and run PCA across shapes.

The consequence: **a mis-corresponded index injects artificial variance that PCA then reports as a shape mode.** There is no downstream step that can distinguish "limb bud bud width varies" from "particle 137 slid onto the wrong sheet on two shapes." Both look like variance along some eigenvector. Once noise is in the basis it cannot be removed, only reinterpreted.

The downstream scripts both trust the correspondence absolutely. `generate_synthetic_shapes.py` builds shapes from the PCA basis; `axolotl_fixed_domains.py` projects new shapes onto it and then checks whether the recovered mode scores match known ground truth. If the basis is contaminated, that validation measures nothing.

ShapeWorks trades off two objectives that pull in opposite directions (see the [optimization docs](https://sciinstitute.github.io/ShapeWorks/latest/workflow/optimize.html)):

$$Q = \alpha\,H(\mathbf{Z}) - \sum_{n=1}^{N} H(\mathbf{X}_n)$$

- **Inter-shape / configuration space** ($\mathbf{X}_n$, the particles on shape $n$) — maximize entropy so particles cover the surface evenly.
- **Inter-surface / shape space** ($\mathbf{Z}$, the cohort in world coordinates) — minimize entropy so corresponding points agree across shapes.

Failing the first gives clumped particles and bad reconstructions. Failing the second gives particles that are individually well-spread but mean nothing anatomically. The three strategies below are all aimed at the second failure mode, which is the harder one on this dataset.

**Why this dataset is hard.** The population is not a set of modest perturbations around one typical shape. Developmental stage drives a large, structured, directional change in overall scale. Stage is the dominant axis of variation by a wide margin (§7), and a correspondence model that is only locally correct will not survive being stretched across that range.

## 3. Strategy 1 — Entropy-based particle splitting

This one is delegated entirely to ShapeWorks; the script's contribution is choosing parameters and picking which shapes to seed with.

Step 2 (`:140-180`) builds `BASE.swproj` from `base_shapes` and runs `shapeworks optimize`. In the example configuration this is `Stage_47` only — 5 shapes.

Particle count is `512`. ShapeWorks produces the smallest power of two ≥ that, so the initialization ladder splits 1 → 2 → 4 → … → 512. Relevant parameters (`Example/multi_stage_incremental_axolotl_params.json:59-79`):

| Parameter | Value | Role |
|---|---|---|
| `number_of_particles` | 512 | Target correspondence density; also fixes the ladder length |
| `iterations_per_split` | 5000 | Optimization iterations at each initialization scale |
| `optimization_iterations` | 2500 | Iterations at the full-resolution optimization step |
| `initial_relative_weighting` | 0.001 | Correspondence weight during *initialization* — deliberately near zero, so early scales only spread particles out and correspondence does not yet distort them |
| `relative_weighting` | 10 | Correspondence weight during *optimization* — the emphasis is well past 1, prioritizing correspondence over local coverage |
| `starting_regularization` | 36000 | Initial regularization of the shape-space covariance; high start hides an immature covariance structure |
| `ending_regularization` | 3600 | Final regularization, decayed exponentially over the run |
| `use_normals` / `normals_strength` | 1 / 10 | Surface normals as an *additional correspondence feature*, weighted 10× the XYZ coordinates |
| `use_landmarks` | false | Do not seed from user landmarks — build from scratch |
| `multiscale` | false | Single-scale run |
| `procrustes` | false | Inputs are pre-aligned, so no in-run alignment needed |
| `narrow_band` | 4 | Only meaningful for image domains; inert for meshes |

Two entries deserve emphasis:

**`use_normals: 1`.** Normals are not a rendering or reconstruction aid here — they are part of the feature vector the entropy term operates on. This is the ShapeWorks docs' own recommendation for exactly this pathology ("if particles are flipping sides on thin structures, enabling normals can resolve this"), and it is the first line of defence against the problem §5 addresses. It reduces flips; it does not eliminate them.

**`starting_regularization: 36000`.** Particle movement requires inverting the cohort covariance, which is rank-deficient and badly conditioned early. This is effectively a Gaussian ball in shape space that decays over the run, keeping the estimate invertible while the correspondence model is still immature.

## 4. Strategy 2 — Incremental optimization

### 4.1 Two different rationales — do not conflate them

The published motivation for incremental SSM building (Johnson et al. 2024; the ShapeWorks [incremental-supershapes use case](https://sciinstitute.github.io/ShapeWorks/latest/use-cases/multistep/incremental_supershapes.html)) is: fit a model on a tight cluster of **similar** shapes to establish a good local search region, then append outliers, thereby avoiding a spurious local minimum. The sorting heuristic there is "inliers first, then outliers by increasing distance from the median shape."

**That is not what drives this pipeline.** Here the dominant variation is growth-driven scale change, and the ordering is monotone in size:

```
BASE          Stage_47    5 shapes    largest
EXTEND_0      Stage_46    8 shapes
EXTEND_1      Stage_45-5  7 shapes
EXTEND_2      Stage_45    8 shapes
EXTEND_3      Stage_44    8 shapes    smallest
```

Starting from the **largest** buds and appending progressively smaller batches gave the best results. Note this inverts the "inliers first" heuristic — the base group here is the largest stage, not the most typical one.

### 4.2 Why the direction is one-way

This is the load-bearing technical point, and it is a property of the parameter regime rather than a preference.

Seeding happens via `use_landmarks: true` with `iterations_per_split: 1` (`:218-229`, `Example/...params.json:80-100`). Because no splitting ladder runs, **the mean shape is the initialization, and redistribution during optimization is driven only by the energy gradient.** With `relative_weighting: 10` the correspondence term dominates, and it resists spread — particles only move as far as the gradient requires.

The failure mode follows directly: particles seeded from a *smaller* shape's mean do not fan out to cover a *larger* target surface. They remain clustered near their initialization, the intra-shape entropy term stays unsatisfied, and the result is under-covered surfaces plus a corrupted basis. Under these weights, optimizing small → large is **infeasible, not merely worse** — it does not converge to a usable model.

Large → small has no such problem: an initialization that is already large relative to the target still has room to contract into even coverage.

### 4.3 Why the previous batch's mean, not the overall mean

At `:197-206`, batch *i* is seeded from `local_mean_shape.particles` computed over `extend_indices[i-1]` — **only the immediately preceding batch**:

```python
if i == 0:
    idxs = list(base_indices)
    prev_project_path = output_directory + "BASE.swproj"
else:
    idxs = list(extend_indices[i-1])
    prev_project_path = output_directory + "/EXTEND_" + str(i-1) + ".swproj"
    shape_model_dir = output_directory + 'EXTEND_' + str(i-1) + '_particles/'

local_utils.find_mean_shape(shape_model_dir, idxs)
mean_shape_path = shape_model_dir + '/local_mean_shape.particles'
```

This is intentional. Because the ladder is monotone in size, the mean of batch *i−1* is geometrically closer to batch *i* than the all-shape mean would be — it sits nearer a feasible basin, which is exactly what §4.2 says matters. The trade-off is a better-conditioned but more local initializer: less cohort information is used than a global mean would provide, in exchange for landing the new particles closer to where they need to be.

### 4.4 Why the cleanup happens once, at the end

Because seeding propagates batch-to-batch, any error introduced at one stage is inherited by every subsequent stage. Removing flipped particles per batch would require re-running every later batch each time the set changed. Running cleanup once, after all batches are in (§5), is the cheap ordering. See commit `9d1ebae` ("Move bad particle removal to end").

### 4.5 Parameter shift, base → extend

| Parameter | Base | Extend | Reading |
|---|---|---|---|
| `use_landmarks` | false | **true** | Initialize from the mean shape instead of splitting from scratch |
| `iterations_per_split` | 5000 | **1** | Effectively no initialization ladder — particles arrive pre-placed |
| `optimization_iterations` | 2500 | 2500 | Unchanged |
| `starting_regularization` | 36000 | **50000** | Empirically tuned; see below |
| `ending_regularization` | 3600 | **5000** | Tracks the above |
| `relative_weighting` | 10 | 10 | Unchanged |

The `use_landmarks` / `iterations_per_split` pair is the mechanical definition of "incremental": seed from the previous model, skip the split ladder, optimize only.

The raised regularization values are **empirically chosen** — they produced better output in trial and error. They are not derived from the mechanism described in §3, and the pipeline as written contains no record of *why*. Treat them as tuned constants; changing them requires re-validating the model, not just re-running.

## 5. Strategy 3 — Iterative removal of flipped particles

### 5.1 Why this dataset needs it

Axolotl limb buds have a clear dorsal ("top") and ventral ("bottom") surface separated by a thin rim / marginal zone with a sharp transition. A particle that lands on the wrong sheet is anatomically meaningless, and its surface normal flips by roughly 180° relative to its counterparts on other shapes.

This is unusually damaging here for three compounding reasons:

1. The sharp transition means flipped particles are not near-boundary noise — they are confidently on the wrong side.
2. A 180° normal disagreement is a large, structured displacement. It does not average out across the cohort; it produces its own variance direction.
3. Surface reconstruction warps the mesh through the particle set. Flipped particles drag surface patches with them, which is the "desperate attempts to get better surface reconstructions" failure that prompted this step (commit `a757513`).

`use_normals: 1` (§3) mitigates this. It does not eliminate it — the rim is thin enough that particles still cross it during optimization.

### 5.2 The four sub-steps

Step 4 spans `:252-327`.

**Step 1 — sample surface normals at particle positions.** `compute_particle_normals` (`utils.py:709`, called at `:263`) loads each particle file and, for every particle, calls `calculate_normal_at_point` (`utils.py:506`). That function finds the closest face via `mesh.closestPoint`, computes barycentric coordinates of the particle within it (`compute_barycentric_coordinates`, `utils.py:760`), and returns the barycentric blend of the face's three vertex normals. This is why `*_wptsFeatures.particles` files appear next to the particle sets — they are the correspondence feature vectors ShapeWorks itself built, which include the normals.

**Step 2 — flag flipped particles.** `evaluate_particle_normals_flipped` (`utils.py:644`, called at `:266` with `threshold_angle=120`) marks particle *i* flipped if **any pair** of shapes disagrees by more than the threshold:

```python
cos_appex = np.dot(normals_list[i][particle_idx], normals_list[j][particle_idx])
angle = np.arccos(np.clip(cos_appex, -1.0, 1.0)) * 180.0 / np.pi
if angle > threshold_angle:
    result[particle_idx] = True
```

Worth noting: this is a **pairwise** criterion, not deviation from the mean normal. The mean-normal variant `evaluate_particle_normals` (`utils.py:560`) exists in `utils.py` but is not used here — the call site is commented out at `:264`. The pairwise form is the more conservative of the two, which is the right bias for culling. Cost is O(P·N²) = 512 × 36² ≈ 660k dot products, negligible.

The threshold is 120°, not 90°. A tighter threshold would catch subtler disagreements at the cost of culling particles that are legitimately steep but correct. The count is printed at `:269` — check it after any parameter change; a sudden jump means the flips are getting worse upstream, not that Step 4 needs retuning.

**Step 3 — select survivors.** `remove_half_indices_closest` (`utils.py:868`, called at `:279`):

```python
temp_landmarks_indices = local_utils.remove_half_indices_closest(
    math.log2(512),
    local_utils.find_true_indices(flipped_particles),
    particles_directory + 'world_mean_shape.particles',
    num_neighbors=5)
```

Two things happen inside:

- The flipped indices are removed first, unconditionally.
- Then the set is halved from 512 to 256 by **repeatedly removing the particle with the smallest mean distance to its 5 nearest neighbours in the world mean shape**, recomputing after each removal.

The geometric criterion matters. Because we must also halve (the model drops to 256 particles for the final stage), *something* has to go, and choosing arbitrarily would punch holes in coverage. Particles sitting in already-dense regions of the mean shape are the redundant ones — removing the most-crowded first preserves coverage of sparse regions. This is the difference from `remove_half_indices_random` (`utils.py:833`), which is the non-geometric alternative; it is kept in `utils.py` but unused.

Distances are measured in the **world** mean shape (`find_mean_shape_world`, called at `:277`), not the local one, so that crowding is judged in a common frame across all shapes.

**Step 4 — re-optimize with survivors as hard landmarks.** Each shape gets a 256-row `.particles` file in `Working/POSTPROCESS_landmarks_temp/` (`:281-286`), wired into the reloaded `EXTEND_{n-1}` project as `landmarks_file_1` with `use_landmarks: True`, `number_of_particles: 256`, `optimization_iterations: 5000` (`:297-314`).

Because every remaining particle is a landmark, **the correspondence is now inherited, not re-discovered**. This is the point of the step: it is not a cleanup pass that tidies up a finished model, it is a re-derivation in which the correspondence is *given* and only re-refined under surface constraints.

## 6. Pipeline walkthrough

```
BASE.swproj          Stage_47    x5    512 particles   <- entropy splitting from scratch
EXTEND_0.swproj      Stage_46    x8    512             <- seed = mean of BASE
EXTEND_1.swproj      Stage_45-5  x7    512             <- seed = mean of EXTEND_0
EXTEND_2.swproj      Stage_45    x8    512             <- seed = mean of EXTEND_1
EXTEND_3.swproj      Stage_44    x8    512             <- seed = mean of EXTEND_2
POSTPROCESS.swproj   all         x36   256             <- seed = retained landmarks
```

### Step 1 — load and sort (`:17-130`)

Reads the params JSON, globs `Data/*.stl`, and assigns a **dense integer index** to every shape in the order `base_shapes` then each `extend_shapes` batch (`:47-67`). Meshes are copied to `Working/meshes/<i>.stl` (`:70-83`), which is what keeps particle filenames short and uniform across all stages — important on Windows where path length is a real failure mode.

Also finds a reference mesh via `sw.find_reference_mesh_index` (`:102`) and copies it aside. Transforms are hardcoded identity with a TODO (`:109-123`) since inputs arrive pre-aligned.

### Step 2 — base optimization (`:134-180`)

Clears `BASE_particles/`, calls `setup_project` with `base_optimize_params` and no landmarks, runs `shapeworks optimize`, writes `base_done.txt`, then launches ShapeWorksStudio and blocks until you close it. The Studio launch is intentional — it is a **manual inspection gate**. Each stage of this pipeline can fail in ways that are obvious in 3D and invisible in the numbers.

### Step 3 — incremental optimization (`:182-247`)

For each batch: compute the previous model's local mean shape, build the next project on top of the previous one, optimize, launch Studio. Writes `extend_done.txt` after the last batch.

### Step 4 — postprocessing (`:249-327`)

As described in §5. Writes `postprocess_done.txt`.

### Step 5 — save (`:329-427`)

As described in §7. Writes `save_done.txt`.

### Status files

| Marker | Guards | Delete to re-run |
|---|---|---|
| `base_done.txt` | Step 2 | Steps 2-5 |
| `extend_done.txt` | Step 3 | Steps 3-5 |
| `postprocess_done.txt` | Step 4 | Steps 4-5 |
| `save_done.txt` | Step 5 | Step 5 |

## 7. Step 5 outputs and how to read them

### Portable model directory

`setup_project(copy_files=True)` (`:341-347`) writes a self-contained `Model_YYYYMMDD_HHMM/` with copies of meshes and particles, so it can be moved or archived independently of `Working/`.

### Reference and mean meshes

`save_reference_and_mean_meshes` (`utils.py:1273`) runs once overall and once per group (`:354-358`), producing `<group>_mean.stl` and `reference_mesh_<i>.stl`.

Note a deliberate difference from Step 1: the reference shape here is chosen by `compute_median_shape` (`utils.py:93`) — the shape with minimum **mean L1 distance to all other particle sets** — rather than by `sw.find_reference_mesh_index` as in Step 1 (`:102`). Since particle counts are equal across shapes, L1 on the stacked particle sets is a direct correspondence-aware centrality measure, which is what you want for a surface warp target. The Step 1 usage only picks a mesh to eyeball, so the cheaper geometric heuristic is fine there.

Both meshes are built through the same `sw.MeshWarper` warp from that reference, so the mean mesh is guaranteed topologically consistent with its reference.

### PCA files

`sw.ParticleShapeStatistics` on **world** particles with `domainsPerShape=1` (`:405-412`), written as three CSVs (`:417-424`):

| File | Shape | Notes |
|---|---|---|
| `eigenvectors.csv` | 768 × 36 | One row per flattened coordinate (256 particles × 3), columns reversed so `p0` is first |
| `eigenvalues.csv` | 1 × 36 | Reversed, descending |
| `pca_scores.csv` | 36 × 36 | Per-shape projections, with a `Shape index` column |

`generate_synthetic_shapes.py` reads all three plus `overall_world_mean_shape.particles`, so this directory is the complete input contract for downstream work.

### Sanity check on the existing model

From `Model_20260413_1502/eigenvalues.csv` (36 shapes, 256 particles):

| Mode | Eigenvalue | Cumulative variance |
|---|---|---|
| p0 | 568,552 | 85.9% |
| p1 | 50,225 | 93.5% |
| p2 | 13,169 | 95.5% |

A single dominant mode is **expected** here — developmental stage is the largest axis of variation by construction of the cohort. It is also a useful check: if p0 did *not* dominate, that would suggest correspondence noise rather than biology. The drop from p0 to p1 (≈11×) is the healthy signature.

## 8. Known issues and TODO inventory

**Dead code.**
- `import DeepSSMUtils.run_utils as run_utils` (`:14`) is unused, as is the commented `import ShapeCohortGen` (`:9`). Both add dependency surface for nothing.
- The two loops at `:208-214` build `particle_file` paths for base and previously-added batches and then never use the variable. Leftover from an earlier approach to seeding.

**Hardcoded values that must stay in sync.**
- Step 4 hardcodes the particle count in two places that must agree: `math.log2(512)` (`:279`) and `number_of_particles = 256` (`:310`). Changing `number_of_particles` in the params JSON breaks Step 4 silently — the landmark files will not match the requested count and the failure will surface as an opaque ShapeWorks error, not a Python one. Worth parameterizing from a single source.

**Easy-to-misread file placement.**
- `find_mean_shape_world` (`:277`) writes `world_mean_shape.particles` into `EXTEND_{n-1}_particles/`, **not** `POSTPROCESS_particles/`. Confirmed on disk. Looking for it in the postprocess directory will waste time.

**Order-dependent filename globbing.**
- `find_mean_shape` globs `*_local.particles` (`utils.py:19`), which sorts lexicographically — index `10` sorts before index `2`. The function then re-orders explicitly via its `ids` argument (`utils.py:22-28`) to compensate. Correct, but the ordering guarantee lives in the caller, not the function; a caller passing an unordered `ids` gets a silently wrong mean.

**Unchanged identity transforms.**
- `:109-123` hardcodes identity with a `# TODO - remove this because I'm just using identity now`. Fine while inputs are pre-aligned; will silently do nothing if they ever are not.

**OneDrive workaround — do not "clean this up".**
- `:145-152` deletes particle files individually with `os.remove` rather than `shutil.rmtree`, with a comment explaining that `rmtree` fails on Windows OneDrive directories due to missing permissions. This is load-bearing in this working directory.

**Cosmetic.**
- `Working/POSTPROCESS_particles/` accumulates a stale `transform/` subdirectory. Harmless.
- `shape_groups` (`:363`) is assigned and consumed only by the generated README table.
- `evaluate_particle_normals` (`utils.py:560`) is implemented, unused, and its call site is commented out at `:264`. The pairwise `..._flipped` variant is the one in use (§5.2).

## 9. References

- ShapeWorks, [How to Optimize Your Shape Model?](https://sciinstitute.github.io/ShapeWorks/latest/workflow/optimize.html) — entropy cost function, splitting scheme, parameter roles.
- ShapeWorks, [Optimization Parameters](https://sciinstitute.github.io/ShapeWorks/latest/workflow/parameters.html) — per-parameter reference.
- ShapeWorks, [Incremental Supershapes](https://sciinstitute.github.io/ShapeWorks/latest/use-cases/multistep/incremental_supershapes.html) — incremental optimization mechanics and the inliers-first heuristic that this pipeline deliberately departs from (§4.1).
- Johnson, L. G., Mozingo, J. D., Atkins, P. R., Schwab, S., Morris, A., Elhabian, S. Y., Wilson, D. R., Kim, H. K. W., & Anderson, A. E. (2024). A framework for three-dimensional statistical shape modeling of the proximal femur in Legg–Calvé–Perthes disease. *International Journal of Computer Assisted Radiology and Surgery*, 20(3), 569–578. [doi.org/10.1007/s11548-024-03272-2](https://doi.org/10.1007/s11548-024-03272-2)