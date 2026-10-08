# Axolotl Limb Bud Statistical Shape Modeling

This repository contains tools for building and using statistical shape models (SSMs) from axolotl limb bud meshes using ShapeWorks. It supports multi-stage incremental model building, synthetic shape generation, and applying fixed correspondence domains to new shapes.

## Table of Contents

- [Quick-start instructions](#quick-start-instructions)
- [Using your own data](#using-your-own-data)
  - [1. Training a Limb Bud SSM](#1-training-a-limb-bud-ssm)
  - [2. Fixed Domains: Placing Particles on New Shapes](#2-fixed-domains-placing-particles-on-new-shapes)
  - [3. Generating Synthetic Shapes](#3-generating-synthetic-shapes)

---

## Quick-start instructions

The `Example/` directory contains a small, ready-to-run dataset so you can test this repository out of the box before supplying your own data.

### 1. Copy the example files into the repository root

Copy everything in `Example/` into the repository base directory so that the following exist at the top level:

```
multi_stage_incremental_axolotl_params.json
Data/
Data_fd/
```

### 2. Install ShapeWorks

Follow the ShapeWorks installation instructions (includes setting up a conda environment):

https://sciinstitute.github.io/ShapeWorks/latest/users/install.html

This repository was developed using ShapeWorks version 6.6.1. Newer versions should also be compatible.

### 3. Activate the conda environment

```bash
# Replace shapeworks_661 with whatever you decided to call your environment
conda activate shapeworks_661
```

### 4. Build a statistical shape model

```bash
python multi_stage_incremental_axolotl.py
```

This builds an SSM from the surfaces in `Data/` using the parameters in `multi_stage_incremental_axolotl_params.json`. When the model is complete, ShapeWorksStudio opens so you can inspect it; close the studio window to let the pipeline finish. The portable model is written to a timestamped `Model_YYYYMMDD_HHMM/` directory.

### 5. Apply fixed domains to a new shape

```bash
python axolotl_fixed_domains.py Model_YYYYMMDD_HHMM Data_fd
```

This applies the correspondence domain from the model you just built to the new surfaces in `Data_fd/`, writing a new model to `Output_fd/limb_bud_fixed_domains_YYYYMMDD_HHMM/` and opening ShapeWorksStudio to inspect the result.

---

## Using your own data

### 1. Training a Limb Bud SSM

#### Input Preparation

1. Place your pre-smoothed, pre-aligned STL mesh files in the `Data/` directory.

2. Define your shapes and optimization parameters in `multi_stage_incremental_axolotl_params.json`:

```json
{
  "base_shapes": ["ShapeID1", "ShapeID2", ...],
  "extend_shapes": {
    "batch_0": ["ShapeID3", "ShapeID4", ...],
    "batch_1": [...]
  },
  "group_names": {
    "base_shapes": "GroupLabel1",
    "extend_shapes": {
      "batch_0": "GroupLabel2",
      "batch_1": "GroupLabel3"
    }
  },
  "base_optimize_params": {...},
  "extend_optimize_params": {...}
}
```

**Important:** The shape IDs listed in `base_shapes` and `extend_shapes` must match the filenames in the `Data/` directory **without the `.stl` extension**. For example, if you have `Data/AER_Stage_47_FinalMesh.stl`, use `"AER_Stage_47_FinalMesh"` as the shape ID.

The optimization parameters control how particles are placed on the mesh surfaces. For a detailed explanation of each parameter, see:

https://sciinstitute.github.io/ShapeWorks/latest/workflow/optimize.html

Key parameters include:
- `number_of_particles`: Number of correspondence points to place on each shape
- `optimization_iterations`: Maximum iterations for optimization
- `starting_regularization` / `ending_regularization`: Regularization weights (start high, decrease over time)
- `relative_weighting`: Balance between shape term and regularization term
- `use_normals`: Whether to use mesh normals in optimization (1 = yes)
- `normals_strength`: Weight for normal constraints

#### Running the Pipeline

```bash
python multi_stage_incremental_axolotl.py
```

The pipeline executes 5 steps:

1. **Load data** - Sorts meshes into batches
2. **Base optimization** - Builds initial model from base shapes
3. **Incremental optimization** - Extends model with new batches
4. **Postprocessing** - Removes flipped particles
5. **Save** - Creates portable model directory

The pipeline uses marker files in `Working/status/` to track completed steps. To restart from a specific step, delete the corresponding marker file.

#### Output

The final portable model is saved in a timestamped directory:

```
Model_YYYYMMDD_HHMM/
├── multi_stage_incremental_axolotl.swproj     # ShapeWorks project file
├── multi_stage_incremental_axolotl_particles/ # Particle files (*_local.particles, *_world.particles)
├── meshes/                               # Mesh files (STL)
├── overall_reference_X.stl                # Overall reference mesh
├── overall_mean.stl                    # Overall mean shape mesh
├── <GroupName>_reference_X.stl           # Group-specific reference meshes
├── <GroupName>_mean.stl                # Group-specific mean shape meshes
├── eigenvectors.csv                   # Eigenvectors of the shape model
├── eigenvalues.csv                  # Eigenvalues of the shape model
├── pca_scores.csv                  # PCA component scores for each shape
└── README.md                        # Model-specific documentation
```

This portable model directory can be used for subsequent analyses, including generating synthetic shapes and applying fixed domains to new meshes.

---

### 2. Fixed Domains: Placing Particles on New Shapes

Apply the correspondence domain from an existing model to new shapes. This is useful when you have additional meshes that should use the same particle correspondences as your trained model.

#### Input

Place your new STL meshes in the `Data_fd/` directory.

**Important:** These meshes must be prepared and aligned in the same way as the original meshes used to train the model. In this codebase, meshes were smoothed and aligned using a MATLAB script (future addition to repository).

#### Command

```bash
python axolotl_fixed_domains.py <source_model_dir> <data_dir> [options]
```

#### Arguments

- `source_model_dir`: Path to the portable model directory (from step 1)
- `data_dir`: Directory containing new shapes (STL files)

#### Options

| Option | Description | Default |
|--------|------------|---------|
| `--output_dir` | Custom output directory | Timestamp in `Output_fd/` |
| `--no_launch` | Skip launching ShapeWorksStudio after optimization | False |

#### Example

```bash
python axolotl_fixed_domains.py Model_20250413_1430 Data_fd
```

#### Output

```
Output_fd/limb_bud_fixed_domains_YYYYMMDD_HHMM/
├── FD.swproj                              # ShapeWorks project file
├── FD_particles/                         # Particle files (*_local.particles, *_world.particles)
├── meshes/                              # Mesh files (STL)
├── pca_scores.csv                      # PCA scores from fixed domains model
├── source_pca_scores.csv               # PCA scores projected onto source model
├── source_eigenvectors.csv            # Copied from source model
├── source_eigenvalues.csv              # Copied from source model
└── README.md                          # Output documentation
```

The output includes PCA scores computed two ways:
1. **pca_scores.csv**: PCA computed from the fixed domains model (all shapes)
2. **source_pca_scores.csv**: All shapes projected onto the source model's eigenvectors

---

### 3. Generating Synthetic Shapes

Generate synthetic limb bud shapes by sampling from the principal component analysis (PCA) shape space.

#### Why generate synthetic shapes?

Synthetic shapes are sampled from a normal distribution in shape space using the principal components of the trained model: each shape is the population mean plus a linear combination of the leading modes, weighted by the square root of their eigenvalues and by a z-score drawn from N(0, 1) and clipped to +/- `z_score_limit`. Because the z-scores used to build each shape are recorded in `pc_scores.csv`, these shapes come with *known* shape mode scores.

That makes this an evaluation tool rather than just a way to visualize variation. To test how well the fixed domains workflow recovers shape variation, generate a population of synthetic shapes, run them through `axolotl_fixed_domains.py`, and compare the shape mode scores predicted for those shapes against the known scores they were built from. Close agreement indicates that placing particles on new shapes with fixed domains preserves the model's shape statistics, and therefore that the particles placed by fixed domains are a close match to the "true" particle set.

```bash
python generate_synthetic_shapes.py Model_20250413_1430 --num_shapes 100 --num_eigenvectors 3
python axolotl_fixed_domains.py Model_20250413_1430 Synthetic_20250413_1500/meshes
```

Then compare:

- `Synthetic_*/pc_scores.csv` - the z-scores each shape was generated from (ground truth)
- `Output_fd/.../source_pca_scores.csv` - scores predicted for those same shapes by the fixed domains workflow

**Note:** `source_pca_scores.csv` contains *raw projections* onto the source eigenvectors, while `pc_scores.csv` contains *z-scores*. Convert before comparing:

```
z = score / sqrt(eigenvalue)
```

using the eigenvalues from the source model's `eigenvalues.csv`. Synthetic meshes should also be pre-smoothed and aligned the same way as the training meshes before being passed to the fixed domains workflow.

#### Command

```bash
python generate_synthetic_shapes.py <model_dir> [options]
```

#### Arguments

- `model_dir`: Path to the portable model directory (from step 1)

#### Options

| Option | Description | Default |
|--------|------------|---------|
| `--num_shapes` | Number of synthetic shapes to generate | 50 |
| `--num_eigenvectors` | Number of eigenvectors to use for variation | 2 |
| `--z_score_limit` | Maximum absolute Z-score for sampling | 3.0 |
| `--seed` | Random seed for reproducibility | None (time-based) |

#### Example

```bash
python generate_synthetic_shapes.py Model_20250413_1430 --num_shapes 100 --num_eigenvectors 3 --z_score_limit 2.5
```

#### Output

```
Synthetic_YYYYMMDD_HHMM/
├── pc_scores.csv              # Z-scores for each shape (shape label, p0, p1, ...)
├── particles/              # Particle files (s0.particles, s1.particles, ...)
├── meshes/               # Mesh files (s0.stl, s1.stl, ...)
└── README.md             # Generation parameters and notes
```

---

## Technical documentation

`Docs/` contains developer-facing notes on the algorithms behind each script and why they are configured the way they are:

- [`Docs/multi_stage_incremental_axolotl.py` notes](Docs/multi_stage_incremental_axolotl.md) - why particle correspondence is the hard part of an SSM, and how the three strategies in the main pipeline (entropy-based splitting, incremental optimization, flipped-particle removal) address it.

## Additional Resources

- [ShapeWorks Documentation](https://sciinstitute.github.io/ShapeWorks/latest/)
- [ShapeWorks Installation Guide](https://sciinstitute.github.io/ShapeWorks/latest/users/install.html)
- [Optimization Parameters Explainers](https://sciinstitute.github.io/ShapeWorks/latest/workflow/optimize.html)