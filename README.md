# Axolotl Limb Bud Statistical Shape Modeling

This repository contains tools for building and using statistical shape models (SSMs) from axolotl limb bud meshes using ShapeWorks. It supports multi-stage incremental model building, synthetic shape generation, and applying fixed correspondence domains to new shapes.

## Table of Contents

1. [Environment Setup](#1-environment-setup)
2. [Training a Limb Bud SSM](#2-training-a-limb-bud-ssm)
3. [Generating Synthetic Shapes](#3-generating-synthetic-shapes)
4. [Fixed Domains: Placing Particles on New Shapes](#4-fixed-domains-placing-particles-on-new-shapes)

---

## 1. Environment Setup

Instructions for installing ShapeWorks are available at:

https://sciinstitute.github.io/ShapeWorks/latest/users/install.html

This repository was developed using ShapeWorks version 6.6.1. Newer versions should also be compatible.

---

## 2. Training a Limb Bud SSM

### Input Preparation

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

### Running the Pipeline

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

### Output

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

## 3. Generating Synthetic Shapes

Generate synthetic limb bud shapes by sampling from the principal component analysis (PCA) shape space.

### Command

```bash
python generate_synthetic_shapes.py <model_dir> [options]
```

### Arguments

- `model_dir`: Path to the portable model directory (from Step 2)

### Options

| Option | Description | Default |
|--------|------------|---------|
| `--num_shapes` | Number of synthetic shapes to generate | 50 |
| `--num_eigenvectors` | Number of eigenvectors to use for variation | 2 |
| `--z_score_limit` | Maximum absolute Z-score for sampling | 3.0 |
| `--seed` | Random seed for reproducibility | None (time-based) |

### Example

```bash
python generate_synthetic_shapes.py Model_20250413_1430 --num_shapes 100 --num_eigenvectors 3 --z_score_limit 2.5
```

### Output

```
Synthetic_YYYYMMDD_HHMM/
├── pc_scores.csv              # Z-scores for each shape (shape label, p0, p1, ...)
├── particles/              # Particle files (s0.particles, s1.particles, ...)
├── meshes/               # Mesh files (s0.stl, s1.stl, ...)
└── README.md             # Generation parameters and notes
```

---

## 4. Fixed Domains: Placing Particles on New Shapes

Apply the correspondence domain from an existing model to new shapes. This is useful when you have additional meshes that should use the same particle correspondences as your trained model.

### Input

Place your new STL meshes in the `Data_fd/` directory.

**Important:** These meshes must be prepared and aligned in the same way as the original meshes used to train the model. In this codebase, meshes were smoothed and aligned using a MATLAB script (future addition to repository).

### Command

```bash
python axolotl_fixed_domains.py <source_model_dir> <data_dir> [options]
```

### Arguments

- `source_model_dir`: Path to the portable model directory (from Step 2)
- `data_dir`: Directory containing new shapes (STL files)

### Options

| Option | Description | Default |
|--------|------------|---------|
| `--output_dir` | Custom output directory | Timestamp in `Output_fd/` |
| `--no_launch` | Skip launching ShapeWorksStudio after optimization | False |

### Example

```bash
python axolotl_fixed_domains.py Model_20250413_1430 Data_fd
```

### Output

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

## Additional Resources

- [ShapeWorks Documentation](https://sciinstitute.github.io/ShapeWorks/latest/)
- [ShapeWorks Installation Guide](https://sciinstitute.github.io/ShapeWorks/latest/users/install.html)
- [Optimization Parameters Explainers](https://sciinstitute.github.io/ShapeWorks/latest/workflow/optimize.html)