# Agent Notes

## Conda Environment

- **Environment name:** `shapeworks_661`
- **Location:** `C:\Users\lu.johnson\AppData\Local\miniconda3\envs\shapeworks_661`
- **Usage:** Use full path for Python since conda is not initialized in the bash shell. Example:
  ```
  C:\Users\lu.johnson\AppData\Local\miniconda3\envs\shapeworks_661\python.exe
  ```

## Project Overview

This codebase builds shape models from axolotl limb bud data using ShapeWorks. It performs multi-stage incremental shape modeling across developmental stages (Stages 44-47 and beyond).

## Main Scripts

- `multi_stage_incremental_axolotl.py` - Main pipeline for building incremental shape models
- `axolotl_fixed_domains.py` - Applies fixed correspondence domains to new shapes using an existing model
- `utils.py` - Utility functions for particle handling, mesh processing, and project setup
- `ellipsoid_fd.py` - Ellipsoid fixed domains workflow
- `test_fixed_domains.py`, `test_particle_normals.py` - Test scripts

## Input/Output Directories

- **Input:** `Data/*.stl` - Mesh files (STL format)
- **Working:** `Working/` - Intermediate files and particles
- **Output:** `Model_YYYYMMDD_HHMM/` - Final portable model directory
- **Fixed domains input:** `Data_fd/*.stl` - New shapes for fixed domains workflow
- **Fixed domains output:** `Output_fd/limb_bud_fixed_domains_YYYYMMDD_HHmm/`

## Workflow

The main pipeline (`multi_stage_incremental_axolotl.py`) runs 5 steps:
1. **Step 1:** Load and sort data into batches
2. **Step 2:** Base optimization on initial shapes
3. **Step 3:** Incremental optimization (extend with new batches)
4. **Step 4:** Postprocess (remove flipped particles)
5. **Step 5:** Save final model with reference/mean meshes and PCA files

## Status Tracking

The pipeline uses marker files in `Working/status/` to track completed steps:
- `base_done.txt` - Base optimization complete
- `extend_done.txt` - Incremental optimization complete
- `postprocess_done.txt` - Postprocessing complete
- `save_done.txt` - Final save complete

## Dependencies

- `shapeworks` - ShapeWorks Python library
- `DeepSSMUtils.run_utils` - DeepSSM utilities
- `numpy`, `pandas`, `scipy`, `trimesh` - Standard scientific computing

## Parameters

Configuration is stored in `multi_stage_incremental_axolotl_params.json` containing:
- `base_shapes` - Initial shape IDs
- `extend_shapes` - Batches of shapes to incrementally add
- `base_optimize_params` / `extend_optimize_params` - Optimization settings

## Running Scripts

```bash
# Main pipeline (uses shapeworks CLI)
python multi_stage_incremental_axolotl.py

# Fixed domains workflow
python axolotl_fixed_domains.py

# ShapeWorks CLI commands
shapeworks optimize --progress --name project.swproj
ShapeWorksStudio project.swproj
```
