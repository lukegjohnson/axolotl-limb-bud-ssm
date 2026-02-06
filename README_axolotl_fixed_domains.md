# Axolotl Fixed Domains Script

## Overview
`axolotl_fixed_domains.py` applies fixed correspondence domains to new axolotl limb bud shapes using an existing shape model. This script adapts the ellipsoid fixed domains workflow to work with the complex axolotl limb bud anatomy.

## Purpose
- Load existing shape model from `Output/multi_stage_incremental_axolotl/FINAL.swproj`
- Apply fixed particle correspondences to new shapes from `Data_fd/`
- Create timestamped output in `Output_fd/limb_bud_fixed_domains_{YYYYMMDD_HHmm}/`
- Run ShapeWorks optimization with fixed domains

## Usage

### Prerequisites
- ShapeWorks environment with shapeworks Python library
- Existing FINAL.swproj project in `Output/multi_stage_incremental_axolotl/`
- New STL mesh files in `Data_fd/` directory

### Running the Script
```bash
# In ShapeWorks environment
python axolotl_fixed_domains.py
```

### Input Requirements
1. **Source Project**: `Output/multi_stage_incremental_axolotl/FINAL.swproj`
   - Must contain existing shape model with particles
   - Used as fixed domains reference

2. **New Shapes**: `Data_fd/*.stl`
   - New axolotl limb bud mesh files
   - STL format (same as existing Data directory)
   - Will be fitted using fixed correspondences

### Output Structure
```
Output_fd/
└── limb_bud_fixed_domains_YYYYMMDD_HHmm/
    ├── FD.swproj                    # Main project file
    ├── groomed/                     # Processed shapes (if needed)
    └── [optimization results]       # ShapeWorks output
```

## Workflow Steps

### 1. Data Loading
- Loads existing FINAL.swproj project
- Extracts subjects, parameters, and optimization settings
- Locates mean shape particles for initialization

### 2. Fixed Subjects Setup
- Copies all existing shapes from FINAL.swproj
- Marks them as `fixed: "yes"`
- Preserves their particle correspondences

### 3. New Subjects Setup
- Reads new STL files from Data_fd/
- Initializes with mean shape particles
- Marks as `fixed: "no"` for optimization

### 4. Project Creation
- Combines fixed and new subjects
- Uses parameters from existing project
- Adapts optimization for fixed domains (reduced iterations)

### 5. Optimization
- Runs ShapeWorks optimization with `--progress` flag
- Fixed subjects maintain their correspondences
- New subjects are fitted to established domains

### 6. Analysis
- Launches ShapeWorksStudio for visualization
- Allows analysis of fitted shapes

## Key Features

### Fixed Domains Implementation
- **Fixed Subjects**: Original 21 shapes from FINAL.swproj
- **New Subjects**: Shapes from Data_fd directory
- **Particle Count**: 512 particles (from existing model)
- **Initialization**: Mean shape particles for new shapes

### Parameter Adaptation
- Uses existing optimization parameters
- Reduces iterations for fixed domains (1000 vs 2500)
- Maintains all other settings (normals, regularization, etc.)

### Path Handling
- Relative paths for project portability
- Proper file copying and organization
- Timestamped output directories

## Testing
Run the test script to validate components:
```bash
python test_fixed_domains.py
```

This tests:
- JSON parsing of FINAL.swproj
- Directory creation
- Data_fd setup
- Mean shape location

## Dependencies
- `shapeworks` - ShapeWorks Python library
- `utils.py` - Existing utility functions
- Standard Python libraries (os, json, glob, subprocess, datetime)

## Notes
- Script only edits files within the same directory
- Reads from `Output/multi_stage_incremental_axolotl/`
- Requires ShapeWorks environment for execution
- Follows same conventions as existing axolotl pipeline