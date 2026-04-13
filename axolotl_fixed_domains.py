# -*- coding: utf-8 -*-
"""
=====================================================================
Fixed Domains for Axolotl Limb Bud Statistical Shape Modeling
=====================================================================

This script applies fixed domains correspondence to new axolotl limb bud
shapes using an existing shape model. It loads the POSTPROCESS.swproj project
and fits new shapes from Data_fd using established particle correspondences.
"""
import os
import glob
import subprocess
import argparse
import shutil
from datetime import datetime
import shapeworks as sw
import numpy as np
import pandas as pd

from utils import setup_project

def find_closest_stage_mean_mesh(source_project_dir, target_mesh_file):
    """
    Find the closest stage mean mesh to a target mesh using Mesh.distance().
    
    Uses PointToCell distance (default) to compute average surface distance
    from the target mesh to each stage mean mesh, returning the one with
    minimum mean distance.
    
    Parameters:
    - source_project_dir: Directory containing the model (Stage_*_mean.stl files)
    - target_mesh_file: Path to target mesh (STL)
    
    Returns:
    - Path to the corresponding world particle file for the closest stage
    """
    mean_meshes = sorted(glob.glob(os.path.join(source_project_dir, "Stage_*_mean.stl")))
    
    if not mean_meshes:
        raise FileNotFoundError(f"No Stage_*_mean.stl files found in {source_project_dir}")
    
    target_mesh = sw.Mesh(target_mesh_file)
    
    min_distance = float('inf')
    closest_stage = None
    
    for mean_mesh_path in mean_meshes:
        mean_mesh = sw.Mesh(mean_mesh_path)
        
        distances_forward, _ = mean_mesh.distance(target_mesh)
        distances_backward, _ = target_mesh.distance(mean_mesh)
        
        mean_distance = (np.mean(distances_forward) + np.mean(distances_backward)) / 2
        
        stage_name = os.path.basename(mean_mesh_path).replace('_mean.stl', '')
        print(f"  {stage_name}: mean distance = {mean_distance:.4f}")
        
        if mean_distance < min_distance:
            min_distance = mean_distance
            closest_stage = stage_name
    
    print(f"  Closest stage: {closest_stage}")
    
    particles_dir = os.path.join(source_project_dir, "multi_stage_incremental_axolotl_particles")
    world_particles_path = os.path.join(particles_dir, f"{closest_stage}_world_mean_shape.particles")
    
    if not os.path.exists(world_particles_path):
        raise FileNotFoundError(f"World particles not found: {world_particles_path}")
    
    return world_particles_path

def get_landmark_files_for_shapes(source_project_dir, mesh_files):
    """
    Find the closest stage mean mesh and corresponding world particles for each shape.
    
    Parameters:
    - source_project_dir: Directory containing the model
    - mesh_files: List of mesh file paths
    
    Returns:
    - List of world particle file paths (one per mesh file, in same order)
    """
    print(f"\nFinding closest stage mean meshes for {len(mesh_files)} shapes...")
    
    landmark_files = []
    for mesh_file in mesh_files:
        print(f"\nProcessing: {os.path.basename(mesh_file)}")
        particles_file = find_closest_stage_mean_mesh(source_project_dir, mesh_file)
        landmark_files.append(particles_file)
    
    return landmark_files

def run_optimization(project_file):
    """
    Run ShapeWorks optimization on the fixed domains project
    """
    print("Running ShapeWorks optimization...")
    
    optimize_cmd = ['shapeworks', 'optimize', '--progress', '--name', os.path.basename(project_file)]
    print(f"Running: {' '.join(optimize_cmd)}")
    
    try:
        subprocess.check_call(optimize_cmd, cwd=os.path.dirname(project_file))
        print("Optimization completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Optimization failed: {e}")
        return False
    
    return True

def launch_analysis(project_file):
    """
    Launch ShapeWorksStudio for analysis
    """
    print("Launching ShapeWorksStudio for analysis...")
    
    analyze_cmd = ['ShapeWorksStudio', os.path.basename(project_file)]
    print(f"Running: {' '.join(analyze_cmd)}")
    
    try:
        subprocess.check_call(analyze_cmd, cwd=os.path.dirname(project_file))
        print("Analysis completed!")
    except subprocess.CalledProcessError as e:
        print(f"Analysis failed: {e}")
        return False
    
    return True

def save_results(output_dir, source_model_dir, data_fd_dir):
    """
    Save PCA results and create README for fixed domains output.
    
    This function:
    1. Computes PCA scores from the fixed domains model (all shapes)
    2. Projects new shapes onto source model eigenvectors to get alternative PCA scores
    3. Creates a README.md describing the output directory structure
    
    Parameters:
    - output_dir: Directory containing the fixed domains project
    - source_model_dir: Directory containing the source model
    - data_fd_dir: Directory containing the new shapes for fixed domains
    """
    print("\n=== Saving results and computing PCA scores ===")
    
    project = sw.Project()
    project_path = os.path.join(output_dir, "FD.swproj")
    project.load(project_path)
    
    subjects = project.get_subjects()
    project_directory = os.path.abspath(project.get_project_path())
    
    world_point_files = []
    local_point_files = []
    shape_names = []
    
    for subject in subjects:
        rel_path = subject.get_world_particle_filenames()[0]
        world_point_files.append(os.path.join(project_directory, rel_path))
        local_point_files.append(os.path.join(project_directory, subject.get_local_particle_filenames()[0]))
        shape_names.append(os.path.basename(subject.get_original_filenames()[0]))
    
    print(f"Total shapes in fixed domains model: {len(world_point_files)}")
    
    print("\n1. Computing PCA from fixed domains model...")
    particle_data = sw.ParticleSystem(world_point_files)
    shape_statistics = sw.ParticleShapeStatistics()
    shape_statistics.PCA(particleSystem=particle_data, domainsPerShape=1)
    shape_statistics.principalComponentProjections()
    
    eigenvectors_fd = np.array(shape_statistics.eigenVectors())[:, ::-1]
    eigenvalues_fd = np.array(shape_statistics.eigenValues())[::-1]
    pca_loadings_fd = shape_statistics.pcaLoadings()
    
    num_components = eigenvalues_fd.shape[0]
    header = [f'p{i}' for i in range(num_components)]
    
    shape_indices = np.arange(len(world_point_files))
    pca_df = pd.DataFrame(pca_loadings_fd, columns=header)
    pca_df.insert(0, 'Shape index', shape_indices)
    pca_df.insert(1, 'Shape name', shape_names)
    pca_df.to_csv(os.path.join(output_dir, "pca_scores.csv"), index=False, float_format='%.6f')
    print(f"  Saved pca_scores.csv with {num_components} components")
    
    print("\n2. Projecting all shapes onto source model eigenvectors...")
    source_eigenvectors_path = os.path.join(source_model_dir, "eigenvectors.csv")
    source_eigenvalues_path = os.path.join(source_model_dir, "eigenvalues.csv")
    source_mean_path = os.path.join(source_model_dir, "multi_stage_incremental_axolotl_particles", "overall_world_mean_shape.particles")
    
    source_eigenvectors = pd.read_csv(source_eigenvectors_path).values
    source_eigenvalues_df = pd.read_csv(source_eigenvalues_path)
    source_eigenvalues = source_eigenvalues_df.values.flatten()
    
    source_mean = np.loadtxt(source_mean_path)
    
    num_source_components = source_eigenvectors.shape[1]
    header_source = [f'p{i}' for i in range(num_source_components)]
    
    mesh_files = sorted(glob.glob(os.path.join(data_fd_dir, "*.stl")))
    new_shape_names = [os.path.basename(f) for f in mesh_files]
    
    num_new_shapes = len(mesh_files)
    num_source_shapes = len(world_point_files) - num_new_shapes
    
    source_pca_scores = []
    for i in range(len(world_point_files)):
        world_particles = np.loadtxt(world_point_files[i])
        
        centered = world_particles.flatten() - source_mean.flatten()
        scores = centered @ source_eigenvectors
        source_pca_scores.append(scores)
    
    source_pca_df = pd.DataFrame(source_pca_scores, columns=header_source)
    source_pca_df.insert(0, 'Shape index', np.arange(len(world_point_files)))
    source_pca_df.insert(1, 'Shape name', shape_names)
    source_pca_df.to_csv(os.path.join(output_dir, "source_pca_scores.csv"), index=False, float_format='%.6f')
    print(f"  Saved source_pca_scores.csv for all {len(world_point_files)} shapes")
    
    print("\n3. Copying source model eigenvectors and eigenvalues...")
    shutil.copy(source_eigenvectors_path, os.path.join(output_dir, "source_eigenvectors.csv"))
    shutil.copy(source_eigenvalues_path, os.path.join(output_dir, "source_eigenvalues.csv"))
    print("  Copied source_eigenvectors.csv and source_eigenvalues.csv")
    
    print("\n4. Creating README.md...")
    readme_content = f"""# Fixed Domains Output

## Project Description
This directory contains results from applying fixed domains correspondence to new axolotl limb bud shapes
using an existing multi-stage incremental shape model. The fixed domains workflow fits new shapes from
{os.path.basename(data_fd_dir)} to established particle correspondences from the source model.

## Directory Structure
```
{os.path.basename(output_dir)}/
├── FD.swproj                              # ShapeWorks project file
├── FD_particles/                          # Particle files (*_local.particles, *_world.particles)
├── meshes/                                 # Mesh files (STL)
├── pca_scores.csv                         # PCA scores from fixed domains model (all shapes)
├── source_pca_scores.csv                  # PCA scores using source model eigenvectors (all shapes)
├── source_eigenvectors.csv                 # Copied from source model
├── source_eigenvalues.csv                  # Copied from source model
└── README.md                               # This file
```

## PCA Files Description

### pca_scores.csv
PCA component scores computed from the fixed domains model including all shapes (source + new shapes).
- Number of components: {num_components} (N-1 where N is total number of shapes)
- Contains all {len(world_point_files)} shapes from the combined model

### source_pca_scores.csv
PCA scores computed by projecting all shapes onto the source model's shape space.
- Uses eigenvectors from the source model: {source_eigenvectors_path}
- Uses eigenvalues from the source model
- Contains all {len(world_point_files)} shapes (source + new shapes)
- For source shapes, scores should match the original source model PCA scores (sanity check)

## Source Model Information
Source model: {source_model_dir}
- Number of source shapes: {num_source_shapes}
- Number of components in source model: {num_source_components}

## New Shapes (Fixed Domains)
The following shapes were processed using fixed domains (indices {num_source_shapes} onwards):

| Shape Index | Shape ID |
|-------------|----------|
"""
    
    for i, name in enumerate(new_shape_names):
        readme_content += f"| {num_source_shapes + i} | {name} |\n"
    
    with open(os.path.join(output_dir, "README.md"), 'w', encoding='utf-8') as f:
        f.write(readme_content)
    print("  Saved README.md")
    
    print("\n=== Results saved successfully ===")


def main():
    """
    Main function to run the fixed domains workflow
    """
    print("=== Axolotl Limb Bud Fixed Domains Workflow ===")
    
    parser = argparse.ArgumentParser(
        description="Fixed Domains for Axolotl Limb Bud Statistical Shape Modeling"
    )
    parser.add_argument(
        "source_model_dir",
        help="Path to directory containing the multi-stage incremental model"
    )
    parser.add_argument(
        "data_dir",
        help="Directory containing new shapes (STL files) for fixed domains"
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory (default: timestamped Output_fd/limb_bud_fixed_domains_*)"
    )
    parser.add_argument(
        "--no_launch",
        action="store_true",
        help="Skip launching ShapeWorksStudio after optimization"
    )
    
    args = parser.parse_args()
    
    source_model_dir = args.source_model_dir
    source_project_path = os.path.join(source_model_dir, "multi_stage_incremental_axolotl.swproj")
    data_fd_dir = args.data_dir
    output_dir = args.output_dir if args.output_dir else "Output_fd/limb_bud_fixed_domains_" + datetime.now().strftime("%Y%m%d_%H%M") + "/"
    
    if not os.path.exists(source_project_path):
        print(f"Error: Source project not found: {source_project_path}")
        return
    
    source_project_dir = os.path.abspath(source_model_dir)
    
    mesh_files = sorted(glob.glob(os.path.join(data_fd_dir, "*.stl")))
    if not mesh_files:
        print(f"Error: No STL files found in {data_fd_dir}")
        return
    
    landmark_files = get_landmark_files_for_shapes(source_project_dir, mesh_files)
    
    print(f"\nSetting up fixed domains project in: {output_dir}")
    
    fixed_domains_project_path = setup_project(
        output_dir,
        mesh_files,
        landmark_files=landmark_files,
        per_shape_landmarks=True,
        project_name='FD.swproj',
        existing_project=source_project_path,
        copy_files=True,
        fixed_domains=True,
        groom_files=mesh_files
    )
    
    current_project = sw.Project()
    current_project.load(fixed_domains_project_path)
    
    if run_optimization(fixed_domains_project_path):
        save_results(output_dir, source_model_dir, data_fd_dir)
        if not args.no_launch:
            launch_analysis(fixed_domains_project_path)
        print(f"\nFixed domains workflow completed!")
        print(f"Results saved to: {output_dir}")
    else:
        print("Fixed domains workflow failed during optimization.")

if __name__ == "__main__":
    main()