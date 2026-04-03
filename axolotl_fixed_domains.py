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
from datetime import datetime
import shapeworks as sw
import numpy as np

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
        fixed_domains=True
    )
    
    current_project = sw.Project()
    current_project.load(fixed_domains_project_path)
    
    if run_optimization(fixed_domains_project_path):
        if not args.no_launch:
            launch_analysis(fixed_domains_project_path)
        print(f"\nFixed domains workflow completed!")
        print(f"Results saved to: {output_dir}")
    else:
        print("Fixed domains workflow failed during optimization.")

if __name__ == "__main__":
    main()