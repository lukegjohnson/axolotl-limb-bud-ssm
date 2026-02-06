# -*- coding: utf-8 -*-
"""
=====================================================================
Fixed Domains for Axolotl Limb Bud Statistical Shape Modeling
=====================================================================

This script applies fixed domains correspondence to new axolotl limb bud
shapes using an existing shape model. It loads the FINAL.swproj project
and fits new shapes from Data_fd using established particle correspondences.
"""
import os
import glob
import subprocess
import shutil
import json
from datetime import datetime
import shapeworks as sw

# Import utility functions from existing codebase
from utils import find_mean_shape, find_mean_shape_world, extract_rotation_around_z, compute_median_shape, find_closest_shape

def load_existing_project(final_swproj_path):
    """
    Load and parse the existing FINAL.swproj to extract parameters and subjects
    """
    print(f"Loading existing project from: {final_swproj_path}")
    
    with open(final_swproj_path, 'r') as f:
        project_data = json.load(f)
    
    # Extract key information
    subjects = project_data.get('data', [])
    optimize_params = project_data.get('optimize', {})
    
    return project_data, subjects, optimize_params

def create_output_directory():
    """
    Create timestamped output directory for fixed domains results
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    output_dir = f"Output_fd/limb_bud_fixed_domains_{timestamp}"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print(f"Created output directory: {output_dir}")
    return output_dir, timestamp

def get_mean_shape_particles(source_project_dir):
    """
    Get the mean shape particles from the existing project
    """
    # Check if mean shape exists
    mean_shape_path = os.path.join(source_project_dir, "FINAL_particles")
    
    if not os.path.exists(mean_shape_path):
        print(f"FINAL_particles directory not found: {mean_shape_path}")
        return None
    
    # Find mean shape file (look for local_mean_shape.particles or compute it)
    mean_shape_file = None
    potential_files = [
        "local_mean_shape.particles",
        "meanshape_local.particles"
    ]
    
    for filename in potential_files:
        filepath = os.path.join(mean_shape_path, filename)
        if os.path.exists(filepath):
            mean_shape_file = filepath
            break
    
    if not mean_shape_file:
        # Compute mean shape if not found
        print("Mean shape file not found, computing mean shape...")
        sw.utils.findMeanShape(mean_shape_path)
        mean_shape_file = os.path.join(mean_shape_path, "local_mean_shape.particles")
    
    print(f"Using mean shape: {mean_shape_file}")
    return mean_shape_file

def copy_fixed_subjects(project_data, output_dir, project_location):
    """
    Copy fixed subjects from existing project to new project
    """
    print("Setting up fixed subjects from existing project...")
    
    fixed_subjects = []
    existing_subjects = project_data.get('data', [])
    
    for subject_data in existing_subjects:
        subject = sw.Subject()
        
        # Get original shape file (relative to new project location)
        original_shape = subject_data.get('shape_1', '')
        if original_shape:
            # Convert relative paths to absolute then back to relative for new location
            abs_shape = os.path.abspath(os.path.join(os.path.dirname(project_data['_source_file']), original_shape))
            rel_shape = sw.utils.get_relative_paths([abs_shape], project_location)[0]
            subject.set_original_filenames([rel_shape])
        
        # Get groomed file
        groomed_file = subject_data.get('groomed_1', '')
        if groomed_file:
            abs_groomed = os.path.abspath(os.path.join(os.path.dirname(project_data['_source_file']), groomed_file))
            rel_groomed = sw.utils.get_relative_paths([abs_groomed], project_location)[0]
            subject.set_groomed_filenames([rel_groomed])
        
        # Get particle files
        local_particles = subject_data.get('local_particles_1', '')
        world_particles = subject_data.get('world_particles_1', '')
        
        if local_particles:
            abs_local = os.path.abspath(os.path.join(os.path.dirname(project_data['_source_file']), local_particles))
            rel_local = sw.utils.get_relative_paths([abs_local], project_location)[0]
            subject.set_local_particle_filenames([rel_local])
        
        if world_particles:
            abs_world = os.path.abspath(os.path.join(os.path.dirname(project_data['_source_file']), world_particles))
            rel_world = sw.utils.get_relative_paths([abs_world], project_location)[0]
            subject.set_world_particle_filenames([rel_world])
        
        # Mark as fixed
        subject.set_extra_values({"fixed": "yes"})
        subject.set_name(subject_data.get('name', ''))
        
        fixed_subjects.append(subject)
    
    print(f"Created {len(fixed_subjects)} fixed subjects")
    return fixed_subjects

def setup_new_subjects(data_fd_dir, mean_shape_particles, output_dir, project_location):
    """
    Setup new subjects from Data_fd directory for fixed domains optimization
    """
    print(f"Setting up new subjects from: {data_fd_dir}")
    
    if not os.path.exists(data_fd_dir):
        print(f"Warning: Data_fd directory not found: {data_fd_dir}")
        return []
    
    # Find new STL files
    new_shape_files = sorted(glob.glob(os.path.join(data_fd_dir, "*.stl")))
    
    if not new_shape_files:
        print("No STL files found in Data_fd directory")
        return []
    
    new_subjects = []
    
    for shape_file in new_shape_files:
        subject = sw.Subject()
        
        # Get shape name
        shape_name = os.path.basename(shape_file).replace('.stl', '')
        
        # Set original and groomed filenames (same file for STL)
        rel_shape = sw.utils.get_relative_paths([shape_file], project_location)[0]
        subject.set_original_filenames([rel_shape])
        subject.set_groomed_filenames([rel_shape])
        
        # Initialize with mean shape particles
        if mean_shape_particles and os.path.exists(mean_shape_particles):
            rel_mean = sw.utils.get_relative_paths([mean_shape_particles], project_location)[0]
            subject.set_local_particle_filenames([rel_mean])
            subject.set_world_particle_filenames([rel_mean])
        
        # Mark as new (not fixed)
        subject.set_extra_values({"fixed": "no"})
        subject.set_name(shape_name)
        
        new_subjects.append(subject)
        print(f"Added new subject: {shape_name}")
    
    print(f"Created {len(new_subjects)} new subjects")
    return new_subjects

def apply_grooming_to_new_shapes(new_shape_files, output_dir):
    """
    Apply grooming pipeline to new shapes (alignment and distance transform)
    """
    print("Applying grooming to new shapes...")
    
    # Create groomed directory
    groomed_dir = os.path.join(output_dir, 'groomed')
    if not os.path.exists(groomed_dir):
        os.makedirs(groomed_dir)
    
    groomed_files = []
    
    for shape_file in new_shape_files:
        shape_name = os.path.basename(shape_file).replace('.stl', '')
        print(f"Grooming: {shape_name}")
        
        # Load the mesh
        mesh = sw.Mesh(shape_file)
        
        # Apply Z-axis alignment (using existing utility functions)
        # Note: This may need adaptation based on the existing alignment logic
        
        # Convert to distance transform for optimization
        # For STL meshes, we may need to convert to image first
        
        # Save groomed result
        groomed_file = os.path.join(groomed_dir, f"{shape_name}_groomed.stl")
        mesh.write(groomed_file)
        groomed_files.append(groomed_file)
    
    return groomed_files

def create_project_with_fixed_domains(fixed_subjects, new_subjects, optimize_params, output_dir, timestamp):
    """
    Create the final project with fixed and new subjects
    """
    print("Creating fixed domains project...")
    
    # Combine all subjects
    all_subjects = fixed_subjects + new_subjects
    
    project = sw.Project()
    project.set_subjects(all_subjects)
    
    # Set optimization parameters (adapted from existing project)
    parameters = sw.Parameters()
    
    # Use parameters from existing project but adapt for fixed domains
    param_dict = {
        "number_of_particles": int(optimize_params.get("number_of_particles", 512)),
        "use_normals": int(optimize_params.get("use_normals", 1)),
        "normals_strength": float(optimize_params.get("normals_strength", 10)),
        "checkpointing_interval": 0,
        "keep_checkpoints": 0,
        "iterations_per_split": int(optimize_params.get("iterations_per_split", 1)),
        "optimization_iterations": 1000,  # Reduced for fixed domains
        "starting_regularization": float(optimize_params.get("starting_regularization", 50000)),
        "ending_regularization": float(optimize_params.get("ending_regularization", 5000)),
        "relative_weighting": float(optimize_params.get("relative_weighting", 10)),
        "initial_relative_weighting": float(optimize_params.get("initial_relative_weighting", 0.001)),
        "procrustes_interval": int(optimize_params.get("procrustes_interval", 10)),
        "procrustes_scaling": int(optimize_params.get("procrustes_scaling", 0)),
        "save_init_splits": 0,
        "verbosity": 1,
        "narrow_band": float(optimize_params.get("narrow_band", 4)),
        "use_landmarks": int(optimize_params.get("use_landmarks", 1)),
        "multiscale": int(optimize_params.get("multiscale", 0)),
        "geodesic_cache_multiplier": 0
    }
    
    for key, value in param_dict.items():
        parameters.set(key, sw.Variant(value))
    
    project.set_parameters("optimize", parameters)
    
    # Set studio parameters
    studio_dict = {
        "show_landmarks": 0,
        "tool_state": "analysis"
    }
    studio_parameters = sw.Parameters()
    for key, value in studio_dict.items():
        studio_parameters.set(key, sw.Variant(value))
    project.set_parameters("studio", studio_parameters)
    
    # Save project
    project_file = os.path.join(output_dir, f"FD.swproj")
    project.save(project_file)
    
    print(f"Project saved to: {project_file}")
    return project_file

def run_optimization(project_file):
    """
    Run ShapeWorks optimization on the fixed domains project
    """
    print("Running ShapeWorks optimization...")
    
    optimize_cmd = ['shapeworks', 'optimize', '--progress', '--name', project_file]
    print(f"Running: {' '.join(optimize_cmd)}")
    
    try:
        subprocess.check_call(optimize_cmd)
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
    
    analyze_cmd = ['ShapeWorksStudio', project_file]
    print(f"Running: {' '.join(analyze_cmd)}")
    
    try:
        subprocess.check_call(analyze_cmd)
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
    
    # Define paths
    source_project_path = "Output/multi_stage_incremental_axolotl/FINAL.swproj"
    source_project_dir = os.path.dirname(source_project_path)
    data_fd_dir = "Data_fd"
    
    # Check if source project exists
    if not os.path.exists(source_project_path):
        print(f"Error: Source project not found: {source_project_path}")
        return
    
    # Create output directory
    output_dir, timestamp = create_output_directory()
    project_location = output_dir
    
    # Load existing project
    project_data, existing_subjects, optimize_params = load_existing_project(source_project_path)
    
    # Store source file path for relative path calculations
    project_data['_source_file'] = source_project_path
    
    # Get mean shape particles
    mean_shape_particles = get_mean_shape_particles(source_project_dir)
    
    # Copy fixed subjects
    fixed_subjects = copy_fixed_subjects(project_data, output_dir, project_location)
    
    # Setup new subjects
    new_subjects = setup_new_subjects(data_fd_dir, mean_shape_particles, output_dir, project_location)
    
    if not new_subjects:
        print("Warning: No new subjects found. Only fixed subjects will be included.")
    
    # Create project
    project_file = create_project_with_fixed_domains(fixed_subjects, new_subjects, optimize_params, output_dir, timestamp)
    
    # Run optimization
    if run_optimization(project_file):
        # Launch analysis
        launch_analysis(project_file)
        print(f"\nFixed domains workflow completed!")
        print(f"Results saved to: {output_dir}")
    else:
        print("Fixed domains workflow failed during optimization.")

if __name__ == "__main__":
    main()