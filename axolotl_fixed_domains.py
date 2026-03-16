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
import shutil
import json
from datetime import datetime
import shapeworks as sw

# Import utility functions from existing codebase
from utils import find_mean_shape, find_mean_shape_world, extract_rotation_around_z, compute_median_shape, find_closest_shape, setup_project
import DeepSSMUtils.run_utils as run_utils

def load_existing_project(existing_swproj_path):
    """
    Load and parse the existing POSTPROCESS.swproj to extract parameters and subjects
    """
    print(f"Loading existing project from: {existing_swproj_path}")
    
    project = sw.Project()
    project.load(existing_swproj_path)

    return project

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
    mean_shape_path = os.path.join(source_project_dir, "POSTPROCESS_particles")
    
    if not os.path.exists(mean_shape_path):
        print(f"POSTPROCESS_particles directory not found: {mean_shape_path}")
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

def copy_fixed_subjects(existing_project, new_project_location):
    """
    Copy fixed subjects from existing project to new project
    """
    print("Setting up fixed subjects from existing project...")
    
    fixed_subjects = []
    existing_subjects = existing_project.get_subjects()
    existing_project_path = existing_project.get_project_path()

    new_particles_directory = os.path.join(new_project_location, 'FD_particles/')
    if not os.path.exists(new_particles_directory):
        os.makedirs(new_particles_directory)
    
    for existing_subject in existing_subjects:
        fixed_subject = existing_subject
        
        # Get original shape file (relative to new project location)
        original_shape = existing_subject.get_original_filenames()[0]
        if original_shape:
            # Convert relative paths to absolute then back to relative for new location
            abs_shape = os.path.abspath(os.path.join(existing_project_path, original_shape))
            rel_shape = sw.utils.get_relative_paths([abs_shape], new_project_location)[0]
            fixed_subject.set_original_filenames([rel_shape])
        
        # Get groomed file
        groomed_file = existing_subject.get_groomed_filenames()[0]
        if groomed_file:
            abs_groomed = os.path.abspath(os.path.join(existing_project_path, groomed_file))
            rel_groomed = sw.utils.get_relative_paths([abs_groomed], new_project_location)[0]
            fixed_subject.set_groomed_filenames([rel_groomed])

        # Remove landmarks file
        fixed_subject.set_landmarks_filenames([""])
        
        # Get particle files
        # Because of a frustrating bug in SW, there appears to be a character limit for relative paths
        # This means we have to copy the particles files to a closer local folder.
        local_particles = existing_subject.get_local_particle_filenames()[0]
        world_particles = existing_subject.get_world_particle_filenames()[0]
        
        if local_particles:
            abs_local = os.path.abspath(os.path.join(existing_project_path, local_particles))
            shutil.copy(abs_local, os.path.join(new_particles_directory, os.path.basename(abs_local)))
            rel_local = sw.utils.get_relative_paths([os.path.join(new_particles_directory, os.path.basename(abs_local))], new_project_location)[0]
            fixed_subject.set_local_particle_filenames([rel_local])
            fixed_subject.set_landmarks_filenames([rel_local])
        
        if world_particles:
            abs_world = os.path.abspath(os.path.join(existing_project_path, world_particles))
            shutil.copy(abs_world, os.path.join(new_particles_directory, os.path.basename(abs_world)))
            rel_world = sw.utils.get_relative_paths([os.path.join(new_particles_directory, os.path.basename(abs_world))], new_project_location)[0]
            fixed_subject.set_world_particle_filenames([rel_world])
        
        # Mark as fixed
        fixed_subject.set_extra_values({"fixed": "yes"})
        #subject.set('name', subject_data.get('name', ''))
        
        fixed_subjects.append(fixed_subject)
    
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
            subject.set_landmarks_filenames([rel_mean])
        
        # Mark as new (not fixed)
        subject.set_extra_values({"fixed": "no"})
        #subject.set('name', shape_name)
        
        new_subjects.append(subject)
        print(f"Added new subject: {shape_name}")
    
    print(f"Created {len(new_subjects)} new subjects")
    return new_subjects

def align_new_shapes_to_reference(project, existing_project):
    """
    Align new shapes in project to existing project's reference.
    """
    print("Aligning new shapes in project to reference...")
    
    existing_project_dir = existing_project.get_project_path()
    current_project_dir = project.get_project_path()
    reference_mesh_file = glob.glob(existing_project_dir + '/reference*.vtk')
    reference_mesh = sw.Mesh(reference_mesh_file[0])
    
    subjects = project.get_subjects()

    for i in range(len(subjects)):
        if subjects[i].get_groomed_transforms() == []:
            shape_file = subjects[i].get_original_filenames()[0]
            abs_shape_file = os.path.abspath(os.path.join(current_project_dir, shape_file))

            print(f"Aligning: {os.path.basename(shape_file).replace('.stl', '')}")

            mesh = sw.Mesh(abs_shape_file)
            transform = mesh.createTransform(reference_mesh, sw.Mesh.AlignmentType.Rigid, 100)

            # Extract rotation around z-axis from alignment transform
            alignment_transform = run_utils.convert_transform_to_numpy(transform)

            final_transform = extract_rotation_around_z(alignment_transform)

            subjects[i].set_groomed_transforms([final_transform.flatten()])

    project.set_subjects(subjects)
    project.save()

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
    parameters = optimize_params
    
    # Reduce optimization_iterations for fixed domains - originally 2500
    parameters.set("optimization_iterations", sw.Variant(1000))
    parameters.set("save_init_splits", sw.Variant(0))
    parameters.set("use_fixed_subjects", sw.Variant(1))
    parameters.set("fixed_subjects_column", sw.Variant("fixed"))
    parameters.set("fixed_subjects_choice", sw.Variant("yes"))
    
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
    
    print(f"Project saved to: {os.path.abspath(project_file)}")

    # analyze_cmd = ('ShapeWorksStudio ' + os.path.basename(project_file)).split()
    # subprocess.check_call(analyze_cmd, cwd=os.path.abspath(output_dir))

    return project_file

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
    
    # Define paths
    source_project_path = "Model_20260310_1539/multi_stage_incremental_axolotl.swproj"
    source_project_dir = os.path.dirname(source_project_path)
    data_fd_dir = "Data_fd"
    
    # Check if source project exists
    if not os.path.exists(source_project_path):
        print(f"Error: Source project not found: {source_project_path}")
        return
    
    output_dir = "Output_fd/limb_bud_fixed_domains_" + datetime.now().strftime("%Y%m%d_%H%M") + "/"

    # Set up fixed domains project
    fixed_domains_project_path = setup_project(
        output_dir,
        sorted(glob.glob(data_fd_dir + '/*.stl')),
        project_name = 'FD.swproj',
        existing_project = source_project_path,
        copy_files = True,
        fixed_domains = True
    )

    # # Create output directory
    # output_dir, timestamp = create_output_directory()
    # project_location = output_dir
    
    # # Load existing project
    # existing_project = load_existing_project(source_project_path)
    # optimize_params = existing_project.get_parameters("optimize")
    
    # # # Store source file path for relative path calculations
    # # project_data['_source_file'] = source_project_path
    
    # # Get mean shape particles
    # mean_shape_particles = get_mean_shape_particles(source_project_dir)
    
    # # Copy fixed subjects
    # fixed_subjects = copy_fixed_subjects(existing_project, project_location)
    
    # # Setup new subjects
    # new_subjects = setup_new_subjects(data_fd_dir, mean_shape_particles, output_dir, project_location)
    
    # if not new_subjects:
    #     print("Warning: No new subjects found. Only fixed subjects will be included.")
    
    # # Create project
    # project_file = create_project_with_fixed_domains(fixed_subjects, new_subjects, optimize_params, output_dir, timestamp)

    current_project = sw.Project()
    # current_project.load(project_file)
    current_project.load(fixed_domains_project_path)

    # align_new_shapes_to_reference(current_project, existing_project)
    
    # Run optimization
    if run_optimization(fixed_domains_project_path):
        # Launch analysis
        launch_analysis(fixed_domains_project_path)
        print(f"\nFixed domains workflow completed!")
        print(f"Results saved to: {output_dir}")
    else:
        print("Fixed domains workflow failed during optimization.")

if __name__ == "__main__":
    main()