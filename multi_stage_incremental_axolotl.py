import os
import glob
import math
import shutil
import subprocess
import numpy as np
import shapeworks as sw
#import ShapeCohortGen
import json
import re

import DeepSSMUtils.run_utils as run_utils
from utils import find_mean_shape, find_mean_shape_world, extract_rotation_around_z, compute_median_shape, find_closest_shape
from utils import compute_particle_normals, evaluate_particle_normals_flipped, threshold_particle_normals, remove_half_indices_random, remove_half_indices_closest
from utils import find_false_indices, find_true_indices

print("\nStep 0. Groom meshes w/ alignment around Z axis")
"""
Step 0: ROTATE AROUND Z AXIS TO ALIGN LIMB BUD DIRECTION

"""
dataset_name = "multi_stage_incremental_axolotl"
input_directory = "Data/"
output_directory = "Output/" + dataset_name + "/"
status_directory = output_directory + "status/"

if not os.path.exists(output_directory):
    os.makedirs(output_directory)

if not os.path.exists(status_directory):
    os.makedirs(status_directory)
        
# Read JSON parameters
with open("multi_stage_incremental_axolotl_params.json") as json_file:
    json_data = json.load(json_file)
    #print(json_data)

# Select mesh files
mesh_files = sorted(glob.glob(input_directory + "*_FinalMesh.stl"))  # This gets used a lot later
    
number_domains = 1

subjects = []
    
print("\nStep 1. Sort data into batches")
"""
Step 1: ACQUIRE AND SORT DATA

"""

all_shape_ids = []
base_shape_ids = json_data["base_shapes"]
base_optimize_params = json_data["base_optimize_params"]
extend_optimize_params = json_data["extend_optimize_params"]

# nested dictionaries of extend shape IDs
extend_shape_ids = json_data["extend_shapes"]
    
# select base filenames from list
base_mesh_files = [file_name for file_name in mesh_files for shape_id
                    in base_shape_ids if shape_id in file_name]
all_mesh_files = []
all_mesh_files.extend(base_mesh_files)

# Add base_ids to all ids list
all_shape_ids.extend(base_shape_ids)

extend_mesh_files = []
extend_mesh_transforms = []
    
# select extend filename from batches
for i in range(len(extend_shape_ids)):
    extend_mesh_files.append([file_name for file_name in mesh_files for shape_id
                        in extend_shape_ids["batch_" + str(i)] if shape_id in file_name])
    
    # Add extend ids to all ids list
    all_shape_ids.extend(extend_shape_ids["batch_" + str(i)])
    all_mesh_files.extend(extend_mesh_files[i])

# Create mesh list based on ordered shape_ids
mesh_list = [] 
# all_mesh_files = [file_name for file_name in mesh_files for shape_id
#                     in all_shape_ids if shape_id in file_name]

for mesh_filename in all_mesh_files:
    # Get mesh
    mesh = sw.Mesh(mesh_filename)
    mesh_list.append(mesh)

print("Finding reference mesh...")
ref_index = sw.find_reference_mesh_index(mesh_list)

ref_name = re.split(r'[\\/]', all_mesh_files[ref_index])[-1].replace("_FinalMesh.stl", "")
# Make a copy of the reference mesh
ref_mesh = mesh_list[ref_index]
ref_mesh.copy().write(output_directory + 'reference_' + ref_name + '.vtk')
ref_mesh.copy().write(output_directory + 'reference_' + ref_name + '.stl')

# create transforms
transforms = [] 
for mesh in mesh_list:
    # # compute rigid transformation
    # transform = mesh.createTransform(ref_mesh, sw.Mesh.AlignmentType.Rigid, 100)

    # # Extract rotation around z-axis from alignment transform
    # alignment_transform = run_utils.convert_transform_to_numpy(transform)

    # final_transform = extract_rotation_around_z(alignment_transform)

    # NO TRANSFORM - return identity
    final_transform = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

    # apply transform
    transforms.append(final_transform)

# Sort transforms into batches
base_mesh_transforms = []
for i in range(len(all_mesh_files)):
    if all_mesh_files[i] in base_mesh_files:
        base_mesh_transforms.append(transforms[i])

for i in range(len(extend_shape_ids)):
    extend_mesh_transforms.append([])
    for j in range(len(all_mesh_files)):
        if all_mesh_files[j] in extend_mesh_files[i]:
            extend_mesh_transforms[i].append(transforms[j])

shape_model_dir = output_directory + 'BASE_particles/'

"""
Step 3: Base optimization
Next we create a base shape model by optimizing on the first batch
For more details on the plethora of parameters for shapeworks please refer 
to: http://sciinstitute.github.io/ShapeWorks/workflow/optimize.html
"""
print("\nStep 3: Optimize particles on initial shapes")
# Create project spreadsheet

if not os.path.exists(status_directory + '/base_done.txt'):

    # Clear particle directory if it already exists
    if os.path.exists(shape_model_dir):
        particle_files = glob.glob(shape_model_dir + '*')    
        for f in particle_files:
            os.remove(f)    
        # shutil.rmtree fails on Windows Onedrive folders because python doesn't have permission to
        # delete directories there. 
        #shutil.rmtree(shape_model_dir)

    # Set subjects
    subjects = []
        
    for i in range(len(base_mesh_files)):
        subject = sw.Subject()
        subject.set_number_of_domains(number_domains)
        rel_mesh_file = sw.utils.get_relative_paths(
            [os.getcwd() + "/" + base_mesh_files[i]], output_directory)
        subject.set_original_filenames(rel_mesh_file)
        subject.set_groomed_filenames(rel_mesh_file)

        transform = [ base_mesh_transforms[i].flatten() ]
        subject.set_groomed_transforms(transform)

        subjects.append(subject)

    # Set project
    project = sw.Project()
    project.set_subjects(subjects)
    parameters = sw.Parameters()

    # Add param dictionary to spreadsheet
    for key in base_optimize_params:
        parameters.set(key, sw.Variant([base_optimize_params[key]]))
    project.set_parameters("optimize", parameters)
    spreadsheet_file = output_directory + "/BASE.swproj"
    project.save(spreadsheet_file)

    # Run optimization
    optimize_cmd = ('shapeworks optimize --progress --name ' + spreadsheet_file).split()
    print(optimize_cmd)
    subprocess.check_call(optimize_cmd)

    # Create completion marker file
    open(status_directory + "/base_done.txt", 'w').close()

    # Analyze initial model
    print("\nOpening studio to display initial model. \nClose studio to continue running the use case.\n")
    analyze_cmd = ('ShapeWorksStudio ' + spreadsheet_file).split()
    subprocess.check_call(analyze_cmd)

# """
# Step 4: Incrementally optimize 
# Next we incrementally add meshes in optimization using the previous shape model to
# initialize particles. The mean particles are used as initalization for new shapes.
# """
print("\nStep 4: Incremental optimization")

if not os.path.exists(status_directory + '/extend_done.txt'):

    for i in range(len(extend_mesh_files)):    

        # Run optimization on complete dataset
        # Update meanshape
        if i == 0:
            ids = base_shape_ids
        else:
            ids = extend_shape_ids["batch_" + str(i-1)]
            shape_model_dir = output_directory + 'EXTEND_' + str(i-1) + '_particles/'

        find_mean_shape(shape_model_dir, ids)
        mean_shape_path = shape_model_dir + '/local_mean_shape.particles'
        # Set subjects
        subjects = []
        # Add base shapes
        for j in range(len(base_mesh_files)):
            subject = sw.Subject()
            subject.set_number_of_domains(number_domains)
            rel_mesh_file = sw.utils.get_relative_paths(
                [os.getcwd() + "/" + base_mesh_files[j]], output_directory)
            subject.set_original_filenames(rel_mesh_file)
            subject.set_groomed_filenames(rel_mesh_file)

            transform = [ base_mesh_transforms[j].flatten() ]
            subject.set_groomed_transforms(transform)

            particle_file = shape_model_dir + \
                os.path.basename(rel_mesh_file[0]).replace(
                    ".stl", "_local.particles")
            rel_particle_file = sw.utils.get_relative_paths(
                [os.getcwd() + "/" + particle_file],  output_directory)
            subject.set_landmarks_filenames(rel_particle_file)
            subjects.append(subject)
        # Add in previous extend batches 
        if i > 0:
            for m in range(i):
                for n in range(len(extend_mesh_files[m])):
                    subject = sw.Subject()
                    subject.set_number_of_domains(number_domains)
                    rel_mesh_file = sw.utils.get_relative_paths(
                        [os.getcwd() + "/" + extend_mesh_files[m][n]], output_directory)
                    subject.set_original_filenames(rel_mesh_file)
                    subject.set_groomed_filenames(rel_mesh_file)
                    
                    transform = [ extend_mesh_transforms[m][n].flatten() ]
                    subject.set_groomed_transforms(transform)

                    particle_file = shape_model_dir + \
                        os.path.basename(rel_mesh_file[0]).replace(
                            ".stl", "_local.particles")
                    rel_particle_file = sw.utils.get_relative_paths(
                        [os.getcwd() + "/" + particle_file],  output_directory)
                    subject.set_landmarks_filenames(rel_particle_file)
                    subjects.append(subject)
        # Add new shapes in current batch - intialize with meanshape
        for k in range(len(extend_mesh_files[i])):
            subject = sw.Subject()
            subject.set_number_of_domains(number_domains)
            rel_mesh_file = sw.utils.get_relative_paths(
                [os.getcwd() + "/" + extend_mesh_files[i][k]], output_directory)
            subject.set_original_filenames(rel_mesh_file)
            subject.set_groomed_filenames(rel_mesh_file)

            transform = [ extend_mesh_transforms[i][k].flatten() ]
            subject.set_groomed_transforms(transform)

            rel_particle_file = sw.utils.get_relative_paths(
                [os.getcwd() + "/" + mean_shape_path],  output_directory)
            subject.set_landmarks_filenames(rel_particle_file)
            subjects.append(subject)
        # Set project
        project = sw.Project()
        project.set_subjects(subjects)
        parameters = sw.Parameters()
        
        # Update parameters for incremental optimization
        for key in extend_optimize_params:
            parameters.set(key, sw.Variant([extend_optimize_params[key]]))
        project.set_parameters("optimize", parameters)

        if i == len(extend_mesh_files)-1:
            spreadsheet_file = output_directory + "FINAL.swproj"
        else:
            spreadsheet_file = output_directory + "/EXTEND_" + str(i) + ".swproj"
        project.save(spreadsheet_file)

        # Run optimization
        optimize_cmd = ('shapeworks optimize --progress --name ' +
                        spreadsheet_file).split()
        subprocess.check_call(optimize_cmd)


        """
        Step 5: ANALYZE - open in studio
        For more information about the analysis step, see:
        # http://sciinstitute.github.io/ShapeWorks/workflow/analyze.html
        """
        print("\nStep 5. Analysis - Launch ShapeWorksStudio")
        analyze_cmd = ('ShapeWorksStudio ' + spreadsheet_file).split()
        subprocess.check_call(analyze_cmd)
    
    # Create completion marker file
    open(status_directory + "/extend_done.txt", 'w').close()

# """
# Step 5: Postprocess model by removing flipped particles
# """

if not os.path.exists(status_directory + '/postprocess_done.txt'):
    # Identify bad particles
    particles_directory = output_directory + "FINAL_particles/"
    particles_files = []
    for i in range(len(all_mesh_files)):
        particles_files.append(particles_directory + os.path.basename(all_mesh_files[i]).replace('.stl', '_local.particles'))

    # particles_files = [file_name for file_name in sorted(glob.glob(particles_directory + '*local.particles'))
    #     for shape_id in all_shape_ids if shape_id in file_name]

    normals_list = compute_particle_normals(particles_files, mesh_list)
    # angular_deviations = evaluate_particle_normals(normals_list)

    flipped_particles = evaluate_particle_normals_flipped(normals_list, threshold_angle=120)

    # good_particles = threshold_particle_normals(angular_deviations, degree_threshold)
    print(f"Number of flipped particles at 120 degrees: {np.sum(flipped_particles)}")

    # Create temp landmarks directory
    temp_landmarks_directory = output_directory + "POSTPROCESS_landmarks_temp/"
    if not os.path.exists(temp_landmarks_directory):
        os.makedirs(temp_landmarks_directory)

    # Find world average particles
    find_mean_shape_world(particles_directory, all_shape_ids)

    # Select indices of landmarks to include in temp landmarks files
    temp_landmarks_indices = remove_half_indices_closest(math.log2(512), find_true_indices(flipped_particles), particles_directory + 'world_mean_shape.particles',num_neighbors=5)

    for particles_file in particles_files:
        particles = np.loadtxt(particles_file)

        temp_landmarks = np.array(particles[temp_landmarks_indices, :])

        np.savetxt(temp_landmarks_directory + os.path.basename(particles_file), temp_landmarks)

    # landmarks_files = [file_name for file_name in sorted(glob.glob(temp_landmarks_directory + '*local.particles'))
    #     for shape_id in all_shape_ids if shape_id in file_name]

    landmarks_files = []
    for i in range(len(all_mesh_files)):
        landmarks_files.append(temp_landmarks_directory + os.path.basename(all_mesh_files[i]).replace(".stl", "_local.particles"))

    spreadsheet_file = output_directory + "/POSTPROCESS.swproj"

    project = sw.Project()
    project.load(output_directory + "/FINAL.swproj")

    subjects = project.get_subjects()
    for i in range(len(subjects)):
        rel_landmarks_file = sw.utils.get_relative_paths(
            [os.getcwd() + "/" + landmarks_files[i]], output_directory)
        subjects[i].set_landmarks_filenames(rel_landmarks_file)

    project.set_subjects(subjects)

    parameters = project.get_parameters("optimize")
    parameters.set("use_landmarks", sw.Variant(True))
    parameters.set("number_of_particles", sw.Variant(256))
    parameters.set("optimization_iterations", sw.Variant(5000))

    project.set_parameters("optimize", parameters)
    project.save(spreadsheet_file)

    # # Open model to check particles before optimization
    # print("\nOpening studio to display final model. \nClose studio to continue running the use case.\n")
    # analyze_cmd = ('ShapeWorksStudio ' + spreadsheet_file).split()
    # subprocess.check_call(analyze_cmd)

    # Run optimization
    optimize_cmd = ('shapeworks optimize --progress --name ' + spreadsheet_file).split()
    print(optimize_cmd)
    subprocess.check_call(optimize_cmd)

    # Analyze postprocessed model
    print("\nOpening studio to display postprocessed model. \nClose studio to continue running the use case.\n")
    analyze_cmd = ('ShapeWorksStudio ' + spreadsheet_file).split()
    subprocess.check_call(analyze_cmd)

    # Create completion marker file
    open(status_directory + "/postprocess_done.txt", 'w').close()

# """
# Step 5: Find mean shape particles and surface from final model
# """
print("\nStep 6: Find mean shape particles and surface from final model")

if not os.path.exists(status_directory + '/save_done.txt'):

    shape_model_dir = output_directory + 'POSTPROCESS_particles/'
    find_mean_shape(shape_model_dir, all_shape_ids)
    find_mean_shape_world(shape_model_dir, all_shape_ids)

    # Find particles for reference shape
    # TODO for now using ref shape identified earlier but should change to closest
    # shape to mean.
    #local_particle_files = sorted(glob.glob(shape_model_dir + '*local.particles'))
    local_particle_files = []
    world_particle_files = []
    for i in range(len(all_mesh_files)):
        local_particle_files.append(shape_model_dir + os.path.basename(all_mesh_files[i]).replace('.stl', '_local.particles'))
        world_particle_files.append(shape_model_dir + os.path.basename(all_mesh_files[i]).replace('.stl', '_world.particles'))

    # local_particle_files = [file_name for file_name in glob.glob(shape_model_dir + '*local.particles')
    #     for shape_id in all_shape_ids if shape_id in file_name]

    # #world_particle_files = sorted(glob.glob(shape_model_dir+ '*world.particles'))
    # world_particle_files = [file_name for file_name in glob.glob(shape_model_dir + '*world.particles')
    #     for shape_id in all_shape_ids if shape_id in file_name]

    world_meanshape_file = shape_model_dir + "world_mean_shape.particles"
    #meanshape_file = output_directory + "meanshape_particles_studio.particles"

    median_index = compute_median_shape(world_particle_files)

    median_name = re.split(r'[\\/]', all_mesh_files[median_index])[-1].replace("_FinalMesh.stl", "")

    print("Found median shape: " + median_name)

    # Make a copy of the reference mesh
    median_mesh = mesh_list[median_index]
    median_mesh.copy().write(output_directory + 'median_' + median_name + '.vtk')
    median_mesh.copy().write(output_directory + 'median_' + median_name + '.stl')

    median_particle_file = local_particle_files[median_index]

    median_particles = np.loadtxt(median_particle_file)
    meanshape_particles = np.loadtxt(world_meanshape_file)

    # Create mesh warper object
    warper = sw.MeshWarper()

    # Load reference mesh and reference particle set
    warper.generateWarp(median_mesh, median_particles)

    mean_mesh = warper.buildMesh(meanshape_particles)
    mean_mesh.copy().write(output_directory + 'POSTPROCESS_meanshape_test.vtk')
    mean_mesh.copy().write(output_directory + 'POSTPROCESS_meanshape_test.stl')

    # closest_index = find_closest_shape(world_meanshape_file, world_particle_files)

    # closest_name = re.split(r'[\\/]', all_mesh_files[closest_index])[-1].replace("_FinalMesh.stl", "")

    # print("Found closest shape: " + closest_name)

    # # Make a copy of the reference mesh
    # closest_mesh = mesh_list[closest_index]
    # closest_mesh.copy().write(output_directory + 'closest_' + closest_name + '.vtk')
    # closest_mesh.copy().write(output_directory + 'closest_' + closest_name + '.stl')

    # closest_particle_file = local_particle_files[closest_index]

    # closest_particles = np.loadtxt(closest_particle_file)
    # meanshape_particles = np.loadtxt(world_meanshape_file)

    # # Create mesh warper object
    # warper = sw.MeshWarper()

    # # Load reference mesh and reference particle set
    # warper.generateWarp(closest_mesh, closest_particles)

    # mean_mesh = warper.buildMesh(meanshape_particles)
    # mean_mesh.copy().write(output_directory + 'FINAL_meanshape_test.vtk')
    # mean_mesh.copy().write(output_directory + 'FINAL_meanshape_test.stl')


    # # Evaluate particle quality
    # normals_list = compute_particle_normals(local_particle_files, mesh_list)
    # angular_deviations = evaluate_particle_normals(normals_list)

    # good_particles_45 = threshold_particle_normals(angular_deviations, 45)
    # print(f"Number of bad particles with 45 degree threshold: {512 - np.sum(good_particles_45)}")

    # good_particles_30 = threshold_particle_normals(angular_deviations, 30)
    # print(f"Number of bad particles with 30 degree threshold: {512 - np.sum(good_particles_30)}")

    # Create completion marker file
    open(status_directory + "/save_done.txt", 'w').close()
