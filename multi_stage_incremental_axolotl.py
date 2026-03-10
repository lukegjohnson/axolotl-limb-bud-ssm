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
import datetime

import DeepSSMUtils.run_utils as run_utils
import utils as local_utils

print("\nStep 1. Load data and sort into batches")
"""
Step 1: ACQUIRE AND SORT DATA

"""
dataset_name = "multi_stage_incremental_axolotl"
input_directory = "Data/"
output_directory = "Working/"
status_directory = output_directory + "status/"
meshes_directory = output_directory + "meshes/"

if not os.path.exists(output_directory):
    os.makedirs(output_directory)

if not os.path.exists(status_directory):
    os.makedirs(status_directory)

if not os.path.exists(meshes_directory):
    os.makedirs(meshes_directory)
        
# Read JSON parameters
with open("multi_stage_incremental_axolotl_params.json") as json_file:
    json_data = json.load(json_file)
    #print(json_data)

# Select mesh files
input_mesh_files = sorted(glob.glob(input_directory + "*.stl"))  # This gets used a lot later
    
number_domains = 1

all_shape_ids = []
base_shape_ids = json_data["base_shapes"]
base_optimize_params = json_data["base_optimize_params"]
extend_optimize_params = json_data["extend_optimize_params"]

group_names = []
group_names.append(json_data["group_names"]["base_shapes"])

# nested dictionaries of extend shape IDs
extend_shape_ids = json_data["extend_shapes"]

# Populate list of all shape ids and indices of base and extend groups
all_shape_ids.extend(base_shape_ids)
base_indices = range(len(base_shape_ids))
extend_indices = []
for i in range(len(extend_shape_ids)):
    start_idx = len(all_shape_ids)
    all_shape_ids.extend(extend_shape_ids["batch_" + str(i)])
    extend_indices.append(range(start_idx, len(all_shape_ids)))

    group_names.append(json_data["group_names"]["extend_shapes"]["batch_" + str(i)])


## Copy input mesh files into output directory with index-based names
# Delete files in meshes directory if they exist.
old_mesh_files = glob.glob(meshes_directory + '*')    
for f in old_mesh_files:
    os.remove(f)

# Copy input mesh files to meshes directory.
all_mesh_files = []
for i, shape_id in enumerate(all_shape_ids):
    for input_file_name in input_mesh_files:
        if shape_id in input_file_name:
            new_file_name = meshes_directory + str(i) + '.stl'
            shutil.copyfile(input_file_name, new_file_name)
            all_mesh_files.append(new_file_name)
    
# select base filenames from list (preserve order of base_shape_ids)
base_mesh_files = [all_mesh_files[i] for i in base_indices]

# select extend filenames from batch lists (preserve order of shape_ids)
extend_mesh_files = []
for i in range(len(extend_shape_ids)):
    extend_mesh_files.append([all_mesh_files[j] for j in extend_indices[i]])

# Create mesh list based on ordered shape_ids
mesh_list = [] 

for mesh_filename in all_mesh_files:
    # Get mesh
    mesh = sw.Mesh(mesh_filename)
    mesh_list.append(mesh)

print("Finding reference mesh...")
ref_index = sw.find_reference_mesh_index(mesh_list)

ref_name = re.split(r'[\\/]', all_mesh_files[ref_index])[-1]
# Make a copy of the reference mesh
ref_mesh = mesh_list[ref_index]
ref_mesh.copy().write(output_directory + 'reference_' + ref_name)

# create transforms
# TODO - remove this because I'm just using identity now. 
transforms = [] 
for mesh in mesh_list:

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
base_mesh_transforms = [transforms[i] for i in base_indices]

extend_mesh_transforms = []
for i in range(len(extend_shape_ids)):
    extend_mesh_transforms.append([transforms[j] for j in extend_indices[i]])

shape_model_dir = output_directory + 'BASE_particles/'

"""
Step 2: Base optimization
Next we create a base shape model by optimizing on the first batch
For more details on the plethora of parameters for shapeworks please refer 
to: http://sciinstitute.github.io/ShapeWorks/workflow/optimize.html
"""
print("\nStep 2: Optimize particles on initial shapes")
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

    # Create project using setup_project
    transforms_list = [base_mesh_transforms[i].flatten() for i in range(len(base_mesh_files))]
    spreadsheet_file = local_utils.setup_project(
        output_dir=output_directory,
        mesh_files=base_mesh_files,
        transforms=transforms_list,
        landmark_files=None,
        optimize_params=base_optimize_params,
        project_name="BASE.swproj",
        number_domains=number_domains,
        existing_project=None,
        new_group_name = json_data["group_names"]["base_shapes"]
    )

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
# Step 3: Incrementally optimize 
# Next we incrementally add meshes in optimization using the previous shape model to
# initialize particles. The mean particles are used as initalization for new shapes.
# """
print("\nStep 3: Incremental optimization")

if not os.path.exists(status_directory + '/extend_done.txt'):

    for i in range(len(extend_mesh_files)):    

        print(f"\n ---> Optimizing incremental batch {i+1} of {len(extend_mesh_files)}")

        # Run optimization on complete dataset
        # Update meanshape
        if i == 0:
            idxs = list(base_indices)
            prev_project_path = output_directory + "BASE.swproj"
        else:
            idxs = list(extend_indices[i-1])
            prev_project_path = output_directory + "/EXTEND_" + str(i-1) + ".swproj"
            shape_model_dir = output_directory + 'EXTEND_' + str(i-1) + '_particles/'

        local_utils.find_mean_shape(shape_model_dir, idxs)
        mean_shape_path = shape_model_dir + '/local_mean_shape.particles'

        for j in range(len(base_mesh_files)):
            particle_file = shape_model_dir + \
                os.path.basename(base_mesh_files[j]).replace(".stl", "_local.particles")
        for m in range(i):
            for n in range(len(extend_mesh_files[m])):
                particle_file = shape_model_dir + \
                    os.path.basename(extend_mesh_files[m][n]).replace(".stl", "_local.particles")

        # Create project using setup_project
        transforms_list = [extend_mesh_transforms[i][k].flatten() for k in range(len(extend_mesh_files[i]))]
        spreadsheet_file = local_utils.setup_project(
            output_dir=output_directory,
            mesh_files=extend_mesh_files[i],
            transforms=transforms_list,
            landmark_files=mean_shape_path,
            optimize_params=extend_optimize_params,
            project_name="EXTEND_" + str(i) + ".swproj", # if i < len(extend_mesh_files) - 1 else "FINAL.swproj",
            number_domains=number_domains,
            existing_project=prev_project_path,
            new_group_name=json_data["group_names"]["extend_shapes"][f"batch_{str(i)}"]
        )

        # Run optimization
        optimize_cmd = ('shapeworks optimize --progress --name ' +
                        spreadsheet_file).split()
        subprocess.check_call(optimize_cmd)


        """
        ANALYZE - open in studio
        For more information about the analysis step, see:
        # http://sciinstitute.github.io/ShapeWorks/workflow/analyze.html
        """
        print("\nAnalysis - Launch ShapeWorksStudio")
        analyze_cmd = ('ShapeWorksStudio ' + spreadsheet_file).split()
        subprocess.check_call(analyze_cmd)
    
    # Create completion marker file
    open(status_directory + "/extend_done.txt", 'w').close()

# """
# Step 4: Postprocess model by removing flipped particles
# """
print("\nStep 4: Postprocessing")
if not os.path.exists(status_directory + '/postprocess_done.txt'):
    # Identify bad particles
    particles_directory = output_directory + f"EXTEND_{len(extend_mesh_files)-1}_particles/"
    particles_files = []
    for i in range(len(all_mesh_files)):
        particles_files.append(particles_directory + os.path.basename(all_mesh_files[i]).replace('.stl', '_local.particles'))

    # particles_files = [file_name for file_name in sorted(glob.glob(particles_directory + '*local.particles'))
    #     for shape_id in all_shape_ids if shape_id in file_name]

    normals_list = local_utils.compute_particle_normals(particles_files, mesh_list)
    # angular_deviations = evaluate_particle_normals(normals_list)

    flipped_particles = local_utils.evaluate_particle_normals_flipped(normals_list, threshold_angle=120)

    # good_particles = threshold_particle_normals(angular_deviations, degree_threshold)
    print(f"Number of flipped particles at 120 degrees: {np.sum(flipped_particles)}")

    # Create temp landmarks directory
    temp_landmarks_directory = output_directory + "POSTPROCESS_landmarks_temp/"
    if not os.path.exists(temp_landmarks_directory):
        os.makedirs(temp_landmarks_directory)

    # Find world average particles
    local_utils.find_mean_shape_world(particles_directory, range(len(all_shape_ids)))

    temp_landmarks_indices = local_utils.remove_half_indices_closest(math.log2(512), local_utils.find_true_indices(flipped_particles), particles_directory + 'world_mean_shape.particles',num_neighbors=5)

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
    project.load(output_directory + f"/EXTEND_{len(extend_mesh_files)-1}.swproj")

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
# Step 5: Save final model and reference shapes into portable directory
# """
print("\nStep 5: Save final model and reference shapes into portable directory")

if not os.path.exists(status_directory + '/save_done.txt'):
    
    # Create portable save directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    save_dir = f'Model_{timestamp}/'

    # use setup_project to save into portable folder
    local_utils.setup_project(
        output_dir = save_dir,
        mesh_files = [],
        project_name = f"{dataset_name}.swproj",
        existing_project = output_directory + "POSTPROCESS.swproj",
        copy_files=True
    )

    # Open newly-saved project
    project = sw.Project()
    project.load(save_dir + f"{dataset_name}.swproj")

    # Calculate overall reference and mean shape
    local_utils.save_reference_and_mean_meshes(project)

    # Calculate group reference and mean shapes
    for group_name in group_names:
        local_utils.save_reference_and_mean_meshes(project, group_name)
    
    # shape_model_dir = save_dir + dataset_name + '_particles/'

    # local_utils.find_mean_shape(shape_model_dir, all_shape_ids)
    # local_utils.find_mean_shape_world(shape_model_dir, all_shape_ids)

    # # Find particles for reference shape
    # # TODO for now using ref shape identified earlier but should change to closest
    # # shape to mean.
    # #local_particle_files = sorted(glob.glob(shape_model_dir + '*local.particles'))
    # local_particle_files = []
    # world_particle_files = []
    # for i in range(len(all_mesh_files)):
    #     local_particle_files.append(shape_model_dir + os.path.basename(all_mesh_files[i]).replace('.stl', '_local.particles'))
    #     world_particle_files.append(shape_model_dir + os.path.basename(all_mesh_files[i]).replace('.stl', '_world.particles'))

    # world_meanshape_file = shape_model_dir + "world_mean_shape.particles"

    # median_index = local_utils.compute_median_shape(world_particle_files)

    # median_name = re.split(r'[\\/]', all_mesh_files[median_index])[-1].replace("_FinalMesh.stl", "")

    # print("Found median shape: " + median_name)

    # # Make a copy of the reference mesh
    # median_mesh = mesh_list[median_index]
    # median_mesh.copy().write(output_directory + 'median_' + median_name + '.stl')

    # median_particle_file = local_particle_files[median_index]

    # median_particles = np.loadtxt(median_particle_file)
    # meanshape_particles = np.loadtxt(world_meanshape_file)

    # # # Create mesh warper object
    # mean_mesh = local_utils.morph_mesh(median_mesh, median_particles, meanshape_particles)
    # mean_mesh.copy().write(output_directory + 'POSTPROCESS_meanshape_test.stl')

    # Create completion marker file
    open(status_directory + "/save_done.txt", 'w').close()
