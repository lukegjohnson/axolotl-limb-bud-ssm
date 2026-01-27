import os
import glob
import math
import shutil
import subprocess
import numpy as np
import shapeworks as sw
#import ShapeCohortGen
import json

import DeepSSMUtils.run_utils as run_utils

def findMeanShape(shapeModelDir, ids):

    # shapeModelDir = 'C:/Users/Joe/Desktop/Perthes/FINAL final model/BASE_particles'

    print(ids)

    if os.path.exists(shapeModelDir + '/meanshape_local.particles'):
        os.remove(shapeModelDir + '/meanshape_local.particles')
    
    fileList = sorted(glob.glob(shapeModelDir + '/*local.particles'))

    selectFiles = [file_name for file_name in fileList for shape_id
                    in ids if shape_id in file_name]

    print(selectFiles)

    for i in range(len(selectFiles)):
        if i == 0:
            meanShape = np.loadtxt(selectFiles[i])
        else:
            meanShape += np.loadtxt(selectFiles[i])
    meanShape = meanShape / len(selectFiles)
    nmMS = shapeModelDir + '/meanshape_local.particles'
    np.savetxt(nmMS, meanShape)

def extract_rotation_around_z(T):
    z_rotation_angle = np.arctan2(T[1, 0], T[0, 0])
    T_z = np.array([
        [np.cos(z_rotation_angle), -np.sin(z_rotation_angle), 0, 0],
        [np.sin(z_rotation_angle), np.cos(z_rotation_angle), 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

    return T_z

print("\nStep 0. Groom meshes w/ alignment around Z axis and define constraints")
"""
Step 0: ROTATE AROUND Z AXIS TO ALIGN LIMB BUD DIRECTION

"""
dataset_name = "two_stage_incremental_axolotl"
groomed_directory = "Groomed"
output_directory = "Output/two_stage_incremental_axolotl"
status_directory = output_directory + "/status"

if not os.path.exists(groomed_directory):
    os.makedirs(groomed_directory)
else:
    # Clear groomed surface files if they already exist
    groomed_files = glob.glob(groomed_directory + '/*')    
    for f in groomed_files:
        os.remove(f) 

if not os.path.exists(output_directory):
    os.makedirs(output_directory)

if not os.path.exists(status_directory):
    os.makedirs(status_directory)
        
# Read JSON parameters
with open("two_stage_incremental_axolotl_params.json") as json_file:
    json_data = json.load(json_file)
    #print(json_data)

project_location = output_directory + "/"
if not os.path.exists(project_location):
    os.makedirs(project_location)

# Select mesh files
mesh_files = sorted(glob.glob("Data/*_FinalMesh.stl"))  # This gets used a lot later
upper_mesh_files = sorted(glob.glob("Data/*_FinalMesh_top.stl"))    # This is just for alignment
mesh_list = []
upper_mesh_list = []

for mesh_filename, upper_mesh_filename in zip(mesh_files, upper_mesh_files):
    # Get mesh
    mesh = sw.Mesh(mesh_filename)
    mesh_list.append(mesh)

    upper_mesh = sw.Mesh(upper_mesh_filename)
    upper_mesh_list.append(mesh)

print("Finding reference mesh...")
ref_index = sw.find_reference_mesh_index(upper_mesh_list)
# Make a copy of the reference mesh
ref_mesh = upper_mesh_list[ref_index].copy().write(groomed_directory + 'reference.vtk')

# create transforms
transforms = [] 
for mesh in upper_mesh_list:
    # compute rigid transformation
    transform = mesh.createTransform(ref_mesh, sw.Mesh.AlignmentType.Rigid, 100)

    # Extract rotation around z-axis from alignment transform
    alignment_transform = run_utils.convert_transform_to_numpy(transform)

    final_transform = extract_rotation_around_z(alignment_transform)

    # apply transform
    transforms.append(final_transform)
    
number_domains = 1

subjects = []

# ###################################
# DEFINING CONSTRAINTS FOR UPPER/LOWER
# ###################################
for i in range(len(mesh_files)):
    top_mesh_file = mesh_files[i].replace("_FinalMesh.stl", "_FinalMesh_top.stl")

    mesh = mesh_list[i]
    top_mesh = sw.Mesh(top_mesh_file)

    points = mesh.points()
    top_points = top_mesh.points()

    include_list_top = []
    include_list_bot = []

    for point in points:
        if point in top_points:
            include_list_top.append(1)
            include_list_bot.append(0)
        else:
            include_list_top.append(0)
            include_list_bot.append(1)

    top_constraint_dict = {
        "free_form_constraints": {
            "field": {
                "points": points.tolist(),
                "scalars": include_list_top
            }
        }
    }

    bot_constraint_dict = {
        "free_form_constraints": {
            "field": {
                "points": points.tolist(),
                "scalars": include_list_bot
            }
        }
    }

    with open(top_mesh_file.replace('.stl', '.json'), 'w') as json_file:
        json.dump(top_constraint_dict, json_file, indent=4)

    with open(top_mesh_file.replace('_top.stl', '_bot.json'), 'w') as json_file:
        json.dump(bot_constraint_dict, json_file, indent=4)


# for i in range(len(mesh_files)):
#     subject = sw.Subject()
#     subject.set_number_of_domains(number_domains)
#     rel_mesh_file = sw.utils.get_relative_paths(
#         [os.getcwd() + "/" + mesh_files[i]], project_location)
#     subject.set_original_filenames(rel_mesh_file)
#     # rel_constraint_files = sw.utils.get_relative_paths([os.getcwd() + '/' + base_constraint_files[i]], project_location)
#     # subject.set_constraints_filenames(rel_constraint_files)
#     subjects.append(subject)

# # Set groom project
# groom_project = sw.Project()
# groom_project.set_subjects(subjects)
# parameters = sw.Parameters()

# # Add param dictionary to spreadsheet
# for key in groom_params:
#     parameters.set(key, sw.Variant([groom_params[key]]))
# groom_project.set_parameters("groom", parameters)
# spreadsheet_file = output_directory + "/GROOM.swproj"
# groom_project.save(spreadsheet_file)

# groom = sw.Groom(groom_project)
# groom.run()

# groom_project.save(spreadsheet_file)

# # Load each subject, read alignment transform and extract rotation around Z axis. 
# for subject in groom_project.get_subjects():
    

#     # I don't think the "groomed" meshes actually include the transform, so updating
#     # the transform parameter in the project file will be sufficient. 
#     subject.set_groomed_transform(0, final_groomed_transform)

    
print("\nStep 1. Sort data into batches")
"""
Step 1: ACQUIRE AND SORT DATA

"""

base_shape_ids = json_data["base_shapes"]
base_optimize_params = json_data["base_optimize_params"]
extend_optimize_params = json_data["extend_optimize_params"]

# nested dictionaries of extend shape IDs
extend_shape_ids = json_data["extend_shapes"]
      
top_constraint_files = sorted(glob.glob("Data/*_top.json"))
bot_constraint_files = sorted(glob.glob("Data/*_bot.json"))
    
# select base filenames from list
base_mesh_files = [file_name for file_name in mesh_files for shape_id
                    in base_shape_ids if shape_id in file_name]

base_mesh_transforms = []
for i in range(len(mesh_files)):
    if mesh_files[i] in base_mesh_files:
        base_mesh_transforms.append(transforms[i])

top_base_constraint_files = [file_name for file_name in top_constraint_files for shape_id 
    in base_shape_ids if shape_id in file_name]
bot_base_constraint_files = [file_name for file_name in bot_constraint_files for shape_id 
    in base_shape_ids if shape_id in file_name]

extend_mesh_files = []
top_extend_constraint_files = []
bot_extend_constraint_files = []
extend_mesh_transforms = []
    
# select extend filename from batches
for i in range(len(extend_shape_ids)):
    extend_mesh_files.append([file_name for file_name in mesh_files for shape_id
                        in extend_shape_ids["batch_" + str(i)] if shape_id in file_name])
    top_extend_constraint_files.append([file_name for file_name in top_constraint_files for shape_id
                        in extend_shape_ids["batch_" + str(i)] if shape_id in file_name])
    bot_extend_constraint_files.append([file_name for file_name in bot_constraint_files for shape_id
                        in extend_shape_ids["batch_" + str(i)] if shape_id in file_name])

for i in range(len(extend_shape_ids)):
    extend_mesh_transforms.append([])
    for j in range(len(mesh_files)):
        if mesh_files[j] in extend_mesh_files[i]:
            extend_mesh_transforms[i].append(transforms[j])

shape_model_dir = project_location + 'BASE_particles/'

"""
Step 3: Base optimization
Next we create a base shape model by optimizing on the first batch
For more details on the plethora of parameters for shapeworks please refer 
to: http://sciinstitute.github.io/ShapeWorks/workflow/optimize.html
"""
print("\nStep 3: Optimize particles on initial shapes: upper limb surface")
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
            [os.getcwd() + "/" + base_mesh_files[i]], project_location)
        subject.set_original_filenames(rel_mesh_file)
        subject.set_groomed_filenames(rel_mesh_file)

        transform = [ base_mesh_transforms[i].flatten() ]
        subject.set_groomed_transforms(transform)

        rel_constraint_files = sw.utils.get_relative_paths([os.getcwd() + '/' + top_base_constraint_files[i]], project_location)
        subject.set_constraints_filenames(rel_constraint_files)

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
            shape_model_dir = project_location + 'EXTEND_' + str(i-1) + '_particles/'

        findMeanShape(shape_model_dir, ids)
        mean_shape_path = shape_model_dir + '/meanshape_local.particles'
        # Set subjects
        subjects = []
        # Add base shapes
        for j in range(len(base_mesh_files)):
            subject = sw.Subject()
            subject.set_number_of_domains(number_domains)
            rel_mesh_file = sw.utils.get_relative_paths(
                [os.getcwd() + "/" + base_mesh_files[j]], project_location)
            subject.set_original_filenames(rel_mesh_file)
            subject.set_groomed_filenames(rel_mesh_file)

            transform = [ base_mesh_transforms[j].flatten() ]
            subject.set_groomed_transforms(transform)

            particle_file = shape_model_dir + \
                os.path.basename(rel_mesh_file[0]).replace(
                    ".stl", "_local.particles")
            rel_particle_file = sw.utils.get_relative_paths(
                [os.getcwd() + "/" + particle_file],  project_location)
            subject.set_landmarks_filenames(rel_particle_file)
            rel_constraint_files = sw.utils.get_relative_paths([os.getcwd() + '/' + top_base_constraint_files[j]], project_location)
            subject.set_constraints_filenames(rel_constraint_files)
            subjects.append(subject)
        # Add in previous extend batches 
        if i > 0:
            for m in range(i):
                for n in range(len(extend_mesh_files[m])):
                    subject = sw.Subject()
                    subject.set_number_of_domains(number_domains)
                    rel_mesh_file = sw.utils.get_relative_paths(
                        [os.getcwd() + "/" + extend_mesh_files[m][n]], project_location)
                    subject.set_original_filenames(rel_mesh_file)
                    subject.set_groomed_filenames(rel_mesh_file)
                    
                    transform = [ extend_mesh_transforms[m][n].flatten() ]
                    subject.set_groomed_transforms(transform)

                    particle_file = shape_model_dir + \
                        os.path.basename(rel_mesh_file[0]).replace(
                            ".stl", "_local.particles")
                    rel_particle_file = sw.utils.get_relative_paths(
                        [os.getcwd() + "/" + particle_file],  project_location)
                    subject.set_landmarks_filenames(rel_particle_file)
                    rel_constraint_files = sw.utils.get_relative_paths([os.getcwd() + '/' + top_extend_constraint_files[m][n]], project_location)
                    subject.set_constraints_filenames(rel_constraint_files)
                    subjects.append(subject)
        # Add new shapes in current batch - intialize with meanshape
        for k in range(len(extend_mesh_files[i])):
            subject = sw.Subject()
            subject.set_number_of_domains(number_domains)
            rel_mesh_file = sw.utils.get_relative_paths(
                [os.getcwd() + "/" + extend_mesh_files[i][k]], project_location)
            subject.set_original_filenames(rel_mesh_file)
            subject.set_groomed_filenames(rel_mesh_file)

            transform = [ extend_mesh_transforms[i][k].flatten() ]
            subject.set_groomed_transforms(transform)

            rel_particle_file = sw.utils.get_relative_paths(
                [os.getcwd() + "/" + mean_shape_path],  project_location)
            subject.set_landmarks_filenames(rel_particle_file)
            rel_constraint_files = sw.utils.get_relative_paths([os.getcwd() + '/' + top_extend_constraint_files[i][k]], project_location)
            subject.set_constraints_filenames(rel_constraint_files)
            subjects.append(subject)
        # Set project
        project = sw.Project()
        project.set_subjects(subjects)
        parameters = sw.Parameters()
        
        # Update parameters for incremental optimization
        for key in extend_optimize_params:
            parameters.set(key, sw.Variant([extend_optimize_params[key]]))
        project.set_parameters("optimize", parameters)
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

    upper_particle_files = glob.glob(shape_model_dir + '*')
    
    # Create completion marker file
    open(status_directory + "/extend_done.txt", 'w').close()

# """
# Step 5: Optimize the cut surface at base of limb buds
# """
print("\nStep 5: Limb bud cut optimization")

if not os.path.exists(status_directory + '/bot_done.txt'):
        
    shape_model_dir = project_location + 'BOT_particles/'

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

    for i in range(len(mesh_files)):
        subject = sw.Subject()
        subject.set_number_of_domains(number_domains)
        rel_mesh_file = sw.utils.get_relative_paths(
            [os.getcwd() + "/" + mesh_files[i]], project_location)
        subject.set_original_filenames(rel_mesh_file)
        subject.set_groomed_filenames(rel_mesh_file)

        transform = [ transforms[i].flatten() ]
        subject.set_groomed_transforms(transform)

        rel_constraint_files = sw.utils.get_relative_paths([os.getcwd() + '/' + bot_constraint_files[i]], project_location)
        subject.set_constraints_filenames(rel_constraint_files)

        subjects.append(subject)
    # Set project
    project = sw.Project()
    project.set_subjects(subjects)
    parameters = sw.Parameters()

    # Add param dictionary to spreadsheet
    for key in base_optimize_params:
        parameters.set(key, sw.Variant([base_optimize_params[key]]))
    project.set_parameters("optimize", parameters)
    spreadsheet_file = output_directory + "/BOT.swproj"
    project.save(spreadsheet_file)

    # Run optimization
    optimize_cmd = ('shapeworks optimize --progress --name ' + spreadsheet_file).split()
    print(optimize_cmd)
    subprocess.check_call(optimize_cmd)

    # Create completion marker file
    open(status_directory + "/bot_done.txt", 'w').close()

    # Analyze initial model
    print("\nOpening studio to display cut model." )
    analyze_cmd = ('ShapeWorksStudio ' + spreadsheet_file).split()
    subprocess.check_call(analyze_cmd)
# """
# The dataset used in this use case was generated using the following function
# """


# def generate_data(num_samples=50):
#     out_dir = "Output/incremental_supershapes/supershapes3D/"
#     ss_generator = ShapeCohortGen.SupershapesCohortGenerator(out_dir)
#     meshFiles = ss_generator.generate(
#         num_samples, randomize_center=False, randomize_rotation=False, m=-1)


# # generate_data()

# """
# Step 6: Combine top and bottom particle sets for final model
# """
print("\nStep 6: Combine top and bot surface particle sets")

if not os.path.exists(status_directory + '/combine_done.txt'):
    upper_particle_files = glob.glob(project_location + 'EXTEND_0_particles/*_local.particles')
    lower_particle_files = glob.glob(project_location + 'BOT_particles/*_local.particles')

    combine_particle_files = []

    print("Finding reference mesh...")

    # Open new particle directory
    shape_model_dir = project_location + 'COMBINE_particles/'

        # Clear particle directory if it already exists
    if os.path.exists(shape_model_dir):
        particle_files = glob.glob(shape_model_dir + '*')    
        for f in particle_files:
            os.remove(f)    
    else: 
        os.makedirs(shape_model_dir)

        # shutil.rmtree fails on Windows Onedrive folders because python doesn't have permission to
        # delete directories there. 
        #shutil.rmtree(shape_model_dir)

    # Open and read existing particle files
    for upper_particle_file, lower_particle_file in zip(upper_particle_files, lower_particle_files):
        upper_particles = np.loadtxt(upper_particle_file)
        lower_particles = np.loadtxt(lower_particle_file)

        combine_particles = np.vstack((upper_particles, lower_particles))
        combine_particle_file = shape_model_dir + \
            os.path.basename(upper_particle_file).replace(
                '_top_local.particles', '_combined_local.particles'
            )

        np.savetxt(combine_particle_file, combine_particles)

        combine_particle_files.append(combine_particle_file)

    # Set subjects
    subjects = []

    for i in range(len(mesh_files)):
        subject = sw.Subject()
        subject.set_number_of_domains(number_domains)
        rel_mesh_file = sw.utils.get_relative_paths(
            [os.getcwd() + "/" + mesh_files[i]], project_location)
        subject.set_original_filenames(rel_mesh_file)
        subject.set_groomed_filenames(rel_mesh_file)

        transform = [ transforms[i].flatten() ]
        subject.set_groomed_transforms(transform)

        rel_particle_file = sw.utils.get_relative_paths(
            [os.getcwd() + "/" + combine_particle_files[i]],  project_location)

        subject.set_landmarks_filenames(rel_particle_file)

        # rel_constraint_files = sw.utils.get_relative_paths([os.getcwd() + '/' + base_constraint_files[i]], project_location)
        # subject.set_constraints_filenames(rel_constraint_files)

        subjects.append(subject)
    # Set project
    project = sw.Project()
    project.set_subjects(subjects)
    parameters = sw.Parameters()

    # Update parameters for "optimization" (no optimization steps)
    for key in extend_optimize_params:
        parameters.set(key, sw.Variant([extend_optimize_params[key]]))

    # Set zero optimization iterations
    parameters.set("optimization_iterations", sw.Variant([0]))
    project.set_parameters("optimize", parameters)

    spreadsheet_file = output_directory + "/COMBINE.swproj"
    project.save(spreadsheet_file)

    # Run "optimization"
    optimize_cmd = ('shapeworks optimize --progress --name ' +
                    spreadsheet_file).split()
    subprocess.check_call(optimize_cmd)

        # Analyze combined model
    print("\nOpening studio to display combined model." )
    analyze_cmd = ('ShapeWorksStudio ' + spreadsheet_file).split()
    subprocess.check_call(analyze_cmd)

    # Create completion marker file
    open(status_directory + "/combine_done.txt", 'w').close()

