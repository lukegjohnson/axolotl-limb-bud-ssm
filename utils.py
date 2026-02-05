import os
import glob
import numpy as np

def find_mean_shape(shapeModelDir, ids, outputDir=None):

    # shapeModelDir = 'C:/Users/Joe/Desktop/Perthes/FINAL final model/BASE_particles'

    if outputDir is None:
        outputDir = shapeModelDir

    if os.path.exists(outputDir + 'local_mean_shape.particles'):
        os.remove(outputDir + 'local_mean_shape.particles')
    
    fileList = sorted(glob.glob(shapeModelDir + '*local.particles'))

    selectFiles = [file_name for file_name in fileList for shape_id
                    in ids if shape_id in file_name]

    for i in range(len(selectFiles)):
        if i == 0:
            meanShape = np.loadtxt(selectFiles[i])
        else:
            meanShape += np.loadtxt(selectFiles[i])
    meanShape = meanShape / len(selectFiles)
    nmMS = outputDir + 'local_mean_shape.particles'
    np.savetxt(nmMS, meanShape)

def find_mean_shape_world(shapeModelDir, ids, outputDir=None):

    # shapeModelDir = 'C:/Users/Joe/Desktop/Perthes/FINAL final model/BASE_particles'

    if outputDir is None:
        outputDir = shapeModelDir

    if os.path.exists(outputDir + 'world_mean_shape.particles'):
        os.remove(outputDir + 'world_mean_shape.particles')
    
    fileList = sorted(glob.glob(shapeModelDir + '*world.particles'))

    selectFiles = [file_name for file_name in fileList for shape_id
                    in ids if shape_id in file_name]

    for i in range(len(selectFiles)):
        if i == 0:
            meanShape = np.loadtxt(selectFiles[i])
        else:
            meanShape += np.loadtxt(selectFiles[i])
    meanShape = meanShape / len(selectFiles)
    nmMS = outputDir + 'world_mean_shape.particles'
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

def l1_norm_distance(particles_file1, particles_file2):
    """
    Calculate L1-norm (Manhattan) distance between two shapes stored in PARTICLES files.
    
    Parameters:
    - particles_file1 (str): Path to first PARTICLES file
    - particles_file2 (str): Path to second PARTICLES file
    
    Returns:
    - float: L1-norm distance between the two shapes
    
    Raises:
    - ValueError: If particle counts don't match or files are invalid
    - FileNotFoundError: If either file doesn't exist
    """
    
    # Check file existence
    if not os.path.exists(particles_file1):
        raise FileNotFoundError(f"File not found: {particles_file1}")
    if not os.path.exists(particles_file2):
        raise FileNotFoundError(f"File not found: {particles_file2}")
    
    # Load particle data
    try:
        particles1 = np.loadtxt(particles_file1)
        particles2 = np.loadtxt(particles_file2)
    except Exception as e:
        raise ValueError(f"Error loading particle files: {e}")
    
    # Validate file shapes
    if particles1.shape != particles2.shape:
        raise ValueError(f"Particle file shapes don't match: {particles1.shape} vs {particles2.shape}")
    
    # Calculate L1-norm distance (sum of absolute differences)
    abs_diff = np.abs(particles1 - particles2)
    l1_distance = np.sum(abs_diff)
    
    return l1_distance

def compute_median_shape(particles_files):
    """
    Find the median shape by computing average L1-norm distances to all other shapes.
    
    Parameters:
    - particles_files (list): List of PARTICLES file paths
    
    Returns:
    - int: Index of the file with smallest average L1-norm distance (median shape)
    
    Raises:
    - ValueError: If list is empty or contains invalid files
    - FileNotFoundError: If any file doesn't exist
    """
    
    if not particles_files:
        raise ValueError("Empty list of particle files provided")
    
    if len(particles_files) == 1:
        return 0
    
    n_files = len(particles_files)
    avg_distances = []
    
    print(f"Computing median shape from {n_files} files...")
    
    # Load all particle data once for efficiency
    particle_data = []
    reference_shape = None
    
    for i, file_path in enumerate(particles_files):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        try:
            data = np.loadtxt(file_path)
            particle_data.append(data)
            
            # Validate shape consistency
            if reference_shape is None:
                reference_shape = data.shape
            elif data.shape != reference_shape:
                raise ValueError(f"File {file_path} has shape {data.shape}, expected {reference_shape}")
                
        except Exception as e:
            raise ValueError(f"Error loading file {file_path}: {e}")
    
    # Compute average L1-norm distance for each file to all others
    for i in range(n_files):
        total_distance = 0.0
        
        for j in range(n_files):
            if i != j:
                # Calculate L1-norm distance
                abs_diff = np.abs(particle_data[i] - particle_data[j])
                distance = np.sum(abs_diff)
                total_distance += distance
        
        avg_distance = total_distance / (n_files - 1)
        avg_distances.append(avg_distance)
        print(f"  File {i} ({os.path.basename(particles_files[i])}): avg distance = {avg_distance:.2f}")
    
    # Find index of minimum average distance (median shape)
    median_index = np.argmin(avg_distances)
    
    print(f"Median shape: File {median_index} ({os.path.basename(particles_files[median_index])})")
    print(f"Average distance: {avg_distances[median_index]:.2f}")
    
    return median_index

def find_closest_shape(test_particles_file, particles_files):
    """
    Find the closest shape in particles_files to the test_particles_file 
    by computing L1-norm distances to all shapes.
    
    Parameters:
    - test_particles_file (string): path to PARTICLES file
    - particles_files (list): List of PARTICLES file paths
    
    Returns:
    - int: Index of the file in particles_files with smallest average L1-norm distance (median shape)
    
    Raises:
    - ValueError: If list is empty or contains invalid files
    - FileNotFoundError: If any file doesn't exist
    """
    
    if not particles_files:
        raise ValueError("Empty list of particle files provided")
    
    if len(particles_files) == 1:
        return 0
    
    n_files = len(particles_files)
    distances = []

    if not os.path.exists(test_particles_file):
        raise FileNotFoundError(f"File not found: {test_particles_file}")

    
    test_data = np.loadtxt(test_particles_file)
    reference_shape = test_data.shape
    
    print(f"Computing closest shape from {n_files} files...")
    
    # Load all particle data once for efficiency
    particle_data = []
    reference_shape = None
    
    for i, file_path in enumerate(particles_files):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        try:
            data = np.loadtxt(file_path)
            particle_data.append(data)
            
            # Validate shape consistency
            if reference_shape is None:
                reference_shape = data.shape
            elif data.shape != reference_shape:
                raise ValueError(f"File {file_path} has shape {data.shape}, expected {reference_shape}")
                
        except Exception as e:
            raise ValueError(f"Error loading file {file_path}: {e}")
    
    # Compute average L1-norm distance for each file to all others
    for i in range(n_files):
        total_distance = 0.0

        # Calculate L1-norm distance
        abs_diff = np.abs(test_data - particle_data[i])
        distance = np.sum(abs_diff)

        print(f"  File {i} ({os.path.basename(particles_files[i])}): distance = {distance:.2f}")
        
        distances.append(distance)
    
    # Find index of minimum average distance (median shape)
    closest_index = np.argmin(distances)
    
    print(f"Closest shape: File {closest_index} ({os.path.basename(particles_files[closest_index])})")
    print(f"Distance: {distances[closest_index]:.2f}")
    
    return closest_index