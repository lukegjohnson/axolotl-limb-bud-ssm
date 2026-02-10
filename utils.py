import os
import glob
import numpy as np
import shapeworks as sw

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

# ============================================================================
# Particle Normal Evaluation Functions
# ============================================================================

def cartesian_to_spherical(cartesian):
    """
    Convert cartesian coordinates to spherical coordinates.
    
    Args:
        cartesian: numpy array of shape (3,) representing (x, y, z)
        
    Returns:
        numpy array of shape (3,) representing (r, theta, phi)
        where r is radius, theta is azimuth angle, phi is polar angle
    """
    x, y, z = cartesian[0], cartesian[1], cartesian[2]
    r = np.sqrt(x**2 + y**2 + z**2)
    
    # Handle case where r is 0 (origin)
    if r < 1e-10:
        return np.array([0.0, 0.0, 0.0])
    
    theta = np.arctan2(y, x)  # azimuth angle
    phi = np.arccos(z / r)   # polar angle
    
    return np.array([r, theta, phi])

def spherical_to_cartesian(spherical):
    """
    Convert spherical coordinates to cartesian coordinates.
    
    Args:
        spherical: numpy array of shape (3,) representing (r, theta, phi)
        
    Returns:
        numpy array of shape (3,) representing (x, y, z)
    """
    r, theta, phi = spherical[0], spherical[1], spherical[2]
    
    x = r * np.sin(phi) * np.cos(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(phi)
    
    return np.array([x, y, z])

def average_theta_arc(angles):
    """
    Average angles on a unit sphere using circular statistics.
    This handles the periodicity of angles correctly.
    
    Args:
        angles: numpy array of angles in radians
        
    Returns:
        float: averaged angle in radians
    """
    # Convert angles to unit vectors in 2D
    x_coords = np.cos(angles)
    y_coords = np.sin(angles)
    
    # Average the vectors
    avg_x = np.mean(x_coords)
    avg_y = np.mean(y_coords)
    
    # Convert back to angle
    avg_angle = np.arctan2(avg_y, avg_x)
    
    return avg_angle

def calculate_normal_at_point(mesh, point, idx=-1):
    """
    Calculate normal at a specific point on a mesh using barycentric interpolation.
    This corresponds to the C++ calculate_normal_at_point function.
    
    Args:
        mesh: shapeworks.Mesh object
        point: numpy array of shape (3,) representing the point coordinates
        idx: optional particle index for caching (not used in Python version)
        
    Returns:
        numpy array of shape (3,) representing the interpolated normal
    """
    # Find the closest face to the point
    face_id = mesh.getClosestFace(point)
    
    # Compute barycentric coordinates of the point relative to that face
    barycentric_coords = mesh.computeBarycentricCoordinates(point, face_id)
    
    # Get the face vertices
    face_vertices = mesh.getFace(face_id)
    
    # Initialize weighted normal
    weighted_normal = np.array([0.0, 0.0, 0.0])
    
    # Get normals for each vertex of the face and interpolate
    for i in range(3):
        vertex_id = face_vertices[i]
        
        # Get the normal for this vertex
        # ShapeWorks stores normals as point data
        normal = mesh.getMultiFieldValue("normals", vertex_id)
        if len(normal) >= 3:
            vertex_normal = np.array([normal[0], normal[1], normal[2]])
        else:
            # Fallback: compute face normal if vertex normals not available
            v0 = mesh.getPoint(face_vertices[0])
            v1 = mesh.getPoint(face_vertices[1])
            v2 = mesh.getPoint(face_vertices[2])
            edge1 = np.array(v1) - np.array(v0)
            edge2 = np.array(v2) - np.array(v0)
            vertex_normal = np.cross(edge1, edge2)
            vertex_normal = vertex_normal / np.linalg.norm(vertex_normal)
        
        # Add weighted contribution
        weighted_normal += vertex_normal * barycentric_coords[i]
    
    # Normalize the result
    norm = np.linalg.norm(weighted_normal)
    if norm > 1e-10:
        weighted_normal = weighted_normal / norm
    
    return weighted_normal

def sample_normal_at_point(mesh, point):
    """
    Sample normal at a point on a mesh surface.
    This is the main interface function that corresponds to the C++ version.
    
    Args:
        mesh: shapeworks.Mesh object
        point: numpy array of shape (3,) representing the point coordinates
        
    Returns:
        numpy array of shape (3,) representing the normal at that point
    """
    return calculate_normal_at_point(mesh, point)

def evaluate_particle_normals(particles, normals):
    """
    Evaluate particle normals by computing angular deviations from mean normals.
    Corresponds to ParticleNormalEvaluation::evaluate_particle_normals in C++.
    
    Args:
        particles: numpy array of shape (3*num_particles, num_shapes)
                  containing particle coordinates
        normals: numpy array of shape (3*num_particles, num_shapes)
                 containing normal coordinates
        
    Returns:
        numpy array of shape (num_particles,) with angular deviations in degrees
    """
    num_shapes = particles.shape[1]
    num_particles = particles.shape[0] // 3
    
    # Initialize arrays for spherical coordinates
    thetas = np.zeros((num_particles, num_shapes))
    phis = np.zeros((num_particles, num_shapes))
    result = np.zeros(num_particles)
    
    # Convert normals to spherical coordinates
    for shape_idx in range(num_shapes):
        for particle_idx in range(num_particles):
            # Extract current normal
            cur_normal = np.array([
                normals[particle_idx * 3 + 0, shape_idx],
                normals[particle_idx * 3 + 1, shape_idx],
                normals[particle_idx * 3 + 2, shape_idx]
            ])
            
            # Convert to spherical coordinates
            cur_normal_spherical = cartesian_to_spherical(cur_normal)
            phis[particle_idx, shape_idx] = cur_normal_spherical[1]  # theta (azimuth)
            thetas[particle_idx, shape_idx] = cur_normal_spherical[2]  # phi (polar)
    
    # Compute mean normal for every particle
    average_normals = np.zeros((num_particles, 3))
    for particle_idx in range(num_particles):
        # Average spherical coordinates using circular statistics
        avg_normal_spherical = np.array([1.0, 
                                        average_theta_arc(phis[particle_idx, :]),
                                        average_theta_arc(thetas[particle_idx, :])])
        
        # Convert back to cartesian
        avg_normal_cart = spherical_to_cartesian(avg_normal_spherical)
        average_normals[particle_idx, :] = avg_normal_cart
    
    # Compute angular deviations
    for particle_idx in range(num_particles):
        cur_cos_appex = 0.0
        
        # Mean normal for this particle
        nx_jj = average_normals[particle_idx, 0]
        ny_jj = average_normals[particle_idx, 1]
        nz_jj = average_normals[particle_idx, 2]
        
        # Sum dot products with all shape normals for this particle
        for shape_idx in range(num_shapes):
            nx_kk = normals[particle_idx * 3 + 0, shape_idx]
            ny_kk = normals[particle_idx * 3 + 1, shape_idx]
            nz_kk = normals[particle_idx * 3 + 2, shape_idx]
            
            cur_cos_appex += (nx_jj * nx_kk + ny_jj * ny_kk + nz_jj * nz_kk)
        
        cur_cos_appex /= num_shapes
        
        # Arc cosine
        cur_angle = np.arccos(np.clip(cur_cos_appex, -1.0, 1.0))
        
        # Convert to degrees
        cur_angle *= 180.0 / np.pi
        
        result[particle_idx] = cur_angle
    
    return result

def threshold_particle_normals(angles, max_angle_degrees):
    """
    Threshold particle normals based on maximum allowed angle.
    Corresponds to ParticleNormalEvaluation::threshold_particle_normals in C++.
    
    Args:
        angles: numpy array of angular deviations in degrees
        max_angle_degrees: float, maximum allowed angle in degrees
        
    Returns:
        numpy array of booleans indicating which particles pass the threshold
    """
    result = angles < max_angle_degrees
    return result

def compute_particle_normals(particles, meshes):
    """
    Compute normals for particles at mesh surface points.
    Corresponds to ParticleNormalEvaluation::compute_particle_normals in C++.
    
    Args:
        particles: numpy array of shape (3*num_particles, num_shapes)
        meshes: list of shapeworks.Mesh objects, one per shape
        
    Returns:
        numpy array of shape (3*num_particles, num_shapes) containing normals
    """
    num_shapes = particles.shape[1]
    num_particles = particles.shape[0] // 3
    
    if len(meshes) != num_shapes:
        raise ValueError(f"Number of shapes ({num_shapes}) does not match number of meshes ({len(meshes)})")
    
    normals = np.zeros((particles.shape[0], particles.shape[1]))
    
    # Ensure meshes have normals computed
    for mesh in meshes:
        mesh.computeNormals()
    
    for particle_idx in range(num_particles):
        for shape_idx in range(num_shapes):
            # Extract particle position
            position = np.array([
                particles[particle_idx * 3 + 0, shape_idx],
                particles[particle_idx * 3 + 1, shape_idx],
                particles[particle_idx * 3 + 2, shape_idx]
            ])
            
            # Sample normal at this position
            normal = sample_normal_at_point(meshes[shape_idx], position)
            
            # Store in result matrix
            normals[particle_idx * 3 + 0, shape_idx] = normal[0]
            normals[particle_idx * 3 + 1, shape_idx] = normal[1]
            normals[particle_idx * 3 + 2, shape_idx] = normal[2]
    
    return normals