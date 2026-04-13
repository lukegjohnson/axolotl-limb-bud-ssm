import os
import glob
import numpy as np
import shapeworks as sw
import random
import math
import shutil
from scipy.stats import zscore
import trimesh # already a dependency for shapeworks so no need to install separately

def find_mean_shape(shapeModelDir, ids, outputDir=None, suffix="local", fileName="local_mean_shape.particles"):

    if outputDir is None:
        outputDir = shapeModelDir

    if os.path.exists(outputDir + 'local_mean_shape.particles'):
        os.remove(outputDir + 'local_mean_shape.particles')
    
    file_list = sorted(glob.glob(shapeModelDir + '/*_' + suffix + '.particles'))

    # select files preserving order of ids
    selected_files = []
    for shape_id in ids:
        for file_name in file_list:
            base_name = os.path.basename(file_name).replace(f"_{suffix}.particles", "")
            if base_name == str(shape_id):
                selected_files.append(file_name)
                break
    
    for i in range(len(selected_files)):
        if i == 0:
            mean_shape = np.loadtxt(selected_files[i])
        else:
            mean_shape += np.loadtxt(selected_files[i])
    mean_shape = mean_shape / len(selected_files)
    output_file = outputDir + fileName
    np.savetxt(output_file, mean_shape)

def find_mean_shape_world(shapeModelDir, ids, outputDir=None, fileName="world_mean_shape.particles"):

    find_mean_shape(shapeModelDir, ids, outputDir, suffix="world", fileName=fileName)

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

def find_closest_shape_alt(test_particles_file, particles_files):
    """
    Find the closest shape in particles_files to the test_particles_file 
    by computing L1-norm distances to all shapes. This version selects by
    the maximum distance for any one particle, heavily punishing flips. 
    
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

        # Calculate L1-norm distance and record the max for any particle
        abs_diff = np.abs(test_data - particle_data[i])
        distance = np.max(np.sum(abs_diff, axis=1))

        print(f"  File {i} ({os.path.basename(particles_files[i])}): distance = {distance:.2f}")
        
        distances.append(distance)
    
    # Find index of minimum average distance (median shape)
    closest_index = np.argmin(distances)
    
    print(f"Closest shape: File {closest_index} ({os.path.basename(particles_files[closest_index])})")
    print(f"Distance: {distances[closest_index]:.2f}")
    
    return closest_index

def find_closest_shape_with_rigid_registration(test_particles_file, particles_files):
    """
    Find the closest shape in particles_files to the test_particles_file 
    by computing L1-norm distances to all shapes after rigid registration (including
    scaling)
    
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

        # Calculate procrustes transform from moving particles to test particles
        transform = rigid_register_procrustes(particle_data[i], test_data)

        # Convert particle_data[i] to homogeneous coordinates
        homogeneous_coords = np.hstack((particle_data[i], np.ones((len(particle_data[i]), 1))))

        # Apply the transformation matrix
        transformed_particles = transform @ homogeneous_coords.T

        # Remove the homogeneous coordinate column
        transformed_particles = transformed_particles[:3, :].T

        # Calculate L1-norm distance
        abs_diff = np.abs(test_data - transformed_particles)
        distance = np.sum(abs_diff)

        print(f"  File {i} ({os.path.basename(particles_files[i])}): distance = {distance:.2f}")
        
        distances.append(distance)
    
    # Find index of minimum average distance (median shape)
    closest_index = np.argmin(distances)
    
    print(f"Most similar shape: File {closest_index} ({os.path.basename(particles_files[closest_index])})")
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
        numpy array of shape (3,) representing (r, phi, theta)
        where r is radius, theta is azimuth angle, phi is polar angle
    """
    x, y, z = cartesian[0], cartesian[1], cartesian[2]
    r = np.sqrt(x**2 + y**2 + z**2)
    
    # Handle case where r is 0 (origin)
    if r < 1e-10:
        return np.array([0.0, 0.0, 0.0])
    
    # Change range to [0, 2*Pi], otherwise the same as np.arctan2(y, x)
    theta = np.pi + np.arctan2(-y, -x)  # azimuth angle
    phi = np.arccos(z / r)   # polar angle
    
    return np.array([r, phi, theta])

def spherical_to_cartesian(spherical):
    """
    Convert spherical coordinates to cartesian coordinates.
    
    Args:
        spherical: numpy array of shape (3,) representing (r, phi, theta)
        
    Returns:
        numpy array of shape (3,) representing (x, y, z)
    """
    r, phi, theta = spherical[0], spherical[1], spherical[2]
    
    x = r * np.sin(phi) * np.cos(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(phi)
    
    return np.array([x, y, z])

def average_angle_arc(angles):
    # """
    # Average angles on a unit sphere using circular statistics.
    # This handles the periodicity of angles correctly.
    
    # Args:
    #     angles: numpy array of angles in radians
        
    # Returns:
    #     float: averaged angle in radians
    # """
    # # Convert angles to unit vectors in 2D
    # x_coords = np.cos(angles)
    # y_coords = np.sin(angles)
    
    # # Average the vectors
    # avg_x = np.mean(x_coords)
    # avg_y = np.mean(y_coords)
    
    # # Convert back to angle
    # avg_angle = np.arctan2(avg_y, avg_x)
    
    # return avg_angle
    x = [mod2pi(angle) for angle in angles]  # Map to [-PI, PI]
    x.sort()  # Ascending numerical order.

    # Compute first and second moments without adding 2PI
    A1 = sum(x)
    A2 = sum(xi * xi for xi in x)

    sz = len(x)
    
    best_error = float('inf')
    best_angle = -1
    
    # Note: i=-1 iteration tests case where none are flipped.
    for i in range(-1, sz):
        if i >= 0:
            # Flip the i'th component into the +2PI version
            A1 += 2 * math.pi
            A2 += 4 * math.pi * x[i] + 4 * math.pi ** 2
        
        angle = A1 / sz
        error = A2 - 2 * A1 * angle + sz * angle ** 2
        
        if error < best_error:
            best_error = error
            best_angle = angle
    
    return mod2pi(best_angle)

def mod2pi(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi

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
    close_p, face_id = mesh.closestPoint(point)
    
    # Compute barycentric coordinates of the point relative to that face
    barycentric_coords = compute_barycentric_coordinates(point, mesh, face_id)
    
    # Get the face vertices
    face_vertices = mesh.getFace(face_id)
    
    # Initialize weighted normal
    weighted_normal = np.array([0.0, 0.0, 0.0])
    
    # Get normals for each vertex of the face and interpolate
    for i in range(3):
        vertex_id = face_vertices[i]
        
        # Get the normal for this vertex
        # ShapeWorks stores normals as point data
        normal = mesh.getMultiFieldValue("Normals", vertex_id)
        if len(normal) >= 3:
            vertex_normal = np.array([normal[0], normal[1], normal[2]])
        else:
            # Fallback: compute face normal if vertex normals not available
            v0 = mesh.getPoint(face_vertices[0])
            v1 = mesh.getPoint(face_vertices[1])
            v2 = mesh.getPoint(face_vertices[2])
            edge0 = np.array(v1) - np.array(v0)
            edge1 = np.array(v2) - np.array(v0)
            vertex_normal = np.cross(edge0, edge1)
            vertex_normal = vertex_normal / np.linalg.norm(vertex_normal)
        
        # Add weighted contribution
        weighted_normal += vertex_normal * barycentric_coords[i]
    
    # Normalize the result
    norm = np.linalg.norm(weighted_normal)
    if norm > 1e-10:
        weighted_normal = weighted_normal / norm
    
    return weighted_normal

def evaluate_particle_normals(normals_list):
    """
    Evaluate particle normals by computing angular deviations from mean normals.
    Corresponds to ParticleNormalEvaluation::evaluate_particle_normals in C++.
    
    Args:
        particle_files: list of .PARTICLES files, one per shape
        normals_list: list of numpy arrays, one per shape, (3*num_particles)
                 containing normal coordinates at particle locations
        
    Returns:
        numpy array of shape (1*num_particles) with average angular deviation 
            from mean normal direction in degrees
    """
    num_shapes = len(normals_list)
    num_particles = len(normals_list[0][:,0])
    
    # Initialize arrays for spherical coordinates
    thetas = np.zeros((num_particles, num_shapes))
    phis = np.zeros((num_particles, num_shapes))
    result = np.zeros(num_particles)
    
    # Convert normals to spherical coordinates
    for shape_idx in range(num_shapes):

        normals = normals_list[shape_idx]

        for particle_idx in range(num_particles):
            # Extract current normal
            cur_normal = normals[particle_idx, :]
            
            # Convert to spherical coordinates
            cur_normal_spherical = cartesian_to_spherical(cur_normal)
            phis[particle_idx, shape_idx] = cur_normal_spherical[1]  
            thetas[particle_idx, shape_idx] = cur_normal_spherical[2]  
    
    # Compute mean normal for every particle
    average_normals = np.zeros((num_particles, 3))
    for particle_idx in range(num_particles):
        # Average spherical coordinates using circular statistics
        avg_normal_spherical = np.array([1.0, 
                                        average_angle_arc(phis[particle_idx, :]),
                                        average_angle_arc(thetas[particle_idx, :])])
        
        # Convert back to cartesian
        avg_normal_cart = spherical_to_cartesian(avg_normal_spherical)
        average_normals[particle_idx, :] = avg_normal_cart
    
    # Compute angular deviations
    for particle_idx in range(num_particles):
        cur_cos_appex = 0.0
        
        # Mean normal for this particle
        average_normal = average_normals[particle_idx]
        # nx_jj = average_normals[particle_idx, 0]
        # ny_jj = average_normals[particle_idx, 1]
        # nz_jj = average_normals[particle_idx, 2]
        
        # Sum dot products with all shape normals for this particle
        for shape_idx in range(num_shapes):

            normals = normals_list[shape_idx]

            normal = normals[particle_idx]

            # nx_kk = normals[particle_idx * 3 + 0]
            # ny_kk = normals[particle_idx * 3 + 1]
            # nz_kk = normals[particle_idx * 3 + 2]
            
            # cur_cos_appex += (np.dot(nx_jj, nx_kk) + np.dot(ny_jj, ny_kk) + np.dot(nz_jj, nz_kk))
            cur_cos_appex += np.dot(average_normal, normal)
        
        cur_cos_appex /= num_shapes
        
        # Arc cosine
        cur_angle = np.arccos(np.clip(cur_cos_appex, -1.0, 1.0))
        
        # Convert to degrees
        cur_angle *= 180.0 / np.pi
        
        result[particle_idx] = cur_angle
    
    return result

def evaluate_particle_normals_flipped(normals_list, threshold_angle=90):
    """
    Evaluate particle normals by computing pairwise angular deviations across shapes 
    and designating a particle "flipped" if any normal pair deviates by more than 90 degrees.
    
    Args:
        normals_list: list of numpy arrays, one per shape, (3*num_particles)
                 containing normal coordinates at particle locations
        threshold_angle (optional): minimum angle between normals to label particle as flipped.
        
    Returns:
        numpy array of booleans (1*num_particles) indicating whether each particle is flipped.
    """
    num_shapes = len(normals_list)
    num_particles = len(normals_list[0][:,0])
    
    result = np.zeros(num_particles)
    result = result.astype(bool)
    
    # Compute angular deviations
    for particle_idx in range(num_particles):

        for i in range(num_shapes):

            # Break out if flipped particle already found
            if result[particle_idx] == True:
                break

            for j in range(i,num_shapes):

                # Skip comparing same index
                if i==j:
                    continue

                # Compute cosine of angle between particle normal in shape i and shape j
                cos_appex = np.dot(normals_list[i][particle_idx], normals_list[j][particle_idx])

                # Angle between two normals
                angle = np.arccos(np.clip(cos_appex, -1.0, 1.0))

                # Convert to degrees
                angle *= 180.0 / np.pi

                if angle > threshold_angle:
                    # Assign particle as flipped and move to next particle
                    result[particle_idx] = True
                    break
    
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

def compute_particle_normals(particle_files, meshes):
    """
    Compute normals for particles at mesh surface points.
    Corresponds to ParticleNormalEvaluation::compute_particle_normals in C++.
    
    Args:
        particle_files: list of .PARTICLES files, one per shape
        meshes: list of corresponding shapeworks.Mesh objects, one per shape
        
    Returns:
        list of numpy arrays, one per shape, each containing normal vectors corresponding to
            shape particles
    """
    num_shapes = len(particle_files)
    # num_particles = particles.shape[0] // 3
    
    if len(meshes) != num_shapes:
        raise ValueError(f"Number of shapes ({num_shapes}) does not match number of meshes ({len(meshes)})")
    
    normals_list = []
    
    # Ensure meshes have normals computed
    for mesh in meshes:
        mesh.computeNormals()

    for i in range(len(particle_files)):
        particles = np.loadtxt(particle_files[i])

        # Initialize array for normals
        normals = np.empty_like(particles)

        # Loop through particles
        for j in range(len(particles[:,0])):
            # Extract particle position
            position = np.array([
                particles[j, 0],
                particles[j, 1],
                particles[j, 2]
            ])
            
            # Sample normal at this position
            normal = calculate_normal_at_point(meshes[i], position)

            # Store in result array
            normals[j, :] = normal
        
        normals_list.append(normals)
    
    return normals_list


def compute_barycentric_coordinates(query_point, mesh, face_id):
    """
    Compute the barycentric coordinates of a point on a triangular mesh face.

    Parameters:
    query_point (np.array): 1x3 numpy array with query point location.
    mesh (shapeworks.Mesh): Shapeworks mesh object.
    face_id (int): Index of the face to compute barycentric coordinates for.

    Returns:
    np.array: 1x3 numpy array with barycentric coordinates.
    """
    # Get vertex indices of the face
    vertex_indices = mesh.getFace(face_id)
    
    # Get vertex locations
    v0 = mesh.getPoint(vertex_indices[0])
    v1 = mesh.getPoint(vertex_indices[1])
    v2 = mesh.getPoint(vertex_indices[2])
    
    # Compute vectors for the triangle
    edge0 = v1 - v0
    edge1 = v2 - v0
    
    # Compute the normal vector to the plane of the triangle
    normal = np.cross(edge0, edge1)

    # Project query point onto triangle plane
    distance = np.dot(query_point - v0, normal) / np.linalg.norm(normal)
    projected_point = query_point - distance * normal

    # Vector from v0 to projected point
    vec = projected_point - v0

    # Intermediate functions, see https://gamedev.stackexchange.com/a/23745
    d00 = np.dot(edge0, edge0)
    d01 = np.dot(edge0, edge1)
    d11 = np.dot(edge1, edge1)
    d20 = np.dot(vec, edge0)
    d21 = np.dot(vec, edge1)

    denom = d00 * d11 - d01 * d01
    beta = (d11 * d20 - d01 * d21) / denom
    gamma = (d00 * d21 - d01 * d20) / denom

    
    # # Compute the determinant of the matrix formed by the edges and the query point
    # det = np.dot(normal, np.cross(edge0, query_point - v0))
    
    # # Compute barycentric coordinates
    # alpha = np.dot(np.cross(query_point - v0, edge1), normal) / det
    # beta = np.dot(np.cross(edge0, query_point - v0), normal) / det

    # det = np.dot(np.cross(edge0, edge1), projected_point - v0)
    
    # alpha = np.dot(np.cross(projected_point - v0, edge1), np.cross(edge0, edge1)) / det
    # beta = np.dot(np.cross(edge0, projected_point - v0), np.cross(edge0, edge1)) / det

    alpha = 1.0 - beta - gamma
    
    return np.array([alpha, beta, gamma])

"""
Function to help remove half of items from a list of length 2^n, starting with user-defined elements to remove and then randomly selecting the rest.

Inputs: 
- n (int)
- user_removed_indices: list of (int) - must be within range 2^n. Indices of user-defined list elements to remove.
- seed (int). Seed for random number generator to ensure repeatability.

Outputs:
- final_indices. List of (int), length 2^(n-1) contining indices to retain. 
"""
def remove_half_indices_random(n, user_removed_indices, seed=42):
    # Calculate the initial range of indices
    total_indices = int(2**n)
    
    # Create the full list of indices
    all_indices = list(range(total_indices))
    
    # Remove the indices provided by the user
    remaining_indices = [index for index in all_indices if index not in user_removed_indices]
    
    # Set the seed for the random number generator to ensure repeatability
    random.seed(seed)
    
    # Calculate the number of indices to remove
    num_indices_to_remove = len(remaining_indices) - int(2**(n-1))
    
    # Randomly remove 'num_indices_to_remove' indices
    random.shuffle(remaining_indices)
    final_indices = remaining_indices[num_indices_to_remove:]
    
    return final_indices


"""
Function to help remove half of items from a list of length 2^n, starting with user-defined elements to remove, then iteratively removing the particle with smallest average distance to its N closest neighbors in the meanshape.

Inputs: 
- n (int)
- user_removed_indices: list of (int) - must be within range 2^n. Indices of user-defined list elements to remove.
- meanshape_path: path to .particles file containing the meanshape
- num_neighbors: int, default=3 - number of closest neighbors for distance calculation

Outputs:
- final_indices. List of (int), length 2^(n-1) containing indices to retain. 
"""
def remove_half_indices_closest(n, user_removed_indices, meanshape_path, num_neighbors=3):
    meanshape = np.loadtxt(meanshape_path)
    
    total_indices = int(2**n)
    
    all_indices = list(range(total_indices))
    
    remaining_indices = [index for index in all_indices if index not in user_removed_indices]
    
    while len(remaining_indices) > int(2**(n-1)):
        avg_distances = {}
        
        for idx in remaining_indices:
            particle = meanshape[idx]
            
            distances = []
            for other_idx in remaining_indices:
                if other_idx != idx:
                    dist = np.linalg.norm(particle - meanshape[other_idx])
                    distances.append(dist)
            
            distances.sort()
            avg_dist = np.mean(distances[:num_neighbors])
            avg_distances[idx] = avg_dist
        
        idx_to_remove = min(avg_distances, key=avg_distances.get)
        remaining_indices.remove(idx_to_remove)
    
    return remaining_indices


def find_false_indices(boolean_list):
    return [i for i, value in enumerate(boolean_list) if not value]


def find_true_indices(boolean_list):
    return [i for i, value in enumerate(boolean_list) if value]


def setup_project(
    output_dir,
    seg_files,
    shape_ids=None,
    transforms=None,
    landmark_files=None,
    per_shape_landmarks=False,
    optimize_params=None,
    groom_params=None,
    groom_files=None,
    project_name="project.swproj",
    number_domains=1,
    existing_project=None,
    copy_files=False,
    fixed_domains=False,
    new_group_name=None
):
    """
    Create a ShapeWorks project with meshes, transforms, and particle initializations.
    
    Args:
        output_dir: Directory to save project
        seg_files: List of new segmentation file paths to add (may be surface meshes or labelmaps)
        shape_ids: Optional list of shape ids corresponding to segmentation files
        transforms: Optional list of 4x4 transform matrices (flat) for new meshes
        landmark_files: Optional list of particle file paths.
                        - If list has 1 file: use directly as initialization
                        - If list has multiple files: compute mean shape from them
        per_shape_landmarks: If True and landmark_files has same length as seg_files,
                            assign each shape its own corresponding landmark file directly
                            instead of computing the mean. When True, landmark_files length
                            must match seg_files length.
        optimize_params: Optional dict of optimization parameters
        groom_params: Optional dict of groom parameters
        groom_files: Optional list of groomed segmentation file paths to add
        project_name: Name of output project file
        number_domains: Number of domains per subject
        existing_project: Optional path to existing .swproj to extend
        copy_files: if existing_project is given, determines whether to direct the new project
            to the original files or to copy them into the new project directory (using the 
            same relative directory structure as the existing project)
        fixed_domains: Whether to designate shapes with existing particle sets as "fixed" 
            domains (particles won't change during optimization).
        new_group_name: Optional group designation for newly-added shapes
        
    Returns:
        str: Path to saved project file
        
    Behavior:
        1. If existing_project provided:
           - Load project, copy all subjects with existing transforms
           - Get mean shape from its particles directory
        2. Determine initialization particles:
           - If landmark_files has 1 entry: use it directly
           - If landmark_files has multiple entries: compute mean shape
        3. Create new subjects from seg_files:
           - Apply corresponding transforms
           - Initialize with mean shape particles
        4. Save project to output_dir/project_name
    """
    os.makedirs(output_dir, exist_ok=True)
    
    subjects = []
    
    existing_optimize_params = None
    existing_groom_params = None

    # Handle existing project
    if existing_project is not None:
        existing = sw.Project()
        existing.load(existing_project)
        existing_subjects = existing.get_subjects()
        existing_project_dir = os.path.dirname(existing_project)

        existing_optimize_params = existing.get_parameters("optimize")
        existing_groom_params = existing.get_parameters("groom")

        # Get number of domains from existing project
        number_domains = existing.get_number_of_domains_per_subject()
        
        for existing_subject in existing_subjects:
            new_subject = sw.Subject()
            new_subject.set_number_of_domains(number_domains)

            shape_id = existing_subject.get_display_name()
            if shape_id:
                new_subject.set_display_name(shape_id)
            
            orig_file = existing_subject.get_original_filenames()[0]
            if orig_file:
                abs_path = os.path.abspath(os.path.join(existing_project_dir, orig_file))
                if not copy_files:
                    # Change relative path to point towards original file
                    rel_path = sw.utils.get_relative_paths([abs_path], output_dir)[0]
                else:
                    # Copy original file to directory that matches original relative path
                    copy_dir = output_dir + os.path.dirname(orig_file) + "/"
                    os.makedirs(copy_dir, exist_ok=True)
                    new_abs_path = os.path.abspath(os.path.join(copy_dir, os.path.basename(orig_file)))
                    shutil.copyfile(abs_path, new_abs_path)
                    rel_path = sw.utils.get_relative_paths([new_abs_path], output_dir)[0]

                new_subject.set_original_filenames([rel_path])
            
            groomed_file = existing_subject.get_groomed_filenames()[0]
            if groomed_file:
                abs_path = os.path.abspath(os.path.join(existing_project_dir, groomed_file))
                if not copy_files:
                    # Change relative path to point towards original file
                    rel_path = sw.utils.get_relative_paths([abs_path], output_dir)[0]
                else:
                    # Copy original file to directory that matches original relative path
                    copy_dir = output_dir + os.path.dirname(groomed_file) + "/"
                    os.makedirs(copy_dir, exist_ok=True)
                    new_abs_path = os.path.abspath(os.path.join(copy_dir, os.path.basename(groomed_file)))
                    shutil.copyfile(abs_path, new_abs_path)
                    rel_path = sw.utils.get_relative_paths([new_abs_path], output_dir)[0]

                new_subject.set_groomed_filenames([rel_path])
            
            groomed_transforms = existing_subject.get_groomed_transforms()
            if groomed_transforms:
                new_subject.set_groomed_transforms(groomed_transforms)

            procrustes_transforms = existing_subject.get_procrustes_transforms()
            if procrustes_transforms:
                new_subject.set_procrustes_transforms(procrustes_transforms)
            
            local_particles = existing_subject.get_local_particle_filenames()[0]
            if local_particles:
                abs_path = os.path.abspath(os.path.join(existing_project_dir, local_particles))
                if not copy_files:
                    # Change relative path to point towards original file
                    rel_path = sw.utils.get_relative_paths([abs_path], output_dir)[0]
                else:
                    # Copy original file to directory that matches new project name
                    copy_dir = output_dir + project_name.split(".")[0] + "_particles/"
                    os.makedirs(copy_dir, exist_ok=True)
                    new_abs_path = os.path.abspath(os.path.join(copy_dir, os.path.basename(local_particles)))
                    shutil.copyfile(abs_path, new_abs_path)
                    rel_path = sw.utils.get_relative_paths([new_abs_path], output_dir)[0]

                new_subject.set_landmarks_filenames([rel_path])
                new_subject.set_local_particle_filenames([rel_path])
            else:
                if fixed_domains:
                    raise(Exception(f"Fixed domains require existing particle sets, but no local particles found for {existing_subject.get_display_name()}"))

            world_particles = existing_subject.get_world_particle_filenames()[0]
            if world_particles:
                abs_path = os.path.abspath(os.path.join(existing_project_dir, world_particles))
                if not copy_files:
                    # Change relative path to point towards original file
                    rel_path = sw.utils.get_relative_paths([abs_path], output_dir)[0]
                else:
                    # Copy original file to directory that matches new project name
                    copy_dir = output_dir + project_name.split(".")[0] + "_particles/"
                    os.makedirs(copy_dir, exist_ok=True)
                    new_abs_path = os.path.abspath(os.path.join(copy_dir, os.path.basename(world_particles)))
                    shutil.copyfile(abs_path, new_abs_path)
                    rel_path = sw.utils.get_relative_paths([new_abs_path], output_dir)[0]
                
                new_subject.set_world_particle_filenames([rel_path])
            else:
                if fixed_domains:
                    raise(Exception(f"Fixed domains require existing particle sets, but no world particles found for {existing_subject.get_display_name()}"))


            group_name = existing_subject.get_group_value("ids")
            if group_name:
                new_subject.set_group_values({"ids": group_name})

            if fixed_domains:
                new_subject.set_fixed(True)
            
            subjects.append(new_subject)
    
    init_particles = None
    # Handle landmark_files for initialization
    if landmark_files is not None and len(landmark_files) > 0:
        if len(landmark_files[0]) == 1:
            # Single character returned so list likely only contains a single path
            init_particles = landmark_files
        elif per_shape_landmarks:
            # Validate: number of landmark files must match number of new shapes
            if len(landmark_files) != len(seg_files):
                raise ValueError(
                    f"Number of landmark files ({len(landmark_files)}) must match "
                    f"number of segmentation files ({len(seg_files)}) when per_shape_landmarks=True"
                )
            # Copy landmark files to local directory to avoid long absolute paths
            landmarks_dir = os.path.join(output_dir, "landmark_files/")
            os.makedirs(landmarks_dir, exist_ok=True)
            local_landmark_files = []
            for lm_file in landmark_files:
                basename = os.path.basename(lm_file)
                local_path = os.path.join(landmarks_dir, basename)
                shutil.copyfile(lm_file, local_path)
                local_landmark_files.append(local_path)
            init_particles = local_landmark_files
        else:
            # Compute mean of all landmark files (existing behavior)
            mean_shape = None
            for i, pf in enumerate(landmark_files):
                particles = np.loadtxt(pf)
                if mean_shape is None:
                    mean_shape = particles
                else:
                    mean_shape = mean_shape + particles
            mean_shape = mean_shape / len(landmark_files)
            
            temp_mean_path = os.path.join(output_dir, "temp_mean_shape.particles")
            np.savetxt(temp_mean_path, mean_shape)
            init_particles = temp_mean_path
    
    # Create new subjects for seg_files
    if transforms is None:
        transforms = [None] * len(seg_files)
    
    for i, seg_file in enumerate(seg_files):
        subject = sw.Subject()
        subject.set_number_of_domains(number_domains)

        abs_seg = os.path.abspath(os.path.join(os.getcwd(), seg_file))

        if not copy_files:
            rel_seg = sw.utils.get_relative_paths(abs_seg, output_dir)[0]
        else:
            # Copy original file to directory that matches new project name
            copy_dir = output_dir + project_name.split(".")[0] + "_segmentations/"
            os.makedirs(copy_dir, exist_ok=True)
            new_abs_seg = os.path.abspath(os.path.join(copy_dir, os.path.basename(seg_file)))
            shutil.copyfile(abs_seg, new_abs_seg)
            rel_seg = sw.utils.get_relative_paths([new_abs_seg], output_dir)[0]

        subject.set_original_filenames([rel_seg])

        if groom_files is not None:
            if len(groom_files) == len(seg_files):
                abs_groomed = os.path.abspath(os.path.join(os.getcwd(), groom_files[i]))
                if not copy_files:
                    rel_groomed = sw.utils.get_relative_paths(abs_groomed, output_dir)[0]
                else:
                    # Copy original file to directory that matches new project name
                    copy_dir = output_dir + project_name.split(".")[0] + "_groomed/"
                    os.makedirs(copy_dir, exist_ok=True)
                    new_abs_groomed = os.path.abspath(os.path.join(copy_dir, os.path.basename(groom_files[i])))
                    shutil.copyfile(abs_groomed, new_abs_groomed)
                    rel_groomed = sw.utils.get_relative_paths([new_abs_groomed], output_dir)[0]

                subject.set_groomed_filenames([rel_groomed])
            else:
                # TODO - if only one seg_file is provided then len will count characters
                # Handle this!
                raise(IndexError("Lists of new segmentation files and groomed files should be the same length."))

        if shape_ids is not None:
            if len(shape_ids) == len(seg_files):
                subject.set_display_name(shape_ids[i])
            else:
                # TODO - if only one seg_file is provided then len will count characters
                # Handle this!
                raise(IndexError("Lists of new segmentation files and shape ids should be the same length."))
        
        if transforms[i] is not None:
            subject.set_groomed_transforms([transforms[i].flatten()])
        
        # Don't need to worry about relative/absolute paths here as files were 
        # copied earlier
        if init_particles is not None:
            if per_shape_landmarks and isinstance(init_particles, list) and i < len(init_particles):
                rel_particles = sw.utils.get_relative_paths([os.getcwd() + "/" + init_particles[i]], output_dir)[0]
            else:
                rel_particles = sw.utils.get_relative_paths([os.getcwd() + "/" + init_particles], output_dir)[0]
            subject.set_local_particle_filenames([rel_particles])
            subject.set_world_particle_filenames([rel_particles])
            subject.set_landmarks_filenames([rel_particles])

        if new_group_name is not None:
            subject.set_group_values({"ids":new_group_name})
        
        subjects.append(subject)
    
    # Create and save project
    project = sw.Project()
    project.set_subjects(subjects)

    # Copy and overwrite groom parameters
    if existing_groom_params is not None:
        parameters = existing_groom_params
    else:
        parameters = sw.Parameters()

    if groom_params is not None:
        for key, value in groom_params.items():
            try:
                parameters.set(key, value)
            except TypeError:
                parameters.set(key, sw.Variant([value]))
        
    project.set_parameters("groom", parameters)
    
    # Copy and overwrite optimization parameters
    if existing_optimize_params is not None:
        parameters = existing_optimize_params
    else:
        parameters = sw.Parameters()

    if optimize_params is not None:
        for key, value in optimize_params.items():
            parameters.set(key, sw.Variant([value]))
        
    project.set_parameters("optimize", parameters)
    
    project_file = os.path.join(output_dir, project_name)
    project.save(project_file)
    
    return project_file

"""
MORPH_MESH uses ShapeWorks MeshWarper object to warp an input mesh and particle set
    to match the target particle set. The output is a mesh with the same # of vertices and 
    face definitions as the input mesh. 

Inputs: 
    - input_mesh: ShapeWorks mesh object
    - input_particles: Numpy array describing corresponding particles for input mesh
    - target_particles: Numpy array with same shape as input_particles from which new mesh is generated

Outputs:
    - output_mesh: final warped mesh with extra vertices at particle locations removed.
"""
def morph_mesh(input_mesh, input_particles, target_particles):

    # TODO evaluate inputs and check for same shape in input and target particles
    warper = sw.MeshWarper()

    warper.generateWarp(input_mesh, input_particles)

    # this function results in a mesh with extra vertices appended at particle locations
    warped_mesh = warper.buildMesh(target_particles)

    warped_points = warped_mesh.points()
    # Remove last N points where N is # landmarks (rows of input_particles)
    number_landmarks = input_particles.shape[0]
    number_warped_vertices = warped_points.shape[0]

    output_points = warped_points[:number_warped_vertices - number_landmarks]

    output_faces = input_mesh.faces()

    output_mesh = sw.Mesh(output_points, output_faces)

    return output_mesh

"""
SAVE_REFERENCE_AND_MEAN_MESHES uses sw.find_reference_mesh and MeshWarper to find
    overall or group reference meshes, calculate a morph for the corresponding 
    group mean mesh and save both with added vertices at particle locations. 

Inputs: 
    - project: Shapeworks project
    - group_name (optional): subgroup to calculate from

Outputs: void.
"""
def save_reference_and_mean_meshes(project, group_name=None):
    subjects = project.get_subjects()
    project_directory = os.path.abspath(project.get_project_path())

    selected_subject_indices = []
    world_particles_files = []

    for i, subject in enumerate(subjects):
        if group_name is None or subject.get_group_value("ids") == group_name:

            world_particles_files.append(project_directory + "/" + subject.get_world_particle_filenames()[0])

            selected_subject_indices.append(i)

    # Assign a string value to group name if None
    if group_name == None:
        group_name = "overall"

    # Calculate local and world particles files for group
    # TODO this will break if only one subject in the group (world_particles_files[0] will return first character)
    shape_model_dir = os.path.dirname(world_particles_files[0]) + "/"
    find_mean_shape(shape_model_dir, selected_subject_indices, fileName=f"{group_name}_local_mean_shape.particles", suffix="groomed_local")
    find_mean_shape(shape_model_dir, selected_subject_indices, fileName=f"{group_name}_world_mean_shape.particles", suffix="groomed_world")

    mean_particles = np.loadtxt(shape_model_dir + f"{group_name}_world_mean_shape.particles")

    # Find reference mesh and calculate morph for mean mesh
    j = compute_median_shape(world_particles_files)
    ref_index = selected_subject_indices[j]

    reference_mesh_groomed = sw.Mesh(os.path.join(project_directory, subjects[ref_index].get_groomed_filenames()[0]))

    reference_particles_file_local = os.path.join(project_directory, subjects[ref_index].get_local_particle_filenames()[0])
    reference_particles_local = np.loadtxt(reference_particles_file_local)

    # Warp mesh to same particles (to add vertices at particle locations) and to mean particles
    # to create mean warped mesh.
    warper = sw.MeshWarper()

    warper.generateWarp(reference_mesh_groomed, reference_particles_local)

    reference_mesh_added_vertices = warper.buildMesh(reference_particles_local)
    mean_mesh = warper.buildMesh(mean_particles)

    reference_mesh_added_vertices.copy().write(project_directory + f"/reference_mesh_{ref_index}.stl")
    mean_mesh.copy().write(project_directory + f"/{group_name}_mean.stl")


"""
FIND_BEST_QUALITY_MORPH uses sw.MeshWarper class to warp a list of meshes and corresponding particles
to a target particle set, scoring the quality of the morphs based on both the compactness (sphericity)
of the morphed mesh 

inputs: 
    - mesh_list: list of shapeworks Mesh objects
    - particle_file_list: list of string paths to PARTICLES files
    - target_particles: a numpy array containing target particles to morph to.

output:
    - best_quality_index: index of the input mesh that produced the best quality morph
"""
def find_best_quality_morph(mesh_list, particles_file_list, target_particles):
    # TODO error handling similar to find_closest_shape functions

    areas = []
    volumes = []
    sphericities = []
    # distances = []

    print(f"Computing best morph from {len(mesh_list)} files...")
    
    for i, mesh in enumerate(mesh_list):
        particles = np.loadtxt(particles_file_list[i])

        warper = sw.MeshWarper()
        warper.generateWarp(mesh, particles)

        target_mesh = warper.buildMesh(target_particles)
        area = get_surface_area(target_mesh)
        areas.append(area)

        print(f"  File {os.path.basename(particles_file_list[i])}:\n    Morphed surface area = {area:.2f}")

        volume = get_volume(target_mesh)

        print(f"    Morphed volume = {volume:.2f}")

        # calculate sphericity (ratio of the surface area of a sphere with the same volume to the 
        # mesh's surface area)
        sphericity = ( np.pi ** (1/3) ) * ( ( 6 * volume ) ** (2/3) ) / area

        print(f"    Sphericity = {sphericity:.4f}\n")

        sphericities.append(sphericity)

        # total_distance = 0.0
        # for j, particles_file in enumerate(particles_file_list):

        #     if i != j:
        #         other_particles = np.loadtxt(particles_file_list[j])

        #         # Calculate L1-norm distance
        #         abs_diff = np.abs(other_particles - particles)
        #         distance = np.sum(abs_diff)
        #         total_distance += distance

        # distance = total_distance / (len(particles_file_list) - 1)
        # distances.append(distance)

        # print(f"      Average distance to other particle sets = {distance:.2f}")

    # area_z_scores = zscore(areas)
    # distance_z_scores = zscore(distances)

    # # Final score is negative sum (in both cases lower is better)
    # total_scores = -area_z_scores - distance_z_scores

    best_quality_index = np.argmax(sphericities)

    print(f"Best quality morph: File {best_quality_index} ({os.path.basename(particles_file_list[best_quality_index])})")
    #  print(f"Morph score: {total_scores[best_quality_index]:.2f}")

    return best_quality_index

def get_surface_area(mesh):
    """
    Calculate the surface area of a ShapeWorks Mesh object.

    Args:
        mesh (ShapeWorks Mesh object).

    Returns:
        float: The total surface area of the mesh.
    """
    total_area = 0.0

    faces = mesh.faces()
    points = mesh.points()

    for face in faces:
        # Extract vertices
        v1, v2, v3 = np.array(points[face[0]]), np.array(points[face[1]]), np.array(points[face[2]])

        # Calculate vectors representing two sides of the triangle
        edge1 = v2 - v1
        edge2 = v3 - v1

        # Calculate the cross product of these two edges
        cross_product = np.cross(edge1, edge2)

        # The area of the triangle is half the magnitude of the cross product
        area = 0.5 * np.linalg.norm(cross_product)
        total_area += area

    return total_area

def get_volume(mesh):
    """
    Calculate the volume of a ShapeWorks Mesh object.

    Args:
        mesh (ShapeWorks Mesh object).

    Returns:
        float: The total volume of the mesh.
    """
    # Convert the ShapeWorks Mesh to a Trimesh object
    trimesh_mesh = trimesh.Trimesh(vertices=mesh.points(), faces=mesh.faces())
    
    # Calculate and return the volume
    return trimesh_mesh.volume


"""
FIND_MEDIAN_MORPH uses sw.MeshWarper class to warp a list of meshes and corresponding particles
to a target particle set, selecting the median output based on sw.find_reference_mesh_index()

inputs: 
    - mesh_list: list of shapeworks Mesh objects
    - particle_file_list: list of string paths to PARTICLES files
    - target_particles: a numpy array containing target particles to morph to.

output:
    - best_quality_index: index of the input mesh that produced the best quality morph
"""
def find_median_morph(mesh_list, particles_file_list, target_particles):
    # TODO error handling similar to find_closest_shape functions

    morphed_meshes = []

    print(f"Computing best morph from {len(mesh_list)} files...")
    
    for mesh, particles_file in zip(mesh_list, particles_file_list):
        particles = np.loadtxt(particles_file)

        warper = sw.MeshWarper()
        warper.generateWarp(mesh, particles)

        target_mesh = warper.buildMesh(target_particles)
        morphed_meshes.append(target_mesh)

        print(f"  Morphed {os.path.basename(particles_file)}")

    median_index = sw.find_reference_mesh_index(morphed_meshes)

    print(f"Median morph: File {median_index} ({os.path.basename(particles_file_list[median_index])})")

    return median_index

def rigid_register_procrustes(moving, fixed):
    """
    Rigidly register two sets of 3D coordinates "moving" and "fixed" using Procrustes.
    
    Parameters:
    - moving: (N, 3) array of source points
    - fixed: (N, 3) array of target points
    
    Returns:
    - transform: (4, 4) transformation matrix that aligns moving to fixed
    """
    # Center the points
    centroid_moving = np.mean(moving, axis=0)
    centroid_fixed = np.mean(fixed, axis=0)
    
    moving_centered = moving - centroid_moving
    fixed_centered = fixed - centroid_fixed
    
    # Compute the covariance matrix
    H = np.dot(moving_centered.T, fixed_centered)
    
    # Singular Value Decomposition (SVD)
    U, S, Vt = np.linalg.svd(H)
    
    # Ensure a right-handed rotation
    R = np.dot(Vt.T, U.T)
    
    # Handle the reflection case
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = np.dot(Vt.T, U.T)
    
    # Compute the translation vector
    t = centroid_fixed - np.dot(R, centroid_moving)
    
    # Construct the transformation matrix
    transform = np.eye(4)
    transform[:3, :3] = R
    transform[:3, 3] = t
    
    return transform






