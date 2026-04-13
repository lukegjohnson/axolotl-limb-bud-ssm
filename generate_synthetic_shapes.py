import os
import sys
import argparse
import numpy as np
import shapeworks as sw
from datetime import datetime


def generate_synthetic_shapes(
    model_dir,
    num_shapes=50,
    num_eigenvectors=2,
    z_score_limit=3.0,
    seed=None
):
    if seed is not None:
        np.random.seed(seed)
    else:
        seed = int(datetime.now().strftime("%H%M%S"))
        np.random.seed(seed)
        print(f"  Using time-based seed: {seed}")

    model_dir = os.path.abspath(model_dir)
    
    print(f"Loading model from: {model_dir}")
    
    eigenvectors_path = os.path.join(model_dir, "eigenvectors.csv")
    eigenvalues_path = os.path.join(model_dir, "eigenvalues.csv")
    world_mean_path = os.path.join(
        model_dir,
        "multi_stage_incremental_axolotl_particles",
        "overall_world_mean_shape.particles"
    )
    mean_mesh_path = os.path.join(model_dir, "overall_mean.stl")
    
    if not os.path.exists(eigenvectors_path):
        raise FileNotFoundError(f"Eigenvectors file not found: {eigenvectors_path}")
    if not os.path.exists(eigenvalues_path):
        raise FileNotFoundError(f"Eigenvalues file not found: {eigenvalues_path}")
    if not os.path.exists(world_mean_path):
        raise FileNotFoundError(f"World mean particles not found: {world_mean_path}")
    if not os.path.exists(mean_mesh_path):
        raise FileNotFoundError(f"Mean mesh not found: {mean_mesh_path}")
    
    print("Loading eigenvectors...")
    eigenvectors_flat = np.loadtxt(eigenvectors_path, delimiter=',', skiprows=1)
    print(f"  Eigenvectors shape (flattened): {eigenvectors_flat.shape}")
    
    print("Loading eigenvalues...")
    eigenvalues = np.loadtxt(eigenvalues_path, delimiter=',', skiprows=1)
    print(f"  Eigenvalues shape: {eigenvalues.shape}")
    
    print("Loading world mean particles...")
    mean_particles = np.loadtxt(world_mean_path)
    print(f"  Mean particles shape: {mean_particles.shape}")
    
    num_particles = mean_particles.shape[0]
    if eigenvectors_flat.shape[0] != num_particles * 3:
        raise ValueError(f"Eigenvectors dimension mismatch: expected {num_particles * 3} rows (flattened), got {eigenvectors_flat.shape[0]}")
    
    print("Loading mean mesh...")
    mean_mesh = sw.Mesh(mean_mesh_path)
    print(f"  Mean mesh: {mean_mesh.points().shape[0]} vertices, {mean_mesh.faces().shape[0]} faces")
    
    eigenvectors = eigenvectors_flat.reshape(num_particles, 3, -1)
    print(f"  Reshaped eigenvectors to: {eigenvectors.shape}")
    
    num_eigenvectors = min(num_eigenvectors, eigenvalues.shape[0])
    print(f"\nUsing {num_eigenvectors} eigenvectors for shape generation")
    print(f"Z-score limit: +/- {z_score_limit}")
    print(f"Number of shapes to generate: {num_shapes}")
    
    eigenvectors_subset = eigenvectors[:, :, :num_eigenvectors]
    eigenvalues_subset = eigenvalues[:num_eigenvectors]
    
    sqrt_eigenvalues = np.sqrt(eigenvalues_subset)
    
    output_dir = f"Synthetic_{datetime.now().strftime('%Y%m%d_%H%M')}"
    output_dir = os.path.join(os.getcwd(), output_dir)
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")
    
    particles_dir = os.path.join(output_dir, "particles")
    meshes_dir = os.path.join(output_dir, "meshes")
    os.makedirs(particles_dir, exist_ok=True)
    os.makedirs(meshes_dir, exist_ok=True)
    print(f"  Created subdirectories: particles/, meshes/")
    
    print("\nGenerating synthetic shapes...")
    
    z_scores_list = []
    
    print("Setting up mesh warper...")
    warper = sw.MeshWarper()
    warper.generateWarp(mean_mesh, mean_particles)
    print("Mesh warper ready")
    
    for i in range(num_shapes):
        print(f"  Generating shape {i}...")
        z_scores = np.random.normal(0, 1, num_eigenvectors)
        z_scores = np.clip(z_scores, -z_score_limit, z_score_limit)
        z_scores_list.append(z_scores)
        
        displacement = np.zeros_like(mean_particles)
        for j in range(num_eigenvectors):
            displacement += z_scores[j] * sqrt_eigenvalues[j] * eigenvectors_subset[:, :, j]
        
        synthetic_particles = mean_particles + displacement
        
        particles_filename = os.path.join(particles_dir, f"s{i}.particles")
        np.savetxt(particles_filename, synthetic_particles)
        print(f"    Saved particles: {particles_filename}")
        
        print(f"    Morphing mesh...")
        warped_mesh = warper.buildMesh(synthetic_particles)
        print(f"    Morph complete, writing mesh...")
        mesh_filename = os.path.join(meshes_dir, f"s{i}.stl")
        warped_mesh.write(mesh_filename)
        print(f"    Saved mesh: {mesh_filename}")
        
        if (i + 1) % 10 == 0 or i == num_shapes - 1:
            print(f"  Generated {i + 1}/{num_shapes} shapes")
    
    header = ",".join([f"p{i}" for i in range(num_eigenvectors)])
    z_scores_array = np.array(z_scores_list)
    z_scores_rounded = np.round(z_scores_array, 3)
    
    shape_labels = np.array([[f"s{i}"] for i in range(num_shapes)])
    pc_scores_with_labels = np.hstack([shape_labels, z_scores_rounded])
    
    header_with_label = "shape," + header
    pc_scores_path = os.path.join(output_dir, "pc_scores.csv")
    np.savetxt(pc_scores_path, pc_scores_with_labels, delimiter=",", fmt="%s", header=header_with_label, comments="")
    print(f"Saved PCA scores to: {pc_scores_path}")
    
    readme_content = f"""# Synthetic Shape Generation

## Directory Structure
```
{os.path.basename(output_dir)}/
├── pc_scores.csv              # Z-scores for each shape (shape label, p0, p1, ...)
├── particles/                 # Particle files
│   ├── s0.particles
│   ├── s1.particles
│   └── ...
├── meshes/                    # Mesh files
│   ├── s0.stl
│   ├── s1.stl
│   └── ...
├── README.md                  # This file
```

## Generation Parameters
- Model directory: {model_dir}
- Number of shapes: {num_shapes}
- Number of eigenvectors: {num_eigenvectors}
- Z-score limit: {z_score_limit}
- Random seed: {seed}
- Output directory: {os.path.basename(output_dir)}

## Notes
- Z-scores are clipped to +/- {z_score_limit}
- Meshes generated using ShapeWorks MeshWarper with mean mesh from model
- Shape labels in pc_scores.csv correspond to s0, s1, etc. particle/mesh files
"""
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    print(f"Saved README to: {readme_path}")
    
    print("\nDone!")
    print(f"Generated {num_shapes} synthetic shapes in: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic limb bud shapes from a ShapeWorks SSM"
    )
    parser.add_argument(
        "model_dir",
        help="Path to the model directory containing the SSM"
    )
    parser.add_argument(
        "--num_shapes",
        type=int,
        default=50,
        help="Number of synthetic shapes to generate (default: 50)"
    )
    parser.add_argument(
        "--num_eigenvectors",
        type=int,
        default=2,
        help="Number of eigenvectors to use for variation (default: 2)"
    )
    parser.add_argument(
        "--z_score_limit",
        type=float,
        default=3.0,
        help="Maximum absolute Z-score for random sampling (default: 3.0)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (default: None)"
    )
    
    args = parser.parse_args()
    
    generate_synthetic_shapes(
        args.model_dir,
        num_shapes=args.num_shapes,
        num_eigenvectors=args.num_eigenvectors,
        z_score_limit=args.z_score_limit,
        seed=args.seed
    )


if __name__ == "__main__":
    main()