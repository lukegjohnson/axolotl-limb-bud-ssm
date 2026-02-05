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
    nmMS = outputDir + 'meanshape_world.particles'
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