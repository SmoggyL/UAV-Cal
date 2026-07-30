import numpy as np
import os
import bpy

def qvec2rotmat(qvec):
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]])


def parse_render_image_list(path):
    images = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip('\n')
            if len(line) == 0 or line[0] == '#':
                continue
            data_line = line.split(' ')
            name = (data_line[0].split('/')[-1]).split('.')[0]
            w, h, fx, fy, cx, cy = list(map(float, data_line[2:8]))[:]
            images[name] = [w, h, fx, fy, cx, cy]
    return images


def parse_pose_list(path, origin_coord):
    poses = {}
    with open(path, 'r') as f:
        for data_line in f.read().rstrip().split('\n'):
            data = data_line.split()
            name = (data[0].split('/')[-1]).split('.')[0]
            x, y, z = data[5], data[6], data[7]
            q, t = np.split(np.array(data[1:], float), [4])

            R = np.asmatrix(qvec2rotmat(q)).transpose()

            T = np.identity(4)
            T[0:3, 0:3] = R

            if origin_coord is not None:
                origin_coord = np.array(origin_coord)
                T[0:3, 3] = [float(x), float(y), float(z)]
                T[0:3, 3] -= origin_coord

            transf = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1.]])
            T = T @ transf
            poses[name] = T

    assert len(poses) > 0
    return poses

def add_camera(xyz=(0, 0, 0),
               rot_vec_degree=(0, 0, 0),
               name=None,
               proj_model='PERSP',
               f=35,
               sensor_fit='HORIZONTAL',
               sensor_width=32,
               sensor_height=18,
               clip_start=0.1,
               clip_end=10000):
    bpy.ops.object.camera_add(location=xyz, rotation=rot_vec_degree)
    cam = bpy.context.active_object

    if name is not None:
        cam.name = name
    cam.data.type = proj_model
    cam.data.lens = f
    cam.data.sensor_fit = sensor_fit
    cam.data.sensor_width = sensor_width
    cam.data.sensor_height = sensor_height
    cam.data.clip_start = clip_start
    cam.data.clip_end = clip_end
    return cam