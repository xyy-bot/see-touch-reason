from pathlib import Path

import numpy as np
import yaml

def load_camera_params(config_path=Path(__file__).with_name("hand_eye.yaml")):
    """Load camera calibration parameters from YAML file."""
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    intrinsic_matrix = np.array(config["camera"]["intrinsic_matrix"])
    distortion_coeffs = np.array(config["camera"]["distortion_coeffs"])

    rotation_matrix = np.array(config["extrinsic"]["rotation_matrix"])
    translation_vector = np.array(config["extrinsic"]["translation_vector"]).reshape(3, 1)

    # The stored extrinsics map camera coordinates into the end-effector frame.
    T_cam_matrix = np.eye(4)
    T_cam_matrix[:3, :3] = rotation_matrix
    T_cam_matrix[:3, 3] = translation_vector.flatten()

    return intrinsic_matrix, distortion_coeffs, T_cam_matrix

def pixel_to_camera(pixel_coords, depth, intrinsic_matrix):
    """Convert 2D pixel coordinates + depth to 3D camera frame coordinates."""
    u, v = pixel_coords
    fx, fy = intrinsic_matrix[0, 0], intrinsic_matrix[1, 1]
    cx, cy = intrinsic_matrix[0, 2], intrinsic_matrix[1, 2]

    # Compute 3D coordinates in the camera frame
    X = (u - cx) * depth / fx
    Y = (v - cy) * depth / fy
    Z = depth

    return np.array([X, Y, Z, 1])  # Homogeneous coordinates

def transform_to_robot_frame(pixel_coords, depth, baseTee_matrix, config_path):
    """Convert pixel coordinates to robot base frame using depth data."""
    intrinsic_matrix, _, T_cam_matrix = load_camera_params(config_path)

    # Convert to camera coordinates
    cam_coords = pixel_to_camera(pixel_coords, depth, intrinsic_matrix)

    # Transform to end-effector frame
    ee_coords = np.dot(T_cam_matrix, cam_coords)

    # Transform to robot base frame using real-time baseTee
    base_coords = np.dot(baseTee_matrix, ee_coords)

    return base_coords[:3]  # Return only X, Y, Z (ignore homogeneous component)


def get_coord_of_object(bbox_xywh, base2ee_matrix, object_depth_m, config_path):
    # Back-project the box center at the depth set for this robot setup.
    x_min, y_min, width, height = bbox_xywh
    x_center = x_min + width / 2.0
    y_center = y_min + height / 2.0
    object_coords = transform_to_robot_frame(
        (x_center, y_center),
        object_depth_m,
        base2ee_matrix,
        str(config_path),
    )
    return object_coords
