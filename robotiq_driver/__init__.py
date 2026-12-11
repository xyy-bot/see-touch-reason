"""UR motion and Robotiq gripper control."""

import time

import cv2
import numpy as np


def get_robot_pose_matrix(rtde_receive):
    tcp_pose = rtde_receive.getActualTCPPose()
    x, y, z, rx, ry, rz = tcp_pose
    # Convert the RTDE rotation vector to an end-effector-to-base transform.
    rotation_vector = np.array([rx, ry, rz], dtype=float)
    R, _ = cv2.Rodrigues(rotation_vector)
    pose_mat = np.eye(4)
    pose_mat[:3, :3] = R
    pose_mat[:3, 3] = [x, y, z]
    return pose_mat


class RobotRuntime:
    def __init__(self, robot_ip):
        self.robot_ip = robot_ip
        self.rtde_c = None
        self.rtde_r = None
        self.gripper = None

    def connect(self):
        from rtde_control import RTDEControlInterface
        from rtde_receive import RTDEReceiveInterface
        from .robotiq_gripper_control import RobotiqGripper

        self.rtde_c = RTDEControlInterface(self.robot_ip)
        self.rtde_r = RTDEReceiveInterface(self.robot_ip)
        self.gripper = RobotiqGripper(self.rtde_c)
        self.gripper.activate()
        self.gripper.set_force(0)
        self.gripper.set_speed(0)
        print("Robot and gripper connected.")
        time.sleep(2)
        return self

    def move_initial(self, joint_pos, speed=0.1, acceleration=0.1):
        self.rtde_c.moveJ(joint_pos, speed, acceleration, False)
        time.sleep(2)
        return self.rtde_r.getActualTCPPose()

    def move_above_object(self, initial_tcp_pose, object_coords, x_offset=0.0, y_offset=0.0):
        # Keep the initial height and orientation while moving to the detected XY.
        target_pose = initial_tcp_pose.copy()
        target_pose[0:2] = np.array(object_coords[0:2]).tolist()
        target_pose[0] += x_offset
        target_pose[1] += y_offset
        self.rtde_c.moveL(target_pose, 0.05, 0.05, False)
        time.sleep(1)
        return target_pose

    def move_to_grasp(self, target_pose, grasp_z):
        grasp_pose = target_pose.copy()
        grasp_pose[2] = grasp_z
        self.rtde_c.moveL(grasp_pose, 0.05, 0.05, False)
        return grasp_pose

    def open_gripper(self, sleep_s=2.0):
        self.gripper.open()
        time.sleep(sleep_s)

    def close_gripper(self, sleep_s=5.0):
        self.gripper.close()
        time.sleep(sleep_s)

    def return_from_grasp(self, grasp_pose, initial_tcp_pose):
        return_pose = grasp_pose.copy()
        return_pose[2] = initial_tcp_pose[2]
        self.rtde_c.moveL(return_pose, 0.05, 0.05, False)

    def disconnect(self):
        try:
            if self.rtde_c is not None:
                self.rtde_c.stopScript()
        except Exception:
            pass
