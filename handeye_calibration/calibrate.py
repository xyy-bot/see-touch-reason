"""Calibrate the RealSense camera mounted on the UR3e end effector."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import yaml

from paligemma2.config import load_config
from .calibration_utils import (
    create_chessboard_3d_points,
    estimate_chessboard_pose,
    find_chessboard_corners_bgr,
    handeye_calibration,
    matrix_to_R_t,
)

ROOT = Path(__file__).resolve().parents[1]


def save_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False)


def capture_views(directory, robot_ip, pattern, views):
    from rtde_receive import RTDEReceiveInterface

    from robotiq_driver import get_robot_pose_matrix
    from .camera_interface import RealSenseInterface

    directory.mkdir(parents=True)
    robot = RTDEReceiveInterface(robot_ip)
    try:
        camera = RealSenseInterface(width=640, height=480, fps=30)
        try:
            save_yaml(directory / "camera_intrinsics.yaml", {
                "camera": {
                    "intrinsic_matrix": camera.camera_matrix.tolist(),
                    "distortion_coeffs": camera.dist_coeffs.tolist(),
                }
            })
            with (directory / "poses.csv").open("x", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["capture_index"] + [
                    f"base_T_ee({r},{c})" for r in range(4) for c in range(4)
                ])
                for index in range(1, views + 1):
                    print(f"View {index}/{views}: jog the robot, then press Esc to capture or q to quit.")
                    while True:
                        image = camera.get_color_frame()
                        display = image.copy()
                        found, _ = find_chessboard_corners_bgr(display, pattern, draw=True)
                        cv2.imshow("Hand-eye calibration", display)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q"):
                            raise SystemExit("Capture stopped.")
                        if key == 27 and found:
                            break
                    # Save the robot pose with the corresponding checkerboard image.
                    base_from_ee = get_robot_pose_matrix(robot)
                    image_path = directory / f"capture_{index}.png"
                    if not cv2.imwrite(str(image_path), image):
                        raise OSError(f"Could not save {image_path}")
                    writer.writerow([index, *base_from_ee.ravel()])
                    file.flush()
        finally:
            camera.stop()
    finally:
        cv2.destroyAllWindows()
        robot.disconnect()


def load_intrinsics(path):
    with path.open(encoding="utf-8-sig") as file:
        data = yaml.safe_load(file)
    if "camera" in data:
        camera = data["camera"]
        return np.asarray(camera["intrinsic_matrix"]), np.asarray(camera["distortion_coeffs"])
    # Older captures store the same intrinsics in final_calibration.yaml.
    return (np.asarray(data["camera_matrix"]["data"]).reshape(3, 3),
            np.asarray(data["dist_coeffs"]["data"]).reshape(-1))


def solve_from_captures(directory, pattern, square_size, matrix, distortion):
    # Pair each end-effector pose in the base frame with a board pose in the camera frame.
    board = create_chessboard_3d_points(pattern, square_size)
    gripper_poses, board_poses = [], []
    with (directory / "poses.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file)
        next(rows)
        for index, *values in rows:
            image_path = directory / f"capture_{index}.png"
            image = cv2.imread(str(image_path))
            if image is None:
                raise OSError(f"Could not read {image_path}")
            found, corners = find_chessboard_corners_bgr(image, pattern)
            camera_from_board = (
                estimate_chessboard_pose(corners, board, matrix, distortion) if found else None
            )
            if camera_from_board is None:
                print(f"Skipping {image_path.name}: could not estimate the checkerboard pose.")
                continue
            base_from_ee = np.asarray(values, dtype=float).reshape(-1, 4)
            gripper_poses.append(matrix_to_R_t(base_from_ee))
            board_poses.append(matrix_to_R_t(camera_from_board))

    if len(gripper_poses) < 3:
        raise ValueError("Hand-eye calibration needs at least three views with detected corners.")
    gripper_rotations, gripper_translations = zip(*gripper_poses)
    board_rotations, board_translations = zip(*board_poses)
    rotation, translation = handeye_calibration(
        gripper_rotations, gripper_translations, board_rotations, board_translations,
    )
    print(f"Calibrated from {len(gripper_poses)} views.")
    # OpenCV returns the transform from camera coordinates to the end effector.
    return rotation, translation.ravel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=ROOT / "configs/robot.json")
    parser.add_argument("--capture-dir", type=Path, default=ROOT / "runs/hand_eye_captures")
    parser.add_argument("--from-captures", type=Path, help="Reuse a folder of images and poses.csv")
    parser.add_argument("--intrinsics", type=Path, help="Camera YAML for an existing capture set")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/hand_eye.yaml")
    parser.add_argument("--pattern", type=int, nargs=2, default=(12, 9), metavar=("COLS", "ROWS"))
    parser.add_argument("--square-size", type=float, default=0.015, help="Checkerboard square size in meters")
    parser.add_argument("--views", type=int, default=10)
    args = parser.parse_args()
    if args.intrinsics and not args.from_captures:
        parser.error("--intrinsics is for offline calibration with --from-captures.")
    if min(args.pattern) < 2 or args.square_size <= 0 or args.views < 3:
        parser.error("Use a checkerboard of at least 2 × 2 inner corners, a positive square size and at least three views.")

    pattern = tuple(args.pattern)
    directory = args.from_captures or args.capture_dir
    if args.from_captures is None:
        site = load_config(args.site)
        capture_views(directory, site["robot_ip"], pattern, args.views)

    matrix, distortion = load_intrinsics(args.intrinsics or directory / "camera_intrinsics.yaml")
    rotation, translation = solve_from_captures(directory, pattern, args.square_size, matrix, distortion)
    save_yaml(args.output, {
        "camera": {
            "intrinsic_matrix": matrix.tolist(),
            "distortion_coeffs": distortion.ravel().tolist(),
        },
        "extrinsic": {
            "rotation_matrix": rotation.tolist(),
            "translation_vector": translation.tolist(),
        },
    })
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
