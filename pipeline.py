"""Collect a See–Touch–Reason robot trial or replay a recorded one."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from paligemma2.config import load_config, load_model_settings

ROOT = Path(__file__).resolve().parent


def load_models(settings):
    from vqvae_for_force import DEFORMATION_LABELS, ForcePatternClassifier
    from paligemma2.reasoning import TactileReasoner
    from paligemma2.vision import VisualPriorParser

    from paligemma2.config import CANDIDATE_CLASSES
    from paligemma2.model import load_generator

    # Visual parsing and tactile reasoning share a single loaded adapter.
    vlm = load_generator(settings)
    visual_parser = VisualPriorParser(
        generator=vlm,
        candidate_classes=CANDIDATE_CLASSES,
        loc_order=settings["location_token_order"],
        loc_scale=settings["location_scale"],
        max_new_tokens=settings["vision_tokens"],
    )
    force_classifier = ForcePatternClassifier(
        settings["force_checkpoint"], vlm.device, DEFORMATION_LABELS,
    ).load()
    reasoner = TactileReasoner(vlm, max_new_tokens=settings["reasoning_tokens"])
    return visual_parser, force_classifier, reasoner


def save_results(path, results):
    with path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)


def run_robot(settings, site_path, output):
    from transformers import set_seed

    from arduino_gelsight_data_logging import TouchAcquisition
    from handeye_calibration.camera_interface import capture_realsense_image
    from handeye_calibration.coordinate_transformation import get_coord_of_object
    from paligemma2.vision import annotate_visual_priors
    from robotiq_driver import RobotRuntime, get_robot_pose_matrix
    from vqvae_for_force import clip_force_data_list

    set_seed(0)
    site = load_config(site_path)
    hand_eye = (site_path.parent / site["hand_eye_config"]).resolve()
    trial = datetime.now().strftime("trial_%Y%m%d_%H%M%S_%f")
    result_path = output / f"{trial}.json"
    rgb_dir = output / "rgb_data"
    force_dir = output / "force_data" / trial
    tactile_dir = output / "tactile_data" / trial
    for directory in (rgb_dir, force_dir, tactile_dir):
        directory.mkdir(parents=True, exist_ok=True)

    visual_parser, force_classifier, reasoner = load_models(settings)
    touch = TouchAcquisition(
        arduino_port=site["arduino_port"],
        arduino_baud_rate=site["arduino_baud_rate"],
        arduino_sampling_interval=site["arduino_sampling_interval"],
        gelsight_source=site["gelsight_source"],
        gelsight_sampling_interval=site["gelsight_sampling_interval"],
    )
    robot = RobotRuntime(site["robot_ip"]).connect()
    results = {"experiment_name": trial, "visual_parser": {}, "detections": []}

    try:
        # See: take one RGB image from the initial pose.
        initial_pose = robot.move_initial(site["initial_joint_pos"])
        base_from_ee = get_robot_pose_matrix(robot.rtde_r)
        rgb = capture_realsense_image()
        priors, prompt, raw_output = visual_parser.run(rgb)

        rgb_path = rgb_dir / f"{trial}_rgb.jpg"
        boxes_path = rgb_dir / f"{trial}_visual_priors.jpg"
        rgb.save(rgb_path)
        annotate_visual_priors(rgb, priors).save(boxes_path)
        results["visual_parser"] = {
            "prompt": prompt,
            "raw_output": raw_output,
            "rgb_path": str(rgb_path),
            "annotated_rgb_path": str(boxes_path),
            "num_objects": len(priors),
        }
        print(raw_output)
        if not priors:
            print("No objects found.")
            return

        for index, prior in enumerate(priors):
            # Use the camera pose at the time of the RGB capture for every detection.
            xyz = get_coord_of_object(prior.bbox_xywh, base_from_ee, site["object_depth_m"], hand_eye)
            prior.robot_coord = xyz.tolist()
            print(f"Grasping {prior.object_class} at {prior.robot_coord}")
            above = robot.move_above_object(
                initial_pose, xyz, site["approach_x_offset"], site["approach_y_offset"],
            )
            grasp_pose = robot.move_to_grasp(above, site["grasp_z"])
            name = f"{prior.object_class.replace(' ', '_')}_{index}"
            # Start both contact sensors before the gripper closes.
            force_data, tactile = touch.acquire(force_dir, tactile_dir, name, robot.close_gripper)
            tactile_path = tactile_dir / f"{name}_last_frame.jpg"
            tactile.save(tactile_path)

            # Reason: classify the force trace, then predict the object state.
            force_input = clip_force_data_list(force_data, **settings["force_preprocessing"])
            force = force_classifier.classify(force_input)
            answer, action = reasoner.run(tactile, prior, force.deformation_pattern)
            print(f"{force.deformation_pattern}\n{answer.raw_answer}\nSuggested action: {action}")

            # Log the suggested action. The trial always releases the object in place.
            robot.open_gripper()
            results["detections"].append({
                "object_index": index,
                "visual_prior": prior.to_dict(),
                "force_result": force.to_dict(),
                "reasoning": answer.to_dict(),
                "action": action,
                "tactile_image_path": str(tactile_path),
            })
            save_results(result_path, results)
            robot.return_from_grasp(grasp_pose, initial_pose)

        robot.rtde_c.moveL(initial_pose, 0.05, 0.05, False)
        print(f"Saved {result_path}")
    finally:
        robot.disconnect()
        save_results(result_path, results)


def read_force_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.reader(file)
        next(rows)  # Time (s), ForceReading
        return [(float(row[0]), float(row[1])) for row in rows if row]


def read_sample(row, manifest):
    from PIL import Image

    directory = manifest.parent
    with Image.open(directory / row["rgb"]) as image:
        rgb = image.convert("RGB")
    with Image.open(directory / row["tactile"]) as image:
        tactile = image.convert("RGB")
    force = read_force_csv(directory / row["force_csv"])
    return rgb, tactile, force


def select_target(priors, row):
    """Match the recorded contact location, without supplying its class/state."""
    if not priors:
        return None
    if "target_bbox_xyxy" not in row:
        index = int(row.get("target_index", 0))
        return index if 0 <= index < len(priors) else None
    target = row["target_bbox_xyxy"]

    def iou(box):
        width = max(0., min(box[2], target[2]) - max(box[0], target[0]))
        height = max(0., min(box[3], target[3]) - max(box[1], target[1]))
        intersection = width * height
        union = ((box[2] - box[0]) * (box[3] - box[1]) +
                 (target[2] - target[0]) * (target[3] - target[1]) - intersection)
        return intersection / union if union > 0 else 0.

    scores = [iou(prior.bbox_xyxy) for prior in priors]
    index = max(range(len(scores)), key=scores.__getitem__)
    # An overlapping box is enough to match the recorded contact.
    return index if scores[index] > 0 else None


def replay(manifest, settings, output):
    from vqvae_for_force import clip_force_data_list

    with manifest.open(encoding="utf-8-sig") as file:
        rows = [json.loads(line) for line in file if line.strip()]

    visual_parser, force_classifier, reasoner = load_models(settings)
    output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with output.open("w", encoding="utf-8") as file:
        for row in rows:
            rgb_image, tactile_image, force_data = read_sample(row, manifest)
            priors, prompt, raw_output = visual_parser.run(rgb_image)
            # Associate the recorded grasp with a fresh RGB detection.
            index = select_target(priors, row)
            record = {
                "sample_id": row["sample_id"],
                "visual_prompt": prompt,
                "visual_output": raw_output,
            }
            if index is None:
                record["status"] = "no_detection_overlapping_recorded_contact"
                failures += 1
                print(f"{row['sample_id']}: no RGB box matched the recorded contact")
            else:
                prior = priors[index]
                force_input = clip_force_data_list(force_data, **settings["force_preprocessing"])
                force = force_classifier.classify(force_input)
                reason, action = reasoner.run(tactile_image, prior, force.deformation_pattern)
                record.update(
                    status="ok", visual_prior=prior.to_dict(), force=force.to_dict(),
                    reasoning=reason.to_dict(), suggested_action=action,
                )
                print(f"{row['sample_id']}: {reason.raw_answer}")
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} observations ({failures} unmatched) to {output}")
    if failures == len(rows):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", action="store_true", help="Connect to the robot and execute the grasp")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pipeline.json")
    parser.add_argument("--site", type=Path, default=ROOT / "configs/robot.json")
    parser.add_argument("--manifest", type=Path, help="Use a different replay sample")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--base-model")
    parser.add_argument("--force-checkpoint", type=Path)
    parser.add_argument("--device")
    args = parser.parse_args()
    settings = load_model_settings(args.config, args.adapter, args.base_model, args.force_checkpoint, args.device)

    if args.robot:
        run_robot(settings, args.site, args.output_dir / "robot")
    else:
        manifest = args.manifest or ROOT / "test_result/replay.jsonl"
        replay(manifest, settings, args.output_dir / "replay/predictions.jsonl")


if __name__ == "__main__":
    main()
