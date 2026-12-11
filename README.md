# See–Touch–Reason

See–Touch–Reason uses RGB to locate and describe the object before the grasp. After contact, a VQ-VAE classifies the force trace into one of four deformation classes. PaliGemma2 then uses the visual description, the GelSight image and the deformation label to predict the object state. We use the same fine-tuned PaliGemma2 adapter for RGB and tactile QA.

`pipeline.py` collects or replays robot trials. The live sequence is in `run_robot()`. Training data, checkpoints and evaluations are in [paligemma2/](paligemma2/) and [vqvae_for_force/](vqvae_for_force/). The camera, contact sensors and gripper use [handeye_calibration/](handeye_calibration/), [arduino_gelsight_data_logging/](arduino_gelsight_data_logging/) and [robotiq_driver/](robotiq_driver/).

## Replay the water-bottle trial

Use Python 3.10–3.12 with CUDA-enabled PyTorch. The two contacts in the sample are from a full bottle and an empty bottle.

```bash
python -m pip install -r requirements.txt
python pipeline.py
```

Log in to Hugging Face with access to the base model, or pass `--base-model /path/to/paligemma2` to use a local copy. The script loads the recordings from [test_result/](test_result/) and saves the predictions to `runs/replay/predictions.jsonl`. [Checkpoint paths](configs/pipeline.json) · [PaliGemma2 base model](https://huggingface.co/google/paligemma2-3b-pt-224)

## Training

```bash
python -m paligemma2.train --mode TOF_FULL
python -m vqvae_for_force.train
```

PaliGemma2 mixes RGB visual parsing and tactile QA in each run. Choose `T_D`, `T_DC`, `TO_D`, `TO_DC`, `TOF_DC` or `TOF_FULL` with `--mode`. New adapters go under `paligemma2/checkpoints/trained/`. [Training settings](paligemma2/train_config.json) · [OD and VQA dataset](paligemma2/dataset/README.md)

The force script saves the VQ-VAE to `vqvae_for_force/checkpoints/trained/last_checkpoint.pth`. To use it in the demo, pass that path with `--force-checkpoint`. [Force dataset](vqvae_for_force/dataset/README.md)

## Evaluation

The reasoning validation set supplies the visual and deformation cues in the prompt. The water-bottle replay gets those cues from its RGB image and force trace.

```bash
python -m paligemma2.eval.eval_od
python -m paligemma2.eval.eval_vqa --mode TOF_FULL
python -m vqvae_for_force.eval.eval_force
```

The VQA evaluator selects the supplied adapter for the chosen mode. Use `--adapter` to evaluate one you trained. Saved results are in each model's `eval/results/`, and new evaluations write to a `latest/` subdirectory by default. [PaliGemma2 results](paligemma2/eval/results/) · [VQ-VAE results](vqvae_for_force/eval/results/)

The TVF and TOFc runs have their own train and evaluation scripts, input manifests and results. [TVF and TOFc](paligemma2/TVF_TOFc/)

## Lab robot

Run this on the robot workstation. The defaults are for our UR3e with a Robotiq 2F-85, RealSense, GelSight Mini and Arduino/FSR. Use `--site` with your own setup file if the robot or sensors differ. [Robot settings](configs/robot.json) · [Hand–eye calibration](handeye_calibration/hand_eye.yaml)

The Arduino Mega needs its FSR firmware already flashed. The Python logger reads one numeric sample per line at 115200 baud. [Serial logger](arduino_gelsight_data_logging/arduino_gelsight_data_logger_revised.py)

```bash
python pipeline.py --robot
```

`--robot` moves the robot. The demo logs the suggested action and releases each object at the grasp location.

### Recalibrate the camera

Keep the checkerboard fixed and jog the robot between captures so the camera sees the board from different angles. The lab board has 12 × 9 inner corners and 15 mm squares. Press Esc in the preview to save a view.

```bash
python -m handeye_calibration.calibrate
```

The script saves the images and robot poses in `runs/hand_eye_captures/` and writes `runs/hand_eye.yaml`. To use the result with `configs/robot.json`, set `hand_eye_config` to `../runs/hand_eye.yaml`.

To recompute from saved images and `poses.csv`, pass `--from-captures` with that directory. For older captures, also pass `--intrinsics` with their `final_calibration.yaml`.
