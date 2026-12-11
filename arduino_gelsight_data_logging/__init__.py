"""Record the GelSight image and force trace during a grasp."""

import time

import cv2
from PIL import Image


class TouchAcquisition:
    def __init__(
        self,
        arduino_port,
        arduino_baud_rate,
        arduino_sampling_interval,
        gelsight_source,
        gelsight_sampling_interval,
    ):
        self.arduino_port = arduino_port
        self.arduino_baud_rate = arduino_baud_rate
        self.arduino_sampling_interval = arduino_sampling_interval
        self.gelsight_source = gelsight_source
        self.gelsight_sampling_interval = gelsight_sampling_interval

    def acquire(self, force_log_dir, tactile_log_dir, experiment_name, close_gripper, pre_grasp_wait=2.0):
        from .arduino_gelsight_data_logger_revised import (
            ArduinoReader,
            GelSightReader,
        )

        experiment_start_time = time.time()
        arduino_reader = ArduinoReader(
            serial_port=self.arduino_port,
            baud_rate=self.arduino_baud_rate,
            log_dir=str(force_log_dir),
            experiment_name=experiment_name,
            sampling_interval=self.arduino_sampling_interval,
        )
        arduino_reader.experiment_start_time = experiment_start_time

        gelsight_reader = GelSightReader(
            video_source=self.gelsight_source,
            log_dir=str(tactile_log_dir),
            experiment_name=experiment_name,
            sampling_interval=self.gelsight_sampling_interval,
        )
        gelsight_reader.experiment_start_time = experiment_start_time

        arduino_reader.start()
        gelsight_reader.start()
        try:
            # Record a short baseline before closing the gripper.
            time.sleep(pre_grasp_wait)
            close_gripper()
        finally:
            arduino_reader.stop()
            gelsight_reader.stop()

        force_data = arduino_reader.data
        if gelsight_reader.last_frame is None:
            raise RuntimeError("No GelSight frame captured.")
        # Use the final frame of the grasp as the still image for reasoning.
        tactile_image_rgb = cv2.cvtColor(gelsight_reader.last_frame, cv2.COLOR_BGR2RGB)
        tactile_image = Image.fromarray(tactile_image_rgb)
        return force_data, tactile_image
