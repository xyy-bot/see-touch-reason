"""Force preprocessing and VQ-VAE deformation classification."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .models.vqvae import VQVAEClassifier


DEFORMATION_LABELS = {
    0: "irregular deformation",
    1: "minimal deformation",
    2: "slight deformation",
    3: "uniform deformation",
}


@dataclass
class ForceResult:
    deformation_pattern: str
    class_id: Optional[int]
    class_probs: Optional[List[float]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def clip_force_data_list(
    force_list,
    force_threshold=2.0,
    pre_offset=2,
    clip_length=1200,
    scale_factor=100.0,
):
    """Clip force data around the first threshold-crossing point."""
    index_found = None
    for idx, item in enumerate(force_list):
        t, f = item
        if f > force_threshold:
            index_found = idx
            break
    if index_found is None:
        return None

    # Keep a few samples before contact and take a fixed-length window from there.
    start_idx = max(0, index_found - pre_offset)
    end_idx = start_idx + clip_length
    clipped_segment = force_list[start_idx:end_idx]

    if len(force_list) > 1:
        sampling_interval = force_list[1][0] - force_list[0][0]
    else:
        sampling_interval = 0.001

    # Rebase time to the start of the window and scale the force channel for the GRU.
    clipped_list = [(i * sampling_interval, f / scale_factor) for i, (_, f) in enumerate(clipped_segment)]
    data_array = np.array(clipped_list, dtype=np.float32)
    return torch.tensor(data_array, dtype=torch.float32)


class ForcePatternClassifier:
    def __init__(self, checkpoint_path, device, deformation_mapping):
        self.checkpoint_path = str(checkpoint_path)
        self.device = device
        self.deformation_mapping = deformation_mapping
        self.model = None

    def load(self):
        print("Loading VQ-VAE from {}".format(self.checkpoint_path))
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        self.model = VQVAEClassifier()
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()
        return self

    def classify(self, force_tensor):
        # A trace without detected contact has no deformation prediction.
        if force_tensor is None:
            return ForceResult(
                deformation_pattern="unknown deformation",
                class_id=None,
                class_probs=None,
            )
        sample = force_tensor.unsqueeze(0).to(self.device)
        lengths = torch.tensor([sample.shape[1]])
        with torch.inference_mode():
            scores, _, _ = self.model(sample, lengths, reconstruct=False)
            probabilities = scores.softmax(dim=-1)[0].cpu()
        class_id = int(probabilities.argmax())
        deformation = self.deformation_mapping.get(class_id, "unknown deformation")
        return ForceResult(
            deformation_pattern=deformation,
            class_id=class_id,
            class_probs=probabilities.tolist(),
        )
