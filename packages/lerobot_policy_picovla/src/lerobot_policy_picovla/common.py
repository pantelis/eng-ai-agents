"""What the two policies share: the configuration of the backbone, the inputs and the loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim import AdamWConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_IMAGE


# the words of the ClawGrab instructions in the order of their ids; id 0 is the padding
VOCABULARY = ("<pad>", "block", "blue", "get", "grab", "green", "one", "pick", "red", "square", "the", "up")
IMAGE_SIZE = 64  # pixels; the networks have one position for each of the 64 patches of such an image


@dataclass
class PicoVLAConfig(PreTrainedConfig):
    """Configuration shared by PicoVLA-D and PicoVLA-C.

    Args:
        d: width of the tokens.
        layers: transformer layers.
        heads: attention heads.
        use_film: condition the convolutions on the instruction.
        image_size: side of the square image in pixels.
        text_length: words per instruction, padded.
        vocabulary: the words in the order of their ids; the first entry is the padding.
        max_step: largest claw move per step along each axis.
        optimizer_lr: learning rate of the training preset.
        optimizer_weight_decay: weight decay of the training preset.
    """

    d: int = 128
    layers: int = 3
    heads: int = 4
    use_film: bool = True
    image_size: int = IMAGE_SIZE
    text_length: int = 5
    vocabulary: list[str] = field(default_factory=lambda: list(VOCABULARY))
    max_step: float = 0.05
    optimizer_lr: float = 5e-4
    optimizer_weight_decay: float = 1e-4

    # images are already in [0, 1], and the policies map between tokens or chunks and claw actions themselves
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.image_size != IMAGE_SIZE:
            raise ValueError(
                f"{self.type} reads images of {IMAGE_SIZE} pixels a side, got image_size={self.image_size}"
            )
        if not self.input_features:
            shape = (3, self.image_size, self.image_size)
            self.input_features = {OBS_IMAGE: PolicyFeature(FeatureType.VISUAL, shape)}
        if not self.output_features:
            self.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (3,))}

    def validate_features(self) -> None:
        """Raise ValueError unless there is an image of the right size and an action (dx, dz, grip)."""
        image = self.image_features.get(OBS_IMAGE)
        expected = (3, self.image_size, self.image_size)
        if image is None or tuple(image.shape) != expected:
            raise ValueError(f"{self.type} needs {OBS_IMAGE} of shape {expected}, got {image}")
        if self.action_feature is None or tuple(self.action_feature.shape) != (3,):
            raise ValueError(f"{self.type} predicts an action of shape (3,), got {self.action_feature}")

    @property
    def observation_delta_indices(self) -> None:
        """Only the current observation is read."""
        return None

    @property
    def reward_delta_indices(self) -> None:
        """Rewards are not read."""
        return None

    def get_optimizer_preset(self) -> AdamWConfig:
        """AdamW with the learning rate and weight decay of the published policies."""
        return AdamWConfig(lr=self.optimizer_lr, weight_decay=self.optimizer_weight_decay)

    def get_scheduler_preset(self) -> None:
        """No schedule. The published policies used a one-cycle schedule, which LeRobot 0.7.1 does not offer."""
        return None


class PicoVLAPolicy(PreTrainedPolicy):
    """The inputs and the loading that both policies share. Subclasses set self.model."""

    # abstract for LeRobot, which asks every subclass for these two names; the subclasses replace them
    config_class = PicoVLAConfig
    name = "picovla"

    def __init__(self, config: PicoVLAConfig, **kwargs: Any) -> None:  # noqa: ARG002  LeRobot passes dataset statistics
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.word_id = {w: i for i, w in enumerate(config.vocabulary)}

    @classmethod
    def from_pretrained(cls, *args: Any, strict: bool = True, **kwargs: Any) -> PicoVLAPolicy:
        """Load a checkpoint. Missing or unknown weights are an error, where LeRobot's default only logs them."""
        return super().from_pretrained(*args, strict=strict, **kwargs)

    def get_optim_params(self) -> Any:
        """The parameters to train."""
        return self.parameters()

    def tokenize(self, instructions: list[str]) -> torch.Tensor:
        """Word ids of instructions.

        Args:
            instructions: B sentences, such as "grab the red square".

        Returns:
            (B, text_length) int64 ids on the CPU, padded with 0.
        """
        rows = []
        for sentence in instructions:
            words = sentence.lower().split()
            unknown = [w for w in words if self.word_id.get(w, 0) == 0]
            if unknown or not 0 < len(words) <= self.config.text_length:
                raise ValueError(
                    f"{self.name} cannot read the instruction {sentence!r}: it takes 1 to "
                    f"{self.config.text_length} words from {self.config.vocabulary[1:]}"
                )
            rows.append([self.word_id[w] for w in words] + [0] * (self.config.text_length - len(words)))
        return torch.tensor(rows, dtype=torch.long)

    def inputs(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """The images (B, 3, H, W) in [0, 1] and the word ids (B, text_length) of a LeRobot batch."""
        img = batch[OBS_IMAGE]
        return img, self.tokenize(batch["task"]).to(img.device)
