"""Processors of PicoVLA-C: batching and device placement, with no normalization."""

from __future__ import annotations

from typing import Any

import torch
from lerobot.processor import PolicyAction, PolicyProcessorPipeline, make_default_pre_post_processors

from .configuration_picovla_c import PicoVLACConfig


def make_picovla_c_pre_post_processors(
    config: PicoVLACConfig, dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]], PolicyProcessorPipeline[PolicyAction, PolicyAction]
]:
    """The pipelines before and after the policy. LeRobot finds this function by its name."""
    return make_default_pre_post_processors(config, dataset_stats)
