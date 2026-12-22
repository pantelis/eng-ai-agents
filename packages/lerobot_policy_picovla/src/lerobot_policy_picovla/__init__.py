"""PicoVLA-D and PicoVLA-C as LeRobot policies. Importing the package registers both types."""

from .configuration_picovla_c import PicoVLACConfig
from .configuration_picovla_d import PicoVLADConfig


__all__ = ["PicoVLACConfig", "PicoVLADConfig"]
