from enum import StrEnum

from .cell import DoKernelCellArchitecture
from .convolution import DoKernelConvolutionArchitecture


class Architecture(StrEnum):
    """The names a model's settings may use."""

    CELL = "cell"
    CONVOLUTION = "convolution"


ARCHITECTURES = {
    Architecture.CELL: DoKernelCellArchitecture,
    Architecture.CONVOLUTION: DoKernelConvolutionArchitecture,
}

__all__ = [
    "ARCHITECTURES",
    "Architecture",
    "DoKernelCellArchitecture",
    "DoKernelConvolutionArchitecture",
]
