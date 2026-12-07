from enum import StrEnum

from .causal import DoKernelCausalArchitecture
from .cell import DoKernelCellArchitecture
from .convolution import DoKernelConvolutionArchitecture


class Architecture(StrEnum):
    """The names a model's settings may use."""

    CELL = "cell"
    CONVOLUTION = "convolution"
    CAUSAL = "causal"


ARCHITECTURES = {
    Architecture.CELL: DoKernelCellArchitecture,
    Architecture.CONVOLUTION: DoKernelConvolutionArchitecture,
    Architecture.CAUSAL: DoKernelCausalArchitecture,
}

__all__ = [
    "ARCHITECTURES",
    "Architecture",
    "DoKernelCausalArchitecture",
    "DoKernelCellArchitecture",
    "DoKernelConvolutionArchitecture",
]
