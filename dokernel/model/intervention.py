from torch import Tensor, nn

from .architectures import ARCHITECTURES
from .heads import HistogramHead
from .settings import ModelSettings


class InterventionModel(nn.Module):
    def __init__(self, max_features: int, settings: ModelSettings | None = None) -> None:
        super().__init__()
        settings = ModelSettings() if settings is None else settings
        self.settings = settings
        self.max_features = max_features
        self.architecture = ARCHITECTURES[settings.architecture](max_features, settings)
        self.head = HistogramHead(settings.width, settings.bins, settings.bound)

    # The head's geometry and readouts, so callers need not reach inside.
    @property
    def bins(self) -> int:
        return self.head.bins

    @property
    def bound(self) -> float:
        return self.head.bound

    @property
    def any_width(self) -> bool:
        return bool(self.architecture.any_width)

    @property
    def bin_width(self) -> float:
        return self.head.bin_width

    @property
    def centres(self) -> Tensor:
        return self.head.centres

    def log_density(self, logits: Tensor, y: Tensor) -> Tensor:
        return self.head.log_density(logits, y)

    def mean(self, logits: Tensor) -> Tensor:
        return self.head.mean(logits)

    def quantile(self, logits: Tensor, q: float) -> Tensor:
        return self.head.quantile(logits, q)

    def loss(self, logits: Tensor, y_scored: Tensor, asked: Tensor) -> Tensor:
        return self.head.loss(logits, y_scored, asked)

    def forward(
        self,
        x: Tensor,
        shown: Tensor,
        y: Tensor,
        asked: Tensor,
        shift: Tensor | None = None,
    ) -> Tensor:
        grid = self.architecture(x, shown, y, asked, shift)
        return self.head(grid[:, :, -1])  # the target cell of every row
