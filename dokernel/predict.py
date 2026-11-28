from __future__ import annotations

import torch
from torch import Tensor


def device_for(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, x: Tensor, shown: Tensor, y: Tensor, asked: Tensor, shift: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    device = next(model.parameters()).device
    logits = model(x.to(device), shown.to(device), y.to(device), asked.unsqueeze(0).to(device), None if shift is None else shift.to(device))
    mask = asked.to(device)
    return (
        model.mean(logits)[0][mask].cpu(),
        model.log_density(logits, y.to(device))[0][mask].cpu(),
        logits[0][mask].softmax(dim=-1).cpu(),
    )


@torch.no_grad()
def answers(model, x: Tensor, shown: Tensor, y: Tensor, asked: Tensor, shifts: Tensor, batch_size: int = 4, histograms: bool = False):
    device = next(model.parameters()).device
    x, shown, y, mask = x.to(device), shown.to(device), y.to(device), asked.to(device)
    rows, masses = [], []
    for start in range(0, len(shifts), max(1, batch_size)):
        chunk = shifts[start : start + max(1, batch_size)].to(device)
        k = len(chunk)
        logits = model(x.expand(k, -1, -1), shown.expand(k, -1), y.expand(k, -1), mask.unsqueeze(0).expand(k, -1), chunk)
        rows.append(model.mean(logits)[:, mask].cpu())
        if histograms:
            masses.append(logits[:, mask].softmax(dim=-1).cpu())
    return (torch.cat(rows), torch.cat(masses)) if histograms else torch.cat(rows)


def means(model, x: Tensor, shown: Tensor, y: Tensor, asked: Tensor, shifts: Tensor, batch_size: int = 4) -> Tensor:
    return answers(model, x, shown, y, asked, shifts, batch_size).mean(dim=1)


def outside(histograms: Tensor, centres: Tensor, bin_width: float, low: float, high: float) -> Tensor:
    lower = centres - bin_width / 2
    below = ((low - lower) / bin_width).clamp(0.0, 1.0)
    above = ((lower + bin_width - high) / bin_width).clamp(0.0, 1.0)
    return histograms @ (below + above).clamp(max=1.0)
