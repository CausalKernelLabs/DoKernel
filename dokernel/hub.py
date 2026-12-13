from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .model import InterventionModel, ModelSettings
from .preprocessing import contract

# TODO: Make this configurable.
DEFAULT_REPO = "Causal-Kernel-Labs/DoKernel-v2.1"
WEIGHTS = "model.safetensors"
CONFIG = "config.json"
FORMAT = "dokernel"
KIND = "intervention"


def describe(model: InterventionModel, model_version: str) -> dict[str, Any]:
    return {
        "format": FORMAT,
        "kind": KIND,
        "model_version": model_version,
        "max_features": model.max_features,
        "model": model.settings.to_mapping(),
        "preprocessing_version": contract.VERSION,
        "preprocessing": contract.describe(),
    }


def save(model: InterventionModel, folder: str | Path, *, model_version: str) -> Path:
    from safetensors.torch import save_file

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}, str(folder / WEIGHTS))
    (folder / CONFIG).write_text(json.dumps(describe(model, model_version), indent=1) + "\n")
    return folder


def read_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text())
    if config.get("format") != FORMAT:
        raise ValueError(f"{path} is not a DoKernel release config (format {config.get('format')!r})")
    if config.get("kind") != KIND:
        raise ValueError(f"{path} holds a {config.get('kind')!r} model; this package loads {KIND!r} models")
    found = config.get("preprocessing_version")
    if found != contract.VERSION:
        raise ValueError(
            f"{path} was made for preprocessing contract version {found}, and this package implements version "
            f"{contract.VERSION}: the weights would read tables prepared differently from how they were trained. "
            "Install the package version that matches the weights, or load weights that match the package."
        )
    return config


def _download(repo: str, revision: str | None) -> Path:
    from huggingface_hub import hf_hub_download

    paths = [hf_hub_download(repo_id=repo, filename=name, revision=revision) for name in (CONFIG, WEIGHTS)]
    return Path(paths[0]).parent


def locate(source: str | Path | None = None, *, revision: str | None = None) -> Path:
    source = DEFAULT_REPO if source is None else source
    return Path(source) if Path(source).is_dir() else _download(str(source), revision)


def load(source: str | Path | None = None, *, revision: str | None = None) -> InterventionModel:
    from safetensors.torch import load_file

    folder = locate(source, revision=revision)
    config = read_config(folder / CONFIG)
    model = InterventionModel(int(config["max_features"]), ModelSettings.from_mapping(config["model"]))
    model.load_state_dict(load_file(str(folder / WEIGHTS)))
    return model.eval()
