"""Parameter-matched deterministic autoencoders for MNIST and ETTh1.

The architecture axis is MLP / CNN / Transformer. Every decoder consumes only
one latent vector and has the same architecture within a dataset/dimension.
No pretrained weights, torchvision dependency, or inference-time input bypass
is used. Set torch.manual_seed before construction to reproduce initialization.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


INPUT_SHAPES = {"mnist": (1, 28, 28), "etth1": (96, 7)}
OUTPUT_DIMENSIONS = {"mnist": 784, "etth1": 672}
ARCHITECTURE_LABELS = {"mlp": "A_MLP", "cnn": "B_CNN", "transformer": "C_Transformer"}


def _check_latent_dim(latent_dim: int) -> None:
    if isinstance(latent_dim, bool) or not isinstance(latent_dim, int) or latent_dim < 1:
        raise ValueError("latent_dim must be a positive integer")


def _check_input(x: Tensor, dataset: str) -> None:
    expected = INPUT_SHAPES[dataset]
    if x.ndim != len(expected) + 1 or tuple(x.shape[1:]) != expected:
        raise ValueError(f"{dataset} input must have shape [N, {', '.join(map(str, expected))}]; got {tuple(x.shape)}")


class MLPEncoder(nn.Module):
    """Flattened, fully connected encoder with fixed parameter-matched widths."""

    def __init__(self, dataset: str, latent_dim: int) -> None:
        super().__init__()
        self.dataset = dataset
        widths = [84, 64] if dataset == "mnist" else [96, 64]
        self.network = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(OUTPUT_DIMENSIONS[dataset], widths[0]),
            nn.ReLU(),
            nn.Linear(widths[0], widths[1]),
            nn.ReLU(),
            nn.Linear(widths[1], latent_dim),
        )
        self.config: dict[str, Any] = {
            "kind": "mlp", "hidden_widths": widths,
            "hidden_activation": "relu", "latent_activation": "linear",
        }

    def forward(self, x: Tensor) -> Tensor:
        _check_input(x, self.dataset)
        return self.network(x)


class CNNEncoder(nn.Module):
    """Conv2D for images or Conv1D along time, followed by one vector code."""

    def __init__(self, dataset: str, latent_dim: int) -> None:
        super().__init__()
        self.dataset = dataset
        channels = [16, 32, 32]
        if dataset == "mnist":
            self.convolutions = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            )
            flattened, hidden, kernel, padding = 32 * 4 * 4, 112, 3, 1
        else:
            self.convolutions = nn.Sequential(
                nn.Conv1d(7, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
                nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),
                nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            )
            flattened, hidden, kernel, padding = 32 * 12, 160, 5, 2
        self.projection = nn.Sequential(
            nn.Flatten(start_dim=1), nn.Linear(flattened, hidden), nn.ReLU(),
            nn.Linear(hidden, latent_dim),
        )
        self.config: dict[str, Any] = {
            "kind": "conv2d" if dataset == "mnist" else "conv1d",
            "channels": channels, "kernel_size": kernel, "stride": 2,
            "padding": padding, "flattened_feature_dimension": flattened,
            "projection_hidden_width": hidden, "hidden_activation": "relu",
            "latent_activation": "linear", "normalization": "none",
        }

    def forward(self, x: Tensor) -> Tensor:
        _check_input(x, self.dataset)
        if self.dataset == "etth1":
            x = x.transpose(1, 2)  # [N, time, channels] -> [N, channels, time]
        return self.projection(self.convolutions(x))


class TransformerEncoder(nn.Module):
    """The small patch encoder specified in MODEL_COMPARISON.md.

    Its tokens cover only the supplied observed input. Full attention within
    an observed history is permitted; this module never accepts future targets.
    Fixed shapes require no padding. Position embeddings precede two pre-LN
    blocks; final LayerNorm and mean pooling precede the latent projection.
    """

    def __init__(self, dataset: str, latent_dim: int) -> None:
        super().__init__()
        self.dataset = dataset
        self.token_count = 49 if dataset == "mnist" else 16
        self.patch_dimension = 16 if dataset == "mnist" else 42
        self.patch_projection = nn.Linear(self.patch_dimension, 64)
        self.position_embeddings = nn.Parameter(torch.empty(1, self.token_count, 64))
        nn.init.trunc_normal_(self.position_embeddings, std=0.02)
        # Construct layers independently: avoid cloned, identically initialized
        # layers from a TransformerEncoder prototype.
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=64, nhead=4, dim_feedforward=128, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
                layer_norm_eps=1e-5,
            )
            for _ in range(2)
        ])
        self.final_norm = nn.LayerNorm(64, eps=1e-5)
        self.latent_projection = nn.Linear(64, latent_dim)
        self.config: dict[str, Any] = {
            "kind": "patch_transformer", "patch_shape": [4, 4] if dataset == "mnist" else [6, 7],
            "token_count": self.token_count, "patch_dimension": self.patch_dimension,
            "embedding_width": 64, "layers": 2, "heads": 4, "feedforward_width": 128,
            "activation": "gelu", "dropout": 0.0, "pre_layer_norm": True,
            "final_layer_norm": True, "position_embeddings": "learned",
            "position_initialization": "truncated_normal_std_0.02",
            "pooling": "mean", "class_token": False, "attention": "bidirectional_observed_input_only",
            "latent_activation": "linear",
        }

    def patchify(self, x: Tensor) -> Tensor:
        """Return chronological ETTh1 patches or row-major MNIST patches."""
        _check_input(x, self.dataset)
        if self.dataset == "mnist":
            # [N, C, grid_row, grid_col, patch_row, patch_col]
            patches = x.unfold(2, 4, 4).unfold(3, 4, 4)
            return patches.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], 49, 16)
        return x.reshape(x.shape[0], 16, 42)

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.patch_projection(self.patchify(x)) + self.position_embeddings
        for block in self.blocks:
            tokens = block(tokens)
        pooled = self.final_norm(tokens).mean(dim=1)
        return self.latent_projection(pooled)


class LatentOnlyDecoder(nn.Module):
    """Common d -> 128 ReLU -> D decoder; no access to encoder activations."""

    def __init__(self, dataset: str, latent_dim: int) -> None:
        super().__init__()
        self.output_shape = INPUT_SHAPES[dataset]
        self.latent_dim = latent_dim
        layers: list[nn.Module] = [
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, OUTPUT_DIMENSIONS[dataset]),
        ]
        if dataset == "mnist":
            layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, z: Tensor) -> Tensor:
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(f"decoder requires [N, {self.latent_dim}] latent vectors; got {tuple(z.shape)}")
        return self.network(z).reshape(z.shape[0], *self.output_shape)


class DeterministicAutoencoder(nn.Module):
    def __init__(self, dataset: str, architecture: str, latent_dim: int) -> None:
        super().__init__()
        self.dataset = dataset
        self.architecture = architecture
        self.latent_dim = latent_dim
        encoder_class = {"mlp": MLPEncoder, "cnn": CNNEncoder, "transformer": TransformerEncoder}[architecture]
        self.encoder = encoder_class(dataset, latent_dim)
        self.decoder = LatentOnlyDecoder(dataset, latent_dim)
        self.config: dict[str, Any] = {
            "dataset": dataset, "architecture": architecture,
            "architecture_label": ARCHITECTURE_LABELS[architecture],
            "objective": "deterministic_ae", "latent_dim": latent_dim,
            "input_shape": list(INPUT_SHAPES[dataset]),
            "encoder": dict(self.encoder.config),
            "decoder": {
                "kind": "mlp", "hidden_width": 128, "hidden_activation": "relu",
                "output_dimension": OUTPUT_DIMENSIONS[dataset],
                "output_activation": "sigmoid" if dataset == "mnist" else "linear",
                "inputs": "latent_vector_only", "skip_connections": False,
            },
            "pretrained": False,
        }
        self.config["parameter_counts"] = parameter_counts(self)

    def encode(self, x: Tensor) -> Tensor:
        return self.encoder(x)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))


def build_model(dataset: str, architecture: str, latent_dim: int) -> DeterministicAutoencoder:
    """Build a fresh model; accepted names are mnist/etth1 and mlp/cnn/transformer."""
    dataset, architecture = dataset.lower(), architecture.lower()
    if dataset not in INPUT_SHAPES:
        raise ValueError(f"Unknown dataset {dataset!r}; choose one of {tuple(INPUT_SHAPES)}")
    if architecture not in ARCHITECTURE_LABELS:
        raise ValueError(f"Unknown architecture {architecture!r}; choose one of {tuple(ARCHITECTURE_LABELS)}")
    _check_latent_dim(latent_dim)
    return DeterministicAutoencoder(dataset, architecture, latent_dim)


def build_forecast_head(latent_dim: int) -> nn.Sequential:
    """Common ETTh1 head: one code -> 128 ReLU -> 96 future OT values."""
    _check_latent_dim(latent_dim)
    return nn.Sequential(nn.Linear(latent_dim, 128), nn.ReLU(), nn.Linear(128, 96))


def parameter_counts(model: nn.Module) -> dict[str, int]:
    """Count all registered parameters, including any subsequently frozen ones."""
    return {
        "encoder": sum(p.numel() for p in model.encoder.parameters()),
        "decoder": sum(p.numel() for p in model.decoder.parameters()),
        "total": sum(p.numel() for p in model.parameters()),
    }


__all__ = [
    "build_model", "build_forecast_head", "parameter_counts",
    "DeterministicAutoencoder", "LatentOnlyDecoder", "MLPEncoder",
    "CNNEncoder", "TransformerEncoder",
]
