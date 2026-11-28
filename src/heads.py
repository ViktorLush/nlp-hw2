"""The selected H5 dense Multi-gate Mixture of Experts head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class HeadOutput:
    def __init__(self, predictions, aux=None):
        self.predictions = predictions
        self.aux = aux or {}


def scaled_sigmoid(logits):
    return 1.0 + 8.0 * torch.sigmoid(logits.float())


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.linear = nn.Linear(width, width)
        self.drop = nn.Dropout(0.15)

    def forward(self, x):
        return x + 0.1 * self.drop(F.gelu(self.linear(self.norm(x))))


class _DatasetHead(nn.Module):
    def __init__(self, in_dim, n_datasets):
        super().__init__()
        self.dataset_embedding = nn.Embedding(n_datasets, 32)
        self.input_dim = int(in_dim)

    def fuse(self, features, dataset_id):
        embedded = self.dataset_embedding(dataset_id)
        fused = torch.cat((features.float(), embedded.float()), dim=-1)
        if fused.shape[-1] != self.input_dim:
            raise RuntimeError(
                f"Expected features of width {self.input_dim - 32}, got {features.shape[-1]}."
            )
        return fused


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(256, 128)
        self.norm = nn.LayerNorm(128)
        self.residual = ResidualBlock(128)

    def forward(self, hidden):
        return self.residual(F.gelu(self.norm(self.proj(hidden))))


class LanguageMoEHead(_DatasetHead):
    """H5: dense two-gate mixture of two shared experts and six language experts."""

    def __init__(self, in_dim, n_datasets, n_languages):
        super().__init__(in_dim, n_datasets)
        self.drop = nn.Dropout(0.10)
        self.proj = nn.Linear(in_dim, 256)
        self.norm = nn.LayerNorm(256)
        self.experts = nn.ModuleList(Expert() for _ in range(2 + n_languages))
        self.gate_v = nn.Linear(256, 2 + n_languages)
        self.gate_a = nn.Linear(256, 2 + n_languages)
        nn.init.zeros_(self.gate_v.weight)
        nn.init.zeros_(self.gate_v.bias)
        nn.init.zeros_(self.gate_a.weight)
        nn.init.zeros_(self.gate_a.bias)
        self.out_v = nn.Linear(128, 1)
        self.out_a = nn.Linear(128, 1)

    def _gates(self, hidden, language_id):
        prior = hidden.new_zeros(hidden.shape[0], self.gate_v.out_features)
        prior[torch.arange(hidden.shape[0], device=hidden.device), language_id + 2] = 0.5
        gate_v = torch.softmax(self.gate_v(hidden).float() + prior, dim=-1)
        gate_a = torch.softmax(self.gate_a(hidden).float() + prior, dim=-1)
        return gate_v, gate_a, prior

    def forward(self, features, dataset_id, language_id, return_aux=False):
        hidden = F.gelu(self.norm(self.proj(self.drop(self.fuse(features, dataset_id)))))
        expert = torch.stack([block(hidden) for block in self.experts], dim=1)
        gate_v, gate_a, prior = self._gates(hidden, language_id)
        valence = self.out_v(torch.einsum("be,beh->bh", gate_v, expert))
        arousal = self.out_a(torch.einsum("be,beh->bh", gate_a, expert))
        logits = torch.cat((valence, arousal), dim=-1)
        aux = None
        if return_aux:
            aux = {
                "gates_v": gate_v.detach(),
                "gates_a": gate_a.detach(),
                "prior": prior.detach(),
            }
        return HeadOutput(scaled_sigmoid(logits), aux)
