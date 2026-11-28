"""H1–H5 regression heads. Every head reads the same [B, 2D] features."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_IDS = ("H1", "H2", "H3", "H4", "H5")
EXPERT_NAMES = ("shared_0", "shared_1", "eng", "jpn", "zho", "rus", "ukr", "tat")


def route_by_language(fused, language_id, compute):
    """Evaluate `compute(language, rows)` only for languages that occur in the batch."""
    pieces, indices = [], []
    for language in language_id.unique().tolist():
        mask = language_id == int(language)
        pieces.append(compute(int(language), fused[mask]))
        indices.append(mask.nonzero(as_tuple=False).squeeze(1))
    values = torch.cat(pieces, dim=0)
    order = torch.cat(indices, dim=0)
    return values.new_zeros(fused.shape[0], values.shape[-1]).index_copy(0, order, values)


class HeadOutput:
    def __init__(self, predictions, aux=None):
        self.predictions = predictions
        self.aux = aux or {}


def scaled_sigmoid(logits):
    return 1.0 + 8.0 * torch.sigmoid(logits.float())


def parameter_count(module):
    return sum(param.numel() for param in module.parameters())


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.linear = nn.Linear(width, width)
        self.drop = nn.Dropout(0.15)

    def forward(self, x):
        return x + 0.1 * self.drop(F.gelu(self.linear(self.norm(x))))


class Branch(nn.Module):
    """Dropout, linear, LayerNorm, GELU, residual blocks, linear output."""

    def __init__(self, in_dim, width, n_residual, out_dim):
        super().__init__()
        self.drop = nn.Dropout(0.10)
        self.proj = nn.Linear(in_dim, width)
        self.norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(ResidualBlock(width) for _ in range(n_residual))
        self.out = nn.Linear(width, out_dim)

    def project(self, x):
        return F.gelu(self.norm(self.proj(self.drop(x))))

    def suffix(self, hidden):
        for block in self.blocks:
            hidden = block(hidden)
        return self.out(hidden)

    def forward(self, x):
        return self.suffix(self.project(x))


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


class DualResidualHead(_DatasetHead):
    """H1: independent valence and arousal residual trunks."""

    def __init__(self, in_dim, n_datasets, n_languages):
        super().__init__(in_dim, n_datasets)
        self.valence = Branch(in_dim, 256, 2, 1)
        self.arousal = Branch(in_dim, 256, 2, 1)

    def forward(self, features, dataset_id, language_id, return_aux=False):
        fused = self.fuse(features, dataset_id)
        logits = torch.cat((self.valence(fused), self.arousal(fused)), dim=-1)
        return HeadOutput(scaled_sigmoid(logits))


class IndependentLanguageHead(_DatasetHead):
    """H2: one branch per language. Inactive branches are not evaluated."""

    def __init__(self, in_dim, n_datasets, n_languages):
        super().__init__(in_dim, n_datasets)
        self.branches = nn.ModuleList(Branch(in_dim, 128, 1, 2) for _ in range(n_languages))

    def forward(self, features, dataset_id, language_id, return_aux=False):
        fused = self.fuse(features, dataset_id)
        logits = route_by_language(
            fused, language_id, lambda language, rows: self.branches[language](rows)
        )
        return HeadOutput(scaled_sigmoid(logits))


class SharedPrivateHead(_DatasetHead):
    """H3: shared logits plus a zero-initialized language correction."""

    def __init__(self, in_dim, n_datasets, n_languages):
        super().__init__(in_dim, n_datasets)
        self.shared = Branch(in_dim, 256, 2, 2)
        self.private = nn.ModuleList(Branch(in_dim, 64, 1, 2) for _ in range(n_languages))
        for branch in self.private:
            nn.init.zeros_(branch.out.weight)
            nn.init.zeros_(branch.out.bias)

    def forward(self, features, dataset_id, language_id, return_aux=False):
        fused = self.fuse(features, dataset_id)
        logits = self.shared(fused)
        correction = route_by_language(
            fused, language_id, lambda language, rows: self.private[language](rows)
        )
        aux = {"correction": correction.detach()} if return_aux else None
        return HeadOutput(scaled_sigmoid(logits + correction), aux)


class CrossStitchHead(_DatasetHead):
    """H4: six language branches mixed by a row-stochastic matrix before the residual block."""

    def __init__(self, in_dim, n_datasets, n_languages):
        super().__init__(in_dim, n_datasets)
        self.branches = nn.ModuleList(Branch(in_dim, 128, 1, 2) for _ in range(n_languages))
        logits = torch.full((n_languages, n_languages), math.log(0.03))
        logits.fill_diagonal_(math.log(0.85))
        self.mix_logits = nn.Parameter(logits)
        self.register_buffer("mix_logits_init", logits.clone())

    def mixing_matrix(self, override=None):
        if override is None:
            return torch.softmax(self.mix_logits.float(), dim=-1)
        return override.float()

    def forward(self, features, dataset_id, language_id, return_aux=False, mix=None):
        fused = self.fuse(features, dataset_id)
        projected = torch.stack([branch.project(fused) for branch in self.branches], dim=1)
        matrix = self.mixing_matrix(mix)
        mixed = torch.einsum("bl,blh->bh", matrix[language_id], projected)
        logits = route_by_language(
            mixed, language_id, lambda language, rows: self.branches[language].suffix(rows)
        )
        aux = {"mix": matrix.detach()} if return_aux else None
        return HeadOutput(scaled_sigmoid(logits), aux)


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


def build_head(head_id, encoder_dim, n_datasets=10, n_languages=6, dataset_dim=32):
    if int(n_languages) != 6:
        raise ValueError("H2–H5 are defined for the six DimASR languages.")
    in_dim = 2 * int(encoder_dim) + int(dataset_dim)
    classes = {
        "H1": DualResidualHead,
        "H2": IndependentLanguageHead,
        "H3": SharedPrivateHead,
        "H4": CrossStitchHead,
        "H5": LanguageMoEHead,
    }
    if head_id not in classes:
        raise KeyError(f"Unknown head {head_id}.")
    return classes[head_id](in_dim, n_datasets, n_languages)
