import math

import numpy as np
import torch
import torch.nn as nn

from src.data import DATASET_ORDER, balanced_sampler, connected_groups, grouped_folds
from src.evaluation import score_rows
from src.heads import build_head, parameter_count, scaled_sigmoid
from src.losses import GlobalLogSigma, consistency_loss
from src.training import apply_scaled_step, apply_step, build_scheduler, make_optimizer


def _rows(per_dataset, split="train"):
    rows = []
    for dataset in DATASET_ORDER:
        language, domain = dataset.split("_", 1)
        for index in range(per_dataset):
            rows.append(
                {
                    "split": split,
                    "dataset": dataset,
                    "dataset_id": DATASET_ORDER.index(dataset),
                    "language": language,
                    "domain": domain,
                    "sample_id": f"{split}-{dataset}-{index}",
                    "source_index": index,
                    "aspect": f"aspect-{index}",
                    "text": f"{split} text {dataset} {index}",
                    "valence": 2.0 if index % 2 == 0 else 8.0,
                    "arousal": 3.0 if index % 2 == 0 else 7.0,
                    "row_key": f"{split}|{dataset}|{index}",
                }
            )
    return rows


def test_parameter_counts_and_forward():
    torch.manual_seed(0)
    counts = {}
    features = torch.randn(8, 768)
    dataset_id = torch.arange(8) % 10
    language_id = torch.tensor([0, 1, 2, 3, 4, 5, 0, 5])
    for head_id in ("H1", "H2", "H3", "H4", "H5"):
        torch.manual_seed(0)
        head = build_head(head_id, 384)
        counts[head_id] = parameter_count(head)
        output = head(features, dataset_id, language_id)
        assert output.predictions.shape == (8, 2)
        assert torch.isfinite(output.predictions).all()
        assert torch.all((output.predictions >= 1) & (output.predictions <= 9))
        output.predictions.sum().backward()
        assert torch.isfinite(head.dataset_embedding.weight.grad).all()
        assert float(head.dataset_embedding.weight.grad.abs().sum()) > 0
    assert counts["H1"] == 677186
    assert counts["H4"] - counts["H2"] == 36
    assert parameter_count(build_head("H1", 768)) == 1070402


def test_h2_inactive_branch_is_untouched():
    head = build_head("H2", 384)
    logsigma = GlobalLogSigma()
    optimizer = make_optimizer([(head, 3e-4)], 3e-4, 0.01, logsigma, 1e-3)
    before = {name: param.detach().clone() for name, param in head.branches[5].named_parameters()}
    active = head.branches[0].proj.weight.detach().clone()
    prediction = head(torch.randn(4, 768), torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long)).predictions
    logsigma.loss(prediction, torch.full((4, 2), 5.0)).backward()
    assert head.branches[5].proj.weight.grad is None
    assert head.branches[0].proj.weight.grad is not None
    assert apply_step(optimizer, None, list(head.parameters()) + list(logsigma.parameters()))[0]
    for name, param in head.branches[5].named_parameters():
        assert torch.equal(param, before[name])
    assert head.branches[5].proj.weight not in optimizer.state
    assert not torch.equal(head.branches[0].proj.weight, active)


def test_h3_h4_h5_contracts():
    head = build_head("H3", 384).eval()
    values = torch.randn(6, 768)
    languages = torch.arange(6)
    datasets = torch.arange(6)
    with torch.no_grad():
        shared = scaled_sigmoid(head.shared(head.fuse(values, datasets)))
        prediction = head(values, datasets, languages).predictions
    assert torch.allclose(shared, prediction, atol=1e-6)
    assert all(torch.count_nonzero(branch.out.weight) == 0 for branch in head.private)

    torch.manual_seed(2)
    independent = build_head("H2", 384).eval()
    stitch = build_head("H4", 384).eval()
    stitch.load_state_dict(independent.state_dict(), strict=False)
    values = torch.randn(6, 768)
    with torch.no_grad():
        left = independent(values, datasets, languages).predictions
        right = stitch(values, datasets, languages, mix=torch.eye(6)).predictions
    assert torch.allclose(left, right, atol=1e-5)
    assert torch.allclose(torch.softmax(stitch.mix_logits, dim=-1).sum(-1), torch.ones(6), atol=1e-5)
    stitch.train()
    stitch(torch.randn(1, 768), torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)).predictions.sum().backward()
    assert float(stitch.branches[1].proj.weight.grad.abs().sum()) > 0

    mixture = build_head("H5", 384).eval()
    output = mixture(torch.randn(6, 768), torch.zeros(6, dtype=torch.long), torch.arange(6), return_aux=True)
    assert torch.allclose(output.aux["gates_v"].sum(-1), torch.ones(6), atol=1e-5)
    assert torch.allclose(output.aux["gates_a"].sum(-1), torch.ones(6), atol=1e-5)
    own = output.aux["gates_v"][torch.arange(6), torch.arange(6) + 2]
    assert torch.all(own > output.aux["gates_v"][:, 0])
    assert not torch.allclose(output.predictions[:, 0], output.predictions[:, 1])


def test_loss_clip_schedule_and_nonfinite_step():
    logsigma = GlobalLogSigma()
    assert torch.allclose(logsigma.loss(torch.ones(4, 2), torch.zeros(4, 2)), torch.tensor(1.0))
    logsigma.log_vars.data.fill_(-2)
    assert torch.allclose(logsigma.loss(torch.zeros(4, 2), torch.zeros(4, 2)), torch.tensor(-2.0))
    penalty = consistency_loss(torch.tensor([[[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]]]))
    assert torch.allclose(penalty, torch.tensor((1.0 + 9.0 + 4.0) / 3.0))

    weight = nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    weight.grad = torch.tensor([100.0])
    apply_step(optimizer, None, [weight], max_norm=1.0)
    assert torch.allclose(weight, torch.tensor([0.9]), atol=1e-6)

    weight = nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([weight], lr=0.1, weight_decay=0.1)
    weight.grad = torch.tensor([1.0])
    apply_step(optimizer, None, [weight], max_norm=10.0)
    trained = weight.detach().clone()
    moment = optimizer.state[weight]["exp_avg"].clone()
    calls = {"n": 0}

    class Scheduler:
        def step(self):
            calls["n"] += 1

    weight.grad = torch.tensor([float("nan")])
    ok, _norm = apply_step(optimizer, Scheduler(), [weight], max_norm=1.0)
    assert ok is False and calls["n"] == 0
    assert torch.equal(weight, trained)
    assert torch.equal(optimizer.state[weight]["exp_avg"], moment)

    weight = nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    weight.grad = torch.tensor([0.4])
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    ok, _norm = apply_scaled_step(scaler, optimizer, None, [weight], 10.0, window=2, nominal=4)
    assert ok and torch.allclose(weight, torch.tensor([0.92]), atol=1e-6)

    weight = nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=16, enabled=True)
    scaler.scale(weight.sum()).backward()
    weight.grad = torch.tensor([float("nan")])
    ok, _norm = apply_scaled_step(scaler, optimizer, None, [weight], 1.0, window=4, nominal=4)
    assert ok is False and scaler.get_scale() == 8

    weight = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([weight], lr=1.0)
    scheduler, _lambda = build_scheduler(optimizer, total_steps=4, warmup_ratio=0.5)
    used = []
    for _ in range(4):
        used.append(optimizer.param_groups[0]["lr"])
        weight.grad = torch.ones_like(weight)
        apply_step(optimizer, scheduler, [weight], max_norm=10.0)
    assert all(value > 0 for value in used)
    assert optimizer.param_groups[0]["lr"] == 0.0


def test_sampler_folds_and_duplicate_aspect_metric():
    left = list(balanced_sampler(_rows(2), alpha=0.5, seed=42, epoch=0))
    right = list(balanced_sampler(_rows(2), alpha=0.5, seed=42, epoch=0))
    assert left == right and len(left) == 20
    rows = _rows(1)
    rows[0]["text"] = rows[1]["text"] = "shared sentence"
    parallel = []
    for dataset in ("rus_restaurant", "ukr_restaurant", "tat_restaurant"):
        row = dict(next(item for item in rows if item["dataset"] == dataset))
        row["sample_id"] = "parallel"
        row["row_key"] = f"parallel|{dataset}"
        row["text"] = f"unique {dataset}"
        parallel.append(row)
    groups = connected_groups(rows[:2] + parallel)
    assert groups[0] == groups[1]
    assert len(set(groups[2:])) == 1
    folded = grouped_folds(_rows(5), n_splits=5, seed=42)
    again = grouped_folds(_rows(5), n_splits=5, seed=42)
    assert folded["fold"].tolist() == again["fold"].tolist()
    for _fold, part in folded.groupby("fold"):
        assert set(part["dataset"]) == set(DATASET_ORDER)

    scored = _rows(1, "dev")
    food_low = dict(scored[0])
    food_high = dict(scored[0])
    food_low.update(aspect="Food", source_index=5, valence=5.0, arousal=5.0, row_key="dup|food|5")
    food_high.update(aspect="food", source_index=6, valence=7.0, arousal=7.0, row_key="dup|food|6")
    scored.extend([food_low, food_high])
    predictions = np.tile(np.array([[5.0, 5.0]], dtype=np.float64), (len(scored), 1))
    predictions[-2] = (9.0, 9.0)
    predictions[-1] = (6.0, 6.0)
    table, _macro = score_rows(scored, predictions)
    restaurant = table.set_index("dataset").loc["eng_restaurant"]
    errors = ((5 - 2) ** 2 + (5 - 3) ** 2, (6 - 5) ** 2 + (6 - 5) ** 2, (6 - 7) ** 2 + (6 - 7) ** 2)
    assert abs(restaurant["rmse_va"] - math.sqrt(sum(errors) / 3)) < 1e-8
