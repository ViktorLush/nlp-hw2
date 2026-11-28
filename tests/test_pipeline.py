import os
import subprocess
import sys

from src.cross_validation import run_grouped_oof
from src.data import prepare_data
from src.encoder import extract_features
from src.ensemble import average_predictions
from src.correction import run_correction
from src.evaluation import evaluate_models
from src.submission import make_submission
from src.training import finetune_base, run_consistency, run_head_benchmark
from src.utils import PROJECT_ROOT, load_config, zip_analysis
from src.visualization import plot_head_comparison, plot_history


def test_imports_do_not_create_a_run(tmp_path):
    env = os.environ.copy()
    env["DIMASR_WORK_ROOT"] = str(tmp_path)
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["MPLBACKEND"] = "Agg"
    code = (
        "import src.data, src.encoder, src.heads, src.losses, src.training, "
        "src.evaluation, src.cross_validation, src.ensemble, src.correction, "
        "src.visualization, src.submission, src.utils"
    )
    subprocess.check_call([sys.executable, "-c", code], cwd=PROJECT_ROOT, env=env)
    assert list(tmp_path.iterdir()) == []


def test_synthetic_run_all(tmp_path):
    config = load_config(mode="synthetic", work_root=tmp_path)
    data = prepare_data(config)
    assert data["alignment"]["verified_for_consistency"]
    assert data["triplets"]
    assert all(row["valence"] is None for row in data["rows"]["test"])
    features = extract_features(data)
    assert features["features"]["train"].shape[0] == len(data["active_rows"]["train"])
    assert features["encoder_dim"] == 32
    results = run_head_benchmark(features, data["config"])
    assert list(results["comparison"]["head"]) == ["H1", "H2", "H3", "H4", "H5"]
    evaluate_models(results, data)
    plot_head_comparison(results)
    plot_history(results["history"], data["run_dir"])
    consistency = run_consistency(features, results, data["config"])
    assert set(consistency["lambda"]) == {0.0, 0.1}
    oof = run_grouped_oof(features, results, data["config"])
    assert oof["row_key"].nunique() == len(data["active_rows"]["train"])
    ensemble = average_predictions(oof, data["config"])
    assert ensemble["head"].eq("ensemble").all()
    correction = run_correction(oof, data["config"], results["dev_predictions"], features)
    assert not correction["dev"].empty
    assert not correction["dev"]["fit_on_dev"].any()
    base = finetune_base(data, data["config"], heads=("H1",))
    assert not bool(base["summary"]["real_mmbert_loaded"].iloc[0])
    assert bool(base["summary"]["encoder_changed_during_joint"].iloc[0])
    try:
        make_submission(results["dev_predictions"], data, data["config"])
    except RuntimeError as exc:
        assert "Smoke" in str(exc)
    else:
        raise AssertionError("Synthetic mode created a competition submission.")
    archive = zip_analysis(data["run_dir"])
    assert archive.is_file() and archive.stat().st_size > 0
