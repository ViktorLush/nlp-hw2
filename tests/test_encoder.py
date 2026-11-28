import json
import tempfile
from pathlib import Path

import torch

from src.encoder import assert_pair_masks, encode_pair


PROBES = (
    ("service", "Delicious food, sub-par service"),
    ("服务", "食物很好，服务很差"),
    ("接客", "料理は美味しいですが接客が悪いです"),
    ("хезмәт", "Ашамлык тәмле, хезмәт начар."),
    ("сервис", "Еда вкусная, а сервис плохой."),
    ("сервіс", "Їжа смачна, а сервіс поганий."),
)


def test_modernbert_rope_override_and_sdpa_load():
    from transformers import AutoModel, ModernBertConfig, ModernBertForMaskedLM

    default = ModernBertConfig(
        hidden_size=64, num_hidden_layers=1, num_attention_heads=4, intermediate_size=128, vocab_size=128
    )
    assert default.rope_parameters["sliding_attention"]["rope_theta"] == 10000
    pinned = ModernBertConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        vocab_size=128,
        global_rope_theta=160000,
        local_rope_theta=160000,
        local_attention=32,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=1,
        cls_token_id=2,
        sep_token_id=1,
    )
    assert pinned.rope_parameters["full_attention"]["rope_theta"] == 160000
    assert pinned.rope_parameters["sliding_attention"]["rope_theta"] == 160000
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        donor = ModernBertForMaskedLM(pinned)
        torch.save(donor.state_dict(), folder / "pytorch_model.bin")
        (folder / "config.json").write_text(json.dumps(pinned.to_dict()), encoding="utf-8")
        loaded, info = AutoModel.from_pretrained(
            folder, local_files_only=True, attn_implementation="sdpa", use_safetensors=False, output_loading_info=True
        )
        missing = list(info.get("missing_keys") or [])
        unexpected = list(info.get("unexpected_keys") or [])
        bad = [key for key in unexpected if not key.startswith(("head.", "decoder.", "lm_head.", "cls."))]
        assert not missing and not bad
        assert loaded.config._attn_implementation == "sdpa"
        for kind in ("full_attention", "sliding_attention"):
            assert float(loaded.config.rope_parameters[kind]["rope_theta"]) == 160000


def test_pinned_tokenizer_pair_masks_when_cached():
    snapshot = Path.home() / ".cache/huggingface/hub/models--jhu-clsp--mmBERT-small/snapshots/cb354c22829c363bc11a8fbd6dca095259b87b31"
    if not (snapshot / "tokenizer.json").is_file():
        return
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    assert tokenizer.is_fast
    assert (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id) == (2, 1, 0)
    for aspect, text in PROBES:
        info = assert_pair_masks(tokenizer, aspect, text, 192)
        assert info["aspect_tokens"] >= 1
    _encoded, forced = encode_pair(tokenizer, " ".join(["service"] * 80), "short sentence", 32)
    assert forced is True
