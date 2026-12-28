"""Small, offline checkpoints exercise the real loader and model forward pass."""

import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModel, ModernBertConfig, PreTrainedTokenizerFast

from jev_urdu._checkpoint import DecisionModel


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("checkpoint")
    vocabulary = {token: i for i, token in enumerate([
        "<unk>", "<bos>", "<eos>", "<pad>", "<mask>", "choice", "noul",
        "score", "question:", "topic", "urgent", "yes", "no", "false:",
        "true:", "the", "statement", "holds", "does", "not", "billing",
        "technical", "neutral", "positive", "negative", "hello", "world",
        "میرا", "آرڈر", "نہیں", "پہنچا", "فوری", "معمول",
        "تعليم", "ٽيڪنالاجي", "زراعت", "صحت", "ٻيو",
        "مثبت", "منفي", "غير", "جانبدار", "جلد", "ريفنڊ", "ترسيل",
        "لاگ", "ان", "ادائيگي", "ٽيڪنيڪل", "مسئلو", "اڪائونٽ", "منسوخي", "پراڊڪٽ",
    ])}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    wrapped = PreTrainedTokenizerFast(tokenizer_object=tokenizer,
        unk_token="<unk>", cls_token="<bos>", bos_token="<bos>",
        sep_token="<eos>", eos_token="<eos>", pad_token="<pad>",
        mask_token="<mask>", model_max_length=128)
    wrapped.save_pretrained(directory / "tokenizer")
    config = ModernBertConfig(vocab_size=len(vocabulary), hidden_size=64,
        intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=128, local_attention=32,
        global_attn_every_n_layers=2, pad_token_id=3, cls_token_id=1,
        sep_token_id=2, reference_compile=False)
    config.save_pretrained(directory / "encoder")
    torch.manual_seed(17)
    model = DecisionModel(AutoModel.from_config(config, attn_implementation="sdpa"),
                          head_layers=1, n_act=2)
    save_file({name: value.detach().contiguous() for name, value in model.state_dict().items()},
              str(directory / "model.safetensors"))
    (directory / "rl_agent_config.json").write_text(json.dumps({
        "encoder": "test-only", "head_layers": 1, "max_len": 96,
        "head_max_len": 48, "act_costs": {"escalate": 0.5},
        "temperature": [1.0, 1.0, 1.0], "temperature_by_options": {},
    }), encoding="utf-8")
    return directory


@pytest.fixture(scope="session")
def model(checkpoint):
    import jev_urdu
    return jev_urdu.load(checkpoint, device="cpu")
