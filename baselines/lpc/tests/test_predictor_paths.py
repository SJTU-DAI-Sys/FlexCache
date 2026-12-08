import json
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lpc_vllm import upstream


@pytest.mark.skipif(
    upstream.SOURCE_SHA256[upstream.PREDICTOR_SOURCE] == upstream.UPSTREAM_PREDICTOR_SHA256,
    reason="checks the portable lookup in the bundled reference",
)
def test_checkpoint_load_uses_offline_encoder_without_persisting_its_path(monkeypatch, tmp_path, capsys):
    encoder = Mock()
    model = upstream._model_namespace(encoder)["MLModel"](device="cpu")
    checkpoint = upstream.DEFAULT_CHECKPOINT
    local_encoder = tmp_path / "local-encoder"
    local_encoder.mkdir()
    monkeypatch.setenv("LPC_EMBEDDING_PATH", str(local_encoder))
    model.load_model(str(checkpoint))
    assert encoder.call_args.args == (str(local_encoder),)
    assert model.bert_model_name == "intfloat/multilingual-e5-small"
    output = capsys.readouterr().out
    assert str(local_encoder) not in output
    assert str(checkpoint) not in output

    monkeypatch.delenv("LPC_EMBEDDING_PATH")
    model.load_model(str(checkpoint))
    assert encoder.call_args.args == ("intfloat/multilingual-e5-small",)


def test_predictor_provenance_omits_local_model_paths(monkeypatch, tmp_path):
    embedding = tmp_path / "encoder"
    embedding.mkdir()
    (embedding / "config.json").write_text("{}")
    checkpoint = tmp_path / "predictor.pt"
    shutil.copyfile(upstream.DEFAULT_CHECKPOINT, checkpoint)
    encoder = Mock(return_value=torch.nn.Identity())
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=encoder))

    predictor = upstream.load_predictor(checkpoint, embedding_path=embedding)
    assert encoder.call_args.args == (str(embedding),)
    provenance = predictor.upstream_provenance
    assert str(tmp_path) not in json.dumps(provenance)
    assert provenance["checkpoint_sha256"] == upstream.DEFAULT_CHECKPOINT_SHA256
    assert provenance["embedding_revision"] == upstream.EMBEDDING_REVISION
