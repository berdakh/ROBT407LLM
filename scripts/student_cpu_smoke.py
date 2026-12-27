#!/usr/bin/env python3
"""Offline API checks using real dependencies and tiny local models.

No pretrained weights or model server are used. A passing run establishes API
compatibility, not model quality or full-notebook compatibility.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    import numpy as np
    import torch
    from openai import DefaultHttpxClient, OpenAI
    from packaging.requirements import Requirement
    from pydantic import BaseModel
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import modules
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    from qwen_workshop.chat import chat
    from qwen_workshop.client import Backend, complete
    from qwen_workshop.config import SamplingParams
    from qwen_workshop.loading import load_model
    from qwen_workshop.rag import Chunk, Embedder, VectorIndex

    for line in (ROOT / "requirements-lock.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        req = Requirement(line)
        assert req.specifier.contains(version(req.name)), (req.name, version(req.name))
    assert torch.version.cuda is None, "Install the CPU wheel, not just CUDA_VISIBLE_DEVICES=''"
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(613)
    print(f"PASS direct pins; torch={torch.__version__}, CUDA build={torch.version.cuda}")

    assert np.exp(np.float64(-1e9)) == 0.0
    assert np.exp(np.float64(-10)) > 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert np.isneginf(np.float16(-1e9))
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    try:
        torch.zeros(2, dtype=torch.float16).masked_fill(torch.tensor([False, True]), -1e9)
    except RuntimeError as exc:
        assert "overflow" in str(exc).lower()
    else:
        raise AssertionError("Expected float16 masked_fill to reject -1e9")
    assert torch.isnan(torch.softmax(torch.full((2,), -torch.inf), dim=0)).all()
    np.testing.assert_allclose(torch.softmax(torch.full((2,), -1e9), dim=0), [0.5, 0.5])
    print("PASS finite-mask underflow, float16 overflow and fully-masked-row behavior")

    with tempfile.TemporaryDirectory(prefix="student-api-") as folder:
        local = Path(folder)
        vocab = {word: i for i, word in enumerate(
            ["[UNK]", "[PAD]", "[EOS]", "hello", "world", "cat", "dog", "interest", "rates"]
        )}
        raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        raw.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
        )
        tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=16, max_position_embeddings=128, pad_token_id=1, eos_token_id=2,
        ))
        model.save_pretrained(local / "qwen")
        tokenizer.save_pretrained(local / "qwen")
        loaded = load_model(str(local / "qwen"), device="cpu", local_files_only=True)
        answer = chat(loaded, "hello world", sampling=SamplingParams(
            do_sample=False, max_new_tokens=4,
        ))
        assert loaded.device == "cpu" and answer.completion_tokens > 0
        print("PASS tiny random Qwen3 save/load + workshop chat generation (no quality claim)")

        # A real SentenceTransformer pipeline, saved and loaded through Embedder.
        # BoW avoids downloading weights and gives an exact retrieval oracle.
        sentence_model = SentenceTransformer(modules=[modules.BoW(list(vocab))], device="cpu")
        sentence_model.save(str(local / "embedding"))
        embedder = Embedder(str(local / "embedding"), device="cpu", local_files_only=True)
        chunks = [Chunk("cat dog", "animals"), Chunk("interest rates", "finance")]
        vectors = embedder.encode_documents([c.text for c in chunks])
        assert vectors.shape == (2, embedder.dim)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
        index = VectorIndex(chunks, vectors)
        hits = index.search(embedder.encode_queries(["cat"])[0], k=1)
        assert hits[0][0].source == "animals"
        print("PASS SentenceTransformer/Embedder dim, normalization, query fallback and retrieval")

    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            payload = json.dumps({
                "id": "local-test", "object": "chat.completion", "created": 0,
                "model": "fixture", "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "fixture reply"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}/v1"
        with OpenAI(base_url=base, api_key="local-fixture", max_retries=0, timeout=10,
                    http_client=DefaultHttpxClient(trust_env=False)) as client:
            for backend_name in ("ollama", "llamacpp"):
                response = complete(client, Backend(backend_name, base, "local", "fixture"),
                                    [{"role": "user", "content": "hello"}], enable_thinking=False)
                assert response.choices[0].message.content == "fixture reply"
        assert requests[0]["reasoning_effort"] == "none"
        assert requests[1]["chat_template_kwargs"] == {"enable_thinking": False}
        assert "reasoning_effort" not in requests[1]
        print("PASS real OpenAI SDK HTTP serialization against loopback fixture (not a model server)")
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)

    class Answer(BaseModel):
        count: int

    assert Answer.model_validate_json('{"count": 3}').count == 3
    assert Answer.model_json_schema()["properties"]["count"]["type"] == "integer"
    print("PASS Pydantic validation/schema API")
    hf = str(Path(sys.executable).parent / "hf")
    with tempfile.TemporaryDirectory(prefix="empty-hf-cache-") as empty_cache:
        for command in ([hf, "auth", "login", "--help"], [hf, "download", "--help"],
                        [hf, "cache", "ls", "--cache-dir", empty_cache],
                        [hf, "cache", "rm", "--help"]):
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, timeout=30)
    print("PASS hf auth/download/cache command parsing and empty-cache listing; no login/deletion")


if __name__ == "__main__":
    main()
