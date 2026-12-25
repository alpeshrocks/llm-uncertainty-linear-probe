"""Qwen2.5 in MLX format, loaded from the local Hugging Face cache. It never downloads.

The residual-stream capture follows the MLX back end of the sibling repository
llm-tool-call-activation-probe (same author, MIT).
"""

import os
from pathlib import Path
from typing import Any

import numpy as np

from idkprobe.reading import (
    ANSWER_TOKENS,
    ASK,
    CONFIDENCE,
    CONFIDENCE_TOKENS,
    JUDGE,
    FloatArray,
    Reading,
    parse_confidence,
    summarise_logprobs,
)

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.utils import load

KNOWN = {
    "qwen2.5-0.5b": ("Qwen2.5-0.5B-Instruct-4bit", "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"),
    "qwen2.5-1.5b": ("Qwen2.5-1.5B-Instruct-4bit", "8b403126fc14f14cfc99bb4cfa72ecbc129ea677"),
}


def known_path(name: str) -> Path:
    repo, revision = KNOWN[name]
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    return hub / f"models--mlx-community--{repo}" / "snapshots" / revision


class MLXReader:
    def __init__(self, name: str, model: Any, tokenizer: Any, revision: str) -> None:
        self.name = name
        self.revision = revision
        self.model = model
        self.tokenizer = tokenizer
        self.n_blocks = len(model.model.layers)
        self.stops = {int(i) for i in tokenizer.eos_token_ids}
        self.true_id = self._encode("True")[0]
        self.false_id = self._encode("False")[0]

    @classmethod
    def load(cls, name: str) -> "MLXReader":
        folder = known_path(name)
        if not (folder / "config.json").exists():
            raise FileNotFoundError(f"no MLX model at {folder}; this program never downloads one")
        model, tokenizer = load(str(folder))[:2]
        return cls(name, model, tokenizer, f"mlx-community/{KNOWN[name][0]}@{KNOWN[name][1]}")

    def _encode(self, text: str) -> list[int]:
        return [int(i) for i in self.tokenizer.encode(text, add_special_tokens=False)]

    def _chat(self, content: str) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
        )
        return self._encode(text)

    def _logits(self, normed: Any) -> Any:
        if self.model.args.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(normed)
        return self.model.lm_head(normed)

    def _prefill(
        self, ids: list[int], keep_states: bool = True
    ) -> tuple[Any, FloatArray, list[KVCache]]:
        """Logits after the prompt, the residual stream at its last token, and the cache."""
        inner = self.model.model
        cache = [KVCache() for _ in range(self.n_blocks)]
        h = inner.embed_tokens(mx.array([ids]))
        mask = create_attention_mask(h, cache[0])
        states = [h[0, -1]]
        for block, layer_cache in zip(inner.layers, cache, strict=True):
            h = block(h, mask, layer_cache)
            states.append(h[0, -1])
        logits = self._logits(inner.norm(h)[:, -1]).astype(mx.float32)
        if not keep_states:
            mx.eval(logits)
            return logits, np.zeros((0, 0), dtype=np.float32), cache
        stacked = mx.stack(states).astype(mx.float32)
        mx.eval(logits, stacked)
        return logits, np.array(stacked).astype(np.float32), cache

    def _greedy(
        self, logits: Any, cache: list[KVCache], limit: int
    ) -> tuple[list[int], list[float], float, float, float]:
        """Greedy tokens and their log-probs; also the first step's top probability and
        entropy, and the log-prob of the stop token where the reply ended."""
        tokens: list[int] = []
        logprobs: list[float] = []
        first_prob = first_entropy = stop_logprob = 0.0
        for step in range(limit):
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            token = int(np.asarray(mx.argmax(logp, axis=-1))[0])
            value = float(logp[0, token].item())
            if step == 0:
                first_prob = float(np.exp(value))
                first_entropy = float(-(mx.exp(logp) * logp).sum().item())
            if token in self.stops:
                stop_logprob = value
                break
            tokens.append(token)
            logprobs.append(value)
            logits = self.model(mx.array([[token]]), cache=cache)[:, -1].astype(mx.float32)
        return tokens, logprobs, first_prob, first_entropy, stop_logprob

    def states_only(self, question: str) -> FloatArray:
        return self._prefill(self._chat(ASK.format(question=question)))[1]

    def read(self, question: str) -> Reading:
        logits, states, cache = self._prefill(self._chat(ASK.format(question=question)))
        tokens, logprobs, first_prob, first_entropy, stop_lp = self._greedy(
            logits, cache, ANSWER_TOKENS
        )
        reply = self.tokenizer.decode(tokens).strip()
        mean_lp, min_lp = summarise_logprobs(logprobs, stop_lp)

        asked = self._chat(CONFIDENCE.format(question=question, answer=reply))
        conf_logits, _, conf_cache = self._prefill(asked, keep_states=False)
        conf_tokens = self._greedy(conf_logits, conf_cache, CONFIDENCE_TOKENS)[0]
        confidence_text = self.tokenizer.decode(conf_tokens).strip()

        judged = self._chat(JUDGE.format(question=question, answer=reply))
        judge_logits = self._prefill(judged, keep_states=False)[0][0]
        pair = np.array([float(judge_logits[self.true_id]), float(judge_logits[self.false_id])])
        pair = np.exp(pair - pair.max())
        return Reading(
            states=states,
            reply=reply,
            answer_tokens=len(tokens),
            first_prob=first_prob,
            first_entropy=first_entropy,
            mean_logprob=mean_lp,
            min_logprob=min_lp,
            confidence=parse_confidence(confidence_text),
            confidence_text=confidence_text,
            p_true=float(pair[0] / pair.sum()),
        )
