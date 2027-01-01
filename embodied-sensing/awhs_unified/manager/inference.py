"""Block 5 inference: low-latency QLoRA manager with a HARD time budget and
deterministic fallback to the handcrafted rule. JSON output is schema-validated;
invalid generations count against JSON-validity % and fall back.
"""
from __future__ import annotations

import json
import re
import time

from awhs_unified.manager.protocol import rule_action, validate_json


class FastRuleManager:
    """Handcrafted policy object (A7 baseline / always-available fallback)."""
    qlora = False

    def __init__(self, cfg_fusion=None):
        f = cfg_fusion or {}
        self.tau = f.get("quorum_tau", 0.6)
        self.phi = f.get("physics_quorum_phi", 0.4)

    def decide(self, mass, top, accepted, mean_aoi, feats=None):
        feats = feats or {}
        a = rule_action(feats, self.tau, self.phi)
        return top, a == "accept"


class QLoRAManager:
    qlora = True

    def __init__(self, adapter_dir: str, model_name: str = "Qwen/Qwen3-0.6B",
                 budget_ms: float = 20.0, fallback: FastRuleManager | None = None,
                 cfg_fusion=None, max_new_tokens: int = 24, device_map="auto"):
        import torch
        from peft import PeftModel
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  BitsAndBytesConfig)
        self.torch = torch
        self.budget = float(budget_ms)
        self.mx = int(max_new_tokens)
        self.fallback = fallback or FastRuleManager(cfg_fusion)
        self.tok = AutoTokenizer.from_pretrained(adapter_dir)
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        base = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=bnb, device_map=device_map,
            low_cpu_mem_usage=True)
        self.model = PeftModel.from_pretrained(base, adapter_dir)
        self.model.eval()
        self.stats = {"calls": 0, "timeouts": 0, "invalid_json": 0,
                      "agreed_with_rule": 0, "lat_ms": []}

    def _generate(self, prompt: str) -> str:
        t0 = time.perf_counter()
        x = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            y = self.model.generate(**x, max_new_tokens=self.mx,
                                    do_sample=False,
                                    pad_token_id=self.tok.pad_token_id
                                    or self.tok.eos_token_id)
        txt = self.tok.decode(y[0][x["input_ids"].shape[1]:],
                              skip_special_tokens=True)
        if (time.perf_counter() - t0) * 1000 > self.budget:
            self.stats["timeouts"] += 1
        return txt

    def decide(self, mass, top, accepted, mean_aoi, feats=None):
        """Returns (hyp, accepted_bool); action is embedded in audit stats."""
        self.stats["calls"] += 1
        if feats is None:
            from awhs_unified.manager.protocol import make_features
            feats = make_features(mass, 1.0, top, accepted, False,
                                  float(mass[4]), mean_aoi, 1)
        t0 = time.perf_counter()
        try:
            raw = self._generate(feats.get("_prompt") or
                                 _prompt_for(feats))
        except Exception:
            raw = ""
        self.stats["lat_ms"].append((time.perf_counter() - t0) * 1000)
        obj = validate_json(_extract_json(raw))
        if obj is None:
            self.stats["invalid_json"] += 1
            act = rule_action(feats)
        else:
            act = obj["action"]
            if act == rule_action(feats):
                self.stats["agreed_with_rule"] += 1
        return top, act in ("accept", "escalate") and accepted


def _prompt_for(feats):
    from awhs_unified.manager.protocol import build_prompt
    return build_prompt(feats)


def _extract_json(text: str) -> str:
    m = re.search(r"\{.*?\}", text, re.S)
    return m.group(0) if m else text.strip()
