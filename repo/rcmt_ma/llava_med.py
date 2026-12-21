"""LLaVA-Med v1.5 (Mistral-7B, 4-bit NF4) + optional MMedPO LoRA adapter loader.

The official checkpoint (microsoft/llava-med-v1.5-mistral-7b) uses the
LLaVA-style state dict (``model.vision_tower.vision_tower.vision_model.*``,
``model.mm_projector.*``, ``model.layers.*``) rather than the HuggingFace
`LlavaForConditionalGeneration` layout.  We therefore reconstruct the model
from stock Mistral / CLIP components, load the checkpoint tensors manually,
and (optionally) attach the MMedPO LoRA adapter (which also contains LoRA
weights for the CLIP vision tower's q/k/v projections).

All inference in this module is local-only (HF_HUB_OFFLINE is set by caller).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image

from .paths import ADAPTERS, CLIP_DIR, LLAVA_MED

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

IMAGE_TOKEN_INDEX = -200
ANSWER_SUFFIX = "\nAnswer the question using a single word or phrase."


def expand2square(pil_img: Image.Image, background_color) -> Image.Image:
    width, height = pil_img.size
    if width == height:
        return pil_img
    if width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result
    result = Image.new(pil_img.mode, (height, height), background_color)
    result.paste(pil_img, ((height - width) // 2, 0))
    return result


def build_prompt(question: str, style: str = "v1") -> str:
    """LLaVA-Med mistral_instruct template (see llava/conversation.py)."""
    q = str(question).strip()
    if style == "v1":
        return "[INST] <image>\n" + q + ANSWER_SUFFIX + " [/INST]"
    if style == "plain":
        return "<image>\n" + q + ANSWER_SUFFIX
    if style == "short":
        return "[INST] <image>\n" + q + "\nAnswer with a single word or phrase. [/INST]"
    return "[INST] <image>\n" + q + ANSWER_SUFFIX + " [/INST]"


class CLIPVisionTower(nn.Module):
    """Wrapper giving the state-dict path model.vision_tower.vision_tower.vision_model."""

    def __init__(self, vision_config):
        super().__init__()
        from transformers import CLIPVisionModel
        self.vision_tower = CLIPVisionModel(vision_config)
        self.select_layer = -2
        self.select_feature = "patch"

    def forward(self, pixel_values):
        out = self.vision_tower(pixel_values, output_hidden_states=True)
        hidden = out.hidden_states[self.select_layer]
        if self.select_feature == "patch":
            hidden = hidden[:, 1:, :]
        return hidden


class LlavaMedEngine:
    """4-bit NF4 LLaVA-Med v1.5 inference engine (one arm at a time)."""

    def __init__(self, adapter: str | Path | None = None, device: str = "cuda",
                 quant: bool = True, verbose: bool = True):
        self.device = device
        self.verbose = verbose
        model_dir = str(LLAVA_MED)

        from transformers import (AutoTokenizer, CLIPImageProcessor, CLIPVisionConfig,
                                  MistralConfig, MistralForCausalLM, BitsAndBytesConfig)

        # sentencepiece's native loader cannot open non-ASCII Windows paths
        # (the project directory contains Chinese characters).  Copy the three
        # tiny tokenizer files to an ASCII temp directory and load from there.
        tok_dir = model_dir
        if not str(Path(model_dir)).isascii():
            import shutil, tempfile
            td = Path(tempfile.gettempdir()) / "bec_tokenizer"
            td.mkdir(parents=True, exist_ok=True)
            for fn in ["tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"]:
                src = Path(model_dir) / fn
                dst = td / fn
                if src.exists() and (not dst.exists() or dst.stat().st_size != src.stat().st_size):
                    shutil.copyfile(src, dst)
            tok_dir = str(td)
        from transformers import LlamaTokenizer
        self.tokenizer = LlamaTokenizer.from_pretrained(tok_dir, use_fast=False,
                                                         local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.unk_token_id or 0
        self.processor = CLIPImageProcessor.from_pretrained(str(CLIP_DIR), local_files_only=True)

        raw_cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        mcfg = MistralConfig(
            vocab_size=int(raw_cfg["vocab_size"]),
            hidden_size=int(raw_cfg["hidden_size"]),
            intermediate_size=int(raw_cfg["intermediate_size"]),
            num_hidden_layers=int(raw_cfg["num_hidden_layers"]),
            num_attention_heads=int(raw_cfg["num_attention_heads"]),
            num_key_value_heads=int(raw_cfg.get("num_key_value_heads", raw_cfg["num_attention_heads"])),
            head_dim=int(raw_cfg.get("head_dim", raw_cfg["hidden_size"] // raw_cfg["num_attention_heads"])),
            rms_norm_eps=float(raw_cfg.get("rms_norm_eps", 1e-5)),
            rope_theta=float(raw_cfg.get("rope_theta", 1000000.0)),
            max_position_embeddings=int(raw_cfg["max_position_embeddings"]),
            sliding_window=raw_cfg.get("sliding_window", None),
            tie_word_embeddings=False,
            bos_token_id=int(raw_cfg.get("bos_token_id", 1)),
            eos_token_id=int(raw_cfg.get("eos_token_id", 2)),
            pad_token_id=0,
            attention_dropout=0.0,
            torch_dtype=torch.bfloat16,
        )
        # make sure sliding window is really disabled (MistralModel reads it)
        mcfg.sliding_window = None

        if quant:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            self.lm = MistralForCausalLM.from_pretrained(
                model_dir, config=mcfg, quantization_config=bnb,
                device_map={"": 0}, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            )
        else:  # debugging only (needs ~15GB VRAM)
            self.lm = MistralForCausalLM.from_pretrained(
                model_dir, config=mcfg, device_map={"": 0},
                torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            )

        # ---- vision tower -------------------------------------------------
        clip_cfg = json.loads((CLIP_DIR / "config.json").read_text(encoding="utf-8"))
        vcfg_raw = dict(clip_cfg.get("vision_config", {}))
        vcfg_raw.pop("_name_or_path", None)
        vcfg_raw.pop("transformers_version", None)
        vcfg_raw.setdefault("hidden_act", "quick_gelu")
        vcfg_raw["torch_dtype"] = "bfloat16"
        vcfg = CLIPVisionConfig(**vcfg_raw)
        vision = CLIPVisionTower(vcfg)

        # ---- projector -----------------------------------------------------
        mm_hidden = int(raw_cfg.get("mm_hidden_size", 1024))
        hidden = int(raw_cfg["hidden_size"])
        proj = nn.Sequential(
            nn.Linear(mm_hidden, hidden, bias=True),
            nn.GELU(),
            nn.Linear(hidden, hidden, bias=True),
        )

        # load only vision + projector tensors from the sharded checkpoint
        idx = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wm = idx["weight_map"]
        wanted = sorted([k for k in wm if k.startswith("model.vision_tower.") or k.startswith("model.mm_projector.")])
        from safetensors import safe_open
        state: dict[str, torch.Tensor] = {}
        files = sorted(set(wm[k] for k in wanted))
        for fn in files:
            p = str(Path(model_dir) / fn)
            with safe_open(p, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k in wm and (k.startswith("model.vision_tower.") or k.startswith("model.mm_projector.")):
                        state[k] = f.get_tensor(k)

        vision_sd = {k[len("model.vision_tower."):]: v for k, v in state.items() if k.startswith("model.vision_tower.")}
        info = vision.load_state_dict(vision_sd, strict=True)
        proj_sd = {k[len("model.mm_projector."):]: v for k, v in state.items() if k.startswith("model.mm_projector.")}
        proj.load_state_dict(proj_sd, strict=True)
        del state, vision_sd, proj_sd

        # attach so that state-dict paths match the MMedPO adapter keys:
        #   model.vision_tower.vision_tower.vision_model...
        #   model.mm_projector.0/2...
        self.lm.model.vision_tower = vision
        self.lm.model.mm_projector = proj
        self.vision = vision
        self.proj = proj
        vision.to(device=self.device, dtype=torch.bfloat16)
        proj.to(device=self.device, dtype=torch.bfloat16)

        # ---- optional LoRA adapter ---------------------------------------
        self.adapter = str(adapter) if adapter else None
        if adapter:
            from peft import PeftModel
            self.lm = PeftModel.from_pretrained(self.lm, str(adapter), is_trainable=False)
            # the PeftModel wraps the same LM object; vision/proj references stay valid
        self.lm.eval()
        for p in self.lm.parameters():
            p.requires_grad_(False)

        try:
            self.embed_layer = self.lm.get_input_embeddings()
        except Exception:
            self.embed_layer = self.lm.base_model.model.model.embed_tokens

        if verbose:
            alloc = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0
            print(f"[engine] ready adapter={self.adapter} gpu_alloc={alloc:.2f} GiB", flush=True)

    # ------------------------------------------------------------------ utils
    @torch.inference_mode()
    def build_ids(self, question: str, style: str = "v1") -> list[int]:
        prompt = build_prompt(question, style=style)
        pre, post = prompt.split("<image>")
        pre_ids = self.tokenizer(pre, add_special_tokens=True).input_ids
        post_ids = self.tokenizer(post, add_special_tokens=False).input_ids
        return list(pre_ids) + [IMAGE_TOKEN_INDEX] + list(post_ids)

    def load_image(self, image):
        if isinstance(image, (str, Path)):
            img = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            img = image.convert("RGB") if image.mode != "RGB" else image
            img = img.copy()
        else:
            raise TypeError(f"unsupported image type: {type(image)}")
        return img

    @torch.inference_mode()
    def image_features(self, image) -> torch.Tensor:
        img = self.load_image(image)
        bg = tuple(int(x * 255) for x in self.processor.image_mean)
        img = expand2square(img, bg)
        pv = self.processor(img, do_resize=True, size=336, return_tensors="pt")["pixel_values"]
        pv = pv.to(device=self.device, dtype=torch.bfloat16)
        h = self.vision(pv)                      # [1, 576, 1024]
        h = h.to(dtype=torch.bfloat16)
        return self.proj(h)[0]                   # [576, 4096]

    @torch.inference_mode()
    def prepare_inputs(self, question: str, image, style: str = "v1") -> torch.Tensor:
        ids = self.build_ids(question, style=style)
        assert ids.count(IMAGE_TOKEN_INDEX) == 1
        pos = ids.index(IMAGE_TOKEN_INDEX)
        # the -200 sentinel is not a valid embedding index: substitute a dummy id
        safe_ids = [i if i != IMAGE_TOKEN_INDEX else 0 for i in ids]
        id_t = torch.tensor([safe_ids], dtype=torch.long, device=self.device)
        emb = self.embed_layer(id_t)             # [1, L, 4096]
        feats = self.image_features(image)       # [576, 4096]
        inputs_embeds = torch.cat([emb[:, :pos, :], feats.unsqueeze(0).to(emb.dtype),
                                   emb[:, pos + 1:, :]], dim=1)
        return inputs_embeds

    # ---------------------------------------------------------------- generate
    @torch.inference_mode()
    def generate(self, question: str, image, max_new_tokens: int = 8,
                 do_sample: bool = False, temperature: float | None = None,
                 top_p: float | None = None, num_return_sequences: int = 1,
                 seed: int | None = None, style: str = "v1") -> list[str]:
        embeds = self.prepare_inputs(question, image, style=style)
        if seed is not None:
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))
        attn = torch.ones(embeds.shape[:2], dtype=torch.long, device=self.device)
        kw = dict(inputs_embeds=embeds, attention_mask=attn,
                  max_new_tokens=int(max_new_tokens),
                  do_sample=bool(do_sample),
                  num_return_sequences=int(num_return_sequences),
                  pad_token_id=self.tokenizer.pad_token_id or 0,
                  eos_token_id=self.tokenizer.eos_token_id or 2,
                  use_cache=True)
        if do_sample:
            kw["temperature"] = float(temperature if temperature is not None else 0.7)
            kw["top_p"] = float(top_p if top_p is not None else 0.9)
        out = self.lm.generate(**kw)
        # when inputs_embeds is passed, HF returns only the newly generated tokens
        texts = self.tokenizer.batch_decode(out, skip_special_tokens=True)
        return [t.strip() for t in texts]

    # ---------------------------------------------------------------- logprob
    @torch.inference_mode()
    def score_logprob(self, question: str, image, answer: str,
                      style: str = "v1") -> dict:
        embeds = self.prepare_inputs(question, image, style=style)  # [1,P,4096]
        P = embeds.shape[1]
        ans_ids = self.tokenizer(str(answer), add_special_tokens=False).input_ids
        ans_ids = list(ans_ids) + [int(self.tokenizer.eos_token_id or 2)]
        A = len(ans_ids)
        ans_t = torch.tensor(ans_ids, dtype=torch.long, device=self.device)
        ans_emb = self.embed_layer(ans_t).unsqueeze(0).to(embeds.dtype)
        full = torch.cat([embeds, ans_emb], dim=1)
        attn = torch.ones(full.shape[:2], dtype=torch.long, device=self.device)
        out = self.lm(inputs_embeds=full, attention_mask=attn,
                      use_cache=False, return_dict=True)
        logits = out.logits[0, P - 1:P - 1 + A, :].float()
        logp = torch.log_softmax(logits, dim=-1)
        tok_lp = logp.gather(-1, ans_t.unsqueeze(-1)).squeeze(-1)
        del out, logits, logp, full, embeds, attn
        return {
            "logprob_sum": float(tok_lp.sum().item()),
            "logprob_mean": float(tok_lp.mean().item()),
            "n_answer_tokens": int(A),
            "answer_token_logprobs": [float(x) for x in tok_lp.tolist()],
        }


def adapter_path_for(dataset: str, arm: str):
    """Return the MMedPO adapter path for a dataset arm (None for base arm)."""
    if arm in (None, "", "base"):
        return None
    if str(arm).lower() in ("mmedpo", "lora", "aligned"):
        return ADAPTERS[dataset]
    return arm


def make_engine(dataset: str | None = None, arm: str = "base", verbose: bool = True) -> LlavaMedEngine:
    if arm in (None, "", "base"):
        ap = None
    else:
        ap = adapter_path_for(dataset or "slake", arm)
    return LlavaMedEngine(ap, verbose=verbose)
