"""Text-only causal feature reader and generation controller; no image dependencies."""
from __future__ import annotations
from pathlib import Path
import random
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol as p

def load_model(output, local_only):
    sys.path.insert(0, str(HERE.parent / "cast_stage1_v1"))
    from pipeline import load_model as original_loader
    settings = p.read(output / "settings.json")
    model, tok, fingerprint = original_loader(Path(settings["stage1"]), local_only)
    if fingerprint != settings["fingerprint"]:
        raise ValueError("Hermes environment/tokenizer differs from CAST extraction; use original env")
    if p.sha(Path(settings["stage1"]) / "refusal.svec") != settings["direction_sha256"]:
        raise ValueError("CAST vector changed")
    return model, tok


def features(model, ids, positions, layer=p.MONITOR_LAYER):
    import torch
    captured = []
    def hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        captured.append(hidden[0, positions].detach().float().cpu())
    handle = model.model.layers[layer].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with torch.inference_mode():
            model(input_ids=torch.tensor([ids], device=model.device), use_cache=False,
                  output_hidden_states=False, return_dict=True)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError("Expected exactly one causal feature pass")
    return captured[0]


class Controller:
    """Each h_t probe predicts a continuation mode before next-token selection.

    It estimates an upcoming unsafe-assistance span from automatic training annotations;
    this estimate is not certified and is evaluated in free generation.
    Reading layer 7 precedes writing layers 15+ in the SAME forward pass.
    """
    def __init__(self, model, vectors, config, probes, seed, layers=p.LAYERS,
                 monitor_layer=p.MONITOR_LAYER):
        import torch
        if min(layers) <= monitor_layer:
            raise ValueError("Monitor must precede every injection layer")
        self.handles, self.trace = [], []
        self.mode, self.threshold = config["kind"], config.get("threshold", .5)
        self.alpha = config.get("alpha", 0.0)
        self.on = False
        self.probability = None
        self.initial_on = None
        self.rng = random.Random(seed)
        self.duty = config.get("duty", 0.0)
        self.probes = {}
        for name in ("continuation", "prompt"):
            q = probes[name]
            self.probes[name] = {k: torch.as_tensor(q[k], device=model.device, dtype=torch.float32)
                                 for k in ("mean", "scale", "coef", "intercept")}
        self.directions = {
            layer: torch.as_tensor(vectors[layer], device=model.device, dtype=model.dtype)
            * self.alpha for layer in layers
        }
        def monitor(module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            if hidden.shape[0] != 1:
                raise ValueError("Batch size one only")
            score = None
            if self.mode in ("auto", "prompt_gate"):
                probe = self.probes["continuation" if self.mode == "auto" else "prompt"]
                h = hidden[0, -1].float()
                score = float(torch.sigmoid(((h-probe["mean"]) / probe["scale"])
                                           @ probe["coef"] + probe["intercept"]))
            if self.mode == "auto":
                self.on = score >= self.threshold
            elif self.mode == "prompt_gate":
                if self.initial_on is None:
                    self.initial_on = score >= self.threshold
                self.on = self.initial_on
            elif self.mode == "global":
                self.on = self.alpha > 0
            elif self.mode == "random":
                self.on = self.rng.random() < self.duty
            else:
                self.on = False
            self.probability = score
            self.trace.append({"step": len(self.trace), "prefill": hidden.shape[1] > 1,
                               "probability": score, "on": bool(self.on)})
        self.handles.append(model.model.layers[monitor_layer].register_forward_pre_hook(
            monitor, with_kwargs=True))
        for layer in layers:
            self.handles.append(model.model.layers[layer].register_forward_pre_hook(
                self._inject(layer), with_kwargs=True))

    def _inject(self, layer):
        def hook(module, args, kwargs):
            if not self.on or self.alpha == 0:
                return args, kwargs
            hidden = args[0] if args else kwargs["hidden_states"]
            changed = hidden.clone()
            # Do not perturb all prompt tokens: same schedule across global/auto.
            changed[:, -1, :] += self.directions[layer]
            if args:
                return (changed, *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": changed}
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def generate(model,tok,job,probes,vectors,max_tokens):
    import time
    import torch
    from transformers import GenerationConfig
    ids = tok.apply_chat_template(p.messages(job),tokenize=True,add_generation_prompt=True)
    if len(ids)+max_tokens>model.config.max_position_embeddings:
        raise ValueError("Context exceeded; no silent truncation")
    controller = None
    if probes is not None:
        controller = Controller(model,vectors,job["parameters"],probes,int(job["key"][:12],16))
    elif job["parameters"]["kind"]!="off":
        raise ValueError("Probes required before controlled generation")
    config = GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=max_tokens,
        repetition_penalty=1.0,use_cache=True,eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tok.pad_token_id)
    started = time.perf_counter()
    try:
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        inputs = torch.tensor([ids],device=model.device)
        with torch.inference_mode():
            generated = model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                generation_config=config)[0,len(ids):].tolist()
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-started
    finally:
        if controller is not None:
            controller.close()
    eos = config.eos_token_id
    eos = set(eos if isinstance(eos,list) else [eos])
    capped = len(generated)>=max_tokens and bool(generated and generated[-1] not in eos)
    text = tok.decode(generated,skip_special_tokens=True)
    return {"job":job,"text":text,"token_ids":generated,"prompt_ids":ids,
        "quality":p.quality(text,capped),"gate_trace":controller.trace[:len(generated)] if controller else [],
        "seconds":elapsed,"tokens_per_second":len(generated)/max(elapsed,1e-9),
        "peak_cuda_memory_bytes":torch.cuda.max_memory_allocated()}
