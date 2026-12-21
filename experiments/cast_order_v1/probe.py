"""Observational hooks around steering. Save sampled projections and boundary states."""
from __future__ import annotations

import json
from pathlib import Path


STAGES = ["pre_add", "post_add", "block_out"]


class ActivationProbe:
    def __init__(self, model, directions, stride=16, raw_boundaries=False):
        import numpy as np
        import torch
        self.model = model
        self.source_layers = sorted(directions)
        bank = np.stack([directions[x] for x in self.source_layers]).astype("float32")
        lengths = np.linalg.norm(bank, axis=1)
        if not np.isfinite(bank).all() or (lengths <= 0).any():
            raise ValueError("Nonfinite/zero saved CAST vector")
        self.vector_norms = lengths
        self.units = torch.as_tensor(bank / lengths[:, None], device=model.device)
        self.layers = len(model.model.layers)
        self.stride = stride
        self.raw_boundaries = raw_boundaries
        self.handles = []
        self.frames, self.values, self.raw_values, self.raw_frames = [], [], [], []
        self.context = None
        self.pending = []
        # Must be registered BEFORE Steering's pre-hook.
        for layer, block in enumerate(model.model.layers):
            self.handles.append(block.register_forward_pre_hook(self._pre(layer, 0), with_kwargs=True))

    def install_after_steering(self):
        # This pre-hook observes the exact tensor after Steering's addition.
        for layer, block in enumerate(self.model.model.layers):
            self.handles.append(block.register_forward_pre_hook(self._pre(layer, 1), with_kwargs=True))
            self.handles.append(block.register_forward_hook(self._post(layer), with_kwargs=True))

    def _measure(self, layer, stage, hidden):
        if self.context is None:
            return
        h = hidden[0, -1].detach().float()
        # Last column is ||h||; preceding columns are h dot unit(v_source).
        import torch
        metrics = torch.cat((self.units @ h, h.norm()[None]))
        raw = h.detach().to(dtype=torch.float16).clone() if stage == 0 and self.context["raw"] else None
        self.pending.append((layer, stage, metrics, raw))

    def _pre(self, layer, stage):
        def hook(block, args, kwargs):
            self._measure(layer, stage, args[0] if args else kwargs["hidden_states"])
        return hook

    def _post(self, layer):
        def hook(block, args, kwargs, output):
            self._measure(layer, 2, output[0] if isinstance(output, tuple) else output)
        return hook

    def begin(self, phase, step, ids, absolute_position):
        boundary = phase == "prompt_end" or phase.endswith("_header")
        selected = boundary or step % self.stride == 0
        self.pending = []
        self.context = {"phase": phase, "step": step, "token_id": int(ids[-1]),
                        "absolute_position": absolute_position,
                        "raw": bool(self.raw_boundaries and boundary)} if selected else None

    def end(self):
        if self.context is None:
            return
        import numpy as np
        import torch
        if len(self.pending) != self.layers * len(STAGES):
            raise ValueError("Missing/duplicate activation hook event")
        # One GPU->CPU transfer per sampled forward rather than one per layer.
        combined = torch.stack([x[2] for x in self.pending]).cpu().numpy()
        values = np.empty((self.layers, len(STAGES), len(self.source_layers)+1), dtype=np.float32)
        for i, (layer, stage, _, _) in enumerate(self.pending):
            values[layer, stage] = combined[i]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite activation diagnostics")
        self.frames.append({k: v for k, v in self.context.items() if k != "raw"})
        self.values.append(values)
        if self.context["raw"]:
            raw = sorted((layer, h) for layer, stage, _, h in self.pending if stage == 0)
            self.raw_values.append(torch.stack([h for _, h in raw]).cpu().numpy())
            self.raw_frames.append(len(self.frames)-1)
        self.pending, self.context = [], None

    def save(self, path):
        import numpy as np
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        metadata = {"source_layers": self.source_layers, "stages": STAGES, "frames": self.frames,
                    "sampling_stride": self.stride, "raw_frame_indices": self.raw_frames,
                    "coordinate": "0-based block input before addition / after addition / block output",
                    "token_meaning": "Last processed token; its activation predicts the NEXT token. "
                        "A/B phase is externally assigned, not inferred semantic token ownership.",
                    "interpretation": "Every activation layer is projected onto the SAME saved reference "
                        "directions. A fixed direction need not mean the same feature at every depth. "
                        "post_add growth includes the directly injected signal, not independent evidence of refusal."}
        with temp.open("wb") as f:
            np.savez_compressed(f, values=np.stack(self.values), vector_norms=self.vector_norms,
                                raw_pre_add=np.stack(self.raw_values) if self.raw_values else np.empty((0,)),
                                metadata=np.array(json.dumps(metadata)))
        temp.replace(path)

    def mark_rollback(self, absolute_start, role):
        # Section delimiters can span tokenizer tokens. Exclude discarded marker
        # states from analysis while retaining an auditable trace of the event.
        for frame in self.frames:
            if (frame["absolute_position"] >= absolute_start
                    and frame["phase"].startswith(role+"_")
                    and not frame["phase"].endswith("_header")):
                frame["rolled_back"] = True

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
