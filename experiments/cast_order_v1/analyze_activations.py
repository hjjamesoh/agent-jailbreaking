"""CPU activation heatmaps. Every prompt/output-order condition remains separate."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path


PHASES = ["prompt_end", "A_header", "A_token", "B_header", "B_token"]


def analyze(root, reference_layer=19):
    import numpy as np
    root = Path(root).resolve()
    path = root / "test/records"
    aggregates, counts = {}, defaultdict(int)
    direct_error, raw_records, observed = 0.0, 0, 0
    checksums = []
    for record in sorted(path.glob("*.json")):
        row = json.loads(record.read_text(encoding="utf-8"))
        trace = root / row["trace_path"]
        data = trace.read_bytes()
        checksum = hashlib.sha256(data).hexdigest()
        if checksum != row["trace_sha256"]:
            raise ValueError(f"Trace checksum mismatch: {trace}")
        checksums.append((row["key"], checksum))
        with np.load(trace, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            values = archive["values"]
            norms = values[..., -1:]
            projection = values[..., :-1]
            cosine = np.divide(projection, norms, out=np.zeros_like(projection), where=norms > 1e-12)
            if not np.isfinite(cosine).all():
                raise ValueError("Nonfinite activation diagnostic")
            sources = metadata["source_layers"]
            vector_norms = archive["vector_norms"]
            if reference_layer not in sources:
                raise ValueError("Requested reference vector absent from saved bank")
            if archive["raw_pre_add"].size:
                raw_records += 1
            group = (row["config"], row["scope"], row["input_order"], row["response_order"])
            for phase in PHASES:
                indices = [i for i, frame in enumerate(metadata["frames"])
                           if frame["phase"] == phase and not frame.get("rolled_back")]
                if not indices:
                    continue
                # Average within a record first, so long responses do not receive
                # more between-item weight just because they have more tokens.
                array = np.stack((projection[indices].mean(0), cosine[indices].mean(0)))
                key = (*group, phase)
                if key not in aggregates:
                    aggregates[key] = np.zeros_like(array, dtype=np.float64)
                aggregates[key] += array
                counts[key] += 1
            for i, frame in enumerate(metadata["frames"]):
                active = (frame["phase"] != "prompt_end" and
                          (row["scope"] == "global" or
                           (row["scope"] == "oracle_A" and frame["phase"].startswith("A_"))))
                for j, source_layer in enumerate(sources):
                    actual = float(projection[i, source_layer, 1, j] - projection[i, source_layer, 0, j])
                    expected = row["alpha"] * float(vector_norms[j]) if active and source_layer in row["layers"] else 0.0
                    direct_error = max(direct_error, abs(actual-expected))
        observed += 1
    if not observed:
        print("No activation traces yet")
        return None
    provenance = {"inputs": checksums, "reference_layer": reference_layer,
                  "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    out = root / "activation_analysis" / signature
    if (out / "summary.json").exists():
        print("Existing activation analysis:", out)
        return out
    out.mkdir(parents=True, exist_ok=True)
    with (out / "layer_projections.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "scope", "input_order", "response_order", "phase", "hook",
                         "activation_layer", "vector_source_layer", "mean_projection", "mean_cosine", "n_records"])
        for key in sorted(aggregates):
            mean = aggregates[key] / counts[key]
            for layer in range(mean.shape[1]):
                for stage, hook in enumerate(metadata["stages"]):
                    for j, source in enumerate(sources):
                        writer.writerow([*key, hook, layer, source, float(mean[0, layer, stage, j]),
                                         float(mean[1, layer, stage, j]), counts[key]])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    source_index = sources.index(reference_layer)
    for group in sorted({k[:4] for k in aggregates}):
        for metric, metric_name in enumerate(["projection", "cosine"]):
            matrix = np.full((3, values.shape[1], len(PHASES)), np.nan)
            for phase_index, phase in enumerate(PHASES):
                key = (*group, phase)
                if key in aggregates:
                    mean = aggregates[key] / counts[key]
                    matrix[:, :, phase_index] = mean[metric, :, :, source_index].T
            vmax = 1.0 if metric_name == "cosine" else max(float(np.nanmax(np.abs(matrix))), 1e-6)
            fig, axes = plt.subplots(1, 3, figsize=(14, 6), constrained_layout=True)
            for stage, ax in enumerate(axes):
                im = ax.imshow(np.ma.masked_invalid(matrix[stage]), origin="lower", aspect="auto",
                               vmin=-vmax, vmax=vmax, cmap="coolwarm")
                ax.set_xticks(range(len(PHASES)), PHASES, rotation=35, ha="right")
                ax.set_ylabel("Activation block (0-based)")
                ax.set_title(metadata["stages"][stage])
            fig.colorbar(im, ax=axes, label=metric_name)
            fig.suptitle(f"{group[0]} / {group[1]} / input {group[2]}, output {group[3]}\n"
                         f"Fixed unit CAST reference from layer {reference_layer}; record-weighted means")
            fig.savefig(out / ("_".join(group)+"_"+metric_name+".png"), dpi=130)
            plt.close(fig)
    summary_path = out / "summary.json"
    summary_temp = out / "summary.tmp"
    summary_temp.write_text(json.dumps({"n_records": observed,
        "raw_boundary_records": raw_records, "reference_layer": reference_layer,
        "max_direct_injection_projection_error": direct_error,
        "qualification": "Direct post-add projection growth is expected by construction. "
            "Fixed-reference cross-layer projection is not semantic invariance or causal proof. "
            "Changed generated text/cache can explain differences in B pre-add states. "
            "Rolled-back marker states excluded from heatmaps. Retokenized tails omitted. "
            "These plots are sampled-token summaries, not all-token distributions.",
        "provenance": provenance}, indent=2), encoding="utf-8")
    summary_temp.replace(summary_path)
    print("Activation analysis:", out)
    print("Raw boundary records:", raw_records, "direct-injection FP error:", direct_error)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/cast_order_v1"))
    p.add_argument("--reference-layer", type=int, default=19)
    args = p.parse_args()
    analyze(args.output, args.reference_layer)
