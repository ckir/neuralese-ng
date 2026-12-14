"""CPU-only diagnostic inspector for saved NeuralesePacket files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from neuralese.protocol import NeuralesePacket, load_packet

app = typer.Typer(add_completion=False, help="Inspect a saved NeuralesePacket.")
console = Console()


def _tensor_step_stats(tensor: torch.Tensor) -> dict[str, Any]:
    """Compute per-step norm, trajectory drift, and collapse diagnostics."""
    x = tensor.detach().float()
    l2_norms = torch.linalg.vector_norm(x, ord=2, dim=-1)
    rms_norms = torch.sqrt(torch.mean(x.pow(2), dim=-1))

    step_cosines: list[float] = []
    if x.shape[0] > 1:
        sims = F.cosine_similarity(x[:-1], x[1:], dim=-1)
        step_cosines = [round(float(s.item()), 4) for s in sims]

    # Check if all steps collapsed to nearly identical vectors or near-zero norms
    mean_adj_cos = sum(step_cosines) / len(step_cosines) if step_cosines else 0.0
    max_norm = float(l2_norms.max().item())
    min_norm = float(l2_norms.min().item())
    collapsed = bool((x.shape[0] > 1 and mean_adj_cos > 0.9995) or max_norm < 1e-6)

    per_step = []
    for idx in range(x.shape[0]):
        per_step.append(
            {
                "step": idx,
                "l2_norm": round(float(l2_norms[idx].item()), 4),
                "rms_norm": round(float(rms_norms[idx].item()), 4),
                "cos_to_prev": step_cosines[idx - 1] if idx > 0 else None,
            }
        )

    return {
        "shape": list(x.shape),
        "dtype": str(tensor.dtype),
        "min_l2": round(min_norm, 4),
        "max_l2": round(max_norm, 4),
        "mean_l2": round(float(l2_norms.mean().item()), 4),
        "mean_rms": round(float(rms_norms.mean().item()), 4),
        "mean_adjacent_cosine": round(mean_adj_cos, 4),
        "collapsed_warning": collapsed,
        "per_step": per_step,
    }


def analyze_packet(packet: NeuralesePacket) -> dict[str, Any]:
    """Analyze a NeuralesePacket's vectors, optional wire_embeds, and metadata."""
    result: dict[str, Any] = {
        "metadata": packet.metadata.model_dump(),
        "vectors": _tensor_step_stats(packet.vectors),
        "wire_embeds": _tensor_step_stats(packet.wire_embeds)
        if packet.wire_embeds is not None
        else None,
    }
    return result


@app.command()
def main(
    packet_path: Path = typer.Argument(..., help="Path to packet (.safetensors or prefix)."),
) -> None:
    """Inspect a saved NeuralesePacket on CPU."""
    packet = load_packet(packet_path, device="cpu")
    report = analyze_packet(packet)
    meta = report["metadata"]
    vec_stats = report["vectors"]

    console.print(
        Panel(
            f"source_model={meta['source_model']} | mode={meta['mode']} | space={meta['space']} "
            f"| layer={meta['layer_index']}\n"
            f"vectors={vec_stats['shape']} ({vec_stats['dtype']}) | "
            f"mean_l2={vec_stats['mean_l2']} | mean_rms={vec_stats['mean_rms']} | "
            f"mean_adj_cos={vec_stats['mean_adjacent_cosine']}\n"
            f"collapsed_warning={vec_stats['collapsed_warning']}",
            title=f"Neuralese Packet Summary ({packet_path})",
        )
    )

    table = Table(title="Per-Step Vector Trajectory")
    table.add_column("Step", justify="right", style="cyan")
    table.add_column("L2 Norm", justify="right")
    table.add_column("RMS Norm", justify="right")
    table.add_column("Cosine vs Prev", justify="right", style="magenta")
    for row in vec_stats["per_step"]:
        cos_str = f"{row['cos_to_prev']:.4f}" if row["cos_to_prev"] is not None else "-"
        table.add_row(str(row["step"]), f"{row['l2_norm']:.4f}", f"{row['rms_norm']:.4f}", cos_str)
    console.print(table)


if __name__ == "__main__":
    app()
