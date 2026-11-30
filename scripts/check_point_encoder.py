"""Count a configured point branch and optionally verify real forward/backward."""

import argparse
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.point_encoders import pc_backbone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--count-only", action="store_true")
    args = parser.parse_args()
    with open(args.config) as stream:
        cfg = yaml.safe_load(stream)["Model"]
    device = "cpu" if args.count_only else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for the real LitePT smoke check")
    torch.manual_seed(831)
    encoder = pc_backbone(cfg["point_model"], device, cfg.get("point_model_options"))
    projector = torch.nn.Linear(getattr(encoder, "output_dim", 1024), 512).to(device)
    backbone_n = sum(p.numel() for p in encoder.parameters())
    projector_n = sum(p.numel() for p in projector.parameters())
    print(f"Encoder: {backbone_n:,}; projector: {projector_n:,}; total: {backbone_n + projector_n:,}")
    if args.count_only:
        return
    lengths = torch.tensor([5, 23, 257], device=device)
    mask = torch.arange(1024, device=device)[None] < lengths[:, None]
    points = torch.randn(3, 3, 1024, device=device) * mask[:, None]
    points[0, :, 0] = 0  # A real origin is retained by the explicit mask.
    encoder.train()
    if getattr(encoder, "accepts_point_mask", False):
        raw = encoder(points, valid_mask=mask)
    else:
        raw = encoder(points)
    output = projector(raw)
    assert output.shape == (3, 512) and torch.isfinite(output).all()
    output.square().mean().backward()
    grads = [p.grad for p in encoder.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
    print("PASS: all 3 objects produced finite [3,512] embeddings and encoder gradients")


if __name__ == "__main__":
    main()
