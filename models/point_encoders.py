"""Point encoder factory with optional dependencies imported only when selected."""

from .pointnet2.pointnet2_encoder import PointNet2Encoder


def pc_backbone(name, device, options=None):
    name = name.strip().lower().replace("-", "_")
    options = dict(options or {})
    if name == "pointnet2":
        if options:
            raise ValueError("PointNet2 does not accept point_model_options")
        encoder = PointNet2Encoder()
    elif name == "litept_s":
        from .litept import LitePTEncoder
        encoder = LitePTEncoder(**options)
    else:
        raise ValueError(f"Unknown lidar encoder: {name}; choose PointNet2 or litept_s")
    return encoder.to(device)
