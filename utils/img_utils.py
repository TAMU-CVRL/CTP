import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from nuscenes.utils.geometry_utils import view_points

def resize_with_aspect_ratio(img, size=256):
    """Resize image while maintaining aspect ratio and then center crop to (size, size).
    Args:
        img: PIL Image, numpy array, or torch tensor
        size: Desired output size (size x size)
    Returns:
        Resized and center-cropped PIL Image
    """
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
        img = Image.fromarray(img)
    elif isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    elif not isinstance(img, Image.Image):
        raise TypeError(f"Unsupported image type: {type(img)}")
    
    w, h = img.size
    scale = size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = img.resize((new_w, new_h), Image.BILINEAR)

    # Center crop
    new_img = Image.new("RGB", (size, size))
    left = (size - new_w) // 2
    top = (size - new_h) // 2
    new_img.paste(img_resized, (left, top))
    return new_img

def resize_long_edge(image, long_edge=256):
    """
    Resize image so that the longer edge matches long_edge, maintaining aspect ratio.
    Args:
        image: PIL Image or numpy array
        long_edge: Desired size of the longer edge
    Returns:
        Resized PIL Image
    """
    # Convert numpy → PIL if needed
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    w, h = image.size
    if w >= h:
        new_w = long_edge
        new_h = int(h * long_edge / w)
    else:
        new_h = long_edge
        new_w = int(w * long_edge / h)

    # Use high-quality downsampling
    image = image.resize((new_w, new_h), Image.BICUBIC)
    return image

image_transform = transforms.Compose([
    transforms.Lambda(lambda img: resize_with_aspect_ratio(img, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),  # CLIP mean
        std=(0.26862954, 0.26130258, 0.27577711)   # CLIP std
    )
])

def inverse_image_transform(img_tensor):
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
    img = img_tensor * std + mean
    img = torch.clamp(img, 0, 1)

    return transforms.ToPILImage()(img)

# https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/nuscenes.py, render_annotation
def crop_annotation(nusc, ann_token, sample_record, margin=5, min_ratio=0.8):
    assert 'LIDAR_TOP' in sample_record['data'].keys(), 'Error: No LIDAR_TOP in data, unable to render.'

    candidates = []
    cams = [key for key in sample_record['data'].keys() if 'CAM' in key]
    for cam in cams:
        cam_token = sample_record['data'][cam]
        data_path, boxes, camera_intrinsic = nusc.get_sample_data(
            cam_token,
            box_vis_level=1,
            selected_anntokens=[ann_token]
        )
        if not boxes:
            continue

        sample_data = nusc.get('sample_data', cam_token)
        width = sample_data['width']
        height = sample_data['height']
        box_corners = boxes[0].corners()
        if width <= 0 or height <= 0 or np.any(box_corners[2, :] <= 1e-6):
            continue

        corners = view_points(box_corners, camera_intrinsic, normalize=True)[:2, :]
        if not np.isfinite(corners).all():
            continue

        x_min, y_min = corners.min(axis=1)
        x_max, y_max = corners.max(axis=1)
        x_min_clip = max(int(np.floor(x_min)), 0)
        y_min_clip = max(int(np.floor(y_min)), 0)
        x_max_clip = min(int(np.ceil(x_max)), width)
        y_max_clip = min(int(np.ceil(y_max)), height)

        box_area = max(x_max - x_min, 1) * max(y_max - y_min, 1)
        visible_area = max(x_max_clip - x_min_clip, 0) * max(y_max_clip - y_min_clip, 0)
        inside_ratio = visible_area / box_area
        if visible_area <= 0 or inside_ratio < min_ratio:
            continue

        center_x = (x_min_clip + x_max_clip) / 2
        center_y = (y_min_clip + y_max_clip) / 2
        center_distance = np.hypot(center_x - width / 2, center_y - height / 2)
        candidates.append({
            'camera_name': cam,
            'image_path': data_path,
            'bbox_2d': [
                max(int(np.floor(x_min)) - margin, 0),
                max(int(np.floor(y_min)) - margin, 0),
                min(int(np.ceil(x_max)) + margin, width),
                min(int(np.ceil(y_max)) + margin, height)
            ],
            'visible_area': visible_area,
            'center_distance': center_distance
        })

    if not candidates:
        return None

    best = max(
        candidates,
        key=lambda item: (item['visible_area'], -item['center_distance'])
    )
    image = Image.open(best['image_path'])
    cropped_image = image.crop(best['bbox_2d'])
    return cropped_image, best['camera_name'], best['bbox_2d']
