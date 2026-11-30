# Allow direct execution as python scripts/<name>.py from the repository root.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

# TripletBuilder.py
# ----------------------------------------
# Unified Dataset Extractor for NuScenes and KITTI Triplets
# ----------------------------------------

import argparse
from pathlib import Path
from utils.data_utils import save_triplet_dataset_jsonl
# nuScenes
from nuscenes.nuscenes import NuScenes
from data.nuscenes_data import NuscenesData
from data.nuscenes_triplet import Nuscenes_TripletDataset
# KITTI
from data.kitti_object_triplet import KITTI_Object_TripletDataset
from data.kitti_tracking_triplet import KITTI_Tracking_TripletDataset

def main():
    parser = argparse.ArgumentParser(description="Unified Dataset Extractor for NuScenes and KITTI Triplets")

    # --- Common Arguments ---
    parser.add_argument("--dataset", type=str,
                        choices=['nuscenes', 'kitti', 'kitti_tracking'], required=True,
                        help="Target dataset to process.")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Root directory of the raw dataset.")
    parser.add_argument("--save_path", type=str, default="dataset/",
                        help="Base directory to save output JSONL and images.")
    parser.add_argument("--split", type=str, choices=['train', 'val', 'test'], default='train',
                        help="Dataset split to process.")
    parser.add_argument("--image_format", type=str, choices=['png', 'jpg'], default='png',
                        help="Format for exported images.")
    parser.add_argument("--lidar_format", type=str, choices=['npy', 'txt'], default='npy',
                        help="Format for exported LiDAR data.")
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument("--resume", action="store_true",
                             help="Resume safely from an existing checkpoint.")
    output_mode.add_argument("--overwrite", action="store_true",
                             help="Start from frame zero and overwrite the JSONL.")
    parser.add_argument("--checkpoint_every", type=int, default=25,
                        help="Commit JSONL progress every N completed frames.")

    # --- NuScenes Specific Arguments ---
    parser.add_argument("--version", type=str, default="v1.0-trainval",
                        help="[NuScenes] Dataset version (e.g., v1.0-mini, v1.0-trainval)")
    parser.add_argument("--nusc_img_dir", type=str, default="nuscenes_image",
                        help="[NuScenes] Subfolder name for saved images.")
    parser.add_argument("--nusc_lidar_dir", type=str, default="nuscenes_lidar",
                        help="[NuScenes] Subfolder name for NuScenes LiDAR data.")
    parser.add_argument("--nusc_output_name", type=str, default=None,
                        help="[NuScenes] Output folder name. Defaults to a sweep-based name.")
    parser.add_argument("--num_history_sweeps", type=int, default=0,
                        help="[NuScenes] Historical LiDAR sweeps fused with the current frame.")
    parser.add_argument("--keyframe_interval", type=float, default=2.0,
                        help="[NuScenes] Seconds between processed keyframes within each scene.")
    parser.add_argument("--nusc_min_points", type=int, default=50,
                        help="[NuScenes] Min fused LiDAR points required inside a 3D box.")
    parser.add_argument("--nusc_ground_clearance", type=float, default=0.1,
                        help="[NuScenes] Remove bbox-local points within this distance above the box bottom.")

    # --- KITTI Specific Arguments ---
    parser.add_argument("--min_points", type=int, default=15,
                        help="[KITTI] Min LiDAR points required inside a 3D bounding box.")
    parser.add_argument("--kitti_img_dir", type=str, default="kitti_image",
                        help="[KITTI] Subfolder name for saved images.")
    parser.add_argument("--kitti_lidar_dir", type=str, default="kitti_lidar",
                        help="[KITTI] Subfolder name for KITTI LiDAR data.")

    # --- KITTI Tracking Specific Arguments ---
    parser.add_argument("--tracking_output_name", type=str,
                        default="kitti_tracking_triplets",
                        help="[KITTI Tracking] Output folder name.")
    parser.add_argument("--tracking_img_dir", type=str,
                        default="kitti_tracking_image",
                        help="[KITTI Tracking] Subfolder for saved image crops.")
    parser.add_argument("--tracking_lidar_dir", type=str,
                        default="kitti_tracking_lidar",
                        help="[KITTI Tracking] Subfolder for saved fused LiDAR.")
    parser.add_argument("--tracking_num_history_sweeps", type=int, default=9,
                        help="[KITTI Tracking] Historical target sweeps to fuse.")
    parser.add_argument("--tracking_keyframe_interval", type=float, default=2.0,
                        help="[KITTI Tracking] Seconds between selected frames.")
    parser.add_argument("--tracking_frame_rate", type=float, default=10.0,
                        help="[KITTI Tracking] LiDAR frame rate in Hz.")
    parser.add_argument("--tracking_min_points", type=int, default=50,
                        help="[KITTI Tracking] Min fused points inside an object.")
    parser.add_argument("--tracking_ground_clearance", type=float, default=0.1,
                        help="[KITTI Tracking] Remove bbox-local points below this height in meters.")
    parser.add_argument("--tracking_val_sequences", type=str,
                        default="0017,0018,0019,0020",
                        help="[KITTI Tracking] Comma-separated validation sequences.")

    args = parser.parse_args()

    if args.dataset == 'nuscenes':
        if args.split not in ['train', 'val']:
            print(f"[ERROR] NuScenes extraction supports ['train', 'val'], but '{args.split}' was provided.")
            exit(1)
    elif args.dataset == 'kitti':
        if args.split != 'train':
            print(f"[ERROR] KITTI dataset extraction currently only supports '--split train'.")
            exit(1)
    elif args.dataset == 'kitti_tracking':
        if args.split not in ['train', 'val']:
            print("[ERROR] KITTI Tracking extraction supports only train and val.")
            exit(1)

    # Create base save directory
    save_path = Path(args.save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    split_map = {'train': 0, 'val': 1, 'test': 2}
    split_idx = split_map[args.split]
    # ---------------------------------------------------------
    # NuScenes Dataset
    # ---------------------------------------------------------
    if args.dataset == 'nuscenes':
        print(f"[INFO] Initializing NuScenes ({args.version}) from {args.data_path}...")
        nusc = NuScenes(version=args.version, dataroot=args.data_path)

        # Initialize NuScenes data loaders
        raw_dataset = NuscenesData(
            nusc,
            split_idx,
            pre_frames=0,
            future_frames=0,
            triplet_only=True,
            num_history_sweeps=args.num_history_sweeps,
            keyframe_interval=args.keyframe_interval
        )
        wrapper_dataset = Nuscenes_TripletDataset(
            raw_dataset,
            min_points=args.nusc_min_points,
            ground_clearance=args.nusc_ground_clearance
        )

        # Setup output paths
        if args.nusc_output_name:
            folder_name = args.nusc_output_name
        elif args.num_history_sweeps == 0:
            folder_name = "nuscenes_triplets"
        else:
            total_sweeps = args.num_history_sweeps + 1
            folder_name = f"nuscenes_triplets_{total_sweeps}sweeps"
        save_folder = save_path / folder_name
        save_folder.mkdir(parents=True, exist_ok=True)

        rel_img_path = Path(args.nusc_img_dir) / args.split
        rel_lidar_path = Path(args.nusc_lidar_dir) / args.split
        jsonl_save_path = save_folder / f"nuscenes_triplet_{args.split}.jsonl"
        metadata_save_path = save_folder / f"nuscenes_triplet_{args.split}.json"

        print(f"[INFO] Loaded {len(wrapper_dataset)} samples. Starting extraction...")
        save_triplet_dataset_jsonl(
            wrapper_dataset,
            save_jsonl_path=str(jsonl_save_path),
            rel_image_dir=str(rel_img_path),
            rel_lidar_dir=str(rel_lidar_path),
            split=args.split,
            image_format=args.image_format,
            lidar_format=args.lidar_format,
            resume=args.resume,
            overwrite=args.overwrite,
            checkpoint_every=args.checkpoint_every,
            metadata_json_path=str(metadata_save_path),
            metadata_header={
                "dataset": {
                    "name": "nuscenes",
                    "version": args.version,
                    "split": args.split,
                    "source_root": str(Path(args.data_path).resolve())
                },
                "generation": {
                    "num_history_sweeps": args.num_history_sweeps,
                    "maximum_total_sweeps": args.num_history_sweeps + 1,
                    "keyframe_interval_seconds": args.keyframe_interval,
                    "min_points": args.nusc_min_points,
                    "minimum_visibility_token": 2,
                    "camera_min_inside_ratio": 0.8,
                    "camera_crop_margin_pixels": 5,
                    "ground_filter": True,
                    "ground_filter_method": "bbox_local_height",
                    "ground_clearance_meters": args.nusc_ground_clearance,
                    "coordinate_frame": "current_ego",
                    "image_format": args.image_format,
                    "lidar_format": args.lidar_format
                }
            },
            training_fields=("label", "image_path", "lidar_path"),
            training_filters={
                "num_sweeps_used": args.num_history_sweeps + 1
            },
            run_config={
                "dataset": args.dataset,
                "data_path": str(Path(args.data_path).resolve()),
                "version": args.version,
                "num_history_sweeps": args.num_history_sweeps,
                "keyframe_interval": args.keyframe_interval,
                "min_points": args.nusc_min_points,
                "ground_clearance": args.nusc_ground_clearance
            }
        )

    # ---------------------------------------------------------
    # KITTI Dataset
    # ---------------------------------------------------------
    elif args.dataset == 'kitti':
        # Map 'train/val/test' to KITTI folder structure ('training' or 'testing')
        kitti_split_dir = 'testing' if split_idx == 2 else 'training'

        print(f"[INFO] Loading KITTI Dataset from {args.data_path}/{kitti_split_dir}...")
        dataset = KITTI_Object_TripletDataset(
            root_dir=args.data_path,
            split=kitti_split_dir,
            min_points=args.min_points
        )

        # Setup output paths
        save_folder = save_path / "kitti_triplets"
        save_folder.mkdir(parents=True, exist_ok=True)

        rel_img_path = Path(args.kitti_img_dir) / args.split
        rel_lidar_path = Path(args.kitti_lidar_dir) / args.split
        jsonl_save_path = save_folder / f"kitti_triplet_{args.split}.jsonl"

        print(f"[INFO] Total frames in {args.split}: {len(dataset)}. Starting extraction...")
        save_triplet_dataset_jsonl(
            dataset,
            save_jsonl_path=str(jsonl_save_path),
            rel_image_dir=str(rel_img_path),
            rel_lidar_dir=str(rel_lidar_path),
            split=args.split,
            image_format=args.image_format,
            lidar_format=args.lidar_format,
            resume=args.resume,
            overwrite=args.overwrite,
            checkpoint_every=args.checkpoint_every,
            run_config={
                "dataset": args.dataset,
                "data_path": str(Path(args.data_path).resolve()),
                "min_points": args.min_points
            }
        )

    # ---------------------------------------------------------
    # KITTI Tracking Dataset
    # ---------------------------------------------------------
    elif args.dataset == 'kitti_tracking':
        val_sequences = [
            sequence.strip()
            for sequence in args.tracking_val_sequences.split(',')
            if sequence.strip()
        ]
        print(
            f"[INFO] Loading KITTI Tracking {args.split} split from "
            f"{args.data_path}..."
        )
        dataset = KITTI_Tracking_TripletDataset(
            root_dir=args.data_path,
            split=args.split,
            num_history_sweeps=args.tracking_num_history_sweeps,
            keyframe_interval=args.tracking_keyframe_interval,
            min_points=args.tracking_min_points,
            frame_rate=args.tracking_frame_rate,
            val_sequences=val_sequences,
            ground_clearance=args.tracking_ground_clearance,
        )

        save_folder = save_path / args.tracking_output_name
        save_folder.mkdir(parents=True, exist_ok=True)
        rel_img_path = Path(args.tracking_img_dir) / args.split
        rel_lidar_path = Path(args.tracking_lidar_dir) / args.split
        jsonl_save_path = save_folder / f"kitti_tracking_triplet_{args.split}.jsonl"
        metadata_save_path = save_folder / f"kitti_tracking_triplet_{args.split}.json"
        total_sweeps = args.tracking_num_history_sweeps + 1

        print(
            f"[INFO] Selected sequences: {', '.join(dataset.sequence_ids)}"
        )
        print(
            f"[INFO] Loaded {len(dataset)} keyframes. Starting extraction..."
        )
        save_triplet_dataset_jsonl(
            dataset,
            save_jsonl_path=str(jsonl_save_path),
            rel_image_dir=str(rel_img_path),
            rel_lidar_dir=str(rel_lidar_path),
            split=args.split,
            image_format=args.image_format,
            lidar_format=args.lidar_format,
            resume=args.resume,
            overwrite=args.overwrite,
            checkpoint_every=args.checkpoint_every,
            metadata_json_path=str(metadata_save_path),
            metadata_header={
                "dataset": {
                    "name": "kitti_tracking",
                    "split": args.split,
                    "source_root": str(Path(args.data_path).resolve()),
                    "sequences": dataset.sequence_ids,
                    "validation_sequences": val_sequences,
                },
                "generation": {
                    "num_history_sweeps": args.tracking_num_history_sweeps,
                    "maximum_total_sweeps": total_sweeps,
                    "frame_rate_hz": args.tracking_frame_rate,
                    "history_time_span_seconds": (
                        args.tracking_num_history_sweeps
                        / args.tracking_frame_rate
                    ),
                    "keyframe_interval_seconds": args.tracking_keyframe_interval,
                    "keyframe_stride": dataset.keyframe_stride,
                    "min_points": args.tracking_min_points,
                    "camera_min_inside_ratio": 0.8,
                    "camera_crop_margin_pixels": 5,
                    "ground_filter": True,
                    "ground_filter_method": "bbox_local_height",
                    "ground_clearance_meters": args.tracking_ground_clearance,
                    "coordinate_frame": "current_velodyne",
                    "motion_compensation": (
                        "track_box_object_local_to_current"
                    ),
                    "image_format": args.image_format,
                    "lidar_format": args.lidar_format,
                },
            },
            training_fields=("label", "image_path", "lidar_path"),
            training_filters={"num_sweeps_used": total_sweeps},
            run_config={
                "dataset": args.dataset,
                "data_path": str(Path(args.data_path).resolve()),
                "split": args.split,
                "num_history_sweeps": args.tracking_num_history_sweeps,
                "keyframe_interval": args.tracking_keyframe_interval,
                "frame_rate": args.tracking_frame_rate,
                "min_points": args.tracking_min_points,
                "ground_clearance": args.tracking_ground_clearance,
                "val_sequences": val_sequences,
            },
        )

    print(f"[SUCCESS] Extraction for {args.dataset.upper()} ({args.split}) finished.")

if __name__ == "__main__":
    main()
