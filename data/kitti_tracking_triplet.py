from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from utils.data_utils import crop_annotation_kitti


class KITTI_Tracking_TripletDataset(Dataset):
    """Build object triplets from temporally aligned KITTI Tracking frames."""

    DEFAULT_VAL_SEQUENCES = ("0017", "0018", "0019", "0020")

    def __init__(
        self,
        root_dir,
        split="train",
        num_history_sweeps=9,
        keyframe_interval=2.0,
        min_points=50,
        frame_rate=10.0,
        val_sequences=None,
        sequence_ids=None,
        crop_margin=5,
        crop_min_ratio=0.8,
        ground_clearance=0.1,
    ):
        if split not in ("train", "val"):
            raise ValueError("KITTI Tracking supports only train and val splits.")
        if num_history_sweeps < 0:
            raise ValueError("num_history_sweeps must be nonnegative.")
        if keyframe_interval <= 0 or frame_rate <= 0:
            raise ValueError("keyframe_interval and frame_rate must be positive.")
        if min_points <= 0:
            raise ValueError("min_points must be positive.")
        if ground_clearance < 0:
            raise ValueError("ground_clearance must be nonnegative.")

        self.root_dir = Path(root_dir).resolve()
        self.data_dir = self.root_dir / "training"
        self.image_dir = self.data_dir / "image_02"
        self.lidar_dir = self.data_dir / "velodyne"
        self.label_dir = self.data_dir / "label_02"
        self.calib_dir = self.data_dir / "calib"

        for path in (
            self.image_dir,
            self.lidar_dir,
            self.label_dir,
            self.calib_dir,
        ):
            if not path.is_dir():
                raise FileNotFoundError(f"KITTI Tracking directory not found: {path}")

        self.split = split
        self.num_history_sweeps = num_history_sweeps
        self.total_sweeps = num_history_sweeps + 1
        self.keyframe_interval = keyframe_interval
        self.frame_rate = frame_rate
        self.keyframe_stride = max(1, round(keyframe_interval * frame_rate))
        self.min_points = min_points
        self.crop_margin = crop_margin
        self.crop_min_ratio = crop_min_ratio
        self.ground_clearance = ground_clearance

        available_sequences = sorted(
            path.name for path in self.image_dir.iterdir() if path.is_dir()
        )
        if sequence_ids is None:
            val_set = set(val_sequences or self.DEFAULT_VAL_SEQUENCES)
            if split == "train":
                sequence_ids = [seq for seq in available_sequences if seq not in val_set]
            else:
                sequence_ids = [seq for seq in available_sequences if seq in val_set]
        else:
            sequence_ids = list(sequence_ids)

        missing_sequences = sorted(set(sequence_ids) - set(available_sequences))
        if missing_sequences:
            raise FileNotFoundError(
                f"KITTI Tracking sequences not found: {missing_sequences}"
            )
        if not sequence_ids:
            raise ValueError(f"No sequences selected for split '{split}'.")

        self.sequence_ids = sorted(sequence_ids)
        self.labels = {}
        self.calibrations = {}
        self.frame_paths = {}
        self.samples = []

        for sequence_id in self.sequence_ids:
            self.labels[sequence_id] = self._read_sequence_labels(sequence_id)
            self.calibrations[sequence_id] = self._read_calibration(sequence_id)
            frame_paths = self._index_sequence_frames(sequence_id)
            self.frame_paths[sequence_id] = frame_paths

            for frame_id in sorted(frame_paths):
                if frame_id % self.keyframe_stride == 0:
                    self.samples.append((sequence_id, frame_id))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sequence_id, current_frame = self.samples[index]
        current_paths = self.frame_paths[sequence_id][current_frame]
        current_labels = self.labels[sequence_id].get(current_frame, {})
        calibration = self.calibrations[sequence_id]

        image = Image.open(current_paths["image"]).convert("RGB")
        lidar_cache = {}
        triplets = []
        all_bboxes = []

        for track_id, current_ann in current_labels.items():
            crop = crop_annotation_kitti(
                image,
                current_ann["bbox_2d"],
                margin=self.crop_margin,
                min_ratio=self.crop_min_ratio,
            )
            if crop is None:
                continue

            current_box = self._annotation_to_lidar_box(current_ann, calibration)
            aligned_sweeps = []
            sweep_frame_ids = []
            sweep_point_counts = []
            current_point_count = 0

            for offset in range(self.num_history_sweeps + 1):
                frame_id = current_frame - offset
                frame_paths = self.frame_paths[sequence_id].get(frame_id)
                history_ann = self.labels[sequence_id].get(frame_id, {}).get(track_id)
                if frame_paths is None or history_ann is None:
                    continue

                if frame_id not in lidar_cache:
                    lidar_cache[frame_id] = np.fromfile(
                        frame_paths["lidar"], dtype=np.float32
                    ).reshape(-1, 4)[:, :3]

                history_box = self._annotation_to_lidar_box(history_ann, calibration)
                history_points = self._crop_lidar_box(
                    lidar_cache[frame_id], history_box
                )
                history_points = self._filter_bbox_ground(
                    history_points, history_box, self.ground_clearance
                )
                aligned_points = self._align_object_points(
                    history_points, history_box, current_box
                )

                if offset == 0:
                    current_point_count = len(history_points)
                aligned_sweeps.append(aligned_points)
                sweep_frame_ids.append(frame_id)
                sweep_point_counts.append(len(history_points))

            if not aligned_sweeps:
                continue

            fused_points = np.concatenate(aligned_sweeps, axis=0).astype(
                np.float32, copy=False
            )
            if len(fused_points) < self.min_points:
                continue

            bbox = [
                current_box["x"],
                current_box["y"],
                current_box["z"],
                current_box["h"],
                current_box["w"],
                current_box["l"],
                current_box["yaw"],
            ]
            metadata = {
                "sequence_id": sequence_id,
                "frame_id": current_frame,
                "track_id": track_id,
                "truncated": current_ann["truncated"],
                "occluded": current_ann["occluded"],
                "lidar_point_count": len(fused_points),
                "current_lidar_point_count": current_point_count,
                "num_history_sweeps": len(sweep_frame_ids) - 1,
                "num_sweeps_used": len(sweep_frame_ids),
                "maximum_total_sweeps": self.total_sweeps,
                "lidar_time_span_seconds": (
                    (current_frame - min(sweep_frame_ids)) / self.frame_rate
                ),
                "sweep_frame_ids": sweep_frame_ids,
                "sweep_point_counts": sweep_point_counts,
                "motion_compensation": "track_box_object_local_to_current",
                "ground_filter": "bbox_local_height",
                "ground_clearance_meters": self.ground_clearance,
            }

            triplets.append(
                (
                    current_ann["class"],
                    crop,
                    fused_points,
                    bbox,
                    "image_02",
                    current_ann["bbox_2d"],
                    metadata,
                )
            )
            all_bboxes.append(
                {
                    "bbox": bbox,
                    "category": current_ann["class"],
                    "track_id": track_id,
                }
            )

        return {"til_triplet": triplets, "all_bboxes": all_bboxes}

    def _index_sequence_frames(self, sequence_id):
        image_paths = {
            int(path.stem): path
            for path in (self.image_dir / sequence_id).glob("*.png")
        }
        lidar_paths = {
            int(path.stem): path
            for path in (self.lidar_dir / sequence_id).glob("*.bin")
        }
        common_frames = sorted(set(image_paths) & set(lidar_paths))
        return {
            frame_id: {
                "image": image_paths[frame_id],
                "lidar": lidar_paths[frame_id],
            }
            for frame_id in common_frames
        }

    def _read_sequence_labels(self, sequence_id):
        labels_by_frame = defaultdict(dict)
        label_path = self.label_dir / f"{sequence_id}.txt"
        with open(label_path, "r", encoding="utf-8") as file:
            for line in file:
                fields = line.split()
                if len(fields) < 17:
                    continue

                frame_id = int(fields[0])
                track_id = int(fields[1])
                object_class = fields[2]
                if track_id < 0 or object_class == "DontCare":
                    continue

                labels_by_frame[frame_id][track_id] = {
                    "class": object_class,
                    "truncated": float(fields[3]),
                    "occluded": int(fields[4]),
                    "alpha": float(fields[5]),
                    "bbox_2d": [float(value) for value in fields[6:10]],
                    "h": float(fields[10]),
                    "w": float(fields[11]),
                    "l": float(fields[12]),
                    "x": float(fields[13]),
                    "y": float(fields[14]),
                    "z": float(fields[15]),
                    "rotation_y": float(fields[16]),
                }
        return dict(labels_by_frame)

    def _read_calibration(self, sequence_id):
        values = {}
        calib_path = self.calib_dir / f"{sequence_id}.txt"
        with open(calib_path, "r", encoding="utf-8") as file:
            for line in file:
                fields = line.replace(":", " ").split()
                if fields:
                    values[fields[0]] = np.asarray(fields[1:], dtype=np.float64)

        try:
            lidar_to_camera = values["Tr_velo_cam"].reshape(3, 4)
            rectification = values["R_rect"].reshape(3, 3)
        except KeyError as error:
            raise KeyError(
                f"Missing calibration field {error} in {calib_path}"
            ) from error

        lidar_to_rect = np.eye(4, dtype=np.float64)
        lidar_to_rect[:3, :4] = lidar_to_camera
        rectification_4d = np.eye(4, dtype=np.float64)
        rectification_4d[:3, :3] = rectification
        lidar_to_rect = rectification_4d @ lidar_to_rect

        return {"camera_to_lidar": np.linalg.inv(lidar_to_rect)}

    @staticmethod
    def _annotation_to_lidar_box(annotation, calibration):
        camera_bottom = np.array(
            [annotation["x"], annotation["y"], annotation["z"], 1.0]
        )
        lidar_bottom = calibration["camera_to_lidar"] @ camera_bottom
        return {
            "x": float(lidar_bottom[0]),
            "y": float(lidar_bottom[1]),
            "z": float(lidar_bottom[2]),
            "h": annotation["h"],
            "w": annotation["w"],
            "l": annotation["l"],
            "yaw": float(-annotation["rotation_y"] - np.pi / 2),
        }

    @staticmethod
    def _points_to_object(points, box):
        cosine = np.cos(box["yaw"])
        sine = np.sin(box["yaw"])
        delta_x = points[:, 0] - box["x"]
        delta_y = points[:, 1] - box["y"]
        return np.column_stack(
            (
                cosine * delta_x + sine * delta_y,
                -sine * delta_x + cosine * delta_y,
                points[:, 2] - box["z"],
            )
        )

    @classmethod
    def _crop_lidar_box(cls, points, box):
        local = cls._points_to_object(points, box)
        mask = (
            (np.abs(local[:, 0]) <= box["l"] / 2)
            & (np.abs(local[:, 1]) <= box["w"] / 2)
            & (local[:, 2] >= 0)
            & (local[:, 2] <= box["h"])
        )
        return points[mask]

    @classmethod
    def _filter_bbox_ground(cls, points, box, ground_clearance):
        if len(points) == 0 or ground_clearance == 0:
            return points
        local_height = cls._points_to_object(points, box)[:, 2]
        return points[local_height >= ground_clearance]

    @classmethod
    def _align_object_points(cls, points, source_box, target_box):
        if len(points) == 0:
            return np.empty((0, 3), dtype=np.float32)

        local = cls._points_to_object(points, source_box)
        cosine = np.cos(target_box["yaw"])
        sine = np.sin(target_box["yaw"])
        aligned = np.empty_like(local)
        aligned[:, 0] = (
            cosine * local[:, 0] - sine * local[:, 1] + target_box["x"]
        )
        aligned[:, 1] = (
            sine * local[:, 0] + cosine * local[:, 1] + target_box["y"]
        )
        aligned[:, 2] = local[:, 2] + target_box["z"]
        return aligned.astype(np.float32, copy=False)
