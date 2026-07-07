"""
Traffic Object Detector
=======================
Deep learning model for detecting vehicles, humans, trees, traffic signals,
and other objects on roads using YOLOv8 (Open Images V7 / COCO).

Detects: vehicles (car, bus, truck, motorcycle, bicycle), humans, trees,
         traffic lights, stop signs, and other roadside objects.

Usage:
  python traffic_detector.py video.mp4                         # Process video
  python traffic_detector.py video.mp4 --quick                 # Fast mode
  python traffic_detector.py --list-classes                    # See what's available
  python traffic_detector.py video.mp4 --model yolov8m.pt     # Custom model

Framework: Ultralytics YOLOv8 (PyTorch)
"""

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from tqdm import tqdm

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Config:
    """Central configuration for the detector."""

    # Model selection (searched in order; first found is used)
    # Larger models = better accuracy on fast-moving objects at the cost of speed
    preferred_models: List[str] = field(default_factory=lambda: [
        "yolov8x-oiv7.pt",      # Open Images V7 xlarge — best accuracy
        "yolov8l-oiv7.pt",      # Open Images V7 large
        "yolov8m-oiv7.pt",      # Open Images V7 medium — good balance
        "yolov8s-oiv7.pt",      # Open Images V7 small
        "yolov8n-oiv7.pt",      # Open Images V7 nano (lightest OIV7)
        "yolov8x.pt",           # COCO xlarge (fallback)
        "yolov8l.pt",           # COCO large
        "yolov8m.pt",           # COCO medium
        "yolov8s.pt",           # COCO small
        "yolov8n.pt",           # COCO nano
    ])

    # Detection confidence threshold
    conf_threshold: float = 0.35

    # Non-maximum suppression IoU threshold
    iou_threshold: float = 0.45

    # Output video codec
    output_codec: str = "mp4v"

    # Resize input frames for faster processing (None = original size)
    resize: Optional[Tuple[int, int]] = None

    # Show FPS overlay
    show_fps: bool = True

    # Show detection count overlay
    show_counts: bool = True

    # Output directory
    output_dir: str = "output"

    # Export detection data as CSV
    export_csv: bool = True

    # Frame sampling (1 = every frame, 2 = every 2nd frame, etc.)
    frame_step: int = 1

    # Object tracking (Ultralytics ByteTrack / BoT-SORT)
    use_tracking: bool = True
    tracker_type: str = "bytetrack.yaml"  # "botsort.yaml" or "bytetrack.yaml"

    # Max track history length for trail visualization
    track_history_len: int = 30

    # Apply motion deblur preprocessing (0 = off, >0 = kernel size, odd numbers only)
    deblur_strength: int = 0

    # Device override (None = auto-detect, "cuda:0" = GPU only, "cpu" = CPU only)
    device: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════════════════
# Category system — used for colour-coding detections
# ═══════════════════════════════════════════════════════════════════════════════

CATEGORY_COLORS = {
    "human":       (0,   255, 255),   # Cyan
    "vehicle":     (0,   255, 0),     # Green
    "traffic":     (0,   165, 255),   # Orange
    "tree":        (0,   100, 0),     # Dark Green
    "animal":      (255, 0,   255),   # Magenta
    "road":        (255, 255, 0),     # Yellow
    "other":       (128, 128, 128),   # Gray
}

# Keywords used to classify objects into categories.
# These are matched *case-insensitively* against the model's class names,
# so they work with both COCO and Open Images V7 class labels.
_CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "human": [
        "person", "human", "pedestrian", "man", "woman", "child",
        "cyclist", "rider", "driver", "crowd",
    ],
    "vehicle": [
        "car", "truck", "bus", "motorcycle", "bicycle", "van", "scooter",
        "taxi", "ambulance", "police_car", "police car", "rv", "school_bus",
        "school bus", "tow_truck", "tow truck", "go_kart", "go kart",
        "delivery_truck", "delivery truck", "segway", "train", "minivan",
        "suv", "pickup_truck", "pickup truck", "limousine", "golf_cart",
        "golf cart", "bike", "moped", "tricycle", "unicycle",
    ],
    "traffic": [
        "traffic_light", "traffic light", "traffic_lights", "traffic lights",
        "stop_sign", "stop sign", "traffic_sign", "traffic sign",
        "traffic_cone", "traffic cone", "road_barrier", "road barrier",
        "billboard", "fire_hydrant", "fire hydrant", "street_light",
        "street light", "bollard", "parking_meter", "parking meter",
        "pedestrian_crossing", "pedestrian crossing",
    ],
    "tree": [
        "tree", "palm_tree", "palm tree", "shrub", "bush", "houseplant",
        "christmas_tree", "christmas tree", "plant", "sprout", "flower",
        "vegetation", "foliage", "bush",
    ],
    "road": [
        "road", "sidewalk", "pavement", "median", "roundabout",
        "highway", "street", "lane",
    ],
    "animal": [
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
        "bear", "zebra", "giraffe", "deer", "squirrel", "rabbit",
        "pigeon", "crow", "duck", "goose",
    ],
}


def classify_object(class_name: str) -> str:
    """Categorize a detected object into a broad category using keyword matching."""
    name_lower = class_name.lower().replace("_", " ")

    for category, keywords in _CATEGORY_KEYWORDS.items():
        for kw in keywords:
            # Match whole words or partial — flexible enough for COCO & OIV7
            if kw in name_lower:
                return category
    return "other"


def get_color_for_category(category: str) -> Tuple[int, int, int]:
    """Get BGR colour for a detection category."""
    return CATEGORY_COLORS.get(category, CATEGORY_COLORS["other"])


def build_class_map_from_model(model: YOLO, is_oiv7: bool = False) -> Dict[int, str]:
    """
    Build a class-id → class-name dictionary from the loaded model,
    filtering only for classes relevant to traffic/road scenes.

    This is **model-aware**: instead of hardcoding IDs that may differ
    between model versions, it scans the model's own `names` attribute
    and keeps only classes whose name matches our category keywords.
    """
    all_names = model.names  # Dict[int, str]
    class_map: Dict[int, str] = {}

    for cid, cname in all_names.items():
        cleaned = cname.replace(" ", "_")
        cat = classify_object(cleaned)
        if cat != "other":
            class_map[cid] = cleaned

    return class_map


# ═══════════════════════════════════════════════════════════════════════════════
# Detection Engine
# ═══════════════════════════════════════════════════════════════════════════════

class TrafficDetector:
    """Main object detection engine using YOLOv8."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.model: Optional[YOLO] = None
        self.model_name: str = ""
        self.class_map: Dict[int, str] = {}

        # Track history for trail visualization: track_id -> list of (cx, cy)
        self.track_history: Dict[int, List[Tuple[float, float]]] = {}

        # Tracked objects count (reset each video)
        self.tracked_ids: set = set()

    def load_model(self, model_path: Optional[str] = None) -> str:
        """
        Load a YOLOv8 model.

        If *model_path* is given, use that file directly.  Otherwise try
        each entry in ``preferred_models`` in order and use the first one
        that loads successfully.  Ultralytics will auto-download models
        that are not present locally.

        Returns the model name (for display).
        """
        models_to_try = [model_path] if model_path else self.config.preferred_models

        for m in models_to_try:
            try:
                print(f"  Loading model: {m} ...")
                self.model = YOLO(m, task="detect")
                if self.config.device:
                    self.model.to(self.config.device)
                self.model_name = m

                # Build class map dynamically from the model's own label list
                self.class_map = build_class_map_from_model(self.model)

                model_type = "Open Images V7" if "oiv7" in m.lower() else "COCO"
                print(
                    f"  ✓ {model_type} model loaded — "
                    f"{len(self.class_map)} traffic-relevant classes detected"
                )
                return m

            except Exception as e:
                print(f"  ✗ Failed to load {m}: {e}")
                continue

        raise RuntimeError(
            "Could not load any model. Please install one of:\n"
            + "\n".join(f"  - {m}" for m in self.config.preferred_models)
        )

    def detect_frame(self, frame: np.ndarray) -> list:
        """
        Run detection on a single frame.

        When tracking is enabled (config.use_tracking), uses Ultralytics' built-in
        ByteTrack or BoT-SORT to maintain consistent track IDs across frames.
        This significantly improves accuracy with fast-moving objects.

        Returns a list of detections, each as a tuple:
            (x1, y1, x2, y2, confidence, class_id, class_name, track_id)
          where track_id is None if tracking is disabled.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if self.config.use_tracking:
            # Use tracking-aware inference — persists track state across frames
            results = self.model.track(
                frame,
                conf=self.config.conf_threshold,
                iou=self.config.iou_threshold,
                verbose=False,
                persist=True,
                tracker=self.config.tracker_type,
                device=self.config.device,
            )[0]
        else:
            results = self.model(
                frame,
                conf=self.config.conf_threshold,
                iou=self.config.iou_threshold,
                verbose=False,
                device=self.config.device,
            )[0]

        detections = []
        if results.boxes is not None:
            # Get track IDs if tracking is active
            track_ids = None
            if self.config.use_tracking and results.boxes.id is not None:
                track_ids = results.boxes.id.int().cpu().tolist()

            for i, box in enumerate(results.boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self.class_map.get(
                    cls_id,
                    results.names.get(cls_id, f"Class_{cls_id}"),
                )

                track_id = track_ids[i] if track_ids else None
                detections.append((x1, y1, x2, y2, conf, cls_id, cls_name, track_id))

                # Update track history for trail visualization
                if track_id is not None:
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    if track_id not in self.track_history:
                        self.track_history[track_id] = []
                    self.track_history[track_id].append((cx, cy))
                    # Keep only the last N positions
                    max_len = self.config.track_history_len
                    if len(self.track_history[track_id]) > max_len:
                        self.track_history[track_id].pop(0)
                    self.tracked_ids.add(track_id)

        return detections

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: list,
        show_labels: bool = True,
        show_conf: bool = True,
        show_track_ids: bool = True,
    ) -> None:
        """
        Draw bounding boxes and labels on **frame** (modified in-place).
        When tracking is active, also shows track IDs and draws movement trails.
        """
        for det in detections:
            # Unpack with optional track_id (backward compatible)
            x1, y1, x2, y2, conf, cls_id, cls_name = det[:7]
            track_id = det[7] if len(det) > 7 else None

            category = classify_object(cls_name)
            color = get_color_for_category(category)

            # Bounding box
            thickness = max(2, (x2 - x1) // 150)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # Label
            label_parts = []
            if show_labels:
                label_parts.append(cls_name.replace("_", " ").title())
            if show_track_ids and track_id is not None:
                label_parts.append(f"#{track_id}")
            if show_conf:
                label_parts.append(f"{conf:.2f}")

            if label_parts:
                label = " ".join(label_parts)
                (lw, lh), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                )
                # Place label above box, or inside if at top edge
                label_y = y1 - 10 if y1 - 10 > 10 else y1 + lh + 10
                cv2.rectangle(
                    frame,
                    (x1, label_y - lh - 4),
                    (x1 + lw + 4, label_y + 4),
                    color,
                    -1,
                )
                cv2.putText(
                    frame,
                    label,
                    (x1 + 2, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2,
                )

    def draw_trails(self, frame: np.ndarray) -> None:
        """Draw movement trails from track history (modified in-place)."""
        for track_id, positions in self.track_history.items():
            if len(positions) < 2:
                continue

            # Fade the trail from bright to dim
            for i in range(1, len(positions)):
                alpha = i / len(positions)
                thickness = max(1, int(alpha * 3))
                cv2.line(
                    frame,
                    (int(positions[i - 1][0]), int(positions[i - 1][1])),
                    (int(positions[i][0]), int(positions[i][1])),
                    (0, 255, 255),  # Yellow trail
                    thickness,
                    cv2.LINE_AA,
                )

    def draw_stats(
        self,
        frame: np.ndarray,
        detections: list,
        fps: float = 0.0,
        frame_idx: int = 0,
    ) -> None:
        """Draw a translucent stats overlay (FPS, frame, per-category counts)."""
        category_counts: Dict[str, int] = defaultdict(int)
        tracked_count = 0
        for det in detections:
            cls_name = det[6]
            category_counts[classify_object(cls_name)] += 1
            # Count unique tracked objects
            if len(det) > 7 and det[7] is not None:
                tracked_count += 1

        # Count unique active track IDs
        unique_tracks = len(self.track_history) if self.config.use_tracking else 0

        n_cats = len(category_counts)
        extra_lines = 4 if self.config.use_tracking else 2  # tracking info, total objects, plus categories
        stats_h = 30 + extra_lines * 22 + n_cats * 22

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (280, stats_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, dst=frame)

        y = 30
        if fps > 0:
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y += 22

        cv2.putText(frame, f"Frame: {frame_idx} | Objs: {len(detections)}",
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 22

        if self.config.use_tracking:
            tracker_name = "BT" if "bytetrack" in self.config.tracker_type else "BoT"
            cv2.putText(frame, f"Tracker: {tracker_name} | Tracks: {unique_tracks}",
                        (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1)
            y += 22

        for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
            color = get_color_for_category(cat)
            cv2.rectangle(frame, (20, y - 12), (32, y), color, -1)
            cv2.putText(frame, f"{cat.title()}: {count}", (38, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            y += 22


# ═══════════════════════════════════════════════════════════════════════════════
# Video Processing
# ═══════════════════════════════════════════════════════════════════════════════

def process_video(
    detector: TrafficDetector,
    video_path: str,
    output_path: str,
    csv_path: Optional[str] = None,
    config: Optional[Config] = None,
) -> Dict:
    """
    Process a video file frame by frame.

    Returns a dictionary of detection statistics.
    """
    cfg = config or Config()

    # Reset track history for fresh tracking per video
    detector.track_history.clear()
    detector.tracked_ids.clear()

    # Reset Ultralytics' internal tracker state between videos
    if cfg.use_tracking and hasattr(detector.model, 'predictor') and detector.model.predictor is not None:
        detector.model.predictor.trackers = None

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    # Video properties
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0

    print(f"\n  Video:      {os.path.basename(video_path)}")
    print(f"  Resolution: {orig_w}x{orig_h}")
    print(f"  Duration:   {duration:.1f}s @ {fps:.1f} FPS")
    print(f"  Frames:     {total_frames}")

    # Output dimensions
    out_w, out_h = cfg.resize if cfg.resize else (orig_w, orig_h)

    # Setup output directory & video writer
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*cfg.output_codec)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))

    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    # CSV writer
    csv_writer = None
    csv_file = None
    if csv_path and cfg.export_csv:
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_headers = [
            "frame", "class_id", "class_name", "category",
            "confidence", "x1", "y1", "x2", "y2",
            "bbox_width", "bbox_height",
        ]
        if cfg.use_tracking:
            csv_headers.append("track_id")
        csv_writer.writerow(csv_headers)

    # Processing loop
    frame_idx = 0
    processed_frames = 0
    total_detections = 0
    category_totals: Dict[str, int] = defaultdict(int)
    processing_times: List[float] = []

    progress = tqdm(total=total_frames, desc="Detecting", unit="frames", ncols=80)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Frame sampling
        if frame_idx % cfg.frame_step != 0:
            frame_idx += 1
            progress.update(1)
            continue

        # Resize if configured (work on a copy to keep the original if needed)
        work_frame = cv2.resize(frame, cfg.resize) if cfg.resize else frame

        # Edge sharpening preprocessing (helps define blurry object boundaries)
        if cfg.deblur_strength > 1 and cfg.deblur_strength % 2 == 1:
            kernel = np.array([
                [-1, -1, -1],
                [-1,  9, -1],
                [-1, -1, -1],
            ], dtype=np.float32) / (cfg.deblur_strength * 0.3)
            work_frame = cv2.filter2D(work_frame, -1, kernel)

        # Detect
        start = time.perf_counter()
        detections = detector.detect_frame(work_frame)
        elapsed = time.perf_counter() - start
        processing_times.append(elapsed)

        # Draw results on the working frame
        if detections:
            detector.draw_detections(work_frame, detections)

        # Draw movement trails for tracked objects
        if cfg.use_tracking:
            detector.draw_trails(work_frame)

        detector.draw_stats(work_frame, detections, fps=1.0 / elapsed, frame_idx=frame_idx)

        writer.write(work_frame)

        # Accumulate stats
        processed_frames += 1
        total_detections += len(detections)
        for det in detections:
            cls_name = det[6]
            category_totals[classify_object(cls_name)] += 1

        # CSV
        if csv_writer:
            for det in detections:
                x1, y1, x2, y2, conf, cls_id, cls_name = det[:7]
                track_id = str(det[7]) if len(det) > 7 and det[7] is not None else ""
                row = [
                    frame_idx, cls_id, cls_name, classify_object(cls_name),
                    f"{conf:.4f}", x1, y1, x2, y2,
                    x2 - x1, y2 - y1,
                ]
                if cfg.use_tracking:
                    row.append(track_id)
                csv_writer.writerow(row)

        frame_idx += 1
        progress.update(1)

    progress.close()
    cap.release()
    writer.release()

    if csv_file:
        csv_file.close()
        print(f"  📊 Detection data → {csv_path}")

    avg_time = float(np.mean(processing_times)) if processing_times else 0.0

    return {
        "video":              os.path.basename(video_path),
        "resolution":         f"{orig_w}x{orig_h}",
        "total_frames":       total_frames,
        "processed_frames":   processed_frames,
        "total_detections":   total_detections,
        "average_fps":        1.0 / avg_time if avg_time > 0 else 0,
        "average_ms_per_frame": avg_time * 1000,
        "unique_tracks":      len(detector.tracked_ids),
        "categories":         dict(category_totals),
        "output_video":       output_path,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CLI helpers
# ═══════════════════════════════════════════════════════════════════════════════

def print_stats(stats: Dict):
    """Pretty-print detection statistics."""
    print("\n" + "═" * 60)
    print("  📊 DETECTION RESULTS")
    print("═" * 60)
    for key, label in [
        ("video", "Video"),
        ("resolution", "Resolution"),
        ("total_frames", "Total frames"),
        ("processed_frames", "Processed"),
        ("total_detections", "Total objects"),
        ("unique_tracks", "Unique tracks"),
        ("average_fps", "Avg FPS"),
        ("average_ms_per_frame", "Avg time/frame"),
    ]:
        val = stats.get(key, "")
        if isinstance(val, float):
            print(f"  {label:15s}: {val:.1f} {'ms' if 'ms' in label else ''}")
        elif isinstance(val, int):
            print(f"  {label:15s}: {val:d}")
        else:
            print(f"  {label:15s}: {val}")
    print("─" * 60)
    print("  Detections by category:")
    for cat, count in sorted(stats.get("categories", {}).items(), key=lambda x: -x[1]):
        print(f"    {cat.title():15s}: {count:5d}")
    print("═" * 60)


def list_available_classes(detector: TrafficDetector):
    """Print all traffic-relevant classes the loaded model can detect."""
    print("\n  🌳 Traffic / road classes available in this model:\n")

    by_cat: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for cid, cname in sorted(detector.class_map.items()):
        by_cat[classify_object(cname)].append((cid, cname))

    for cat in ("human", "vehicle", "traffic", "tree", "road", "animal", "other"):
        items = by_cat.get(cat)
        if not items:
            continue
        print(f"  [{cat.upper()}]")
        for cid, cname in sorted(items, key=lambda x: x[1]):
            print(f"    ID {cid:3d}:  {cname.replace('_', ' ').title()}")
    print()


def show_video_preview(path: str):
    """Open a GUI window to preview the result video (safe on headless)."""
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return
        print("\n  ▶ Preview — press 'q' to close")
        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            cv2.imshow("Traffic Detection — Press 'q' to quit", frame)
            if cv2.waitKey(25) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
    except cv2.error:
        pass  # Headless environment — silently skip


# ═══════════════════════════════════════════════════════════════════════════════
# Entry-point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Traffic Object Detection using YOLOv8",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # Process video (auto-downloads model on first run)
  python traffic_detector.py video.mp4

  # Quick mode — nano model @ 640×640
  python traffic_detector.py video.mp4 --quick

  # Use a specific model / higher confidence
  python traffic_detector.py video.mp4 --model yolov8m-oiv7.pt --conf 0.5

  # Export to specific path, skip preview
  python traffic_detector.py video.mp4 -o result.mp4 --no-display

  # See what the model can detect
  python traffic_detector.py --list-classes --model yolov8s-oiv7.pt
""",
    )

    parser.add_argument("video", nargs="?", help="Input video file")
    parser.add_argument("--model", help="YOLOv8 model (.pt) — downloaded if absent")
    parser.add_argument("--conf", type=float, default=Config.conf_threshold,
                        help=f"Confidence threshold (default: {Config.conf_threshold})")
    parser.add_argument("--iou", type=float, default=Config.iou_threshold,
                        help=f"IoU threshold (default: {Config.iou_threshold})")
    parser.add_argument("--output", "-o", help="Output video path")
    parser.add_argument("--resize", nargs=2, type=int, metavar=("W", "H"),
                        help="Resize frames, e.g. 1280 720")
    parser.add_argument("--no-display", action="store_true",
                        help="Skip the final preview window")
    parser.add_argument("--frame-step", type=int, default=1,
                        help="Process every Nth frame (default: all)")
    parser.add_argument("--list-classes", action="store_true",
                        help="List relevant classes and exit")
    parser.add_argument("--no-csv", action="store_true",
                        help="Skip CSV export")
    parser.add_argument("--no-tracking", action="store_true",
                        help="Disable object tracking (uses plain detection)")
    parser.add_argument("--tracker", default="bytetrack.yaml",
                        choices=["bytetrack.yaml", "botsort.yaml"],
                        help="Tracking algorithm (default: bytetrack)")
    parser.add_argument("--deblur", type=int, default=0,
                        help="Edge sharpening strength (odd int, e.g. 3, 5, 7). Helps define blurry object boundaries.")
    parser.add_argument("--gpu-only", action="store_true",
                        help="Force GPU (CUDA) — fail if not available")
    parser.add_argument("--quick", action="store_true",
                        help="Use nano model @ 640×640 with lower threshold")

    args = parser.parse_args()

    # ── Configuration ────────────────────────────────────────────────────
    config = Config()
    config.conf_threshold = args.conf
    config.iou_threshold = args.iou
    config.export_csv = not args.no_csv
    config.frame_step = args.frame_step

    if args.resize:
        config.resize = tuple(args.resize)

    # Tracking & deblur
    config.use_tracking = not args.no_tracking
    config.tracker_type = args.tracker
    if args.deblur > 0:
        # Ensure odd kernel size
        config.deblur_strength = args.deblur if args.deblur % 2 == 1 else args.deblur + 1
        print(f"  Motion deblur: ON (kernel size {config.deblur_strength})")

    # Lower confidence threshold with tracking — tracker filters false positives
    if config.use_tracking and config.conf_threshold >= 0.35:
        config.conf_threshold = 0.25
        print(f"  Tracking ON → lowering conf threshold to {config.conf_threshold} (tracker filters FP)")

    # GPU-only mode — fail early if CUDA is not available
    if args.gpu_only:
        if not torch.cuda.is_available():
            print("\n  ✗  CUDA is not available on this system. Cannot use --gpu-only.")
            print("  Check your GPU drivers or try without --gpu-only (will auto-detect).\n")
            sys.exit(1)
        config.device = "cuda:0"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"  GPU-only: ON — using {gpu_name}")

    if args.quick:
        config.preferred_models = ["yolov8n-oiv7.pt", "yolov8n.pt"]
        config.resize = (640, 640)
        config.conf_threshold = 0.3
        config.use_tracking = False  # Tracking slows quick mode

    # ── Banner ──────────────────────────────────────────────────────────
    # Detect device info for banner
    device_label = "Auto"
    if config.device == "cuda:0":
        device_label = f"GPU ({torch.cuda.get_device_name(0)})"
    elif config.device:
        device_label = config.device
    else:
        if torch.cuda.is_available():
            device_label = f"GPU ({torch.cuda.get_device_name(0)})"
        else:
            device_label = "CPU"

    print("\n" + "═" * 60)
    print("  🚦 TRAFFIC OBJECT DETECTOR")
    print(f"  YOLOv8 · {device_label}")
    if config.use_tracking:
        tracker_label = "ByteTrack" if "bytetrack" in config.tracker_type else "BoT-SORT"
        print(f"  Tracking: {tracker_label}  |  Deblur: {'ON (kernel ' + str(config.deblur_strength) + ')' if config.deblur_strength > 0 else 'OFF'}")
    print("═" * 60)

    detector = TrafficDetector(config)
    detector.load_model(args.model)

    # ── List-classes mode ──────────────────────────────────────────────
    if args.list_classes:
        list_available_classes(detector)
        return

    # ── No video argument — show help ─────────────────────────────────
    if not args.video:
        print("\n  ⚠  No video file specified.")
        print("  See  python traffic_detector.py --help  for usage.\n")
        list_available_classes(detector)
        return

    if not os.path.exists(args.video):
        print(f"\n  ✗  File not found: {args.video}")
        sys.exit(1)

    # ── Prepare paths ──────────────────────────────────────────────────
    os.makedirs(config.output_dir, exist_ok=True)
    stem = Path(args.video).stem
    out_path = args.output or os.path.join(config.output_dir, f"{stem}_detected.mp4")
    csv_path = os.path.join(config.output_dir, f"{stem}_detections.csv")

    # ── Run ────────────────────────────────────────────────────────────
    try:
        stats = process_video(detector, args.video, out_path, csv_path, config)
        print_stats(stats)

        if not args.no_display:
            show_video_preview(out_path)

    except Exception as e:
        print(f"\n  ✗  Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
