<div align="center">

# 🚦 Traffic Object Detector

**AI-powered real-time traffic monitoring using YOLOv8**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-brightgreen?logo=pytorch)](https://ultralytics.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10%2B-red?logo=opencv)](https://opencv.org)
[![GitHub](https://img.shields.io/badge/GitHub-Repo-181717?logo=github)](https://github.com/eddalanaveenkumar-ui/CodeAlpha_Object-detation)

<img src="https://github.com/eddalanaveenkumar-ui/CodeAlpha_Object-detation/raw/main/assets/demo.gif" alt="Traffic Detection Demo" width="720"/>

</div>

---

## 📋 Overview

Traffic Object Detector is a deep learning-based system that detects, classifies, and tracks objects in traffic videos. Built on **Ultralytics YOLOv8**, it supports both **Open Images V7 (601 classes)** and **COCO (80 classes)** models, with intelligent filtering for traffic-relevant objects.

### What It Can Detect

The system intelligently filters and categorizes objects into **6 main categories** with **100+ matching keywords**:

| Category | Objects Detected |
|----------|-----------------|
| 🚗 **Vehicles** | Car, Truck, Bus, Motorcycle, Bicycle, Van, Scooter, Taxi, Ambulance, Police Car, RV, School Bus, Tow Truck, Delivery Truck, Train, Minivan, SUV, Pickup Truck, Limousine, Golf Cart, Moped, Tricycle, and more |
| 🚶 **Humans** | Person, Pedestrian, Cyclist, Rider, Driver, Crowd, Man, Woman, Child |
| 🚦 **Traffic** | Traffic Light, Stop Sign, Traffic Sign, Traffic Cone, Road Barrier, Billboard, Fire Hydrant, Street Light, Bollard, Parking Meter, Pedestrian Crossing |
| 🌳 **Vegetation** | Tree, Palm Tree, Shrub, Bush, Plant, Flower, Vegetation, Foliage |
| 🛣️ **Road** | Road, Sidewalk, Pavement, Median, Roundabout, Highway, Street, Lane |
| 🐾 **Animals** | Bird, Cat, Dog, Horse, Sheep, Cow, Elephant, Bear, Deer, Bird, Squirrel, Rabbit |

> **Note:** With the Open Images V7 model (601 classes), the system detects the most objects. With COCO (80 classes), it detects a core subset. The system dynamically loads whatever model you provide and filters traffic-relevant classes automatically.

---

## ✨ Features

- **🎯 Multi-Object Detection** — Simultaneously detects cars, trucks, buses, pedestrians, traffic lights, and more
- **🔗 Object Tracking** — Built-in ByteTrack and BoT-SORT tracking for consistent object IDs across frames
- **🎨 Color-Coded Categories** — Each category gets a distinct bounding box color for easy identification
- **📊 Live Statistics Overlay** — FPS, frame count, per-category object counts, and tracker info on video
- **🔄 Movement Trails** — Visual trajectory lines for tracked objects showing movement patterns
- **📁 CSV Export** — Detailed detection data exported per frame for analysis
- **⚡ Multi-Model Support** — Works with any YOLOv8 model (Open Images V7, COCO, custom)
- **🔧 Configurable** — Adjustable confidence threshold, frame sampling, deblur, resize, and more
- **🚀 Quick Mode** — Process videos faster with nano model at reduced resolution
- **💻 GPU / CPU** — Auto-detects CUDA GPU; falls back to CPU gracefully

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- [Git LFS](https://git-lfs.com/) (if cloning model files locally)

### Installation

```bash
# Clone the repository
git clone https://github.com/eddalanaveenkumar-ui/CodeAlpha_Object-detation.git
cd CodeAlpha_Object-detation

# Install dependencies
pip install -r requirements.txt
```

> Models are auto-downloaded by Ultralytics on first run. No manual download needed.

### Run Detection

```bash
# Process a video (auto-downloads best available model)
python traffic_detector.py your_video.mp4

# Quick mode — faster processing
python traffic_detector.py your_video.mp4 --quick

# Use a specific model with higher confidence threshold
python traffic_detector.py your_video.mp4 --model yolov8m-oiv7.pt --conf 0.5

# Stream traffic camera URL
python traffic_detector.py rtsp://camera_ip:554/stream

# See all available detection classes
python traffic_detector.py --list-classes --model yolov8s-oiv7.pt
```

---

## 📖 Usage Guide

### Command-Line Options

| Argument | Description | Default |
|----------|-------------|---------|
| `video` | Input video file or stream URL | — |
| `--model` | YOLOv8 model path (.pt) | Auto-selected |
| `--conf` | Confidence threshold | `0.35` |
| `--iou` | IoU threshold for NMS | `0.45` |
| `--output`, `-o` | Output video path | `output/{name}_detected.mp4` |
| `--resize W H` | Resize frames (e.g. `1280 720`) | Original size |
| `--quick` | Nano model @ 640×640, lower threshold | Off |
| `--no-display` | Skip preview window | Off |
| `--frame-step N` | Process every Nth frame | `1` |
| `--no-csv` | Skip CSV export | Off |
| `--no-tracking` | Disable object tracking | Off |
| `--tracker` | Tracking algorithm: `bytetrack` or `botsort` | `bytetrack` |
| `--deblur N` | Edge sharpening (odd int: 3, 5, 7) | `0` (Off) |
| `--gpu-only` | Force GPU; fail if not available | Off |
| `--list-classes` | List detectable classes and exit | Off |

### Examples

```bash
# Full-featured: tracking, deblur, 4K video
python traffic_detector.py highway.mp4 --deblur 5 --tracker botsort

# High confidence detections only
python traffic_detector.py traffic.mp4 --conf 0.7

# Process every 3rd frame for speed
python traffic_detector.py long_video.mp4 --frame-step 3

# Force GPU with resize for high FPS
python traffic_detector.py stream.mp4 --gpu-only --resize 1280 720

# Export data for analysis (no preview)
python traffic_detector.py street.mp4 --no-display
```

---

## 🧠 How It Works

1. **Model Loading** — The system loads a YOLOv8 model (auto-downloading if needed) and builds a dynamic class map of traffic-relevant objects
2. **Frame Processing** — Each video frame is optionally resized, sharpened (deblur), then passed through the detection model
3. **Detection & Tracking** — Objects are detected with confidence scoring; tracking assigns consistent IDs across frames
4. **Visualization** — Bounding boxes, labels, movement trails, and live stats are overlaid on the output video
5. **Export** — Detection data is saved as CSV with per-frame coordinates, confidence, class, and track IDs

### Model Zoo

| Model | Dataset | Classes | Best For |
|-------|---------|---------|----------|
| `yolov8x-oiv7.pt` | Open Images V7 | 601 | Maximum accuracy |
| `yolov8l-oiv7.pt` | Open Images V7 | 601 | High accuracy, good balance |
| `yolov8m-oiv7.pt` | Open Images V7 | 601 | Best compromise |
| `yolov8n-oiv7.pt` | Open Images V7 | 601 | Fastest OIV7 (quick mode) |
| `yolov8x.pt` | COCO | 80 | High accuracy (fallback) |
| `yolov8n.pt` | COCO | 80 | Lightest & fastest |

---

## 📁 Project Structure

```
object-detection/
├── traffic_detector.py      # Main detection application
├── requirements.txt         # Python dependencies
├── .gitignore              # Git ignore rules
├── README.md               # This file
├── output/                 # Detection results
│   ├── *_detected.mp4     # Processed videos with overlays
│   └── *_detections.csv   # Per-frame detection data
└── assets/                 # Screenshots and media
```

---

## 📊 Sample Results

Example detection output from a highway traffic video:

| Metric | Value |
|--------|-------|
| Resolution | 2560×1440 (4K) |
| Total Objects Detected | 5,000+ |
| Unique Tracks | 50+ |
| Detection Categories | Vehicles, Humans, Traffic Signs |
| Avg Processing Time | ~35ms per frame (GPU) |

---

## 📝 LinkedIn Captions

### Option 1: Technical Deep-Dive

> 🚦 **Built a Real-Time Traffic Object Detection System with YOLOv8**
>
> Proud to share my latest project — an AI-powered traffic monitoring system that detects **100+ object types** including vehicles, pedestrians, traffic signs, and animals in real-time video.
>
> **Key Capabilities:**
> - 🚗 Detects 30+ vehicle types (car, truck, bus, motorcycle, train, ambulance, etc.)
> - 🚶 Real-time pedestrian and cyclist detection
> - 🚦 Traffic light and stop sign recognition
> - 🔗 ByteTrack object tracking with movement trails
> - 📊 Per-frame CSV data export for analytics
> - ⚡ GPU-accelerated with auto-fallback to CPU
>
> Built with Ultralytics YOLOv8, OpenCV, and PyTorch.
>
> 🔗 Check out the project: https://github.com/eddalanaveenkumar-ui/CodeAlpha_Object-detation
>
> #ComputerVision #AI #YOLOv8 #DeepLearning #TrafficMonitoring #Python #OpenCV #MachineLearning

### Option 2: Results-Oriented

> 🚦 **Traffic Detection AI — 100+ Object Types in Real-Time**
>
> Just completed an exciting computer vision project under CodeAlpha! This system can detect, classify, and track:
>
> 🚗 **Vehicles** — Cars, trucks, buses, motorcycles, trains, vans & more
> 🚶 **People** — Pedestrians, cyclists, drivers, crowds
> 🚦 **Traffic Infrastructure** — Lights, stop signs, cones, barriers
> 🌳 **Environment** — Trees, vegetation, roadside elements
>
> The system uses ByteTrack tracking to follow objects across frames, outputs detailed CSV data for analysis, and runs on both GPU and CPU.
>
> 🔗 https://github.com/eddalanaveenkumar-ui/CodeAlpha_Object-detation
>
> #CodeAlpha #Internship #ObjectDetection #AI #ComputerVision #YOLOv8 #Python

### Option 3: Short & Punchy

> 🚦 **AI Traffic Detection: 100+ Object Types, Real-Time Tracking**
>
> Built a YOLOv8-powered system that detects vehicles, pedestrians, traffic signs, and more from video — with ByteTrack object tracking, movement trails, and CSV analytics export.
>
> 🔗 https://github.com/eddalanaveenkumar-ui/CodeAlpha_Object-detation
>
> #AI #ComputerVision #YOLOv8 #TrafficDetection #DeepLearning #OpenCV #Python #CodeAlpha

---

## 📦 Dependencies

```
ultralytics>=8.3.0     # YOLOv8 framework
opencv-python>=4.10.0  # Video / image processing
torch>=2.4.0           # PyTorch backend
torchvision>=0.19.0    # PyTorch utilities
numpy>=1.26.0          # Numerical operations
tqdm>=4.66.0           # Progress bars
Pillow>=10.0.0         # Image processing
```

---

## 📄 License

This project is created for the **CodeAlpha Internship Program**.

---

<div align="center">
Made with 🚦 by Naveen Kumar
</div>
