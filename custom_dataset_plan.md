# SmartGuide: Custom YOLO Dataset Plan for Smart Cane Obstacle Detection

This document provides a comprehensive technical blueprint for designing, collecting, annotating, and training a custom YOLOv8 dataset optimized for a wearable **SmartGuide Smart Cane** system. 

Conventional obstacle detection focuses on standard household items (like chairs and tables). However, for a visually impaired user navigating the physical world, a smart cane system must prioritize **navigational safety, physical collision hazards, and ground terrain anomalies**.

---

## 1. Recommended Object Classes

To ensure comprehensive safety, the classes are divided into three critical hazard domains: **Ground Hazards, Body-Height Obstacles, and Upper-Body Collision Hazards**.

| Class Name | Hazard Domain | Description & Examples | Criticality |
| :--- | :--- | :--- | :--- |
| **`drop-off`** | Ground Hazards | Stairs going down, curbs, subway platform edges, open holes, construction trenches. | **CRITICAL (Fall Hazard)** |
| **`stair-up`** | Ground Hazards | Stairs and steps ascending ahead. | **High (Navigational)** |
| **`pothole-crack`** | Ground Hazards | Deep pavement cracks, potholes, major sidewalk displacement, uneven tiles. | **Medium (Tripping)** |
| **`pole`** | Body-Height | Streetlight poles, traffic light pillars, bollards, parking meters, vertical columns. | **High (Collision)** |
| **`low-hanging`** | Upper-Body | Low tree branches, street awnings, hanging signs, scaffolding crossbars. | **CRITICAL (Head Trauma)** |
| **`barrier`** | Body-Height | Construction cones, safety barricades, dynamic fences, temporary road blocks. | **High (Blocked Path)** |

> [!NOTE]
> **Why "low-hanging" is critical:** Traditional white canes only detect hazards at ground level. A head-level tree branch or awning is completely invisible to a physical cane, making a camera-based visual sensor uniquely valuable for preventing head injuries.

---

## 2. Dataset Sizing & Image Distribution

To train a robust YOLOv8 model capable of generalizing across varied real-world environments, we require a high-quality dataset of **10,000+ total annotated images**.

### Recommended Volume
* **Minimum Images per Class:** 1,500 highly diverse images.
* **Target Total Dataset:** 10,000 to 12,000 images.

### Train / Validation / Test Partitioning
A standard, reliable partition ratio should be used:
* **Train Set (70%):** ~7,000 images. Used by the network to learn weights.
* **Validation Set (20%):** ~2,000 images. Used during training to prevent overfitting and tune hyperparameters.
* **Test Set (10%):** ~1,000 images. Held-out dataset used purely for final validation of generalizability.

---

## 3. Data Collection Strategy

Data must reflect the actual physical context of a smart cane user. Gathering clean, academic, front-facing eye-level images will cause the model to fail in production.

### Camera Perspective & Setup
* **Angle:** The camera must be mounted at **waist or chest height** (~1.0 to 1.2 meters above the ground), pointing downwards at a **15 to 20-degree angle**. This replicates a cane-mounted wide-angle camera or chest harness.
* **Field of View (FoV):** A wide-angle lens (90° to 120° horizontal FoV) is recommended to capture both ground drop-offs and overhead branches.

### Environmental & Light Diversity
* **Lighting Conditions:** Gather data across dynamic periods:
  * *Bright sunlight* (high contrast, strong shadows).
  * *Overcast/Cloudy* (soft shadows, flat colors).
  * *Golden hour/Dusk* (low light, warm colors, long shadows).
  * *Night/Artificial street lighting* (high noise, localized light cones).
* **Weather Conditions:** Collect wet-weather datasets (rainy, damp sidewalks) to train the model to ignore reflective wet pavements that mimic open drop-offs.
* **Scenic Diversity:** Split data collection evenly:
  * **50% Urban Outdoors:** City sidewalks, intersections, subway stations, park paths.
  * **30% Suburban Outdoors:** Residential roads, gravel pathways, grassy fields.
  * **20% Indoors:** Office hallways, stairwells, shopping centers, train terminals.

### Frame Extraction Methodology
Record 1080p/4K video at 30 FPS, and extract frames at **1 frame per second (1 FPS)**. Do not extract consecutive frames, as near-identical consecutive frames cause heavy model overfitting.

---

## 4. Annotation Guidelines

High-quality bounding boxes are crucial. Poorly drawn bounding boxes inject heavy noise into the loss functions during training.

### Bounding Box Rules
1. **Tight Borders:** Bounding boxes must tightly hug the outer edges of the object. No excess background margin should be included.
2. **Handle Occlusion:** If an obstacle is partially hidden (e.g., a pothole behind a construction cone):
   * Annotate it *only* if at least **30% of the object is visible**.
   * Draw the bounding box over the visible portion. Do not guess the hidden part.
3. **Truncation:** If an object is cut off at the edge of the screen:
   * Label it and draw the bounding box right up to the image edge pixel `(x=0, y=0)` or `(x=width, y=height)`.
4. **Nested Objects:** Do not draw a single box for overlapping instances. Label each instance (e.g., three separate `pole` boxes if three poles are close together).
5. **Minimum Size:** Do not label extremely distant objects (smaller than 20x20 pixels) as they do not pose an immediate physical hazard and will dilute the network's local focus.

---

## 5. Dataset Folder Structure

YOLOv8 expects a strict directory structure linking images and labels. We define this below:

```text
smart_cane_dataset/
├── data.yaml                  # Core configuration file defining paths and classes
├── train/
│   ├── images/
│   │   ├── frame_0001.jpg
│   │   └── frame_0002.jpg
│   └── labels/
│       ├── frame_0001.txt     # Bounding boxes matching frame_0001.jpg
│       └── frame_0002.txt
├── val/
│   ├── images/
│   │   └── frame_1001.jpg
│   └── labels/
│       └── frame_1001.txt
└── test/
    ├── images/
    │   └── frame_2001.jpg
    └── labels/
        └── frame_2001.txt
```

### Format of Annotation Labels (`.txt` files)
Each text file containing labels uses standard YOLO coordinates: normalized float values relative to the image dimensions.
```text
<class_id> <x_center> <y_center> <width> <height>
```
* **Example (`frame_0001.txt`):** A `drop-off` (Class index 0) in the lower half of the frame:
  ```text
  0 0.5012 0.7523 0.8240 0.2850
  ```

### Content of `data.yaml`
```yaml
path: C:/Users/vicar/OneDrive/Documents/Projects/ObjectDetection/smart_cane_dataset  # Absolute dataset path
train: train/images
val: val/images
test: test/images

nc: 6
names:
  0: drop-off
  1: stair-up
  2: pothole-crack
  3: pole
  4: low-hanging
  5: barrier
```

---

## 6. Training Recommendations & Hyperparameters

For real-time edge processing (such as on a wearable processing unit like a Raspberry Pi 5, Jetson Nano, or an iPhone/Android device on the smart cane):

### Model Selection
* **Recommended Base Model:** `yolov8s.pt` (YOLOv8 Small) or `yolov8m.pt` (YOLOv8 Medium).
* *Rationale:* `yolov8n` (nano) is extremely fast but can suffer from high false-negative rates on smaller ground hazards. `yolov8s` represents the optimal sweet spot between inference speed (30+ FPS on edge devices) and high recall accuracy.

### Hyperparameter Settings
Run your local training using these specialized configurations:

```python
from ultralytics import YOLO

# Load the base model
model = YOLO('yolov8s.pt')

# Execute custom training
results = model.train(
    data='data.yaml',
    epochs=120,             # Sufficient epochs for convergence
    imgsz=640,              # Standard YOLO resolution
    batch=32,               # Adjust based on GPU VRAM (16 or 32 is optimal)
    device=0,               # Set to 'cuda' (0) for Nvidia GPU, or 'cpu'
    workers=8,              # Multi-threaded data loading
    patience=25,            # Early stopping patience to prevent overfitting
    lr0=0.01,               # Initial learning rate
    lrf=0.01,               # Final learning rate fraction
    momentum=0.937,
    weight_decay=0.0005,
    # Data Augmentation values designed for outdoor/indoor shifting
    mosaic=1.0,             # Enable Mosaic augmentation (crucial for small poles)
    mixup=0.15,             # Blend images to handle crowd/overlapping scenarios
    degrees=10.0,           # Slight tilt rotation simulating cane movement
    perspective=0.0005,     # Perspective shifts
    flipud=0.0,             # Visual ground must stay ground; do not flip vertically!
    fliplr=0.5,             # 50% chance of horizontal flip
)
```

---

## 7. Expected Accuracy Metrics (Benchmarks)

A high-performance capstone prototype must establish realistic target benchmarks for visual evaluation metrics.

| Metric | Target Value | Verification Context |
| :--- | :--- | :--- |
| **mAP@50** | **82% – 88%** | Overall Mean Average Precision at an IoU threshold of 0.5. |
| **mAP@50-95** | **55% – 62%** | Standard COCO evaluation average over multiple thresholds. |
| **Recall (Overall)** | **> 90%** | Crucial! For visually impaired navigation, a *false alarm* is mildly annoying, but a *missed obstacle* (false negative) could cause a fall. We prioritize high Recall over extreme Precision. |

### Class-Specific Expected Performance
* **`pole` & `barrier`:** (Expected mAP@50: **~92%**) - Rigid, high-contrast, structured shapes that are highly distinct.
* **`drop-off`:** (Expected mAP@50: **~78%**) - Challenging as a drop-off is "empty space" rather than a positive object. Requires distinct sidewalk borders.
* **`low-hanging`:** (Expected mAP@50: **~75%**) - Extremely variable due to different foliage structures and branches.
