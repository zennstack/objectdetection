# SmartGuide: Installation, Roboflow Configuration, and Setup Guide

This comprehensive handbook provides step-by-step instructions to set up, run, customize, train, and package the **SmartGuide Proof-of-Concept Obstacle Detection System** on a Windows environment.

---

## 1. Project Folder Structure

Once fully set up, your workspace directory will be organized as follows:

```text
ObjectDetection/
├── .env                       # Active environment configurations (contains API keys)
├── .env.example               # Template environment configuration file
├── .gitignore                 # standard Git exclusions
├── custom_dataset_plan.md     # Architectural plan for a custom smart cane dataset
├── requirements.txt           # Python library dependencies
├── smart_guide.py             # Main live multi-threaded webcam detection program
├── setup_guide.md             # This comprehensive system handbook
├── yolov8n.pt                 # Pre-trained YOLOv8 weights (auto-downloaded on first run)
├── detections/                # Folder containing screenshots captured by the system
│   ├── person_conf0.85_20260530_112000.jpg
│   └── chair_conf0.76_20260530_112045.jpg
└── mockups/                   # Mockup assets for reports and slides
    └── detection_mockup.png   # Premium UI representation mockup of active detection
```

---

## 2. Windows Installation Instructions

Follow these exact steps to prepare your system and run the prototype live.

### Step A: Install Python
Ensure Python 3.9, 3.10, or 3.11 is installed on your machine.
> [!IMPORTANT]
> During installation, **MUST** tick the checkbox that says **"Add Python to PATH"** or you will face command errors.

### Step B: Open PowerShell/Terminal
Navigate to your project directory. In Windows Explorer, go to the folder `c:\Users\vicar\OneDrive\Documents\Projects\ObjectDetection`, click on the address bar at the top, type `powershell`, and press Enter.

### Step C: Create a Python Virtual Environment
Creating a virtual environment ensures that the packages do not interfere with other software on your PC.
```powershell
python -m venv venv
```

### Step D: Activate the Virtual Environment
Activate the environment in your PowerShell console:
```powershell
.\venv\Scripts\Activate.ps1
```
*(You should now see `(venv)` prepended to your command line prompt).*

### Step E: Run the Exact Pip Installation Commands
Run these exact commands to install the required libraries:

```powershell
# 1. Ensure pip is up-to-date
python -m pip install --upgrade pip

# 2. Install all core project dependencies
pip install -r requirements.txt
```

#### Optional: GPU Acceleration (For NVIDIA Graphics Cards)
If you have an NVIDIA GPU, you can accelerate object detection to get **30+ FPS** (instead of 5-15 FPS on CPU) by installing CUDA-enabled PyTorch:
```powershell
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## 3. Configuring Roboflow Dataset & Models

Roboflow is used for organizing, labeling, and versioning your object detection datasets. Here is how to create a custom project or leverage existing public datasets.

### A. Creating a Custom Roboflow Project
1. Visit [Roboflow.com](https://roboflow.com/) and create a free account.
2. Click **Create New Project** in your dashboard.
3. Configure your project:
   * **Project Type:** Select `Object Detection (Bounding Boxes)`.
   * **What are you detecting?:** Enter `Obstacles` or `SmartGuide-PoC`.
4. Define your custom target classes:
   * `person`, `chair`, `table`, `bicycle`, `car`
5. Drag and drop your gathered images into the Roboflow upload interface.
6. Use the collaborative **Annotator Tool** to draw bounding boxes around the objects and label them with the correct classes.
7. Go to the **Generate** tab on the left.
   * Add a preprocessing step: `Resize to 640x640 (Stretch)`.
   * Click **Generate** to create Version 1 of your dataset.

### B. Exporting the Dataset for YOLOv8
1. Once Version 1 is generated, click **Export Dataset** in the top-right corner.
2. Select **YOLOv8** as the output format.
3. Select **"show download code"** and click **Continue**.
4. Roboflow will output a Python script snippet that looks like this:
   ```python
   from roboflow import Roboflow
   rf = Roboflow(api_key="YOUR_PRIVATE_API_KEY")
   project = rf.workspace("workspace-id").project("project-id")
   version = project.version(1)
   dataset = version.download("yolov8")
   ```
5. Running this code in a Python terminal will automatically download the images, labels, and `data.yaml` formatted specifically for YOLOv8 training!

### C. Retrieving your Private API Key & Model ID
* **API Key:** Click on your profile avatar in the upper right -> **Workspace Settings** -> **API Keys**. Copy the **Private API Key**.
* **Model ID:** After you train a model on Roboflow, the Model ID can be found under the **Deploy** tab. It is usually formatted as `project-name/version` (e.g. `smartguide-obstacle/1`).
* Paste these values into a `.env` file copied from `.env.example` in the project root to integrate them.

### D. Zero-Setup Option: Using Roboflow Universe Public Datasets
If you do not want to spend hours taking photos and drawing bounding boxes, you can leverage millions of free annotated images on **Roboflow Universe**:
1. Go to [Universe.roboflow.com](https://universe.roboflow.com/).
2. Search for: `"visually impaired obstacle detection"`, `"indoor obstacles"`, or `"sidewalk hazards"`.
3. Select a highly rated public dataset (e.g., a dataset containing chairs, tables, cars, people).
4. Click **Download this Dataset**.
5. Choose **YOLOv8** format, click **"show download code"**, and use the provided code to instantly download a professional, pre-labeled dataset to your machine!

---

## 4. Training Commands using Ultralytics YOLOv8

Once you have downloaded your dataset, you can train a custom-tailored YOLOv8 model directly.

### Via Command Line Interface (CLI)
Make sure you are in the directory containing `data.yaml` and run:
```powershell
yolo task=detect mode=train data=data.yaml model=yolov8n.pt epochs=100 imgsz=640 device=0 batch=16
```
*(If you do not have a dedicated NVIDIA GPU, change `device=0` to `device=cpu`).*

### Via Python Script
Create a simple training script (`train.py`):
```python
from ultralytics import YOLO

# Load base pre-trained model (weights transfer learning)
model = YOLO('yolov8n.pt') 

# Execute custom training
model.train(
    data='path/to/data.yaml', 
    epochs=100, 
    imgsz=640, 
    device=0, # Use GPU (0) or 'cpu'
    batch=16
)
```

After training finishes, your custom-trained weights file will be saved under:
`runs/detect/train/weights/best.pt`

Simply copy this `best.pt` file to your main directory and update `smart_guide.py` to load `best.pt` instead of `yolov8n.pt`:
```python
# In smart_guide.py (line 144)
model_name = "best.pt"
```

---

## 5. Improving Detection Performance

For a college capstone demonstration, smooth performance is critical. Here is how to fine-tune the system:

1. **Adjusting the Frame Size:**
   In `smart_guide.py`, we set a high-definition webcam stream:
   `cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)`
   If the computer is running slowly, lower this to standard definition in the code to boost the frame rate (FPS):
   ```python
   cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
   cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
   ```
2. **Optimizing Confidence Thresholds:**
   * If the model is showing false alarms (e.g. mistaking a box for a chair), increase `CONF_THRESHOLD` in `.env` to `0.6` or `0.7`.
   * If the model is missing obstacles, lower `CONF_THRESHOLD` to `0.4` or `0.35` to increase sensitivity.
3. **Lighting & Motion Blur:**
   * YOLO models perform best in well-lit environments. Ensure the demonstration space is brightly lit.
   * Hold the laptop or camera steady to avoid motion blur, which significantly reduces confidence scores.

---

## 6. Packaging the Project for School Demonstrations

To present this successfully as a college capstone proposal, package it for a seamless, professional experience.

### A. Create an Offline-Friendly Demonstration Bundle
In a classroom, you might have weak or no Wi-Fi. Set up the project to run **100% offline**:
1. Run the script once at home so `yolov8n.pt` downloads completely. It will save to your local folder.
2. Pre-create the `.env` file with offline defaults (`AUDIO_ALERTS_ENABLED=True`, `SAVE_DETECTION_SCREENSHOTS=True`).

### B. Single-Click Executor (.bat file)
Make it incredibly easy to start your demo during the presentation. In your workspace, create a file named `run_smartguide.bat` using a text editor and add the following lines:
```batch
@echo off
title SmartGuide Obstacle Detection System
echo ========================================================
echo Starting SmartGuide Live Webcam Obstacle Detector...
echo ========================================================
call venv\Scripts\activate
python smart_guide.py
pause
```
Double-clicking this file will automatically activate the virtual environment and start your live webcam detection program immediately!

### C. Visual Mockups for Slides
Use the pre-packaged premium mockup file:
* Locate `mockups/detection_mockup.png` inside your project folder.
* Embed this screenshot in your PowerPoint slides to show the target UI design and explain your system's output layout.
* Show the `detections/` directory during your presentation to prove that the system automatically archives screenshots with specific timestamps when hazards are detected.
