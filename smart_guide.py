import os
import cv2
import time
import queue
import threading
from datetime import datetime
from dotenv import load_dotenv
from ultralytics import YOLO

# Load environment variables
load_dotenv()

# ==========================================
# CONFIGURATION & PARAMETERS
# ==========================================
# Try to load values from .env, or use safe defaults
CONF_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.5))
AUDIO_ENABLED = os.getenv("AUDIO_ALERTS_ENABLED", "True").lower() == "true"
AUDIO_COOLDOWN = float(os.getenv("AUDIO_COOLDOWN_SECONDS", 4.0))
SAVE_SCREENSHOTS = os.getenv("SAVE_DETECTION_SCREENSHOTS", "True").lower() == "true"
WEBCAM_INDEX = int(os.getenv("WEBCAM_INDEX", 0))

# Target classes we want to monitor (YOLOv8 default COCO indices)
# 0: person, 1: bicycle, 2: car, 56: chair, 60: dining table (mapped to table)
TARGET_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    56: "chair",
    60: "table"  # dining table in COCO
}

# Mapping of detected classes to their specific speech phrase
VOICE_PHRASES = {
    "person": "Person detected ahead",
    "chair": "Chair detected ahead",
    "table": "Table detected ahead",
    "car": "Vehicle detected ahead",
    "bicycle": "Vehicle detected ahead"
}

# Colors for bounding boxes (BGR format for OpenCV)
CLASS_COLORS = {
    "person": (0, 255, 0),    # Bright Neon Green
    "chair": (255, 144, 30),  # Steel Blue
    "table": (0, 165, 255),   # Bright Orange
    "car": (0, 0, 255),       # Vibrant Red
    "bicycle": (255, 0, 255)  # Purple/Magenta
}
DEFAULT_COLOR = (255, 255, 255)

# Ensure folders exist
os.makedirs("detections", exist_ok=True)

# ==========================================
# MULTI-THREADED TEXT-TO-SPEECH SYSTEM
# ==========================================
speech_queue = queue.Queue()

def tts_worker():
    """Background worker that processes voice alerts sequentially without blocking the main webcam thread."""
    try:
        import pythoncom
        pythoncom.CoInitialize()
    except Exception as e:
        pass  # pythoncom might not be installed or needed on non-Windows platforms
        
    engine = None
    try:
        import pyttsx3
        engine = pyttsx3.init()
        # Configure speech properties for maximum clarity
        engine.setProperty("rate", 160)   # Clear, paced pronunciation
        engine.setProperty("volume", 1.0) # Maximum volume
        
        # Select a friendly voice (typically index 1 is female, 0 is male in Windows)
        voices = engine.getProperty("voices")
        if len(voices) > 1:
            engine.setProperty("voice", voices[1].id) # Select default natural-sounding voice
            
        print("[TTS Engine] Background Voice Alert Thread active.")
    except Exception as e:
        print(f"\n[TTS Error] Failed to initialize pyttsx3 engine: {e}")
        print("Continuing execution with VOICE ALERTS DISABLED. Check your Windows audio drivers.\n")

    while True:
        text = speech_queue.get()
        if text is None: # Exit signal
            break
        try:
            if engine is not None:
                engine.say(text)
                engine.runAndWait()
            else:
                # Try a late initialization in case the driver was busy
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty("rate", 160)
                engine.setProperty("volume", 1.0)
                voices = engine.getProperty("voices")
                if len(voices) > 1:
                    engine.setProperty("voice", voices[1].id)
                engine.say(text)
                engine.runAndWait()
        except Exception as e:
            print(f"[TTS Warning] Error speaking text '{text}': {e}")
            # Try resetting the engine on error
            try:
                import pyttsx3
                engine = pyttsx3.init()
            except:
                engine = None
        finally:
            speech_queue.task_done()

    try:
        import pythoncom
        pythoncom.CoUninitialize()
    except:
        pass

# Start TTS background thread
tts_thread = threading.Thread(target=tts_worker, daemon=True)
tts_thread.start()

# Track cooldowns to prevent spamming audio/screenshots
last_alert_time = {}
last_screenshot_time = {}
last_seen_time = {}  # Tracks when a class was last detected in a frame

def trigger_voice_alert(class_name, x_center, frame_width):
    """Queues a voice alert with localized directions based on horizontal positions."""
    if not AUDIO_ENABLED:
        return
        
    current_time = time.time()
    last_triggered = last_alert_time.get(class_name, 0)
    last_seen = last_seen_time.get(class_name, 0)
    
    # Check if this is a fresh detection (object wasn't in frame for at least 1.5 seconds)
    is_new_detection = (current_time - last_seen) > 1.5
    
    # Trigger alert if it's a new detection OR if the cooldown has expired for a continuous object
    if is_new_detection or (current_time - last_triggered >= AUDIO_COOLDOWN):
        # Determine the direction based on horizontal center of bounding box
        if x_center < frame_width / 3:
            direction = "on your left"
        elif x_center > (2 * frame_width) / 3:
            direction = "on your right"
        else:
            direction = "ahead"
            
        # Customize phrase dynamically based on class and direction
        if class_name == "person":
            phrase = f"Person detected {direction}"
        elif class_name == "chair":
            phrase = f"Chair detected {direction}"
        elif class_name == "table":
            phrase = f"Table detected {direction}"
        elif class_name in ["car", "bicycle"]:
            phrase = f"Vehicle detected {direction}"
        else:
            phrase = f"{class_name.capitalize()} detected {direction}"
            
        speech_queue.put(phrase)
        last_alert_time[class_name] = current_time
        print(f"[Speech Triggered] '{phrase}' (Position: {direction}, New Detection: {is_new_detection})")
        
    # Update the last seen timestamp for this class
    last_seen_time[class_name] = current_time

def capture_detection(frame_annotated, class_name, confidence):
    """Saves a screenshot of the detection to the detections/ folder."""
    if not SAVE_SCREENSHOTS:
        return
        
    current_time = time.time()
    last_saved = last_screenshot_time.get(class_name, 0)
    
    # Save at most 1 screenshot per class every 10 seconds to avoid flooding directories
    if current_time - last_saved >= 10.0:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detections/{class_name}_conf{confidence:.2f}_{timestamp}.jpg"
        cv2.imwrite(filename, frame_annotated)
        last_screenshot_time[class_name] = current_time
        print(f"[Auto-Capture] Saved snapshot of detected '{class_name}' to: {filename}")

# ==========================================
# MAIN WEBCAM DETECTION PIPELINE
# ==========================================
def main():
    print("=" * 60)
    print("   SmartGuide Obstacle Detection PoC (Roboflow + YOLOv8)   ")
    print("=" * 60)
    
    # 1. Load YOLOv8 Model
    model_name = "yolov8n.pt"
    print(f"[Model Setup] Loading detection model: {model_name}...")
    try:
        model = YOLO(model_name)
        print("[Model Setup] Model loaded successfully.")
    except Exception as e:
        print(f"[Model Error] Failed to load model '{model_name}': {e}")
        print("Verify your internet connection (needed for the first download) or local directory.")
        return

    # 2. Initialize Webcam Capture
    print(f"[Webcam Setup] Opening webcam index {WEBCAM_INDEX}...")
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    
    # Set high-performance resolutions if supported
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Let webcam warm up
    time.sleep(1.0)
    
    if not cap.isOpened():
        print("\n" + "!" * 50)
        print(f"[ERROR] Webcam (Index {WEBCAM_INDEX}) could not be opened!")
        print("!" * 50)
        print("Troubleshooting steps:")
        print("1. Ensure your webcam is physically connected to your laptop.")
        print("2. Check if another application (Zoom, Teams, Skype, Browser) is currently using the camera.")
        print("3. Try changing the WEBCAM_INDEX in your .env file or command. (e.g. set index to 1 or 2).")
        print("4. On Windows, verify that 'Camera access for this device' is enabled in Settings -> Privacy -> Camera.")
        print("=" * 60 + "\n")
        # Ask to terminate gracefully
        speech_queue.put(None) # stop TTS worker
        return

    print("[Webcam Setup] Webcam connection established successfully.")
    print("Instructions:")
    print("  - Press 'q' key to quit the demonstration.")
    print("  - Press 's' key to manually save a snapshot of the current frame.")
    print("  - Alerts and screenshots will trigger automatically.")
    print("-" * 60)

    # Frame rate calculation variables
    prev_time = 0
    fps = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Webcam Warning] Failed to capture frame from webcam. Retrying...")
            time.sleep(0.1)
            continue
            
        # Create a clean copy of the frame for drawing overlays
        display_frame = frame.copy()
        
        # 3. Perform YOLOv8 Inference
        # verbose=False reduces terminal clutter to keep it professional
        results = model(frame, verbose=False)[0]
        
        # Track objects detected in the current frame to trigger voice/screenshots
        detected_in_frame = []
        
        # Parse detections
        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < CONF_THRESHOLD:
                continue
                
            class_id = int(box.cls[0])
            
            # Filter by target classes
            if class_id in TARGET_CLASSES:
                class_name = TARGET_CLASSES[class_id]
                detected_in_frame.append((class_name, conf, box))
                
        # 4. Process Detections (Draw UI, trigger alerts & screenshots)
        for class_name, conf, box in detected_in_frame:
            # Extract coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Fetch color
            color = CLASS_COLORS.get(class_name, DEFAULT_COLOR)
            
            # --- Draw Bounding Box (Sleek modern styling) ---
            # Main box line
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            
            # Fancy corner brackets for premium visual aesthetics
            length = min(25, int((x2 - x1) * 0.15))
            # Top-left corner
            cv2.line(display_frame, (x1, y1), (x1 + length, y1), color, 4)
            cv2.line(display_frame, (x1, y1), (x1, y1 + length), color, 4)
            # Top-right corner
            cv2.line(display_frame, (x2, y1), (x2 - length, y1), color, 4)
            cv2.line(display_frame, (x2, y1), (x2, y1 + length), color, 4)
            # Bottom-left corner
            cv2.line(display_frame, (x1, y2), (x1 + length, y2), color, 4)
            cv2.line(display_frame, (x1, y2), (x1, y2 - length), color, 4)
            # Bottom-right corner
            cv2.line(display_frame, (x2, y2), (x2 - length, y2), color, 4)
            cv2.line(display_frame, (x2, y2), (x2, y2 - length), color, 4)
            
            # --- Draw Premium Text Overlay ---
            label = f"{class_name.upper()} {conf*100:.1f}%"
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 0.55
            thickness = 1
            
            # Get text size for background rectangle
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            
            # Draw semi-transparent background behind text for high readability
            cv2.rectangle(display_frame, (x1, y1 - text_h - 10), (x1 + text_w + 10, y1), color, -1)
            # Text string in white
            cv2.putText(display_frame, label, (x1 + 5, y1 - 5), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
            
            # --- Trigger Events ---
            x_center = (x1 + x2) / 2
            frame_width = display_frame.shape[1]
            trigger_voice_alert(class_name, x_center, frame_width)
            capture_detection(display_frame, class_name, conf)

        # 5. UI Overlay Header (SmartGuide Status Dashboard)
        # Calculate FPS
        curr_time = time.time()
        time_diff = curr_time - prev_time
        prev_time = curr_time
        if time_diff > 0:
            fps = 1 / time_diff
            
        # Draw status bar header background (semi-transparent dark)
        cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 45), (15, 15, 15), -1)
        
        # Title text
        cv2.putText(display_frame, "SMARTGUIDE OBSTACLE DETECTION POCC", (20, 28), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Audio status indicator
        audio_status = "TTS: ACTIVE" if AUDIO_ENABLED else "TTS: OFF"
        audio_color = (0, 255, 0) if AUDIO_ENABLED else (0, 0, 255)
        cv2.putText(display_frame, audio_status, (display_frame.shape[1] - 250, 28), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, audio_color, 1, cv2.LINE_AA)
        
        # FPS display
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (display_frame.shape[1] - 100, 28), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

        # Draw a sleek frame border
        cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], display_frame.shape[0]), (50, 50, 50), 3)

        # 6. Render Frame
        cv2.imshow("SmartGuide Real-Time Detection Feed", display_frame)

        # 7. Key Event Listeners
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n[Exiting] Shutdown command received. Cleaning up...")
            break
        elif key == ord('s'):
            # Manual frame screenshot capture
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"detections/manual_capture_{timestamp}.jpg"
            cv2.imwrite(filename, display_frame)
            print(f"[Manual Capture] Saved current frame to: {filename}")

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    
    # Send exit signal to background speech thread
    speech_queue.put(None)
    tts_thread.join(timeout=2.0)
    print("[Shutdown] System closed cleanly. Thank you for using SmartGuide!")

if __name__ == "__main__":
    main()
