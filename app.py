import os
import time
import uuid
import traceback
import re
import io
import difflib
from datetime import datetime

import cv2
import numpy as np
import re
from collections import Counter
import pandas as pd
import flask
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from ultralytics import YOLO
import easyocr
import torch

# ------------------------------------------------------------------------------
# PERFORMANCE SETTINGS
# ------------------------------------------------------------------------------
cv2.setUseOptimized(True)
cv2.setNumThreads(0)

if not torch.cuda.is_available():
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_HALF = DEVICE == "cuda"

print("="*50)
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print(f"Running on: {DEVICE}")
print("="*50)

# ------------------------------------------------------------------------------
# FOLDER STRUCTURE & CONSTANTS
# ------------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
VEHICLE_IMAGES = os.path.join(UPLOAD_FOLDER, 'vehicles')
VIDEO_UPLOADS = os.path.join(UPLOAD_FOLDER, 'videos')
DATA_FOLDER = os.path.join(BASE_DIR, 'data')

for folder in [UPLOAD_FOLDER, VEHICLE_IMAGES, VIDEO_UPLOADS, DATA_FOLDER]:
    os.makedirs(folder, exist_ok=True)

EXCEL_PATH = os.path.join(DATA_FOLDER, "anpr_records.xlsx")
global_state = {
    "video_path": os.path.join(BASE_DIR, 'demo1.mp4'),
    "video_changed": False
}
AI_FRAME_SKIP = 2
OCR_SKIP_FRAMES = 2
SESSION_TIMEOUT = 2  # seconds before vehicle is considered exited

ACTIVE_SESSIONS = {}     # plate_number -> session_data
ocr_frame_counter = 0

STATE_MAP = {
    "AP": "Andhra Pradesh", "AR": "Arunachal Pradesh", "AS": "Assam", "BR": "Bihar",
    "CG": "Chhattisgarh", "GA": "Goa", "GJ": "Gujarat", "HR": "Haryana",
    "HP": "Himachal Pradesh", "JH": "Jharkhand", "KA": "Karnataka", "KL": "Kerala",
    "MP": "Madhya Pradesh", "MH": "Maharashtra", "MN": "Manipur", "ML": "Meghalaya",
    "MZ": "Mizoram", "NL": "Nagaland", "OD": "Odisha", "PB": "Punjab",
    "RJ": "Rajasthan", "SK": "Sikkim", "TN": "Tamil Nadu", "TS": "Telangana",
    "TR": "Tripura", "UP": "Uttar Pradesh", "UK": "Uttarakhand", "WB": "West Bengal",
    "AN": "Andaman & Nicobar", "CH": "Chandigarh", "DN": "Dadra & Nagar Haveli",
    "DD": "Daman & Diu", "LD": "Lakshadweep", "DL": "Delhi", "PY": "Puducherry",
    "JK": "Jammu & Kashmir", "LA": "Ladakh", "BH": "Bharat Series"
}

# ------------------------------------------------------------------------------
# FLASK APP SETUP
# ------------------------------------------------------------------------------
app = flask.Flask(__name__)
app.config['SECRET_KEY'] = 'enterprise_anpr_secret'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///anpr_v3.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# ------------------------------------------------------------------------------
# DATABASE MODELS
# ------------------------------------------------------------------------------
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)

class DetectionRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    plate_number = db.Column(db.String(20))
    entry_time = db.Column(db.DateTime, default=datetime.utcnow)
    exit_time = db.Column(db.DateTime, default=datetime.utcnow)
    duration = db.Column(db.Integer, default=0)
    state = db.Column(db.String(50))
    vehicle_type = db.Column(db.String(50))
    category = db.Column(db.String(50))
    image_path = db.Column(db.String(255))
    plate_image_path = db.Column(db.String(255))

    def to_dict(self):
        return {
            "id": self.id,
            "plate": self.plate_number,
            "entry_time": self.entry_time.strftime("%Y-%m-%d %H:%M:%S") if self.entry_time else "",
            "exit_time": self.exit_time.strftime("%Y-%m-%d %H:%M:%S") if self.exit_time else "",
            "duration": self.duration,
            "state": self.state,
            "vehicle_type": self.vehicle_type,
            "category": self.category,
            "image_path": self.image_path,
            "plate_image_path": self.plate_image_path
        }

with app.app_context():
    db.create_all()
    # Create default admin user if not exists
    if not User.query.filter_by(username="admin").first():
        admin = User(username="admin", password="Passw0rd@123")
        db.session.add(admin)
        db.session.commit()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ------------------------------------------------------------------------------
# LOAD MODELS
# ------------------------------------------------------------------------------
vehicle_model = None
plate_model = None
ocr_reader = None

try:
    vehicle_model = YOLO("yolov8n.pt").to(DEVICE)
    plate_model = YOLO(r"C:\Users\vinod\Downloads\ANPR_Training\runs\detect\train\weights\best.pt").to(DEVICE)

    ocr_reader = easyocr.Reader(
        ['en'],
        gpu=torch.cuda.is_available(),
        model_storage_directory='models'
    )
    print("✔ Models loaded successfully (YOLO + EasyOCR GPU)")
except Exception as e:
    print(f"❌ Error loading models: {e}")

# ------------------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------------------
def preprocess_plate_for_ocr(plate_crop):
    # Single pass, 2x resize for speed
    plate_crop = cv2.resize(plate_crop, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return enhanced

def fix_indian_plate(text):
    # Remove non-alphanumerics
    text = re.sub(r'[^A-Z0-9]', '', text.upper())
    
    if len(text) < 8 or len(text) > 10:
        return text # Don't try to fix if length is weird
        
    char_to_letter = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B'}
    char_to_number = {'O': '0', 'Q': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'B': '8', 'G': '6'}
    
    fixed = list(text)
    
    # State code (first 2 chars) must be letters
    for i in range(2):
        if fixed[i] in char_to_letter: fixed[i] = char_to_letter[fixed[i]]
        
    # Last 4 chars must be numbers
    for i in range(len(fixed)-4, len(fixed)):
        if fixed[i] in char_to_number: fixed[i] = char_to_number[fixed[i]]
        
    return "".join(fixed)

def read_plate_best(plate_crop):
    img = preprocess_plate_for_ocr(plate_crop)
    
    res = ocr_reader.readtext(img, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1, paragraph=False, batch_size=4)
    
    best_text = ""
    best_conf = 0
    
    for r in res:
        bbox, text, conf = r
        if conf > best_conf:
            best_conf = conf
            best_text = text
            
    if best_conf > 0.2:
        # Return raw cleaned text; strict filtering happens at session end
        return re.sub(r'[^A-Z0-9]', '', best_text.upper())
            
    return None

def classify_plate_type(plate_crop):
    try:
        img = cv2.resize(plate_crop, (60, 20))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = np.mean(hsv, axis=(0, 1))
        if s < 50: return "Personal (White)" if v > 150 else "Rental (Black)"
        if 35 <= h <= 85: return "Electric (Green)"
        if 20 <= h <= 34: return "Commercial (Yellow)"
        if h < 10 or h > 160: return "Govt (Red)"
        return "Standard"
    except:
        return "Unknown"

def extract_state_and_category(plate_text):
    state = STATE_MAP.get(plate_text[:2], "Unknown")
    return state, "Standard"

# ------------------------------------------------------------------------------
# CORE PROCESSING LOOP
# ------------------------------------------------------------------------------
current_state = {"fps": 0, "recent_records": [], "models_loaded": True}

def process_frames():
    global ocr_frame_counter
    
    if vehicle_model is None or plate_model is None:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(blank, "Error: Models corrupted", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        _, jpg = cv2.imencode(".jpg", blank)
        while True:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
            time.sleep(1)

    cap = cv2.VideoCapture(global_state["video_path"])
    frame_count = 0
    prev_time = time.time()
    global_state["video_changed"] = False

    while True:
        if global_state["video_changed"]:
            break
            
        ret, frame = cap.read()
        if not ret: break
        
        frame_count += 1
        if frame_count % AI_FRAME_SKIP != 0: continue
        ocr_frame_counter += 1

        results = vehicle_model.track(frame, persist=True, device=DEVICE, half=USE_HALF, conf=0.25, iou=0.5, verbose=False)

        if results and results[0].boxes:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                vtype = results[0].names[cls]
                v_crop = frame[y1:y2, x1:x2]
                
                p_res = plate_model.predict(v_crop, device=DEVICE, half=USE_HALF, conf=0.25, verbose=False)       
                if not p_res or not p_res[0].boxes: continue
                
                # Draw vehicle bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, vtype, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

                if ocr_frame_counter % OCR_SKIP_FRAMES != 0: continue

                px1, py1, px2, py2 = map(int, p_res[0].boxes.xyxy[0])
                
                # Smart Size Filter: Skip OCR entirely if the plate crop is too physically small
                if (px2 - px1) < 40 or (py2 - py1) < 15: continue
                
                # Expand bounding box slightly so text isn't cut
                margin = 5
                px1, py1 = max(0, px1 - margin), max(0, py1 - margin)
                px2, py2 = min(v_crop.shape[1], px2 + margin), min(v_crop.shape[0], py2 + margin)
                
                # Draw plate bounding box (adjusting relative coordinates to absolute)
                abs_px1, abs_py1 = x1 + px1, y1 + py1
                abs_px2, abs_py2 = x1 + px2, y1 + py2
                cv2.rectangle(frame, (abs_px1, abs_py1), (abs_px2, abs_py2), (0, 255, 0), 2)

                plate_crop = v_crop[py1:py2, px1:px2]

                plate_text = read_plate_best(plate_crop)
                if not plate_text or len(plate_text) < 4: continue
                
                # Draw the detected plate text on the video feed
                cv2.putText(frame, plate_text, (abs_px1, abs_py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Session Tracking via fuzzy matching
                now = time.time()
                is_active = False
                matched_plate = None

                for seen_plate in list(ACTIVE_SESSIONS.keys()):
                    if difflib.SequenceMatcher(None, plate_text, seen_plate).ratio() >= 0.55:
                        is_active = True
                        matched_plate = seen_plate
                        break
                        
                if is_active:
                    # Update the exit time and candidate pool of the parked car
                    ACTIVE_SESSIONS[matched_plate]["last_seen"] = now
                    ACTIVE_SESSIONS[matched_plate]["candidates"].append(plate_text)
                else:
                    # New Vehicle detected (Entry)
                    uid = str(uuid.uuid4())[:8]
                    vehicle_path = os.path.join('uploads', 'vehicles', f"vehicle_{uid}.jpg")
                    plate_path = os.path.join('uploads', 'vehicles', f"plate_{uid}.jpg")
                    
                    # Save both images
                    cv2.imwrite(os.path.join(BASE_DIR, vehicle_path), v_crop)
                    cv2.imwrite(os.path.join(BASE_DIR, plate_path), plate_crop)
                    
                    ACTIVE_SESSIONS[plate_text] = {
                        "entry_time": now,
                        "last_seen": now,
                        "vtype": vtype,
                        "vehicle_path": vehicle_path.replace("\\", "/"),
                        "plate_path": plate_path.replace("\\", "/"),
                        "candidates": [plate_text]
                    }

                # Check for Exited Vehicles
                ended_sessions = []
                for sp, data in ACTIVE_SESSIONS.items():
                    if now - data["last_seen"] > SESSION_TIMEOUT:
                        ended_sessions.append(sp)

                for sp in ended_sessions:
                    data = ACTIVE_SESSIONS.pop(sp)
                    duration = int(data["last_seen"] - data["entry_time"])
                    
                    # TEMPORAL OCR VOTING
                    candidates = data["candidates"]
                    if not candidates: continue
                    most_common_text = Counter(candidates).most_common(1)[0][0]
                    
                    # Apply Auto-Corrector and Strict Regex Enforcer
                    fixed_text = fix_indian_plate(most_common_text)
                    if not re.match(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$', fixed_text):
                        continue # Throw away rubbish text
                        
                    state, cat = extract_state_and_category(fixed_text)
                    
                    # Update recent_records UI ONLY on confirmed exit
                    current_state["recent_records"].insert(0, {
                        "plate": fixed_text,
                        "timestamp": datetime.fromtimestamp(data["entry_time"]).strftime("%Y-%m-%d %H:%M:%S"),
                        "state": state,
                        "category": cat,
                        "image_path": data["vehicle_path"],
                        "plate_image_path": data["plate_path"],
                        "vehicle_type": data["vtype"]
                    })
                    current_state["recent_records"] = current_state["recent_records"][:20]
                    
                    with app.app_context():
                        record = DetectionRecord(
                            plate_number=fixed_text,
                            state=state,
                            vehicle_type=data["vtype"],
                            category=cat,
                            image_path=data["vehicle_path"],
                            plate_image_path=data["plate_path"],
                            entry_time=datetime.fromtimestamp(data["entry_time"]),
                            exit_time=datetime.fromtimestamp(data["last_seen"]),
                            duration=duration
                        )
                        db.session.add(record)
                        db.session.commit()

        now = time.time()
        current_state["fps"] = round(1 / (now - prev_time), 2)
        prev_time = now

        _, jpg = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")

# ------------------------------------------------------------------------------
# ROUTES
# ------------------------------------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if flask.request.method == "POST":
        username = flask.request.form.get("username")
        password = flask.request.form.get("password")
        user = User.query.filter_by(username=username).first()
        if user and user.password == password:
            login_user(user)
            return flask.redirect(flask.url_for("index"))
        return flask.render_template("login.html", error="Invalid credentials")
    return flask.render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return flask.redirect(flask.url_for("login"))

@app.route("/")
@login_required
def index():
    return flask.render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return flask.Response(process_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/status")
@login_required
def get_status():
    return flask.jsonify(current_state)

@app.route("/api/history")
@login_required
def get_history():
    records = DetectionRecord.query.order_by(DetectionRecord.entry_time.desc()).limit(100).all()
    return flask.jsonify([r.to_dict() for r in records])

@app.route("/api/analytics")
@login_required
def get_analytics():
    # Example analytics: counts by state
    from sqlalchemy import func
    state_counts = db.session.query(DetectionRecord.state, func.count(DetectionRecord.id)).group_by(DetectionRecord.state).all()
    labels = [s[0] for s in state_counts]
    data = [s[1] for s in state_counts]
    return flask.jsonify({"labels": labels, "data": data})

@app.route("/uploads/vehicles/<path:filename>")
def serve_image(filename): 
    return flask.send_from_directory(VEHICLE_IMAGES, filename)

@app.route("/download_excel")
@login_required
def download_excel():
    records = DetectionRecord.query.all()
    data = [r.to_dict() for r in records]
    df = pd.DataFrame(data)
    df.to_excel(EXCEL_PATH, index=False)
    return flask.send_file(EXCEL_PATH, as_attachment=True)

@app.route("/upload_video", methods=["POST"])
@login_required
def upload_video():
    if 'video' not in flask.request.files:
        return flask.jsonify({"error": "No video file provided"}), 400
    
    file = flask.request.files['video']
    if file.filename == '':
        return flask.jsonify({"error": "Empty filename"}), 400
        
    filename = secure_filename(file.filename)
    save_path = os.path.join(VIDEO_UPLOADS, filename)
    file.save(save_path)
    
    global_state["video_path"] = save_path
    global_state["video_changed"] = True
    current_state["recent_records"].clear()
    
    return flask.jsonify({"success": True})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)