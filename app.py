import os
import time
import uuid
import traceback
import re
import io
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import flask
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

print("Running on:", DEVICE)

# ------------------------------------------------------------------------------
# FOLDER STRUCTURE & CONSTANTS
# ------------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
VEHICLE_IMAGES = os.path.join(UPLOAD_FOLDER, 'vehicles')
DATA_FOLDER = os.path.join(BASE_DIR, 'data')

for folder in [UPLOAD_FOLDER, VEHICLE_IMAGES, DATA_FOLDER]:
    os.makedirs(folder, exist_ok=True)

EXCEL_PATH = os.path.join(DATA_FOLDER, "anpr_records.xlsx")
LOCAL_VIDEO_PATH = os.path.join(BASE_DIR, 'demo1.mp4')
AI_FRAME_SKIP = 2
OCR_SKIP_FRAMES = 2
DUPLICATE_TIMEOUT = 40  # seconds

SEEN_PLATES = {}     # plate_number -> last_seen_timestamp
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
app.secret_key = "super_secure_key_for_anpr"
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(DATA_FOLDER, 'anpr.db')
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
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)

class DetectionRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.now)
    plate_number = db.Column(db.String(20), nullable=False)
    state = db.Column(db.String(50), nullable=True)
    vehicle_type = db.Column(db.String(50), nullable=True)
    plate_category = db.Column(db.String(50), nullable=True)
    image_path = db.Column(db.String(200), nullable=False)

    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "plate": self.plate_number,
            "state": self.state,
            "vehicle_type": self.vehicle_type,
            "category": self.plate_category,
            "image_path": self.image_path
        }

with app.app_context():
    db.create_all()
    # Create default admin user if not exists
    if not User.query.filter_by(username="admin").first():
        admin = User(username="admin", password="password123") # In production use hashed passwords!
        db.session.add(admin)
        db.session.commit()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ------------------------------------------------------------------------------
# LOAD MODELS
# ------------------------------------------------------------------------------
try:
    vehicle_model = YOLO("yolov8n.pt").to(DEVICE)
    plate_model = YOLO("plate_model.pt").to(DEVICE)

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
def read_plate_best(plate_crop):
    results = []
    
    img1 = preprocess_plate_for_ocr(plate_crop)
    res1 = ocr_reader.readtext(img1, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1, paragraph=False, batch_size=4)
    results.append(res1)

    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gray = cv2.equalizeHist(gray)
    res2 = ocr_reader.readtext(gray, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1, paragraph=False, batch_size=4)
    results.append(res2)

    _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    res3 = ocr_reader.readtext(bin_inv, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1, paragraph=False, batch_size=4)
    results.append(res3)

    best_text = ""
    best_score = 0

    for res in results:
        text = ""
        score = 0
        for _, t, c in res:
            if c >= 0.55:
                text += t
                score += c
        text = fix_indian_plate(clean_text(text))
        if is_valid_indian_plate(text) and score > best_score:
            best_text = text
            best_score = score
    return best_text

def preprocess_plate_for_ocr(plate_crop):
    plate_crop = cv2.resize(plate_crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return thresh

def is_valid_indian_plate(plate):
    return bool(re.fullmatch(r'[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}', plate))

def fix_indian_plate(text):
    replacements = {'O': '0', 'Q': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'B': '8'}
    for k, v in replacements.items(): text = text.replace(k, v)
    match = re.search(r'[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}', text)
    return match.group(0) if match else ""

def clean_text(text):
    return "".join(c for c in text if c.isalnum()).upper()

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

# ------------------------------------------------------------------------------
# CORE PROCESSING LOOP
# ------------------------------------------------------------------------------
current_state = {"fps": 0, "recent_records": [], "models_loaded": True}

def process_frames():
    global ocr_frame_counter
    cap = cv2.VideoCapture(LOCAL_VIDEO_PATH)
    frame_count = 0
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame_count += 1
        if frame_count % AI_FRAME_SKIP != 0: continue
        ocr_frame_counter += 1

        results = vehicle_model.track(frame, persist=True, device=DEVICE, half=USE_HALF, conf=0.4, iou=0.5, verbose=False)

        if results and results[0].boxes:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                vtype = results[0].names[cls]
                v_crop = frame[y1:y2, x1:x2]
                
                p_res = plate_model.predict(v_crop, device=DEVICE, half=USE_HALF, conf=0.4, verbose=False)       
                if not p_res or not p_res[0].boxes: continue
                if ocr_frame_counter % OCR_SKIP_FRAMES != 0: continue

                px1, py1, px2, py2 = map(int, p_res[0].boxes.xyxy[0])
                plate_crop = v_crop[py1:py2, px1:px2]

                plate_text = read_plate_best(plate_crop)
                if not plate_text: continue

                now = time.time()
                if now - SEEN_PLATES.get(plate_text, 0) < DUPLICATE_TIMEOUT: continue
                SEEN_PLATES[plate_text] = now

                uid = str(uuid.uuid4())[:8]
                img_name = f"plate_{uid}.jpg"
                rel_path = f"uploads/vehicles/{img_name}"
                cv2.imwrite(os.path.join(BASE_DIR, rel_path), plate_crop)

                # Save to database
                state_name = STATE_MAP.get(plate_text[:2], "Unknown")
                category = classify_plate_type(plate_crop)
                
                with app.app_context():
                    record = DetectionRecord(
                        plate_number=plate_text,
                        state=state_name,
                        vehicle_type=vtype,
                        plate_category=category,
                        image_path=rel_path
                    )
                    db.session.add(record)
                    db.session.commit()
                    
                    # Also append to excel buffer for compatibility if needed, but we'll drop EXCEL_BUFFER entirely
                    # since we have SQLite now.
                
                # Update realtime state for dashboard
                current_state["recent_records"].insert(0, {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "plate": plate_text,
                    "state": state_name,
                    "category": category,
                    "image_path": rel_path,
                    "vehicle_type": vtype
                })
                current_state["recent_records"] = current_state["recent_records"][:20]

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
    records = DetectionRecord.query.order_by(DetectionRecord.timestamp.desc()).limit(100).all()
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

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)