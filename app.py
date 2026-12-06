import base64, csv, hmac, io, json, os, secrets, socket, sqlite3, threading, time
from urllib.parse import urlencode
from datetime import datetime, timedelta, timezone
from math import radians, sin, cos, asin, sqrt

import cv2, numpy as np, qrcode
import mediapipe as mp
from werkzeug.middleware.proxy_fix import ProxyFix
from flask import Flask, request, render_template, send_file

import config

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
app.config["MAX_FORM_MEMORY_SIZE"] = 8 * 1024 * 1024
SECRET = secrets.token_hex(16)
PUBLIC = os.environ.get("PUBLIC") == "1"          # set to 1 when hosted online
CODE = os.environ.get("ACCESS_CODE", "")          # protects registration and QR online
if PUBLIC and not CODE:
    raise SystemExit("Set ACCESS_CODE before hosting online")
if PUBLIC:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
IST = timezone(timedelta(hours=5, minutes=30))
DB_PATH = os.environ.get("DB_PATH", "attendance.db")
landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path="models/face_landmarker.task"),
    output_face_blendshapes=True, num_faces=2))
lock = threading.Lock()
detector = cv2.FaceDetectorYN.create("models/face_detection_yunet_2023mar.onnx", "", (320, 320), 0.8)
recognizer = cv2.FaceRecognizerSF.create("models/face_recognition_sface_2021dec.onnx", "")


def db():
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS students (roll TEXT PRIMARY KEY, name TEXT, face BLOB)")
    con.execute("CREATE TABLE IF NOT EXISTS attendance (roll TEXT, subject TEXT, day TEXT, time TEXT, distance REAL, UNIQUE(roll, subject, day))")
    return con


def face_feature(data_url):
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        detector.setInputSize((img.shape[1], img.shape[0]))
        faces = detector.detect(img)[1]
    except Exception:
        return None
    if faces is None or len(faces) != 1:
        return None
    return recognizer.feature(recognizer.alignCrop(img, faces[0])).copy()


def decode(data_url):
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def blink_score(img):
    """0 = eyes open, 1 = closed. None unless exactly one face."""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if len(result.face_landmarks) != 1:
        return None
    scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
    return (scores["eyeBlinkLeft"] + scores["eyeBlinkRight"]) / 2


def blinked(scores):
    """Eyes open, then closed, then open again."""
    state = 0
    for v in scores:
        if v is None:
            return False
        if state == 0 and v < 0.25: state = 1
        elif state == 1 and v > 0.5: state = 2
        elif state == 2 and v < 0.25: return True
    return False


def check_frames(text, saved, keep=None):
    """Returns an error message, or None if a blink and the right face are seen."""
    try:
        frames = json.loads(text)
        if not 5 <= len(frames) <= 30:
            return "Camera capture failed. Try again."
        with lock:
            scores = [blink_score(decode(f)) for f in frames]
    except Exception:
        return "Camera capture failed. Try again."
    if not blinked(scores):
        return "Blink not detected. Keep only your face in view and blink once."
    open_frames = [f for f, v in zip(frames, scores) if v < 0.25]
    for f in (open_frames[0], open_frames[len(open_frames) // 2], open_frames[-1]):
        with lock:
            feature = face_feature(f)
        if feature is None or recognizer.match(saved, feature, cv2.FaceRecognizerSF_FR_COSINE) < config.MATCH_THRESHOLD:
            return "Face does not match this roll number."
    if keep is not None:
        with lock:
            keep.append(face_feature(open_frames[0]))


def distance_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    a = sin((lat2-lat1)/2)**2 + cos(lat1)*cos(lat2)*sin((lon2-lon1)/2)**2
    return 2 * 6371000 * asin(sqrt(a))


def token(subject, offset=0):
    slot = int(time.time() // config.QR_SECONDS) - offset
    return hmac.new(SECRET.encode(), f"{subject}|{slot}".encode(), "sha256").hexdigest()[:16]


def in_class_list(roll, name, department):
    """True only if all three match the same row of students.csv."""
    def clean(text):
        return " ".join((text or "").split()).lower()
    wanted = [clean(roll), clean(name), clean(department)]
    if not all(wanted) or not os.path.exists("students.csv"):
        return False
    with open("students.csv", encoding="utf-8-sig", newline="") as f:
        return any([clean(r.get(k)) for k in ("roll", "name", "department")] == wanted
                   for r in csv.DictReader(f))


def official_feature(roll):
    """Face from photos/<ID>.jpg, or None if there is no usable photo."""
    if not roll.replace("-", "").replace("_", "").isalnum():
        return None
    for ext in ("jpg", "jpeg", "png", "JPG", "JPEG", "PNG"):
        path = os.path.join("photos", f"{roll}.{ext}")
        if os.path.exists(path):
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return None
            scale = min(1.0, 640 / max(img.shape[:2]))
            img = cv2.resize(img, None, fx=scale, fy=scale)
            with lock:
                detector.setInputSize((img.shape[1], img.shape[0]))
                faces = detector.detect(img)[1]
                if faces is None or len(faces) != 1:
                    return None
                return recognizer.feature(recognizer.alignCrop(img, faces[0])).copy()


def code_ok(value):
    return not CODE or hmac.compare_digest(value.encode(), CODE.encode())


def message(text):
    return render_template("message.html", text=text)


@app.route("/", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("form.html", title="Student Registration", attend=False, need_code=bool(CODE))
    if not code_ok(request.form.get("code", "")):
        return message("Wrong access code.")
    name, roll = request.form["name"].strip(), request.form["roll"].strip().upper()
    if not name or not roll:
        return message("Name and roll number are required.")
    if not in_class_list(roll, name, request.form.get("department", "")):
        return message("ID, name and department do not match the college list.")
    official = official_feature(roll)
    if official is None:
        return message("No clear official photo found for this ID. Ask your teacher.")
    live = []
    error = check_frames(request.form.get("frames", ""), official, live)
    if error:
        return message(error)
    feature = live[0]
    if feature is None:
        return message("Camera capture failed. Try again.")
    try:
        with db() as con:
            con.execute("INSERT INTO students VALUES (?,?,?)", (roll, name, feature.tobytes()))
    except sqlite3.IntegrityError:
        return message("Roll number already registered.")
    return message("Registered successfully!")


@app.route("/qr", methods=["GET", "POST"])
def qr_page():
    if CODE and not (request.method == "POST" and code_ok(request.form.get("code", ""))):
        return render_template("code.html")
    subject = request.values.get("subject", config.SUBJECTS[0])
    if subject not in config.SUBJECTS:
        return message("Unknown subject.")
    return render_template("qr.html", subjects=config.SUBJECTS, subject=subject,
                           code=request.form.get("code", ""))


def sign(subject):
    return hmac.new(SECRET.encode(), subject.encode(), "sha256").hexdigest()[:12]


@app.route("/qr.png", methods=["GET", "POST"])
def qr_png():
    if not code_ok(request.values.get("code", "")):
        return "Forbidden", 403
    subject = request.values.get("subject", "")
    if subject not in config.SUBJECTS:
        return "Unknown subject", 400
    if PUBLIC:
        base = request.host_url.rstrip("/")
    else:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("8.8.8.8", 80))
            base = f"https://{sock.getsockname()[0]}:5000"
        finally:
            sock.close()
    query = urlencode({"subject": subject, "t": token(subject)})
    buf = io.BytesIO()
    qrcode.make(f"{base}/attend?{query}").save(buf, "PNG")
    buf.seek(0)
    response = send_file(buf, mimetype="image/png")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/attend", methods=["GET", "POST"])
def attend():
    t = request.values.get("t", "")
    # POST gets one extra time slot so the student has time to take a selfie
    subject = request.values.get("subject", "")
    if subject not in config.SUBJECTS:
        return message("Unknown subject.")
    allowed = [token(subject, 0), token(subject, 1)] + ([token(subject, 2)] if request.method == "POST" else [])
    if t not in allowed:
        return message("QR expired. Scan the new QR code.")
    if request.method == "GET":
        return render_template("form.html", title="Mark Attendance", attend=True, t=t, subject=subject)
    roll = request.form["roll"].strip().upper()
    with db() as con:
        student = con.execute("SELECT name, face FROM students WHERE roll=?", (roll,)).fetchone()
    if not student:
        return message("Not registered.")
    try:
        dist = distance_m(float(request.form["lat"]), float(request.form["lon"]),
                          config.CLASS_LAT, config.CLASS_LON)
    except ValueError:
        return message("Location not received.")
    if not dist <= config.RADIUS_M:
        return message(f"You are not in the classroom ({dist:.0f} m away).")
    saved = np.frombuffer(student[1], np.float32).reshape(1, -1)
    error = check_frames(request.form.get("frames", ""), saved)
    if error:
        return message(error)
    now = datetime.now(IST)
    try:
        with db() as con:
            con.execute("INSERT INTO attendance VALUES (?,?,?,?,?)",
                        (roll, subject, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), dist))
    except sqlite3.IntegrityError:
        return message("Attendance already marked for this subject today.")
    return render_template("result.html", rows=[
        ("Name", student[0]), ("Roll Number", roll), ("Subject", subject),
        ("Face Verification", "MATCHED"), ("Location Verification", "MATCHED"),
        ("Distance From Classroom", f"{dist:.0f} meters"),
        ("Date & Time", now.strftime("%d-%m-%Y %H:%M:%S")), ("Status", "PRESENT")])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, ssl_context="adhoc")
