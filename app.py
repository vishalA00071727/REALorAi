import io
import json
import os
import smtplib
import sqlite3
import time
from datetime import datetime
from email.message import EmailMessage

import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request, session
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from torchvision.models import convnext_tiny
from werkzeug.security import check_password_hash, generate_password_hash


def load_local_env():
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


load_local_env()

app = Flask(__name__)
app.secret_key = os.environ.get("REALORAI_SECRET_KEY", "realorai-local-dev-secret-2026")
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

serializer = URLSafeTimedSerializer(app.secret_key)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
METADATA_PATH = os.path.join(BASE_DIR, "metadata.json")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "convnext_tiny_cifake.pt")
DB_PATH = os.path.join(BASE_DIR, "realorai.db")
SAMPLES_DIR = os.path.join(BASE_DIR, "static", "samples")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                fake_prob REAL NOT NULL,
                real_prob REAL NOT NULL,
                inference_ms REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
            """
        )
        conn.commit()


init_db()


def send_reset_email(to_email: str, reset_link: str) -> tuple[bool, str]:
    smtp_host = os.environ.get("SMTP_HOST", "").strip()
    smtp_user = os.environ.get("SMTP_USER", "").strip()
    smtp_pass = os.environ.get("SMTP_PASS", "").strip().replace(" ", "")
    smtp_port = int(os.environ.get("SMTP_PORT", "587"))

    print(f"\n[RealOrAI Password Reset] Link for {to_email}:\n{reset_link}\n", flush=True)

    if not (smtp_host and smtp_user and smtp_pass):
        return False, "SMTP not configured in .env; use the reset link printed in your terminal."

    try:
        msg = EmailMessage()
        msg["Subject"] = "RealOrAI — Reset Your Password"
        msg["From"] = smtp_user
        msg["To"] = to_email
        msg.set_content(
            "We received a request to reset your RealOrAI password.\n\n"
            f"Click this link (valid for 15 minutes) to set a new password:\n{reset_link}\n\n"
            "If you did not request this, you can safely ignore this email."
        )

        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=15) as server:
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
                server.starttls()
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)

        return True, "OK"
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        print(f"[RealOrAI Password Reset] SMTP send failed -> {err}", flush=True)
        return False, err


def load_metadata(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    sorted_items = sorted(meta["label_mapping"].items(), key=lambda item: int(item[0]))
    class_names = [label for _, label in sorted_items]

    return {
        "model_name": meta.get("model_name", "ConvNeXt-Tiny"),
        "num_classes": int(meta.get("num_classes", len(class_names))),
        "class_names": class_names,
        "input_size": tuple(meta.get("input_size", [224, 224])),
        "mean": meta["normalization"]["mean"],
        "std": meta["normalization"]["std"],
    }


META = load_metadata(METADATA_PATH)

eval_transform = transforms.Compose([
    transforms.Resize(
        META["input_size"],
        interpolation=transforms.InterpolationMode.BICUBIC,
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=META["mean"], std=META["std"]),
])


def load_model(checkpoint_path: str, num_classes: int) -> nn.Module:
    model = convnext_tiny(weights=None)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)

    state = torch.load(checkpoint_path, map_location=DEVICE)
    if isinstance(state, dict) and "model_state_dict" in state:
        state_dict = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state_dict = state["state_dict"]
    else:
        state_dict = state

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


model = load_model(CHECKPOINT_PATH, num_classes=META["num_classes"])


def is_allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_sample_images() -> list:
    if not os.path.isdir(SAMPLES_DIR):
        return []
    files = sorted(
        f for f in os.listdir(SAMPLES_DIR)
        if os.path.isfile(os.path.join(SAMPLES_DIR, f)) and is_allowed_file(f)
    )
    return [f"/static/samples/{f}" for f in files[:6]]


def fetch_user_history(user_id: int) -> list:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, filename, prediction, confidence, fake_prob, real_prob, inference_ms, created_at
            FROM scan_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 15
            """,
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "File exceeds the 12 MB upload limit."}), 413


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        samples=get_sample_images(),
        device=str(DEVICE).upper(),
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "app": "RealOrAI",
        "device": str(DEVICE),
        "classes": META["class_names"],
    })


@app.route("/api/signup", methods=["POST"])
def signup():
    data = request.get_json(silent=True) or {}
    full_name = (data.get("full_name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not full_name or not email or not password:
        return jsonify({"error": "Please fill in your name, email, and password."}), 400
    if "@" not in email or "." not in email.split("@")[-1]:
        return jsonify({"error": "Please enter a valid email address."}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters long."}), 400

    with get_db() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            return jsonify({"error": "Account already exists with this email. Please log in instead."}), 409

        pw_hash = generate_password_hash(password)
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        cur = conn.execute(
            "INSERT INTO users (full_name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (full_name, email, pw_hash, created_at),
        )
        user_id = cur.lastrowid
        conn.commit()

    session["user_id"] = user_id
    session["user_name"] = full_name
    session["user_email"] = email

    return jsonify({
        "message": f"Account created! Logged in as {full_name}.",
        "user": {"id": user_id, "full_name": full_name, "email": email},
        "history": [],
    })


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not email or not password:
        return jsonify({"error": "Please enter both email and password."}), 400

    with get_db() as conn:
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()

    if not user:
        return jsonify({"error": "Account not found. Please sign up first."}), 404

    if not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Incorrect password. Please try again."}), 401

    session["user_id"] = user["id"]
    session["user_name"] = user["full_name"]
    session["user_email"] = user["email"]

    return jsonify({
        "message": f"Login successful! Welcome back, {user['full_name']}.",
        "user": {"id": user["id"], "full_name": user["full_name"], "email": user["email"]},
        "history": fetch_user_history(user["id"]),
    })


@app.route("/api/forgot-password", methods=["POST"])
def forgot_password():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()

    if not email:
        return jsonify({"error": "Please enter your registered email address."}), 400

    with get_db() as conn:
        user = conn.execute("SELECT id, email FROM users WHERE email = ?", (email,)).fetchone()

    if not user:
        return jsonify({"error": "No account found with that email address."}), 404

    token = serializer.dumps(email, salt="realorai-password-reset")
    base_url = request.host_url.rstrip("/")
    reset_link = f"{base_url}/?reset_token={token}"

    email_sent, smtp_status = send_reset_email(email, reset_link)
    message = (
        f"Password reset link sent to {email}. Check your inbox or spam folder."
        if email_sent
        else f"Email not sent ({smtp_status}). Copy the reset link printed in your terminal."
    )

    return jsonify({
        "message": message,
        "email_sent": email_sent,
    })


@app.route("/api/reset-password", methods=["POST"])
def reset_password():
    data = request.get_json(silent=True) or {}
    token = (data.get("token") or "").strip()
    new_password = data.get("new_password") or ""

    if not token:
        return jsonify({"error": "Missing password reset token."}), 400
    if len(new_password) < 6:
        return jsonify({"error": "New password must be at least 6 characters long."}), 400

    try:
        email = serializer.loads(token, salt="realorai-password-reset", max_age=900)
    except SignatureExpired:
        return jsonify({"error": "This reset link has expired. Please request a new one."}), 400
    except BadSignature:
        return jsonify({"error": "Invalid password reset link."}), 400

    pw_hash = generate_password_hash(new_password)
    with get_db() as conn:
        user = conn.execute("SELECT id, full_name, email FROM users WHERE email = ?", (email,)).fetchone()
        if not user:
            return jsonify({"error": "User account no longer exists."}), 404
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (pw_hash, user["id"]))
        conn.commit()

    session["user_id"] = user["id"]
    session["user_name"] = user["full_name"]
    session["user_email"] = user["email"]

    return jsonify({
        "message": f"Password updated! Logged in as {user['full_name']}.",
        "user": {"id": user["id"], "full_name": user["full_name"], "email": user["email"]},
        "history": fetch_user_history(user["id"]),
    })


@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"status": "logged_out", "message": "You have been logged out."})


@app.route("/api/me", methods=["GET"])
def current_user():
    user_id = session.get("user_id")
    if not user_id:
        return jsonify({"user": None, "history": []})

    return jsonify({
        "user": {
            "id": user_id,
            "full_name": session.get("user_name"),
            "email": session.get("user_email"),
        },
        "history": fetch_user_history(user_id),
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files or request.files["file"].filename == "":
        return jsonify({"error": "No file selected. Please drop, upload, or paste an image."}), 400

    file = request.files["file"]
    filename = file.filename or "uploaded_image.png"

    if not is_allowed_file(filename):
        return jsonify({
            "error": "Unsupported file type. Please use PNG, JPG, JPEG, WEBP, or BMP."
        }), 400

    try:
        image_bytes = file.read()
        if not image_bytes:
            return jsonify({"error": "The uploaded file is empty."}), 400

        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        orig_width, orig_height = image.size
    except (UnidentifiedImageError, OSError, Exception):
        return jsonify({
            "error": "Could not read image data. Please upload a valid, uncorrupted image."
        }), 400

    start_time = time.perf_counter()
    input_tensor = eval_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    inference_ms = round((time.perf_counter() - start_time) * 1000, 2)
    pred_idx = int(torch.argmax(logits, dim=1).item())
    predicted_label = META["class_names"][pred_idx]
    confidence = round(probs[pred_idx] * 100, 2)

    probabilities = {
        label: round(prob * 100, 2) for label, prob in zip(META["class_names"], probs)
    }

    user_id = session.get("user_id")
    updated_history = None
    if user_id:
        fake_p = probabilities.get("FAKE", 0.0)
        real_p = probabilities.get("REAL", 0.0)
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        with get_db() as conn:
            conn.execute(
                """
                INSERT INTO scan_history
                (user_id, filename, prediction, confidence, fake_prob, real_prob, inference_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, filename, predicted_label, confidence, fake_p, real_p, inference_ms, created_at),
            )
            conn.commit()
        updated_history = fetch_user_history(user_id)

    return jsonify({
        "prediction": predicted_label,
        "confidence": confidence,
        "probabilities": probabilities,
        "inference_time_ms": inference_ms,
        "device": str(DEVICE).upper(),
        "image_dimensions": f"{orig_width} x {orig_height} px",
        "saved_to_account": bool(user_id),
        "history": updated_history,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)