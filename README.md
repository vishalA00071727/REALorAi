# RealOrAI — AI-Generated vs. Real Image Detector

RealOrAI is a full-stack local web application built with **Flask**, **PyTorch**, and **SQLite** that classifies whether an image is **REAL** (authentic photography) or **FAKE** (AI-generated). It deploys a fine-tuned **ConvNeXt-Tiny** deep learning model trained on the **CIFAKE** dataset with transparent class probability breakdowns, user authentication, password reset support, and per-user scan history.

---

## Repository Structure

```text
REALorAI/
├── app.py                     # Flask backend server, PyTorch inference engine, auth & SQLite routes
├── metadata.json              # Model architecture, class label mapping (FAKE/REAL), and normalization stats
├── .gitignore                 # Excludes local Conda env, SQLite database, and large model weights
├── README.md                  # Complete setup and usage documentation
├── templates/
│   └── index.html             # Frontend UI (sample gallery, dropzone, results, auth & password reset modals)
└── static/
    └── samples/               # Sample REAL and AI-generated images for one-click testing
```

> **Note on Model Weights (`convnext_tiny_cifake.pt`):** Because PyTorch checkpoint files exceed GitHub's standard file size limit, `convnext_tiny_cifake.pt` is excluded from GitHub via `.gitignore` and stored locally in the project root directory alongside `app.py`.

---

## End-to-End Setup & Deployment Instructions

### Step 1: Export and Download Model Artifacts from Google Colab
1. After training and evaluating the **ConvNeXt-Tiny** classifier on the **CIFAKE** dataset (`0: FAKE`, `1: REAL`) in Google Colab, export the trained state dictionary and preprocessing metadata.
2. Download the exported files into a local deployment directory (e.g., `deployment_bundle/`):
   * `convnext_tiny_cifake.pt` — Fine-tuned PyTorch ConvNeXt-Tiny model weights (2 output classes).
   * `metadata.json` — Model configuration specifying input size (`224 x 224`), BICUBIC resizing, normalization parameters (`mean` and `std`), and class index mapping (`{"0": "FAKE", "1": "REAL"}`).
3. Create a `static/samples/` folder inside the project directory and place sample real and AI-generated test images inside it for quick one-click verification.

### Step 2: Set Up the Local Python / Conda Environment
Open a terminal (PowerShell or Command Prompt) inside the project folder and create an isolated Python environment with the required libraries:

```bash
conda create -p ./.conda python=3.11 -y
conda activate ./.conda
pip install flask torch torchvision pillow itsdangerous werkzeug
```

### Step 3: Configure Optional Environment Variables (`.env`)
Create a `.env` file in the root directory if you want to customize the Flask session secret key or enable outbound SMTP emails for password reset links:

```env
REALORAI_SECRET_KEY=your-custom-secret-key
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=your-email@gmail.com
SMTP_PASS=your-app-password
```

*(If `.env` is omitted, the application runs cleanly using a local development secret key and prints password reset links directly in the terminal.)*

### Step 4: Launch the Local Flask Server
Start the web server from the project root directory:

```bash
python app.py
```

When startup succeeds, the terminal displays:

```text
* Running on [http://127.0.0.1:5000](http://127.0.0.1:5000)
```

Open **`http://127.0.0.1:5000/`** in your web browser. On first launch, `app.py` automatically initializes `realorai.db` with `users` and `scan_history` tables.

---

## Step-by-Step User Guide

### 1. Account Sign Up, Login & Password Reset
* **Guest Mode:** Images can be analyzed immediately without creating an account.
* **Sign Up / Login:** Click **SIGN UP** or **Login** in the top navigation bar to register or sign in. Passwords are hashed using `werkzeug.security.generate_password_hash` and stored in `realorai.db`. Once logged in, every scan is automatically recorded under **My Saved Scans**.
* **Forgot Password:**
  1. Click **Login** → **Forgot password?**.
  2. Enter your registered email address and click **Send Password Reset Link**.
  3. The backend generates a 15-minute signed token (`itsdangerous.URLSafeTimedSerializer`), sends the link (`http://127.0.0.1:5000/?reset_token=...`) via SMTP if configured, and prints the link in the server terminal for local testing.
  4. Opening the reset link launches the **Set New Password** modal, updates your password hash in SQLite, and logs you in automatically.

### 2. Upload an Image and Click Analyze
1. Select an image on the main workspace using any of the four supported input methods:
   * **Sample Gallery:** Click any thumbnail in the left sample grid to load and analyze it immediately.
   * **Drag & Drop:** Drag an image file (`PNG`, `JPG`, `JPEG`, `WEBP`, or `BMP`, up to `12 MB`) into the upload dropzone.
   * **File Browser:** Click **Upload Image** to select a file from your computer.
   * **Clipboard Paste:** Copy any image and click **Paste** (or press `Ctrl + V` anywhere on the page).
2. Verify the image thumbnail and file size in the preview bar, then click **Analyze** (or view the automatic analysis output).
3. Inspect the prediction results:
   * **Verdict Banner:** Displays **REAL** or **FAKE** alongside the model's confidence percentage.
   * **Class Probability Bars:** Shows exact softmax probabilities for both `FAKE (AI-Generated)` and `REAL (Authentic)`.
   * **Inference Diagnostics:** Displays execution device (`CPU` or `CUDA`), inference latency in milliseconds (`ms`), original image dimensions (`width x height px`), and SQLite save status.

---

## System Purpose & Honest Scope

RealOrAI is an academic deep learning deployment prototype trained on the **CIFAKE** dataset to estimate whether an image is authentic or AI-generated. Model outputs represent probabilistic confidence scores based on learned visual patterns and should be treated as assistive indicators rather than definitive forensic proof.
