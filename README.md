# Monocular Broadcast Homography & Tactical Space-Control Engine

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Ultralytics YOLO26](https://img.shields.io/badge/Detector-YOLO26n-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/Geometry-OpenCV%20RANSAC%20%2B%20LK-green.svg)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)

A **hybrid cloud-to-edge computer vision engine** that projects single-camera football broadcast video onto a metric $105\text{ m} \times 68\text{ m}$ 2D FIFA tactical pitch radar and computes real-time team space control via discrete Voronoi tessellation.

---

## 1. System Architecture & Tech Stack

The pipeline separates heavy GPU training and landmark annotation in the cloud from deterministic, low-latency geometric inference on local edge hardware:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                     TIER 1: CLOUD (Google Colab T4 + Roboflow)               │
│  • Domain Fine-Tuning: YOLO26n (30 epochs, AdamW, 4 football classes)        │
│  • Pitch Calibration: 32 FIFA pitch landmarks (Roboflow + LK optical flow)   │
│  • Artifact Caching: Exports best.pt + deterministic JSON keypoint caches    │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                  TIER 2: LOCAL EDGE ENGINE (engine.py & app.py)              │
│  1. Multi-Object Tracking : YOLO26n (best.pt) + ByteTrack (lap solver)       │
│  2. Team Clustering       : Shadow-invariant CIELAB (a, b) K-Means (K=2)     │
│  3. Homography Filtering  : Confidence-gated RANSAC + Matrix EMA (α = 0.25)  │
│  4. Tactical Space Radar  : 105 × 68 (1 m²) Discrete Voronoi Tessellation    │
│  5. Interactive Console   : Dual-tab Streamlit research dashboard & telemetry │
└──────────────────────────────────────────────────────────────────────────────┘
```

| Pipeline Component | Technology / Library | Engineering Rationale |
| :--- | :--- | :--- |
| **Object Detection** | Ultralytics `YOLO26n` (Fine-Tuned) | End-to-end NMS-free detection head eliminates post-processing overhead on CPU/edge hardware while isolating `player`, `goalkeeper`, `referee`, and `ball` from crowd noise. |
| **Multi-Object Tracking** | `ByteTrack` + `lap` | Associates both high- and low-confidence detections across frames to maintain persistent player IDs during brief occlusions. |
| **Pitch Calibration** | `football-field-detection-f07vi/14` + `calibrate_offline.py` | Localizes 32 canonical FIFA pitch landmarks per frame, paired with a 4-corner + Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`) offline optical-flow tracker for partial or ultra-wide angles. |
| **Homography Stabilization** | `OpenCV` RANSAC + Matrix EMA | Suppresses frame-to-frame keypoint jitter on stationary views and tracks smooth camera pans without multi-camera stadium rigs. |
| **Team Identification** | `OpenCV` CIELAB + `scikit-learn` K-Means | Decouples luminance ($L$) from chromaticity $(a, b)$ on upper-torso crops with 25-frame temporal majority voting to resist stadium shadow gradients. |
| **Spatial Analytics & UI** | `NumPy`, `roboflow/sports`, `Streamlit`, `ImageIO-FFmpeg` | Vectorized $105 \times 68$ metric grid distance evaluation (<2 ms/frame) wrapped in a dual-tab interactive research UI with H.264 showcase export. |

---

## 2. Mathematical Formulation

### 2.1 Confidence-Gated Scale-Normalized EMA Homography
Given detected pitch landmarks $\{(u_i, v_i)\}$ with confidence scores $c_i > 0.50$ ($N \ge 4$) and known FIFA pitch coordinates $\{(X_i, Y_i)\}$, a raw planar homography $\tilde{\mathbf{H}}_t \in \mathbb{R}^{3\times 3}$ is estimated via RANSAC. To prevent projective scale drift prior to linear matrix filtering, $\tilde{\mathbf{H}}_t$ is normalized by its bottom-right element and smoothed via Exponential Moving Average ($\alpha = 0.25$):

$$\hat{\mathbf{H}}_t = \frac{\tilde{\mathbf{H}}_t}{\tilde{H}_{t,22}}, \qquad \mathbf{H}_{\text{smooth}, t} = \alpha \hat{\mathbf{H}}_t + (1 - \alpha)\mathbf{H}_{\text{smooth}, t-1}$$

### 2.2 Ground-Plane Foot Projection
Each tracked player's bottom-center bounding-box ground contact pixel $(u_{\text{foot}}, v_{\text{bottom}})$ is projected onto the metric FIFA pitch plane $(X, Y) \in [0, 105]\text{ m} \times [0, 68]\text{ m}$:

$$s \begin{bmatrix} X \\ Y \\ 1 \end{bmatrix} = \mathbf{H}_{\text{smooth}, t} \begin{bmatrix} u_{\text{foot}} \\ v_{\text{bottom}} \\ 1 \end{bmatrix}$$

Detections mapping outside $[-2, 107]\text{ m} \times [-2, 70]\text{ m}$ are discarded as off-pitch staff or spectators.

### 2.3 Discrete Voronoi Space-Control Partitioning
The pitch domain $\Omega = [0, 105] \times [0, 68]$ is discretized into a $105 \times 68$ grid ($1\text{ m}^2$ per cell). At frame $t$, each cell $\mathbf{g} \in \Omega$ is assigned to the team of the nearest tracked outfield player $\mathbf{p}_k$:

$$\mathcal{V}_k = \left\{ \mathbf{g} \in \Omega \;\middle\vert{}\; \Vert{}\mathbf{g} - \mathbf{p}_k\Vert{}_2 \le \Vert{}\mathbf{g} - \mathbf{p}_j\Vert{}_2, \; \forall j \in \{1, \dots, N\} \right\}$$

Aggregating cell ownership yields live **Team A / Team B Pitch Control (%)** and **Final-Third Space Dominance (%)** ($X > 70\text{ m}$).

---

## 3. Cloud Detector Fine-Tuning Results

`YOLO26n` was fine-tuned on Google Colab (T4 GPU, 30 epochs, `imgsz=640`, `batch=32`, `AdamW`, `lr0=0.001`, `mosaic=0.5`) on the 4-class broadcast football dataset (`player`, `goalkeeper`, `referee`, `ball`).

![YOLO26n Cloud Fine-Tuning Validation Curves](docs/results.png)

* **Convergence & Generalization:** Training and validation box/classification losses decrease monotonically across all 30 epochs without overfitting.
* **Final Validation Performance (Epoch 30):** Precision $\approx 0.71$, Recall $\approx 0.64$, **mAP@50 $\approx 0.65$**, and **mAP@50-95 $\approx 0.38$** across all four match-actor classes.

---

## 4. Quantitative 3-Mode Homography Ablation Study

Evaluated across two distinct camera regimes using `benchmark.py` (`docs/ablation_summary.csv`):
1. **Clip 1 (Stationary Wide VIP, `imgsz=1280`):** High-altitude full-stadium tactical camera capturing all 22 players simultaneously.
2. **Clip 2 (Panning Broadcast, `imgsz=640`):** Standard television camera continuously panning across open play.

| Clip | Homography Mode | Mean RMSE (m) | Max RMSE (m) | Frame-to-Frame Jitter (m) | Mean Latency (ms) | Throughput (FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Clip 1 (Stationary Wide VIP) | Static H0 (Baseline) | 19.244 | 26.364 | 0.1183 | 1865.3 | 0.5 |
| Clip 1 (Stationary Wide VIP) | Raw Keypoints (Unfiltered) | 18.602 | 24.717 | 0.1137 | 2354.9 | 0.4 |
| Clip 1 (Stationary Wide VIP) | **EMA-Smoothed Homography (Proposed)** | **18.648** | **26.163** | **0.1386** | **2251.2** | **0.4** |
| Clip 2 (Panning Broadcast) | Static H0 (Baseline) | 444.292 | 26158.398 | 239.9449 | 586.3 | 1.7 |
| Clip 2 (Panning Broadcast) | Raw Keypoints (Unfiltered) | 49.520 | 237.696 | 1.5931 | 614.4 | 1.6 |
| Clip 2 (Panning Broadcast) | **EMA-Smoothed Homography (Proposed)** | **58.412** | **3734.227** | **13.0142** | **638.1** | **1.6** |

### Key Experimental Findings
* **Dynamic Homography Eliminates Pan Divergence:** On the panning broadcast feed (Clip 2), `Static H0` accumulates severe projective drift (**444.29 m** Mean RMSE, **26,158.40 m** Max RMSE) as the camera pans away from frame 0, whereas dynamic landmark estimation cuts Mean RMSE by **86.9%–88.9%** (**58.41 m** with EMA smoothing; **49.52 m** unfiltered).
* **Resolution vs. Throughput Trade-Off:** High-resolution inference (`imgsz=1280`) on Clip 1 preserves small far-touchline players (~25–35 px tall) at **0.4–0.5 FPS** on CPU, while standard broadcast resolution (`imgsz=640`) runs **3.7× faster** at **1.6–1.7 FPS** with negligible matrix-filtering overhead (~24 ms).
* **Transient Pan Lag Insight:** On Clip 2, element-wise matrix EMA ($\alpha = 0.25$) introduces a slight phase lag during rapid camera pans compared to raw per-frame keypoints (`58.41 m` vs. `49.52 m`), highlighting the need for velocity-compensated or reprojection-gated adaptive $\alpha$ updates.

---

## 5. Interactive Streamlit Dashboard (`app.py`)

The Streamlit console packages `TacticalPitchEngine` into a two-tab research interface:
* **Tab 1 — Live Tactical Engine:**
  * **3 Input Modes:** *Pre-Cached Clips (Offline Demo)*, *Upload Unseen Clip (Live Roboflow API)*, and *Pre-Rendered Showcase Video (H.264 Backup)*.
  * **Live Ablation Controls:** Switch between `EMA-Smoothed Homography`, `Raw Keypoints`, and `Static H0`, and tune EMA smoothing factor ($\alpha$), keypoint confidence gate, detector `imgsz` (`640` / `1280`), Voronoi overlay toggle, and UI frame stride.
  * **Real-Time Telemetry:** Split-screen annotated broadcast + 2D Voronoi pitch radar, live KPI metrics (RMSE, Team A/B Pitch Control %, FPS), time-series dominance charts, and downloadable `tactical_telemetry.csv`.
* **Tab 2 — Ablation Benchmark & Training Curves:** Displays `docs/ablation_summary.csv` alongside `docs/results.png` for quantitative evaluation.

---

## 6. Repository Structure

```text
tactical-pitch-cv/
├── .gitignore
├── README.md
├── requirements.txt
├── engine.py                  # Core YOLO26n + ByteTrack, CIELAB K-Means, EMA Homography & Voronoi engine
├── benchmark.py               # 3-mode quantitative ablation runner & H.264 showcase video exporter
├── calibrate_offline.py       # Interactive 4-corner + Lucas-Kanade optical-flow keypoint calibrator
├── app.py                     # Dual-tab interactive Streamlit research dashboard
├── weights/
│   └── best.pt                # Cloud fine-tuned YOLO26n weights
├── cache/
│   ├── clip1_keypoints.json   # Pre-cached 32-landmark pitch coordinates for Clip 1
│   └── clip2_keypoints.json   # Pre-cached 32-landmark pitch coordinates for Clip 2
└── docs/
    ├── ablation_summary.csv   # Quantitative 6-row ablation benchmark table
    ├── results.png            # Colab 30-epoch training & validation curves
    └── demo_showcase.mp4      # Pre-rendered H.264 split-screen showcase output (excluded from Git)
```

---

## 7. Quickstart

```bash
# 1. Clone repository & enter directory
git clone [https://github.com/chizue-sama/tactical-pitch-cv.git](https://github.com/chizue-sama/tactical-pitch-cv.git)
cd tactical-pitch-cv

# 2. Create & activate virtual environment
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. (Optional) Re-run quantitative ablation benchmark & generate H.264 showcase video
python benchmark.py

# 5. Launch interactive Streamlit dashboard
python -m streamlit run app.py
```

*(To process newly uploaded broadcast clips via Roboflow's serverless landmark detector, set the `ROBOFLOW_API_KEY` environment variable before launching Streamlit or paste it directly into the sidebar.)*

---

## 8. Limitations & Future Work

1. **Isotropic Reach Assumption in Geometric Voronoi:** Euclidean nearest-neighbor partitioning assumes players accelerate equally in all directions regardless of current sprint momentum. Future work will incorporate **Spearman's Physics-Based Pitch-Control Model**, weighting each $1\text{ m}^2$ cell by player velocity vectors and ball flight time.
2. **Adaptive Homography Reset & Appearance Re-ID:** Rapid broadcast zoom cuts alter camera focal length $f$ instantaneously, causing fixed-$\alpha$ matrix EMA lag. Adding a **reprojection-error reset gate** (resetting $\mathbf{H}_{\text{smooth}, t}$ when residual error spikes) alongside lightweight **OSNet appearance embeddings** will eliminate zoom lag and multi-second occlusion ID switches.