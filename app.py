import os
import tempfile

import cv2
import pandas as pd
import streamlit as st
from engine import TacticalPitchEngine

st.set_page_config(
    page_title="Monocular Tactical Pitch Space-Control Engine",
    layout="wide",
)

st.title("Monocular Broadcast Homography & Tactical Space-Control Engine")
st.caption(
    "Hybrid Cloud-to-Edge Pipeline: Fine-Tuned YOLO26n + ByteTrack | Confidence-Gated EMA Homography | CIELAB K-Means | 2D Voronoi Pitch Control"
)

with st.sidebar:
    st.header("1. Video Input Source")
    input_mode = st.radio(
        "Select Source",
        [
            "Pre-Cached Clips (Offline Demo)",
            "Upload Unseen Clip (Live Roboflow API)",
            "Pre-Rendered Showcase Video (Backup)",
        ],
    )

    video_path = None
    kp_path = None
    default_imgsz = 640
    api_key = os.getenv("ROBOFLOW_API_KEY", "")

    if input_mode == "Pre-Cached Clips (Offline Demo)":
        clip_choice = st.selectbox(
            "Select Benchmark Clip",
            [
                "Clip 1: Stationary Wide VIP (Full Pitch)",
                "Clip 2: Panning Broadcast (Open Play)",
            ],
        )
        if "Clip 1" in clip_choice:
            video_path = "clips/clip1.mp4"
            kp_path = "cache/clip1_keypoints.json"
            default_imgsz = 1280
        else:
            video_path = "clips/clip2.mp4"
            kp_path = "cache/clip2_keypoints.json"
            default_imgsz = 640

    elif input_mode == "Upload Unseen Clip (Live Roboflow API)":
        api_key = st.text_input(
            "Roboflow API Key (for live 32-landmark detection)",
            value=api_key,
            type="password",
        )
        uploaded = st.file_uploader(
            "Upload Tactical Broadcast Clip (.mp4, .mov, .avi)",
            type=["mp4", "mov", "avi"],
        )
        if uploaded is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded.read())
            video_path = tfile.name
            kp_path = None

    else:
        video_path = "docs/demo_showcase.mp4"

    st.divider()
    st.header("2. Research Ablation Controls")
    homography_mode = st.selectbox(
        "Homography Stabilization Mode",
        [
            "EMA-Smoothed Homography (Proposed)",
            "Raw Keypoints (Unfiltered)",
            "Static H0 (Baseline)",
        ],
    )
    ema_alpha = st.slider(
        "EMA Smoothing Factor (α)",
        min_value=0.05,
        max_value=0.80,
        value=0.25,
        step=0.05,
        help="Lower α = smoother pitch radar; higher α = faster response to rapid camera pans.",
    )
    conf_thresh = st.slider(
        "Keypoint Confidence Gate",
        min_value=0.20,
        max_value=0.85,
        value=0.50,
        step=0.05,
    )
    imgsz = st.selectbox(
        "Detector Input Resolution (imgsz)",
        options=[640, 1280],
        index=0 if default_imgsz == 640 else 1,
        help="Use 1280 for high-altitude full-stadium views; 640 for standard broadcast cameras.",
    )
    show_voronoi = st.checkbox("Render 2D Voronoi Space-Control Zones", value=True)
    frame_stride = st.slider(
        "UI Render Every Nth Frame (Speed Boost)",
        min_value=1,
        max_value=3,
        value=1,
        help="Processes every frame mathematically while updating the browser canvas every Nth frame.",
    )

tab_live, tab_results = st.tabs(
    ["Live Tactical Engine", "Ablation Benchmark & Training Curves"]
)

with tab_live:
    if input_mode == "Pre-Rendered Showcase Video (Backup)":
        st.info(
            "Playing pre-rendered split-screen output (`docs/demo_showcase.mp4`) generated during Phase 2."
        )
        if os.path.exists("docs/demo_showcase.mp4"):
            with open("docs/demo_showcase.mp4", "rb") as vf:
                video_bytes = vf.read()
            st.video(video_bytes)
            st.download_button(
                "Download Showcase MP4 (for external media player)",
                data=video_bytes,
                file_name="demo_showcase.mp4",
                mime="video/mp4",
            )
        else:
            st.warning("`docs/demo_showcase.mp4` not found. Run `python benchmark.py` first.")
    else:
        run_clicked = st.button("Run Tactical Engine", type="primary")

        if run_clicked:
            if not video_path or not os.path.exists(video_path):
                st.error("Please select a valid clip or upload an `.mp4` file first.")
            elif kp_path is None and not api_key:
                st.error("Provide a `ROBOFLOW_API_KEY` in the sidebar to process an uncached clip.")
            else:
                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                engine = TacticalPitchEngine(
                    weights_path="weights/best.pt",
                    keypoints_path=kp_path,
                    roboflow_api_key=api_key or None,
                    homography_mode=homography_mode,
                    ema_alpha=ema_alpha,
                    conf_thresh=conf_thresh,
                    imgsz=imgsz,
                )

                progress_bar = st.progress(0)
                c1, c2, c3, c4 = st.columns(4)
                m_rmse = c1.empty()
                m_teama = c2.empty()
                m_teamb = c3.empty()
                m_fps = c4.empty()
                frame_slot = st.empty()

                frame_idx = 0
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    vis, stats = engine.process_frame(
                        frame, frame_idx, fps, show_voronoi=show_voronoi
                    )

                    if frame_idx % frame_stride == 0:
                        frame_slot.image(
                            cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                            width="stretch",
                        )
                        rmse_str = (
                            f"{stats['rmse_m']:.2f} m"
                            if stats["rmse_m"] is not None
                            else "N/A"
                        )
                        m_rmse.metric("Pitch Reprojection RMSE", rmse_str)
                        m_teama.metric(
                            "Team A Pitch Control",
                            f"{stats['team_a_control_pct']:.1f}%",
                        )
                        m_teamb.metric(
                            "Team B Pitch Control",
                            f"{stats['team_b_control_pct']:.1f}%",
                        )
                        m_fps.metric(
                            "Throughput",
                            f"{1000.0 / max(stats['latency_ms'], 1.0):.1f} FPS",
                        )

                    if total_frames > 0:
                        progress_bar.progress(min((frame_idx + 1) / total_frames, 1.0))
                    frame_idx += 1

                cap.release()
                df = engine.export_dataframe()

                if not df.empty:
                    st.success(f"Processed {len(df)} frames in `{homography_mode}` mode.")
                    chart_col1, chart_col2 = st.columns(2)

                    with chart_col1:
                        st.subheader("Tactical Space Control & Final-Third Dominance (%)")
                        st.line_chart(
                            df.set_index("frame")[
                                [
                                    "team_a_control_pct",
                                    "team_b_control_pct",
                                    "team_a_final_third_pct",
                                ]
                            ]
                        )

                    with chart_col2:
                        st.subheader("Homography Reprojection Error (RMSE in Meters)")
                        st.line_chart(df.set_index("frame")[["rmse_m"]])

                    st.subheader("Frame-Level Telemetry Log")
                    st.dataframe(df, width="stretch")
                    st.download_button(
                        "Download Telemetry CSV",
                        data=df.to_csv(index=False),
                        file_name="tactical_telemetry.csv",
                        mime="text/csv",
                    )

with tab_results:
    st.subheader("3-Mode Homography Ablation Summary")
    if os.path.exists("docs/ablation_summary.csv"):
        ablation_df = pd.read_csv("docs/ablation_summary.csv")
        st.dataframe(ablation_df, width="stretch")
    else:
        st.info("Run `python benchmark.py` to populate `docs/ablation_summary.csv`.")

    st.subheader("Cloud Fine-Tuning Validation Curves (YOLO26n on 4-Class Football Dataset)")
    if os.path.exists("docs/results.png"):
        st.image("docs/results.png", width="stretch")
    else:
        st.info("Place `results.png` from Google Colab into `docs/results.png` to display it here.")