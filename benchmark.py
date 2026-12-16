import os
import subprocess
import cv2
import imageio_ffmpeg as iio
import numpy as np
import pandas as pd
from engine import TacticalPitchEngine

CLIPS = [
    {
        "name": "Clip 1 (Stationary Wide VIP)",
        "video": "clips/clip1.mp4",
        "keypoints": "cache/clip1_keypoints.json",
        "imgsz": 1280,
    },
    {
        "name": "Clip 2 (Panning Broadcast)",
        "video": "clips/clip2.mp4",
        "keypoints": "cache/clip2_keypoints.json",
        "imgsz": 640,
    },
]

MODES = [
    "Static H0 (Baseline)",
    "Raw Keypoints (Unfiltered)",
    "EMA-Smoothed Homography (Proposed)",
]

os.makedirs("docs", exist_ok=True)
summary_rows = []

for clip in CLIPS:
    if not os.path.exists(clip["video"]) or not os.path.exists(clip["keypoints"]):
        print(f"Skipping {clip['name']} (missing clip or cache file).")
        continue

    for mode in MODES:
        print(f"Running [{clip['name']}] -> {mode} ...")
        cap = cv2.VideoCapture(clip["video"])
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        engine = TacticalPitchEngine(
            weights_path="weights/best.pt",
            keypoints_path=clip["keypoints"],
            homography_mode=mode,
            ema_alpha=0.25,
            imgsz=clip["imgsz"],
        )

        # Export browser-compatible H.264 showcase MP4 for Clip 1
        save_video = (
            mode == "EMA-Smoothed Homography (Proposed)"
            and "Clip 1" in clip["name"]
        )
        writer = None

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            vis, _ = engine.process_frame(frame, frame_idx, fps, show_voronoi=True)
            if save_video:
                if writer is None:
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(
                        "docs/demo_showcase.mp4",
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (w, h),
                    )
                writer.write(vis)
            frame_idx += 1

        cap.release()
        if writer is not None:
            writer.release()
            subprocess.run(
                [
                    iio.get_ffmpeg_exe(),
                    "-y",
                    "-i",
                    "docs/demo_showcase.mp4",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "docs/tmp_h264.mp4",
                ],
                check=True,
            )
            os.replace("docs/tmp_h264.mp4", "docs/demo_showcase.mp4")

        df = engine.export_dataframe()
        valid_rmse = df["rmse_m"].dropna()
        mean_rmse = float(valid_rmse.mean()) if not valid_rmse.empty else np.nan
        max_rmse = float(valid_rmse.max()) if not valid_rmse.empty else np.nan
        jitter_rmse = float(valid_rmse.diff().abs().mean()) if len(valid_rmse) > 1 else np.nan
        mean_ms = float(df["latency_ms"].mean()) if not df.empty else np.nan

        summary_rows.append(
            {
                "Clip": clip["name"],
                "Homography Mode": mode,
                "Mean RMSE (m)": round(mean_rmse, 3),
                "Max RMSE (m)": round(max_rmse, 3),
                "Frame-to-Frame Jitter (m)": round(jitter_rmse, 4),
                "Mean Latency (ms)": round(mean_ms, 1),
                "Throughput (FPS)": round(1000.0 / max(mean_ms, 1.0), 1),
            }
        )

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("docs/ablation_summary.csv", index=False)
print("\n=== PHASE 2 ABLATION BENCHMARK RESULTS ===")
print(summary_df.to_string(index=False))
