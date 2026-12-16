import json
import os
import cv2
import numpy as np
from sports.configs.soccer import SoccerPitchConfiguration

CLIPS = [
    ("clips/clip1.mp4", "cache/clip1_keypoints.json"),
    ("clips/clip2.mp4", "cache/clip2_keypoints.json"),
]

cfg = SoccerPitchConfiguration()
verts = np.array(cfg.vertices, dtype=np.float32)
top_y = (cfg.width - cfg.penalty_box_width) / 2.0
bot_y = (cfg.width + cfg.penalty_box_width) / 2.0

# 4 corners of Left and Right 18-yard penalty boxes (clockwise from Top-Left)
BOX_TARGETS = {
    "L": np.array(
        [
            [0.0, top_y],
            [cfg.penalty_box_length, top_y],
            [cfg.penalty_box_length, bot_y],
            [0.0, bot_y],
        ],
        dtype=np.float32,
    ),
    "R": np.array(
        [
            [cfg.length - cfg.penalty_box_length, top_y],
            [cfg.length, top_y],
            [cfg.length, bot_y],
            [cfg.length - cfg.penalty_box_length, bot_y],
        ],
        dtype=np.float32,
    ),
}


def calibrate_clip(video_path: str, out_json: str):
    cap = cv2.VideoCapture(video_path)
    ret, frame0 = cap.read()
    if not ret:
        print(f"Could not read {video_path}")
        return

    h, w = frame0.shape[:2]
    side = "R"
    clicked = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            clicked.append([float(x), float(y)])

    win = f"Calibrate {video_path}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(w, 1280), min(h, 720))
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = frame0.copy()
        cv2.putText(
            vis,
            f"Target Box: [{side}] (Press L=Left Box, R=Right Box, C=Clear)",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            vis,
            "Click 4 corners of 18-yard box: 1:Top-Left -> 2:Top-Right -> 3:Bottom-Right -> 4:Bottom-Left",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        for idx, pt in enumerate(clicked):
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 6, (0, 0, 255), -1)
            cv2.putText(
                vis,
                str(idx + 1),
                (int(pt[0]) + 8, int(pt[1]) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        if len(clicked) == 4:
            cv2.polylines(vis, [np.array(clicked, dtype=np.int32)], True, (0, 255, 0), 2)
            cv2.putText(
                vis,
                "Press ENTER/SPACE to track all frames!",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 0),
                2,
            )

        cv2.imshow(win, vis)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("l"), ord("L")):
            side = "L"
            clicked.clear()
        elif key in (ord("r"), ord("R")):
            side = "R"
            clicked.clear()
        elif key in (ord("c"), ord("C")):
            clicked.clear()
        elif key in (13, 32) and len(clicked) == 4:
            break

    cv2.destroyWindow(win)

    src_pts = np.array(clicked, dtype=np.float32)
    dst_pts = BOX_TARGETS[side]
    H_img_to_pitch, _ = cv2.findHomography(src_pts, dst_pts)
    H_pitch_to_img = np.linalg.inv(H_img_to_pitch)

    prev_gray = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame0, cv2.COLOR_BGR2HSV)
    grass_mask = cv2.inRange(hsv, (30, 35, 35), (90, 255, 255))
    grass_mask = cv2.erode(grass_mask, np.ones((15, 15), np.uint8))
    prev_pts = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=300, qualityLevel=0.01, minDistance=20, mask=grass_mask
    )

    cached = {}
    frame_idx = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame_idx > 0 and prev_pts is not None and len(prev_pts) >= 12:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None)
            good_prev = prev_pts[status.flatten() == 1]
            good_next = next_pts[status.flatten() == 1]
            if len(good_prev) >= 8:
                dH, _ = cv2.findHomography(good_prev, good_next, cv2.RANSAC, 3.0)
                if dH is not None:
                    H_pitch_to_img = dH @ H_pitch_to_img

            if len(good_next) < 80:
                hsv_cur = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                gmask = cv2.inRange(hsv_cur, (30, 35, 35), (90, 255, 255))
                gmask = cv2.erode(gmask, np.ones((15, 15), np.uint8))
                prev_pts = cv2.goodFeaturesToTrack(
                    gray, maxCorners=300, qualityLevel=0.01, minDistance=20, mask=gmask
                )
            else:
                prev_pts = good_next.reshape(-1, 1, 2)

        proj_kps = cv2.perspectiveTransform(verts.reshape(-1, 1, 2), H_pitch_to_img).reshape(-1, 2)
        confs = [0.95 if (0.0 <= u < w and 0.0 <= v < h) else 0.0 for u, v in proj_kps]

        cached[str(frame_idx)] = {"xy": proj_kps.tolist(), "confidence": confs}
        prev_gray = gray
        frame_idx += 1

    cap.release()
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(cached, f)
    print(f"Saved {frame_idx} calibrated frames -> {out_json}")


if __name__ == "__main__":
    for vpath, jpath in CLIPS:
        if os.path.exists(vpath):
            calibrate_clip(vpath, jpath)
