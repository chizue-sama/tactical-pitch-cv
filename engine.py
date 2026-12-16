import json
import os
import time
from collections import Counter, defaultdict, deque

import cv2
import numpy as np
import pandas as pd
from inference_sdk import InferenceHTTPClient
from sklearn.cluster import KMeans
from sports.configs.soccer import SoccerPitchConfiguration
from ultralytics import YOLO


class TacticalPitchEngine:
    def __init__(
        self,
        weights_path: str = "weights/best.pt",
        keypoints_path: str | None = "cache/clip1_keypoints.json",
        roboflow_api_key: str | None = None,
        homography_mode: str = "EMA-Smoothed Homography (Proposed)",
        ema_alpha: float = 0.25,
        conf_thresh: float = 0.50,
        imgsz: int = 1280,
    ):
        self.model = YOLO(weights_path)
        self.imgsz = imgsz
        self.kp_cache: dict = {}

        if keypoints_path and os.path.exists(keypoints_path):
            with open(keypoints_path, "r", encoding="utf-8") as f:
                self.kp_cache = json.load(f)

        api_key = roboflow_api_key or os.getenv("ROBOFLOW_API_KEY")
        self.rf_client = (
            InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=api_key)
            if api_key
            else None
        )

        cfg = SoccerPitchConfiguration()
        raw_vertices = np.array(cfg.vertices, dtype=np.float32)
        self.pitch_length = 105.0
        self.pitch_width = 68.0
        self.world_vertices = np.column_stack(
            [
                (raw_vertices[:, 0] / cfg.length) * self.pitch_length,
                (raw_vertices[:, 1] / cfg.width) * self.pitch_width,
            ]
        ).astype(np.float32)

        self.homography_mode = homography_mode
        self.ema_alpha = ema_alpha
        self.conf_thresh = conf_thresh

        self.H_static: np.ndarray | None = None
        self.H_smooth: np.ndarray | None = None
        self.kmeans: KMeans | None = None
        self.team_votes: dict[int, deque] = defaultdict(lambda: deque(maxlen=25))
        self.track_pos_hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=10))
        self.logs: list[dict] = []

        gx, gy = np.meshgrid(
            np.arange(0.5, self.pitch_length, 1.0),
            np.arange(0.5, self.pitch_width, 1.0),
        )
        self.grid_pts = np.stack([gx, gy], axis=-1)

    def _estimate_homography(self, frame: np.ndarray, frame_idx: int) -> tuple[np.ndarray | None, float]:
        key = str(frame_idx)
        if key in self.kp_cache:
            entry = self.kp_cache[key]
        elif self.rf_client is not None:
            res = self.rf_client.infer(frame, model_id="football-field-detection-f07vi/14")
            preds = res.get("predictions", [])
            if preds and "keypoints" in preds[0]:
                kps = preds[0]["keypoints"]
                entry = {
                    "xy": [[p["x"], p["y"]] for p in kps],
                    "confidence": [p["confidence"] for p in kps],
                }
            else:
                entry = {"xy": [], "confidence": []}
            self.kp_cache[key] = entry
        else:
            entry = {"xy": [], "confidence": []}

        xy = np.array(entry.get("xy", []), dtype=np.float32)
        conf = np.array(entry.get("confidence", []), dtype=np.float32)

        H_raw = None
        n_pts = len(xy)
        valid_len = (0 < n_pts <= len(self.world_vertices)) and (len(conf) == n_pts)
        verts_sub = self.world_vertices[:n_pts] if valid_len else self.world_vertices
        mask = (conf > self.conf_thresh) if valid_len else np.array([], dtype=bool)

        if valid_len and int(np.sum(mask)) >= 4:
            src_pts = xy[mask]
            dst_pts = verts_sub[mask]
            H_cand, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if H_cand is not None and abs(H_cand[2, 2]) > 1e-6:
                H_raw = H_cand / H_cand[2, 2]

        if self.H_static is None and H_raw is not None:
            self.H_static = H_raw.copy()

        if self.homography_mode == "Static H0 (Baseline)":
            H_active = self.H_static
        elif self.homography_mode == "Raw Keypoints (Unfiltered)":
            H_active = H_raw if H_raw is not None else self.H_smooth
        else: 
            if H_raw is not None:
                if self.H_smooth is None:
                    self.H_smooth = H_raw.copy()
                else:
                    blended = self.ema_alpha * H_raw + (1.0 - self.ema_alpha) * self.H_smooth
                    if abs(blended[2, 2]) > 1e-6:
                        self.H_smooth = blended / blended[2, 2]
            H_active = self.H_smooth

        rmse_m = float("nan")
        if H_active is not None and valid_len and int(np.sum(mask)) >= 4:
            proj = cv2.perspectiveTransform(xy[mask].reshape(-1, 1, 2), H_active).reshape(-1, 2)
            errs = np.linalg.norm(proj - verts_sub[mask], axis=1)
            rmse_m = float(np.sqrt(np.mean(errs ** 2)))

        return H_active, rmse_m

    def _extract_jersey_ab(self, frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
        x1, y1, x2, y2 = map(int, box)
        h, w = y2 - y1, x2 - x1
        if h < 10 or w < 6:
            return None

        ty1 = max(0, y1 + int(0.20 * h))
        ty2 = min(frame.shape[0], y1 + int(0.55 * h))
        tx1 = max(0, x1 + int(0.25 * w))
        tx2 = min(frame.shape[1], x1 + int(0.75 * w))
        crop = frame[ty1:ty2, tx1:tx2]
        if crop.size == 0:
            return None

        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        ab = lab[:, :, 1:3].reshape(-1, 2).astype(np.float32)
        return np.median(ab, axis=0)

    def _classify_teams(
        self, frame: np.ndarray, player_boxes: list[np.ndarray], track_ids: list[int]
    ) -> list[int]:
        features = []
        valid_indices = []
        for idx, box in enumerate(player_boxes):
            feat = self._extract_jersey_ab(frame, box)
            if feat is not None:
                features.append(feat)
                valid_indices.append(idx)

        if len(features) >= 4 and self.kmeans is None:
            feat_arr = np.array(features, dtype=np.float32)
            if len(np.unique(np.round(feat_arr, 1), axis=0)) >= 2:
                self.kmeans = KMeans(n_clusters=2, n_init=10, random_state=42).fit(feat_arr)

        team_labels = [0] * len(player_boxes)
        if self.kmeans is not None and len(features) > 0:
            preds = self.kmeans.predict(np.array(features, dtype=np.float32))
            for idx, pred in zip(valid_indices, preds):
                tid = track_ids[idx]
                self.team_votes[tid].append(int(pred))
                team_labels[idx] = Counter(self.team_votes[tid]).most_common(1)[0][0]
        return team_labels

    def _render_voronoi_radar(
        self,
        height: int,
        players: list[dict],
        ball_xy: tuple[float, float] | None,
        show_voronoi: bool = True,
    ) -> tuple[np.ndarray, float, float, float]:
        scale = 7
        pw, ph = int(self.pitch_length * scale), int(self.pitch_width * scale)
        canvas = np.full((ph, pw, 3), (34, 95, 48), dtype=np.uint8)

        team_a_pct, team_b_pct, final_third_a = 50.0, 50.0, 50.0
        outfield = [p for p in players if p["team"] in (0, 1)]

        if show_voronoi and len(outfield) >= 2:
            coords = np.array([[p["X"], p["Y"]] for p in outfield], dtype=np.float32)
            teams = np.array([p["team"] for p in outfield], dtype=np.int32)

            dists = np.linalg.norm(self.grid_pts[:, :, None, :] - coords[None, None, :, :], axis=-1)
            nearest_team = teams[np.argmin(dists, axis=-1)]

            team_a_pct = float(np.mean(nearest_team == 0) * 100.0)
            team_b_pct = 100.0 - team_a_pct
            final_third_a = float(np.mean(nearest_team[:, 70:] == 0) * 100.0)

            voronoi_small = np.zeros((68, 105, 3), dtype=np.uint8)
            voronoi_small[nearest_team == 0] = (195, 75, 55)   # Team A
            voronoi_small[nearest_team == 1] = (55, 75, 205)   # Team B
            voronoi_full = cv2.resize(voronoi_small, (pw, ph), interpolation=cv2.INTER_NEAREST)
            canvas = cv2.addWeighted(canvas, 0.55, voronoi_full, 0.45, 0)

        line_c = (235, 240, 235)
        cv2.rectangle(canvas, (0, 0), (pw - 1, ph - 1), line_c, 2)
        cv2.line(canvas, (pw // 2, 0), (pw // 2, ph), line_c, 2)
        cv2.circle(canvas, (pw // 2, ph // 2), int(9.15 * scale), line_c, 2)
        pb_w, pb_h = int(16.5 * scale), int(40.32 * scale)
        pb_y1 = (ph - pb_h) // 2
        cv2.rectangle(canvas, (0, pb_y1), (pb_w, pb_y1 + pb_h), line_c, 2)
        cv2.rectangle(canvas, (pw - pb_w, pb_y1), (pw, pb_y1 + pb_h), line_c, 2)

        for p in players:
            px = int(np.clip(p["X"] * scale, 4, pw - 5))
            py = int(np.clip(p["Y"] * scale, 4, ph - 5))
            color = (
                (255, 130, 60)
                if p["team"] == 0
                else ((60, 90, 255) if p["team"] == 1 else (0, 230, 255))
            )
            cv2.circle(canvas, (px, py), 7, color, -1)
            cv2.circle(canvas, (px, py), 7, (255, 255, 255), 1)
            cv2.putText(
                canvas,
                str(p["id"]),
                (px + 7, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (255, 255, 255),
                1,
            )

        if ball_xy is not None:
            bx = int(np.clip(ball_xy[0] * scale, 3, pw - 4))
            by = int(np.clip(ball_xy[1] * scale, 3, ph - 4))
            cv2.circle(canvas, (bx, by), 5, (0, 255, 255), -1)

        new_w = int(pw * (height / ph))
        radar_resized = cv2.resize(canvas, (new_w, height))
        cv2.putText(
            radar_resized,
            f"2D VORONOI | Team A: {team_a_pct:.1f}% vs Team B: {team_b_pct:.1f}%",
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        return radar_resized, team_a_pct, team_b_pct, final_third_a

    def process_frame(
        self, frame: np.ndarray, frame_idx: int, fps: float, show_voronoi: bool = True
    ) -> tuple[np.ndarray, dict]:
        t0 = time.perf_counter()
        H, rmse_m = self._estimate_homography(frame, frame_idx)
        hud = frame.copy()

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.imgsz,
            conf=0.25,
            verbose=False,
        )[0]

        player_boxes, player_ids, player_roles = [], [], []
        ball_xy = None

        if results.boxes is not None and results.boxes.id is not None and H is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            ids = results.boxes.id.int().cpu().tolist()
            clss = results.boxes.cls.int().cpu().tolist()
            names = results.names

            for box, tid, cid in zip(boxes, ids, clss):
                role = names[cid]
                u_foot, v_foot = (box[0] + box[2]) / 2.0, box[3]
                world_pt = cv2.perspectiveTransform(
                    np.array([[[u_foot, v_foot]]], dtype=np.float32), H
                )[0][0]
                X, Y = float(world_pt[0]), float(world_pt[1])

                if not (-2.0 <= X <= self.pitch_length + 2.0 and -2.0 <= Y <= self.pitch_width + 2.0):
                    continue

                if role == "ball":
                    ball_xy = (X, Y)
                    bx1, by1, bx2, by2 = map(int, box)
                    cv2.rectangle(hud, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
                else:
                    player_boxes.append(box)
                    player_ids.append(tid)
                    player_roles.append((role, X, Y))

        team_ids = self._classify_teams(frame, player_boxes, player_ids)
        dt = 1.0 / max(fps, 1.0)
        active_players = []

        for box, tid, (role, X, Y), team in zip(player_boxes, player_ids, player_roles, team_ids):
            assigned_team = 2 if role == "referee" else team
            hist = self.track_pos_hist[tid]
            hist.append((frame_idx, X, Y))

            speed_kmh = 0.0
            if len(hist) >= 2:
                f_prev, xp, yp = hist[-2]
                elapsed = max((frame_idx - f_prev) * dt, 1e-3)
                speed_kmh = (np.hypot(X - xp, Y - yp) / elapsed) * 3.6

            color = (
                (255, 130, 60)
                if assigned_team == 0
                else ((60, 90, 255) if assigned_team == 1 else (0, 230, 255))
            )
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(hud, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                hud,
                f"#{tid} {speed_kmh:.0f}km/h",
                (x1, max(y1 - 6, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                2,
            )

            active_players.append(
                {"id": tid, "team": assigned_team, "X": X, "Y": Y, "speed_kmh": speed_kmh}
            )

        radar, team_a_pct, team_b_pct, final_third_a = self._render_voronoi_radar(
            height=hud.shape[0],
            players=active_players,
            ball_xy=ball_xy,
            show_voronoi=show_voronoi,
        )
        combined = np.hstack((hud, radar))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        stat = {
            "frame": frame_idx,
            "mode": self.homography_mode,
            "rmse_m": round(rmse_m, 3) if np.isfinite(rmse_m) else None,
            "tracked_players": len(active_players),
            "team_a_control_pct": round(team_a_pct, 2),
            "team_b_control_pct": round(team_b_pct, 2),
            "team_a_final_third_pct": round(final_third_a, 2),
            "latency_ms": round(latency_ms, 2),
        }
        self.logs.append(stat)
        return combined, stat

    def export_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.logs)