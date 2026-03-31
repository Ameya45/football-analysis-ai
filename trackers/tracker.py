from ultralytics import YOLO
import supervision as sv
import pickle
import os
import numpy as np
import cv2


class Tracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()

    def detect_frames(self, frames):
        detections = []
        batch_size = 20
        for i in range(0, len(frames), batch_size):
            batch = self.model.predict(frames[i:i + batch_size], conf=0.1)
            detections += batch
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        if read_from_stub and stub_path and os.path.exists(stub_path):
            with open(stub_path, 'rb') as f:
                return pickle.load(f)

        detections = self.detect_frames(frames)
        tracks = {"players": [], "referees": [], "ball": []}

        for frame_num, detection in enumerate(detections):
            cls_names     = detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            det_sv = sv.Detections.from_ultralytics(detection)

            for i, cls_id in enumerate(det_sv.class_id):
                if cls_names[cls_id] == "goalkeeper":
                    det_sv.class_id[i] = cls_names_inv["player"]

            det_tracked = self.tracker.update_with_detections(det_sv)

            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            for frame_det in det_tracked:
                bbox     = frame_det[0].tolist()
                cls_id   = frame_det[3]
                track_id = frame_det[4]

                if cls_id == cls_names_inv.get("player"):
                    tracks["players"][frame_num][track_id] = {"bbox": bbox}
                if cls_id == cls_names_inv.get("referee"):
                    tracks["referees"][frame_num][track_id] = {"bbox": bbox}

            for frame_det in det_sv:
                bbox   = frame_det[0].tolist()
                cls_id = frame_det[3]
                if cls_id == cls_names_inv.get("ball"):
                    tracks["ball"][frame_num][1] = {"bbox": bbox}

        if stub_path:
            os.makedirs(os.path.dirname(stub_path), exist_ok=True)
            with open(stub_path, 'wb') as f:
                pickle.dump(tracks, f)

        return tracks

    def draw_ellipse(self, frame, bbox, color, track_id=None):
        x1, y1, x2, y2 = map(int, bbox)
        cx = (x1 + x2) // 2
        w  = x2 - x1

        cv2.ellipse(frame, (cx, y2),
                    (int(w / 2), int(0.35 * w / 2)),
                    0, -45, 235, color, 2, cv2.LINE_4)

        if track_id is not None:
            rw, rh = 40, 20
            rx1, ry1 = cx - rw // 2, y2 - rh // 2 + 15
            rx2, ry2 = cx + rw // 2, y2 + rh // 2 + 15
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), color, cv2.FILLED)
            tx = rx1 + (2 if track_id > 99 else 12)
            cv2.putText(frame, str(track_id), (tx, ry1 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        return frame

    def draw_triangle(self, frame, bbox, color):
        x1, y1, x2, _ = map(int, bbox)
        cx = (x1 + x2) // 2
        pts = np.array([[cx, y1], [cx - 10, y1 - 20], [cx + 10, y1 - 20]])
        cv2.drawContours(frame, [pts], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [pts], 0, (0, 0, 0), 2)
        return frame

    def draw_possession_overlay(self, frame, team_ball_control, frame_num, team_colors):
        frames_so_far = team_ball_control[:frame_num + 1]
        total = len(frames_so_far)
        if total == 0:
            return frame

        team1_pct = int(np.sum(frames_so_far == 1) / total * 100)
        team2_pct = int(np.sum(frames_so_far == 2) / total * 100)

        t1_color = tuple(map(int, team_colors[1]))
        t2_color = tuple(map(int, team_colors[2]))

        frame_h, frame_w = frame.shape[:2]

        # ── Panel dimensions ──────────────────────────────────────
        panel_w, panel_h = 500, 80
        panel_x = (frame_w - panel_w) // 2
        panel_y = 10

        # ── Dark glassy background ────────────────────────────────
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h),
                      (10, 10, 10), cv2.FILLED)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # ── Outer glow border (2 layers) ──────────────────────────
        cv2.rectangle(frame,
                      (panel_x - 1, panel_y - 1),
                      (panel_x + panel_w + 1, panel_y + panel_h + 1),
                      (60, 60, 60), 1)
        cv2.rectangle(frame,
                      (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h),
                      (120, 120, 120), 1)

        # ── Team color accent lines (top edge) ────────────────────
        accent_h = 3
        cv2.rectangle(frame,
                      (panel_x, panel_y),
                      (panel_x + panel_w // 2, panel_y + accent_h),
                      t1_color, cv2.FILLED)
        cv2.rectangle(frame,
                      (panel_x + panel_w // 2, panel_y),
                      (panel_x + panel_w, panel_y + accent_h),
                      t2_color, cv2.FILLED)

        # ── POSSESSION title ──────────────────────────────────────
        title = "POSSESSION"
        title_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)[0]
        title_x = panel_x + (panel_w - title_size[0]) // 2
        cv2.putText(frame, title,
                    (title_x, panel_y + 20),
                    cv2.FONT_HERSHEY_DUPLEX, 0.45, (180, 180, 180), 1)

        # ── Percentage numbers (big, bold, team colored) ──────────
        t1_text = f"{team1_pct}%"
        t2_text = f"{team2_pct}%"

        cv2.putText(frame, t1_text,
                    (panel_x + 15, panel_y + 65),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, t1_color, 2)

        t2_size = cv2.getTextSize(t2_text, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)[0]
        cv2.putText(frame, t2_text,
                    (panel_x + panel_w - t2_size[0] - 15, panel_y + 65),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, t2_color, 2)

        # ── Progress bar ──────────────────────────────────────────
        bar_x  = panel_x + 15
        bar_y  = panel_y + 28
        bar_w  = panel_w - 30
        bar_h  = 12
        radius = 6

        # Bar background (dark track)
        cv2.rectangle(frame,
                      (bar_x, bar_y),
                      (bar_x + bar_w, bar_y + bar_h),
                      (40, 40, 40), cv2.FILLED)

        # Team 1 fill
        t1_bar_w = int(bar_w * team1_pct / 100)
        if t1_bar_w > 0:
            # Gradient effect — draw 3 slightly lighter strips
            cv2.rectangle(frame,
                          (bar_x, bar_y),
                          (bar_x + t1_bar_w, bar_y + bar_h),
                          t1_color, cv2.FILLED)
            lighter1 = tuple(min(255, c + 60) for c in t1_color)
            cv2.rectangle(frame,
                          (bar_x, bar_y),
                          (bar_x + t1_bar_w, bar_y + 4),
                          lighter1, cv2.FILLED)

        # Team 2 fill
        t2_bar_start = bar_x + t1_bar_w
        t2_bar_w     = bar_w - t1_bar_w
        if t2_bar_w > 0:
            cv2.rectangle(frame,
                          (t2_bar_start, bar_y),
                          (bar_x + bar_w, bar_y + bar_h),
                          t2_color, cv2.FILLED)
            lighter2 = tuple(min(255, c + 60) for c in t2_color)
            cv2.rectangle(frame,
                          (t2_bar_start, bar_y),
                          (bar_x + bar_w, bar_y + 4),
                          lighter2, cv2.FILLED)

        # Center dot divider
        center_x = bar_x + bar_w // 2
        cv2.circle(frame, (center_x, bar_y + bar_h // 2), 5, (255, 255, 255), -1)
        cv2.circle(frame, (center_x, bar_y + bar_h // 2), 5, (80, 80, 80),  1)

        # ── Team labels ───────────────────────────────────────────
        cv2.putText(frame, "TEAM 1",
                    (panel_x + 15, panel_y + 44),
                    cv2.FONT_HERSHEY_DUPLEX, 0.35, (160, 160, 160), 1)

        t2_label_size = cv2.getTextSize("TEAM 2", cv2.FONT_HERSHEY_DUPLEX, 0.35, 1)[0]
        cv2.putText(frame, "TEAM 2",
                    (panel_x + panel_w - t2_label_size[0] - 15, panel_y + 44),
                    cv2.FONT_HERSHEY_DUPLEX, 0.35, (160, 160, 160), 1)

        return frame

    def draw_annotations(self, video_frames, tracks, team_ball_control=None, team_colors=None):
        output = []
        for i, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict  = tracks["players"][i]
            ball_dict    = tracks["ball"][i]
            referee_dict = tracks["referees"][i]

            for track_id, player in player_dict.items():
                color = player.get("team_color", (0, 0, 255))
                frame = self.draw_ellipse(frame, player["bbox"], color)
                if player.get("has_ball", False):
                    frame = self.draw_triangle(frame, player["bbox"], (0, 255, 0))

            for _, referee in referee_dict.items():
                frame = self.draw_ellipse(frame, referee["bbox"], (0, 255, 255))

            for _, ball in ball_dict.items():
                frame = self.draw_triangle(frame, ball["bbox"], (0, 255, 0))

            if team_ball_control is not None and team_colors is not None:
                frame = self.draw_possession_overlay(
                    frame, team_ball_control, i, team_colors
                )

            output.append(frame)
        return output