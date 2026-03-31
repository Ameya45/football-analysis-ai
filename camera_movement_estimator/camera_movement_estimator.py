import numpy as np
import cv2
import pickle
import os


class CameraMovementEstimator:
    def __init__(self, frame):
        self.minimum_distance = 5

        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )

        first_frame_grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask_features = np.zeros_like(first_frame_grayscale)
        mask_features[:, 0:20]  = 1
        mask_features[:, 900:]  = 1

        self.features = dict(
            maxCorners=100,
            qualityLevel=0.3,
            minDistance=3,
            blockSize=7,
            mask=mask_features
        )

    def get_camera_movement(self, frames, read_from_stub=False, stub_path=None):
        if read_from_stub and stub_path and os.path.exists(stub_path):
            with open(stub_path, 'rb') as f:
                return pickle.load(f)

        camera_movement = [[0, 0]] * len(frames)

        old_gray     = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        old_features = cv2.goodFeaturesToTrack(old_gray, **self.features)

        for frame_num in range(1, len(frames)):
            frame_gray = cv2.cvtColor(frames[frame_num], cv2.COLOR_BGR2GRAY)

            new_features, status, _ = cv2.calcOpticalFlowPyrLK(
                old_gray, frame_gray, old_features, None, **self.lk_params
            )

            max_distance     = 0
            camera_movement_x = 0
            camera_movement_y = 0

            for new, old, st in zip(new_features, old_features, status):
                if not st:
                    continue
                new_pt = new.ravel()
                old_pt = old.ravel()

                distance = np.sqrt((new_pt[0] - old_pt[0])**2 +
                                   (new_pt[1] - old_pt[1])**2)

                if distance > max_distance:
                    max_distance      = distance
                    camera_movement_x = new_pt[0] - old_pt[0]
                    camera_movement_y = new_pt[1] - old_pt[1]

            if max_distance > self.minimum_distance:
                camera_movement[frame_num] = [camera_movement_x, camera_movement_y]
                old_features = cv2.goodFeaturesToTrack(frame_gray, **self.features)

            old_gray = frame_gray

        if stub_path:
            os.makedirs(os.path.dirname(stub_path), exist_ok=True)
            with open(stub_path, 'wb') as f:
                pickle.dump(camera_movement, f)

        return camera_movement

    def adjust_positions_to_tracks(self, tracks, camera_movement_per_frame):
        for obj, obj_tracks in tracks.items():
            for frame_num, track in enumerate(obj_tracks):
                for track_id, track_info in track.items():
                    position = track_info["bbox"]
                    cam_mv_x, cam_mv_y = camera_movement_per_frame[frame_num]
                    adjusted = [
                        position[0] - cam_mv_x,
                        position[1] - cam_mv_y,
                        position[2] - cam_mv_x,
                        position[3] - cam_mv_y
                    ]
                    tracks[obj][frame_num][track_id]["adjusted_bbox"] = adjusted
        return tracks

    def draw_camera_movement(self, frames, camera_movement_per_frame):
        output_frames = []

        for frame_num, frame in enumerate(frames):
            frame = frame.copy()

            cam_mv_x = camera_movement_per_frame[frame_num][0]
            cam_mv_y = camera_movement_per_frame[frame_num][1]

            frame_h, frame_w = frame.shape[:2]

            # ── Panel ─────────────────────────────────────────────
            panel_w, panel_h = 280, 80
            panel_x = (frame_w - panel_w) // 2
            panel_y = frame_h - panel_h - 10

            # Glassy dark background
            overlay = frame.copy()
            cv2.rectangle(overlay,
                          (panel_x, panel_y),
                          (panel_x + panel_w, panel_y + panel_h),
                          (10, 10, 10), cv2.FILLED)
            cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

            # Border
            cv2.rectangle(frame,
                          (panel_x - 1, panel_y - 1),
                          (panel_x + panel_w + 1, panel_y + panel_h + 1),
                          (60, 60, 60), 1)
            cv2.rectangle(frame,
                          (panel_x, panel_y),
                          (panel_x + panel_w, panel_y + panel_h),
                          (120, 120, 120), 1)

            # Accent line on top
            cv2.rectangle(frame,
                          (panel_x, panel_y),
                          (panel_x + panel_w, panel_y + 3),
                          (0, 200, 255), cv2.FILLED)

            # ── Title ─────────────────────────────────────────────
            cv2.putText(frame, "CAMERA MOVEMENT",
                        (panel_x + panel_w // 2 - 80, panel_y + 18),
                        cv2.FONT_HERSHEY_DUPLEX, 0.4, (180, 180, 180), 1)

            # ── Direction arrow ───────────────────────────────────
            # Center of the arrow area (left side of panel)
            arrow_cx = panel_x + 60
            arrow_cy = panel_y + 50

            # Draw compass circle background
            cv2.circle(frame, (arrow_cx, arrow_cy), 22, (40, 40, 40), -1)
            cv2.circle(frame, (arrow_cx, arrow_cy), 22, (100, 100, 100), 1)

            # Small compass dots
            for angle in [0, 90, 180, 270]:
                rad = np.radians(angle)
                dx  = int(18 * np.cos(rad))
                dy  = int(18 * np.sin(rad))
                cv2.circle(frame, (arrow_cx + dx, arrow_cy + dy), 1, (150, 150, 150), -1)

            # Draw arrow only if camera is moving
            magnitude = np.sqrt(cam_mv_x**2 + cam_mv_y**2)
            if magnitude > self.minimum_distance:
                # Normalize and scale arrow
                norm_x = cam_mv_x / magnitude
                norm_y = cam_mv_y / magnitude
                arrow_len = 15

                end_x = int(arrow_cx + norm_x * arrow_len)
                end_y = int(arrow_cy + norm_y * arrow_len)
                start_x = int(arrow_cx - norm_x * 6)
                start_y = int(arrow_cy - norm_y * 6)

                # Glowing arrow
                cv2.arrowedLine(frame,
                                (start_x, start_y),
                                (end_x, end_y),
                                (0, 180, 255), 3,
                                tipLength=0.4)
                cv2.arrowedLine(frame,
                                (start_x, start_y),
                                (end_x, end_y),
                                (0, 230, 255), 1,
                                tipLength=0.4)
            else:
                # Static dot when no movement
                cv2.circle(frame, (arrow_cx, arrow_cy), 4, (0, 200, 255), -1)

            # ── Direction label ───────────────────────────────────
            # Figure out direction text
            if magnitude <= self.minimum_distance:
                direction = "STATIC"
                d_color   = (150, 150, 150)
            else:
                angle_deg = np.degrees(np.arctan2(cam_mv_y, cam_mv_x))
                if -45 <= angle_deg < 45:
                    direction = "PANNING RIGHT"
                elif 45 <= angle_deg < 135:
                    direction = "TILTING DOWN"
                elif angle_deg >= 135 or angle_deg < -135:
                    direction = "PANNING LEFT"
                else:
                    direction = "TILTING UP"
                d_color = (0, 230, 255)

            cv2.putText(frame, direction,
                        (panel_x + 100, panel_y + 45),
                        cv2.FONT_HERSHEY_DUPLEX, 0.45, d_color, 1)

            # Magnitude value
            cv2.putText(frame, f"{magnitude:.1f}px/frame",
                        (panel_x + 100, panel_y + 65),
                        cv2.FONT_HERSHEY_DUPLEX, 0.38, (130, 130, 130), 1)

            output_frames.append(frame)

        return output_frames