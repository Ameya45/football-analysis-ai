import cv2
import numpy as np


class SpeedAndDistanceEstimator:
    def __init__(self):
        self.frame_window   = 5    # calculate speed every 5 frames
        self.frame_rate     = 24   # fps of your video

    def add_speed_and_distance_to_tracks(self, tracks):
        total_distance = {}

        for obj, obj_tracks in tracks.items():
            if obj == "ball" or obj == "referees":
                continue

            number_of_frames = len(obj_tracks)

            for frame_num in range(0, number_of_frames, self.frame_window):
                last_frame = min(frame_num + self.frame_window, number_of_frames - 1)

                for track_id, _ in obj_tracks[frame_num].items():

                    if track_id not in obj_tracks[last_frame]:
                        continue

                    start_pos = obj_tracks[frame_num][track_id].get("position_transformed")
                    end_pos   = obj_tracks[last_frame][track_id].get("position_transformed")

                    if start_pos is None or end_pos is None:
                        continue

                    # Distance in meters
                    distance = np.sqrt(
                        (end_pos[0] - start_pos[0])**2 +
                        (end_pos[1] - start_pos[1])**2
                    )

                    # Speed in km/h
                    time_elapsed = (last_frame - frame_num) / self.frame_rate
                    speed_ms     = distance / time_elapsed
                    speed_kmh    = speed_ms * 3.6

                    # Init distance tracker
                    if obj not in total_distance:
                        total_distance[obj] = {}
                    if track_id not in total_distance[obj]:
                        total_distance[obj][track_id] = 0

                    total_distance[obj][track_id] += distance

                    # Store speed and distance in every frame of this window
                    for f in range(frame_num, last_frame):
                        if track_id not in obj_tracks[f]:
                            continue
                        tracks[obj][f][track_id]["speed"]    = speed_kmh
                        tracks[obj][f][track_id]["distance"] = total_distance[obj][track_id]

        return tracks

    def draw_speed_and_distance(self, frames, tracks):
        output_frames = []

        for frame_num, frame in enumerate(frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]

            for track_id, player in player_dict.items():
                speed    = player.get("speed", None)
                distance = player.get("distance", None)

                if speed is None or distance is None:
                    continue

                bbox = player["bbox"]
                x1, y1, x2, y2 = map(int, bbox)
                cx = (x1 + x2) // 2

                # ── Speed badge ───────────────────────────────────
                badge_w, badge_h = 90, 40
                badge_x = cx - badge_w // 2
                badge_y = y2 + 5

                # Dark glassy background
                overlay = frame.copy()
                cv2.rectangle(overlay,
                              (badge_x, badge_y),
                              (badge_x + badge_w, badge_y + badge_h),
                              (10, 10, 10), cv2.FILLED)
                cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

                # Border
                cv2.rectangle(frame,
                              (badge_x, badge_y),
                              (badge_x + badge_w, badge_y + badge_h),
                              (80, 80, 80), 1)

                # Speed accent line on top
                cv2.rectangle(frame,
                              (badge_x, badge_y),
                              (badge_x + badge_w, badge_y + 2),
                              (0, 200, 255), cv2.FILLED)

                # Speed text
                speed_text = f"{speed:.1f}km/h"
                cv2.putText(frame, speed_text,
                            (badge_x + 5, badge_y + 16),
                            cv2.FONT_HERSHEY_DUPLEX, 0.35,
                            (0, 220, 255), 1)

                # Distance text
                dist_text = f"{distance:.1f}m"
                cv2.putText(frame, dist_text,
                            (badge_x + 5, badge_y + 32),
                            cv2.FONT_HERSHEY_DUPLEX, 0.35,
                            (180, 180, 180), 1)

            output_frames.append(frame)

        return output_frames