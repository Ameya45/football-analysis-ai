import os
import numpy as np
from utils.video_utils import read_video, save_video
from trackers.tracker import Tracker
from team_assigner.team_assigner import TeamAssigner
from player_ball_assigner.player_ball_assigner import PlayerBallAssigner
from camera_movement_estimator.camera_movement_estimator import CameraMovementEstimator
from view_transformer.view_transformer import ViewTransformer
from speed_and_distance_estimator.speed_and_distance_estimator import SpeedAndDistanceEstimator


def main():

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    input_folder  = os.path.join(BASE_DIR, "input_vidoes")
    output_folder = os.path.join(BASE_DIR, "output_videos")
    model_path    = os.path.join(BASE_DIR, "models", "best.pt")
    stub_path     = os.path.join(BASE_DIR, "stubs", "track_stubs.pkl")
    cam_stub_path = os.path.join(BASE_DIR, "stubs", "camera_movement_stub.pkl")

    # Find first .mp4
    video_file = None
    for file in os.listdir(input_folder):
        if file.endswith(".mp4"):
            video_file = file
            break

    if video_file is None:
        print("❌ No MP4 file found inside input_videos folder")
        return

    input_path  = os.path.join(input_folder, video_file)
    output_path = os.path.join(output_folder, "output.mp4")

    print("Using video:", input_path)

    # Read video
    video_frames = read_video(input_path)
    if len(video_frames) == 0:
        print("❌ Failed to read video")
        return

    # Track
    tracker = Tracker(model_path)
    print("Tracking objects...")
    tracks = tracker.get_object_tracks(
        video_frames,
        read_from_stub=True,
        stub_path=stub_path
    )

    # Team Assignment
    print("Assigning teams...")
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0], tracks["players"][0])

    for frame_num, player_track in enumerate(tracks["players"]):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(
                video_frames[frame_num],
                track["bbox"],
                player_id
            )
            tracks["players"][frame_num][player_id]["team"] = team
            tracks["players"][frame_num][player_id]["team_color"] = (
                team_assigner.team_colors[team]
            )

    # Ball Possession
    print("Assigning ball possession...")
    ball_assigner = PlayerBallAssigner()
    team_ball_control = []

    for frame_num, player_track in enumerate(tracks["players"]):
        ball_bbox = tracks["ball"][frame_num].get(1, {}).get("bbox", None)
        assigned_player = ball_assigner.assign_ball_to_player(
            player_track, ball_bbox
        )

        if assigned_player != -1:
            tracks["players"][frame_num][assigned_player]["has_ball"] = True
            team_ball_control.append(
                tracks["players"][frame_num][assigned_player]["team"]
            )
        else:
            if team_ball_control:
                team_ball_control.append(team_ball_control[-1])
            else:
                team_ball_control.append(0)

    team_ball_control = np.array(team_ball_control)

    # Camera Movement
    print("Estimating camera movement...")
    camera_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frame = camera_estimator.get_camera_movement(
        video_frames,
        read_from_stub=True,
        stub_path=cam_stub_path
    )
    tracks = camera_estimator.adjust_positions_to_tracks(
        tracks, camera_movement_per_frame
    )

    # View Transformation
    print("Transforming positions to pitch coordinates...")
    view_transformer = ViewTransformer()
    tracks = view_transformer.add_transformed_position_to_tracks(tracks)

    # ── Speed & Distance ─────────────────────────────────────────
    print("Calculating speed and distance...")
    speed_estimator = SpeedAndDistanceEstimator()
    tracks = speed_estimator.add_speed_and_distance_to_tracks(tracks)
    # ─────────────────────────────────────────────────────────────

    # Draw annotations
    print("Drawing annotations...")
    output_frames = tracker.draw_annotations(
        video_frames,
        tracks,
        team_ball_control=team_ball_control,
        team_colors=team_assigner.team_colors
    )

    # Draw camera movement overlay
    output_frames = camera_estimator.draw_camera_movement(
        output_frames, camera_movement_per_frame
    )

    # Draw speed and distance
    output_frames = speed_estimator.draw_speed_and_distance(
        output_frames, tracks
    )

    # Save
    print("Saving video...")
    save_video(output_frames, output_path)

    # Stats
    total = len(team_ball_control)
    team1 = np.sum(team_ball_control == 1) / total * 100
    team2 = np.sum(team_ball_control == 2) / total * 100
    print(f"\n📊 Ball Possession:")
    print(f"   Team 1: {team1:.1f}%")
    print(f"   Team 2: {team2:.1f}%")


if __name__ == "__main__":
    main()
