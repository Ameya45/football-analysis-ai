import numpy as np
import cv2


class ViewTransformer:
    def __init__(self):
        # Real pitch dimensions in meters
        court_width  = 68
        court_length = 23.32

        # These 4 points are where the pitch lines appear in the VIDEO frame
        # You may need to tweak these to match your specific video
        self.pixel_vertices = np.array([
            [0,    1080],   # bottom left
            [0,    200],    # top left
            [1920, 200],    # top right
            [1920, 1080]    # bottom right
        ], dtype=np.float32)

        # These are the real world coordinates (top down view)
        self.target_vertices = np.array([
            [0,           court_width],   # bottom left
            [0,           0],             # top left
            [court_length, 0],            # top right
            [court_length, court_width]   # bottom right
        ], dtype=np.float32)

        # Compute perspective transform matrix
        self.perspective_transformer = cv2.getPerspectiveTransform(
            self.pixel_vertices, self.target_vertices
        )

    def transform_point(self, point):
        """Transform a single (x, y) point from video coords to pitch coords."""
        p = (int(point[0]), int(point[1]))
        is_inside = cv2.pointPolygonTest(
            self.pixel_vertices, p, False
        ) >= 0

        if not is_inside:
            return None

        reshaped = np.array(point, dtype=np.float32).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(reshaped, self.perspective_transformer)
        return transformed.reshape(-1, 2)

    def add_transformed_position_to_tracks(self, tracks):
        """
        For every player/ball/referee, compute their
        real-world pitch position and store it in tracks.
        """
        for obj, obj_tracks in tracks.items():
            for frame_num, track in enumerate(obj_tracks):
                for track_id, track_info in track.items():
                    bbox = track_info.get("adjusted_bbox", track_info["bbox"])

                    # Use bottom center of bbox as player position
                    x = (bbox[0] + bbox[2]) / 2
                    y = bbox[3]

                    position = np.array([[x, y]])
                    transformed = self.transform_point(position[0])

                    if transformed is not None:
                        tracks[obj][frame_num][track_id]["position_transformed"] = (
                            transformed.squeeze().tolist()
                        )

        return tracks