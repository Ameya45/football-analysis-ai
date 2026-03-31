import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class PlayerBallAssigner:
    def __init__(self):
        self.max_player_ball_distance = 70  # pixels — tweak if needed

    def measure_distance(self, p1, p2):
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def get_center_of_bbox(self, bbox):
        x1, y1, x2, y2 = bbox
        return int((x1 + x2) / 2), int((y1 + y2) / 2)

    def assign_ball_to_player(self, players, ball_bbox):
        """
        Returns the player_id closest to the ball.
        Returns -1 if no player is close enough.
        """
        if not ball_bbox:
            return -1

        ball_pos = self.get_center_of_bbox(ball_bbox)

        min_distance = float('inf')
        assigned_player = -1

        for player_id, player in players.items():
            player_bbox = player["bbox"]
            player_center = self.get_center_of_bbox(player_bbox)
            distance = self.measure_distance(player_center, ball_pos)

            if distance < self.max_player_ball_distance:
                if distance < min_distance:
                    min_distance = distance
                    assigned_player = player_id

        return assigned_player