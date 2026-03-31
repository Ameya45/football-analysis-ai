import numpy as np
from sklearn.cluster import KMeans


class TeamAssigner:
    def __init__(self):
        self.team_colors = {}
        self.player_team_dict = {}

    def get_player_color(self, frame, bbox):
        """Crop player and return the top half (jersey area) pixels."""
        x1, y1, x2, y2 = map(int, bbox)
        player_img = frame[y1:y2, x1:x2]

        # Use only top half — that's where the jersey is
        top_half = player_img[:player_img.shape[0] // 2, :]

        # Reshape to list of pixels
        pixels = top_half.reshape(-1, 3).astype(np.float32)
        return pixels

    def get_clustering_model(self, pixels):
        """Run KMeans with 2 clusters on pixel colors."""
        kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42)
        kmeans.fit(pixels)
        return kmeans

    def get_player_team_color(self, frame, bbox):
        """
        For a single player crop, separate jersey from background
        and return the dominant jersey color.
        """
        pixels = self.get_player_color(frame, bbox)
        kmeans = self.get_clustering_model(pixels)

        labels = kmeans.labels_
        clustered = labels.reshape(
            frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])].shape[0] // 2,
            frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])].shape[1]
        )

        # Corner pixels are usually background — find which cluster is background
        corners = [clustered[0, 0], clustered[0, -1],
                   clustered[-1, 0], clustered[-1, -1]]
        bg_cluster = max(set(corners), key=corners.count)
        jersey_cluster = 1 - bg_cluster

        return kmeans.cluster_centers_[jersey_cluster]

    def assign_team_color(self, frame, player_detections):
        """
        Called ONCE on the first frame.
        Collects all player jersey colors → KMeans into 2 teams.
        """
        player_colors = []
        for _, player_data in player_detections.items():
            bbox = player_data["bbox"]
            color = self.get_player_team_color(frame, bbox)
            player_colors.append(color)

        # Cluster all players into 2 teams
        kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42)
        kmeans.fit(player_colors)

        self.kmeans = kmeans
        self.team_colors[1] = kmeans.cluster_centers_[0]
        self.team_colors[2] = kmeans.cluster_centers_[1]

    def get_player_team(self, frame, bbox, player_id):
        """Returns team 1 or team 2 for a given player."""

        # Cache result so we don't recompute every frame
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]

        color = self.get_player_team_color(frame, bbox)
        team = self.kmeans.predict([color])[0] + 1  # 1 or 2

        # Hardcode goalkeeper fix if needed (optional)
        self.player_team_dict[player_id] = team
        return team