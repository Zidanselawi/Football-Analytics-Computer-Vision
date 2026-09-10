import cv2
from sklearn.cluster import KMeans

class TeamAssigner:
    def __init__(self):
        self.team_colors = {}
        self.player_team_dict = {}
    ## 3
    def get_clustering_model(self,image):
        ## Reshape The Image Into 2D Array
        image_2d = image.reshape(-1,3)

        ## Preform Kmeans With 2 Clusters
        kmeans = KMeans(n_clusters=2,init='k-means++', n_init=1,).fit(image_2d)

        return kmeans

    ## 2
    def get_player_color(self,frame,bbox):
        image = frame[int(bbox[1]):int(bbox[3]),int(bbox[0]):int(bbox[2])]

        ## Top Half Image
        top_half_image = image[0:int(image.shape[0]/2),:,:]

        ## Get Clustering Model
        kmeans = self.get_clustering_model(top_half_image)

        ## Get The Clusters Labels For Each Pixel
        labels = kmeans.labels_

        ## reshape Labels To The Original Image Shape
        clustered_image = labels.reshape(top_half_image.shape[0],top_half_image.shape[1])

        ## Get The Player Cluster
        corner_clusters = [clustered_image[0,0],clustered_image[0,-1],clustered_image[-1,0],clustered_image[-1,-1]]
        non_player_clusters = max(set(corner_clusters), key=corner_clusters.count)

        player_cluster = 1-non_player_clusters

        player_color = kmeans.cluster_centers_[player_cluster]

        return player_color

    ## 1 Assign Team Color
    def assign_team_color(self,frame,player_detections):
        player_colors = []
        for _,player_detection in player_detections.items():
            bbox = player_detection['bbox']
            player_color = self.get_player_color(frame,bbox)  ## The Color Is 1 Or 0 And The Background is 1 Or 0
            player_colors.append(player_color)

        ## divide The Color To 2 Cluster White And Green
        kmeans = KMeans(n_clusters=2,init='k-means++', n_init=10,).fit(player_colors) ## To Clustering The Colors We Have

        self.kmeans = kmeans

        ## نفترض ان اول فريق اخذ اللون الفلاني والفريق الثاني اخذ اللون الفلاني
        self.team_colors[1] = kmeans.cluster_centers_[0]
        self.team_colors[2] = kmeans.cluster_centers_[1]

    ##4 Assign Player To The Team One Player Each Time 'We Have A Loop In The Main'
    def get_player_team(self,frame,player_bbox,player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]

        player_color = self.get_player_color(frame,player_bbox)

        team_id = self.kmeans.predict(player_color.reshape(1,-1))[0]
        team_id+=1

        if player_id == 114:
            team_id = 1

        self.player_team_dict[player_id] = team_id

        return team_id






