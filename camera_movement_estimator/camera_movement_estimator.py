import pickle
import cv2
import os
import numpy as np
import sys
sys.path.append('../')
from utils import measure_distance, measure_xy_distance

## Measure Camera Movement
## From Each Frame We Are Going To Detect How Much They Moved With Optical Flow
class CameraMovementEstimator:
    def __init__(self,frame):
        self.minimum_distance = 5

        self.lk_params = dict(
            winSize = (15, 15), ## Window Size We Are Going To Search On It
            maxLevel = 2, ## DownScale The Image To Get More Features --> downscale The Image Up to twice
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,10,0.03) ## Stopping Criteria
        )
        ## Params To Extract The First Frame
        first_frame_grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask_features = np.zeros_like(first_frame_grayscale)
        ## Assign the features we need to 1
        mask_features[:,0:20] = 1 ## First 20 Rows Of Pixels From The UpSide
        mask_features[:,900:1050] = 1 ## Last Rows Of Pixels From The DownSide

        self.features = dict(
            maxCorners = 100, ## max corner we can utils for the good features
            qualityLevel = 0.3, ## high quality better features but the less amount we can get
            minDistance = 3, ## Between The Features
            blockSize = 7, ## Search Size Of The Features
            mask = mask_features, ## The Area To Work ON
        )

    def add_adjust_positions_to_tracks(self,tracks,camera_movement_per_frame):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    position = track_info['position']
                    camera_movement = camera_movement_per_frame[frame_num]
                    position_adjusted = (position[0]-camera_movement[0],position[1]-camera_movement[1])
                    tracks[object][frame_num][track_id]['position_adjusted'] = position_adjusted

    def get_camera_movement(self,frames,read_from_stub=False,stub_path=None):
        ## Read The Stub
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path,'rb') as f:
                return pickle.load(f)

        ## This List We Will Return It After Modifying
        camera_movement = [[0,0]]*len(frames) ## List Frame has [x,y]

        ## Before We Loop We Will Modify The First Frame
        ## Convert Image To Gray To Extract The Features Of Frame 0
        old_gray = cv2.cvtColor(frames[0],cv2.COLOR_BGR2GRAY)

        ## Extract The Features --> 'These are the basic features for tracking camera movement so that it remains stable and only moves with the camera.'
        old_features = cv2.goodFeaturesToTrack(old_gray,**self.features) ## self.features is the params we initilize it in the __init__

        for frame_num in range(1,len(frames)):
            frame_gray = cv2.cvtColor(frames[frame_num],cv2.COLOR_BGR2GRAY)
            ## Now Extract Features With The Optical Flow Method
            new_features, _, _ = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, old_features,None, **self.lk_params) ## We Give It The Old Gray And The New Gray And The Old Features

            ## Measure The Distance Between The Old And New Features To See The camera Are Moving Or Not
            max_distance = 0 ## Max Distance Between Any Features
            camera_movement_x, camera_movement_y = 0,0

            for i, (new,old) in enumerate(zip(new_features,old_features)):
                new_features_point = new.ravel() ### EX: [[1,2,3],[4,5,6]] --> [1,2,3,4,5,6]
                old_features_point = old.ravel()

                distance = measure_distance(new_features_point, old_features_point)
                if distance > max_distance:
                    max_distance = distance
                    camera_movement_x, camera_movement_y = measure_xy_distance(old_features_point, new_features_point)

            if max_distance > self.minimum_distance:
                camera_movement[frame_num] = [camera_movement_x, camera_movement_y]
                ## Now We Need To Change The old_features To The Current
                old_features = cv2.goodFeaturesToTrack(frame_gray,**self.features)

            ## And Also We Have A New old_gray
            old_gray = frame_gray.copy()

        if stub_path is not None:
            with open(stub_path,'wb') as f:
                pickle.dump(camera_movement,f)

        return camera_movement

    def draw_camera_movement(self,frames,camera_movement_per_frame):
        output_frame = []
        for frame_num, frame in enumerate(frames):
            frame = frame.copy()

            overlay = frame.copy()
            cv2.rectangle(overlay,(0,0),(500,100),(255,255,255),-1)
            alpha = 0.6
            cv2.addWeighted(overlay,alpha,frame,1-alpha,0,frame)

            x_movement, y_movement = camera_movement_per_frame[frame_num]
            frame = cv2.putText(frame,f'camera movement x: {x_movement:.2f}',(10,30),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),3)
            frame = cv2.putText(frame, f'camera movement y: {y_movement:.2f}', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1,(0, 0, 0), 3)

            output_frame.append(frame)

        return output_frame