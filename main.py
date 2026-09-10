from camera_movement_estimator import CameraMovementEstimator
from utils import read_video, save_video
from trackers import Tracker
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
import numpy as np
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistanceEstimator

def main():
    # Read video
    video_frames = read_video('input_videos/08fd33_4.mp4')

    # Initialize Tracker
    tracker = Tracker('models/best.pt')
    tracks = tracker.get_object_tracks(video_frames,
                                       read_from_stub=True,
                                       stub_path='stubs/track_stubs.pk1',)

    ## get object position --> after run this line we will have tracks[obj][frame_num][track_id]['position']
    ## For The Ball Get The Center And For The Person Find The Foot Center
    tracker.add_positions_to_tracks(tracks)

    ## Camera movement Estimator
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(video_frames,
                                                                              read_from_stub=True,
                                                                              stub_path='stubs/camera_movement_stub.pk1')

    camera_movement_estimator.add_adjust_positions_to_tracks(tracks,camera_movement_per_frame) ## Now We have 'position_adjusted'

    ## View Transformer
    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)


    ## Interpolate Ball Positions
    tracks['ball'] = tracker.interpolate_ball_positions(tracks['ball'])

    ## Speed And Distance Estimator
    speed_and_distance_estimator = SpeedAndDistanceEstimator()
    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)

    ## Assign Player Teams
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0],tracks['players'][0])

    for frame_num ,player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num],track['bbox'],player_id) ## return team_id
            tracks['players'][frame_num][player_id]['team'] = team # team_1 Or team_2
            tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team] # team_color_1 or team_color_2

    ## Assign Ball Acquisition
    ## and we draw team_ball_control in the tracker file using team_ball_control
    player_assigner = PlayerBallAssigner()
    team_ball_control = []
    for frame_num,player_track in enumerate(tracks['players']):
        ball_bbox = tracks['ball'][frame_num][1]['bbox']
        assigned_player = player_assigner.assign_ball_to_player(player_track,ball_bbox)

        if assigned_player != -1: ## so we have a player has the ball
            tracks['players'][frame_num][assigned_player]['has_ball'] = True ## Assigned_player --> player_id which he is has the ball
            team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])

        else:
            team_ball_control.append(team_ball_control[-1])
    team_ball_control = np.array(team_ball_control)


    """
    ####
    WE JUST USE IT ONCE WHEN WE CROPPED THE IMAGE FOR PLAYER
    THEN WE USE THAT IMAGE IN COLAP U CAN SEE THE CODE IN DIR. ((development_and_analysis))
    ####    
    import cv2
    ## Save Cropped Image 
    for track_id, player in tracks['players'][0].items():
        bbox = player['bbox']
        frame = video_frames[0]
        
        ## Crop bbox from frame 
        cropped_image = frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]
        
        ## Save cropped image
        cv2.imwrite('output_videos/cropped_image.jpg', cropped_image)
        break
    """


    ## Draw output
    ## Draw Object Tracks
    output_video_frames = tracker.draw_annotations(video_frames,tracks,team_ball_control)

    ## Draw Camera Movement
    output_video_frames = camera_movement_estimator.draw_camera_movement(output_video_frames,camera_movement_per_frame)

    ## Draw Speed And Distance
    speed_and_distance_estimator.draw_speed_and_distance(output_video_frames,tracks)

    # Save video
    save_video(output_video_frames,'output_videos/output_video.avi')


if __name__ == '__main__':
    main()