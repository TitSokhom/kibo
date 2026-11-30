#!/usr/bin/python3
# -*- coding:utf-8 -*-
import json
import rospy
import actionlib
from platform_msgs.msg import UserLogic
from platform_msgs.srv import StopProcessingUserNode, StopProcessingUserNodeResponse
from geometry_msgs.msg import PoseStamped
from krpc_ib2_msgs.srv import MissionStart, MissionFinished, CheckPoints
from krpc_ib2_msgs.msg import CheckpointPassedAction, CheckpointPassedGoal
from ib2_msgs.msg import CtlCommandAction, CtlCommandGoal, CtlCommandResult, CtlStatusType
from ib2_msgs.msg import Navigation
import time
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
import math
import threading
from tf.transformations import (
    quaternion_inverse,
    quaternion_multiply,
    euler_from_quaternion
)

# Optional IF examples. Uncomment only what your program uses.
# from std_msgs.msg import Time
# from platform_msgs.msg import UserNodeStatus
# from sensor_msgs.msg import Image
# from ib2_msgs.msg import Navigation


class UserTemplate:

    def __init__(self):
        rospy.init_node('krpc_user')

        # Action client
        self.__command = actionlib.SimpleActionClient('/ctl/command', CtlCommandAction)
        self.__checkpoint_client = actionlib.SimpleActionClient('/event/checkpoint_passed', CheckpointPassedAction)

        # Service client
        self.__mission_start = rospy.ServiceProxy('/event/mission_start', MissionStart)
        self.__mission_finished = rospy.ServiceProxy('/event/mission_finished', MissionFinished)
        self.__checkpoints = rospy.ServiceProxy('/mission/get_checkpoints', CheckPoints)

        # Subscriber
        self.__subscriber_start = rospy.Subscriber('/ib2_user/start', UserLogic, self.__callback_start)  # DO NOT REMOVE THIS LINE

        # Optional subscriber examples.
        # /sensor_fusion/navigation provides the current Int-Ball2 pose, velocity and acceleration.
        self.__subscriber_nav = rospy.Subscriber('/sensor_fusion/navigation', Navigation, self.__callback_nav)
        # /camera_main/image_raw provides the main camera image.
        # Camera
        self.__bridge = CvBridge()
        self.__camera_matrix = None
        self.__dist_coeffs = None
        # ArUco Configuration
        self.__aruco_dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
        self.__aruco_parameters = cv2.aruco.DetectorParameters_create()
        self.__marker_length = 0.02  # meters
        # Latest detected markers
        self.__latest_markers = {}
        self.__marker_lock = threading.Lock()
        
        self.__subscriber_camera_info = rospy.Subscriber('/camera_main/camera_info',CameraInfo,self.__callback_camera_info)
        self.__subscriber_camera = rospy.Subscriber('/camera_main/image_raw', Image, self.__callback_camera_image)

        # Service server
        self.__stop_processing_server = rospy.Service('/ib2_user/stop', StopProcessingUserNode, self.__stop_processing) # DO NOT REMOVE THIS LINE

        self.__started = False
        self.__action_active = False
        self.__goalpoint_id = None
        self.__checkpoint_count = 0
        self.__latest_navigation = None
        self.__mission_deadline = None
        rospy.set_param('/ib2_user/ready', True) # DO NOT REMOVE THIS LINE

    def __notify_mission_start(self):
        rospy.wait_for_service('/event/mission_start')
        res = self.__mission_start()
        rospy.loginfo('mission_start result: success=%s message=%s', res.success, res.message)
        return res.success

    def __notify_mission_finished(self):
        rospy.wait_for_service('/event/mission_finished')
        res = self.__mission_finished()
        rospy.loginfo('mission_finished result: success=%s message=%s', res.success, res.message)
        return res.success

    def __notify_checkpoint_passed(self, checkpoint_id):
        if not self.__checkpoint_client.wait_for_server(
            rospy.Duration(10.0)
        ):
            rospy.logerr("Checkpoint action server unavailable")
            return False
        goal = CheckpointPassedGoal()
        goal.checkpoint_id = checkpoint_id
        self.__checkpoint_client.send_goal(goal)

        finished = self.__checkpoint_client.wait_for_result(
            rospy.Duration(15.0)
        )
        if not finished:
            self.__checkpoint_client.cancel_goal()
            rospy.logerr("Checkpoint %d action timed out",checkpoint_id)
            return
        result = self.__checkpoint_client.get_result()
        if result is None:
            rospy.logerr("Checkpoint result is None")
            return False
        rospy.loginfo(
            "Checkpoint %d result: success=%s message=%s",
            checkpoint_id,
            result.success,
            result.message
        )
        return result.success

    def __get_checkpoint_id(self, checkpoint):
        for key in ('checkpoint_id', 'checkpointid', 'id'):
            if key in checkpoint:
                return int(checkpoint[key])
        return None
    
    def __resolve_all_checkpoint_targets(self):
        rospy.wait_for_service('/mission/get_checkpoints')
        res = self.__checkpoints()

        rospy.loginfo(
            'get_checkpoints result: success=%s message=%s',
            res.success, res.message
        )

        if not res.success:
            rospy.logerr('Cannot get checkpoints from API')
            return []

        try:
            payload = json.loads(res.message)
            
            if not isinstance(payload,dict):
                rospy.logerr('Invalid checkpoint payload format')
                return[]
            
            checkpoints = payload.get('checkpoints',[])
            for checkpoint in checkpoints:
                rospy.loginfo(
                    "Checkpoint ID: %s | Position: %s",
                    checkpoint.get('checkpoint_id'),
                    checkpoint.get('position')
                )
            #rospy.loginfo("Checkpoint:",checkpoints)
            
            if not isinstance(checkpoints,list):
                rospy.logerr('Checkpoints must be a list')
                return []
            # Save mission metadata.
            self.__goalpoint_id=payload.get('goalpoint_id')
            self.__checkpoint_count=payload.get(
                'checkpoint_count',
                len(checkpoints),
            )
            
            targets =[]
            for cp in targets:
                rospy.loginfo(
                    "CP=%s | position=%s | quaternion=%s | "
                    "centering=%s | roll=%s",
                    cp['checkpoint_id'],
                    cp['position'],
                    cp['quaternion'],
                    cp['centering_bands'],
                    cp['roll_bands']
                )
            
            for cp in checkpoints:
                
                if not isinstance(cp, dict):
                    continue

                checkpoint_id = self.__get_checkpoint_id(cp)
                position = cp.get('position')
                attitude = cp.get('attitude', {})
                quaternion = (
                    attitude.get('quaternion')
                    if isinstance(attitude, dict)
                    else None
                )

                if checkpoint_id is None:
                    continue

                if not isinstance(position, list) or len(position) < 3:
                    rospy.logwarn(
                        'Skip checkpoint %s: invalid position',
                        checkpoint_id
                    )
                    continue
                
                # Validate target attitude quaternion.
                if not isinstance(quaternion, list) or len(quaternion) < 4:
                    rospy.logwarn(
                        'Skip checkpoint %s: missing quaternion',
                        checkpoint_id
                    )
                    continue

                position = [float(v) for v in position[:3]]
                quaternion = [float(v) for v in quaternion[:4]]

                # Normalize quaternion without changing its orientation.
                norm = sum(v * v for v in quaternion) ** 0.5
                if norm < 1e-8:
                    rospy.logwarn(
                        'Skip checkpoint %s: invalid quaternion',
                        checkpoint_id
                    )
                    continue

                quaternion = [v / norm for v in quaternion]
                
                marker_pose = cp.get('marker_pose', {})
                marker_data = None
                if isinstance(marker_pose,dict):
                    marker_position = marker_pose.get('position')
                    marker_quaternion = marker_pose.get('quaternion')
                    
                    if(
                        isinstance(marker_position, list)
                        and len(marker_position) >= 3
                        and isinstance(marker_quaternion, list)
                        and len(marker_quaternion) >= 4
                    ):
                        marker_data ={
                          'position': [
                            float(v) for v in marker_position[:3]
                        ],
                            'quaternion': [
                            float(v) for v in marker_quaternion[:4]
                            ]
                        }
                # Read scoring bands.
                score_bands = cp.get('score_bands', [])
                centering_bands=(
                    attitude.get('centering_bands', [])
                    if isinstance(attitude, dict)
                    else []
                )
                roll_bands=(
                    attitude.get('roll_bands', [])
                    if isinstance(attitude, dict)
                    else []
                )
                # Keep existing keys and add evaluation metadata.
                targets.append({
                    'checkpoint_id': checkpoint_id,
                    'position': position,
                    'quaternion': quaternion,
                    'marker_pose': marker_data,
                    'score_bands': score_bands,
                    'centering_bands': centering_bands,
                    'roll_bands': roll_bands,
                })

            # Baseline route: visit in ascending checkpoint ID.
            #targets.sort(key=lambda cp: cp['checkpoint_id'])
            
            rospy.loginfo(
                'Checkpoint count from API: %s',
                self.__checkpoint_count
            )
            rospy.loginfo(
                'GoalPoint ID: %s',
                self.__goalpoint_id
            )
            rospy.loginfo(
                'Valid checkpoints found: %s',
                [cp['checkpoint_id'] for cp in targets]
            )
            return targets

        except (ValueError, TypeError, KeyError) as exc:
            rospy.logerr('Cannot parse checkpoint data: %s', exc)
            return []

    
    def __move_to_checkpoint(self, checkpoint_target):
        position = checkpoint_target['position']
        quaternion = checkpoint_target['quaternion']
        checkpoint_id = checkpoint_target['checkpoint_id']

        # 1. Check mission time.
        remaining_time = self.__get_remaining_time()

        if remaining_time <= 0.0:
            rospy.logerr("Mission time expired")
            return False

        # 2. Check action server.
        if not self.__command.wait_for_server(rospy.Duration(5.0)):
            rospy.logerr('/ctl/command server unavailable')
            return False

        rospy.loginfo("Moving to checkpoint %d", checkpoint_id)

        # 3. Build target pose.
        target = PoseStamped()
        target.header.frame_id = 'iss_body'
        target.header.stamp = rospy.Time.now()

        target.pose.position.x = position[0]
        target.pose.position.y = position[1]
        target.pose.position.z = position[2]

        target.pose.orientation.x = quaternion[0]
        target.pose.orientation.y = quaternion[1]
        target.pose.orientation.z = quaternion[2]
        target.pose.orientation.w = quaternion[3]

        command_type = CtlStatusType(
            type=CtlStatusType.MOVE_TO_ABSOLUTE_TARGET
        )

        goal = CtlCommandGoal(
            target=target,
            type=command_type
        )

        # 4. Set timeout.
        # 40 seconds is an initial test limit, not an official rule.
        movement_timeout = min(40.0, remaining_time)
        cancel_wait_timeout = 5.0

        self.__action_active = True

        try:
            rospy.loginfo(
                "Start movement to checkpoint %d | timeout=%.1f sec",
                checkpoint_id,
                movement_timeout
            )

            self.__command.send_goal(goal)
            start_time = time.monotonic()

            while not rospy.is_shutdown():

                elapsed = time.monotonic() - start_time
                remaining_mission = self.__get_remaining_time()

                # 5. Mission deadline.
                if remaining_mission <= 0.0:
                    rospy.logerr("Mission deadline reached")
                    self.__command.cancel_goal()
                    self.__command.wait_for_result(
                        rospy.Duration(cancel_wait_timeout)
                    )
                    return False

                # 6. Movement timeout.
                if elapsed >= movement_timeout:
                    rospy.logwarn(
                        "Movement timeout at checkpoint %d",
                        checkpoint_id
                    )

                    self.__command.cancel_goal()

                    stopped = self.__command.wait_for_result(
                        rospy.Duration(cancel_wait_timeout)
                    )

                    if not stopped:
                        rospy.logerr(
                            "Movement cancellation not confirmed"
                        )

                    return False

                # 7. Check action result.
                if self.__command.wait_for_result(rospy.Duration(0.2)):
                    result = self.__command.get_result()

                    if result is None:
                        rospy.logerr("Movement returned no result")
                        return False

                    rospy.loginfo(
                        "Checkpoint %d movement result: %s",
                        checkpoint_id,
                        result
                    )

                    return (
                        result.type == CtlCommandResult.TERMINATE_SUCCESS
                    )

                # 8. Read feedback continuously.
                #feedback = self.__command.get_feedback()
                #feedback = self.__move_client.get_state()

                # if feedback is not None:
                #     rospy.loginfo_throttle(
                #         2.0,
                #         "Checkpoint %d | elapsed=%.1f | "
                #         "time_to_go=%s | pose_to_go=%s",
                #         checkpoint_id,
                #         elapsed,
                #         feedback.time_to_go,
                #         feedback.pose_to_go
                #     )

            # 9. ROS shutdown.
            self.__command.cancel_goal()

            self.__command.wait_for_result(
                rospy.Duration(cancel_wait_timeout)
            )

            return False

        finally:
            self.__action_active = False

    def __callback_camera_info(self,data):
        # Convert Camera Matrix K to NumPy array.
        self.__camera_matrix = np.array(data.K,dtype=np.float64).reshape(3,3)
        # Convert Distortion Coefficients D.
        self.__dist_coeffs=np.array(data.D,dtype=np.float64)
        rospy.loginfo_once('Camera calibration parameters received')
        
    def __callback_camera_image(self, data):
        
        # 1. Check camera calibration
        if self.__camera_matrix is None or self.__dist_coeffs is None:
            rospy.logwarn_throttle(5.0,"Waiting for CameraInfo...")
            return
        try:
            # 2. Convert ROS Image to OpenCV Image
            image = self.__bridge.imgmsg_to_cv2(data,desired_encoding='bgr8')
            
            # 3. Convert BGR to Grayscale
            gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            
            # 4. Detect ArUco Markers
            corners, ids, rejected = cv2.aruco.detectMarkers(gray,self.__aruco_dictionary,parameters=self.__aruco_parameters)
            
            # 5. No marker detected
            if ids is None:
                rospy.loginfo_throttle(
                    3.0,
                    "No ArUco markers detected in current frame"
                )
                return
            # 6. Filter valid marker IDs (1-12)
            marker_ids = ids.flatten()
            valid_indices = [
                i for i, marker_id in enumerate(marker_ids)
                if 1 <= int(marker_id) <= 12
            ]
            if not valid_indices:
                return
            
            valid_corners = [
                corners[i] for i in valid_indices
            ]
            valid_ids = [
                int(marker_ids[i]) for i in valid_indices
            ]
            # 7. Estimate marker pose
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                valid_corners,
                self.__marker_length,
                self.__camera_matrix,
                self.__dist_coeffs
            )
            # 8. Store detected marker information
            detected_markers = {}
            for index, marker_id in enumerate(valid_ids):
                translation = tvecs[index][0]
                rotation = rvecs[index][0]
                # Validate estimated marker pose
                if not self.__is_valid_marker_pose(rotation, translation):
                    rospy.logwarn("Invalid pose for Marker ID: %d",marker_id)
                    continue
                
                detected_markers[marker_id] = {
                    'tvec': translation.copy(),
                    'rvec': rotation.copy(),
                    'stamp': data.header.stamp
                }
                rospy.loginfo(
                    "Marker %d | "
                    "tvec=(%.3f, %.3f, %.3f)",
                    marker_id,
                    translation[0],
                    translation[1],
                    translation[2]
                )
            # 9. Update shared marker data safely
            with self.__marker_lock:
                self.__latest_markers.update(detected_markers)
                #self.__latest_markers = detected_markers
    
        except Exception as exc:
            rospy.logerr_throttle(3.0,"ArUco detection failed: %s",str(exc))
    
    def __get_marker_distance(self, marker_id):
    
        marker = self.__get_latest_marker(marker_id)

        if marker is None:
            return None

        translation = marker['tvec']

        distance = float(np.linalg.norm(translation))

        if not np.isfinite(distance):
            return None

        return distance

    
    def __calculate_position_distance(self, current_position, target_position):
        dx = target_position[0] - current_position[0]
        dy = target_position[1] - current_position[1]
        dz = target_position[2] - current_position[2]
        
        distance =math.sqrt(dx * dx + dy * dy + dz * dz)
        return distance
    

    def __is_valid_marker_pose(self, rvec, tvec):
      
        try:
            rotation = np.asarray(rvec, dtype=np.float64).reshape(3)
            translation = np.asarray(tvec, dtype=np.float64).reshape(3)

            # 1. Check NaN and Inf
            if not np.all(np.isfinite(rotation)):
                return False

            if not np.all(np.isfinite(translation)):
                return False

            # 2. Check marker is in front of camera
            if translation[2] <= 0.0:
                return False

            # 3. Check distance is valid
            distance = np.linalg.norm(translation)

            if not np.isfinite(distance) or distance <= 0.0:
                return False

            return True

        except (ValueError, TypeError, AttributeError):
            return False

    def __get_latest_marker(self, marker_id, max_age=1.0):
    
        marker_id = int(marker_id)

        if marker_id < 1 or marker_id > 12:
            return None

        with self.__marker_lock:
            marker = self.__latest_markers.get(marker_id)

            if marker is None:
                return None

            # Copy data while holding the lock
            marker_data = {
                'tvec': marker['tvec'].copy(),
                'rvec': marker['rvec'].copy(),
                'stamp': marker['stamp']
            }

        # Check timestamp freshness
        age = (rospy.Time.now() - marker_data['stamp']).to_sec()

        if age < 0.0 or age > max_age:
            return None
        return marker_data

    def __get_all_latest_markers(self):
        
        current_time = rospy.Time.now()
        valid_markers = {}

        with self.__marker_lock:
            markers = dict(self.__latest_markers)

        for marker_id, marker in markers.items():
            age = (current_time - marker['stamp']).to_sec()

            if 0.0 <= age <= 1.0:
                valid_markers[marker_id] = {
                    'tvec': marker['tvec'].copy(),
                    'rvec': marker['rvec'].copy(),
                    'stamp': marker['stamp']
                }

        return valid_markers

    def __evaluate_bands(self, measured_value, bands, threshold_key):
        if measured_value is None:
            return 0

        if not isinstance(bands, list) or not bands:
            return 0
        matched_levels = []

        for band in bands:
            if not isinstance(band, dict):
                continue

            if threshold_key not in band or 'level' not in band:
                continue

            threshold = float(band[threshold_key])
            level = int(band['level'])

            if threshold < 0 or level not in (1, 2, 3):
                continue

            if measured_value <= threshold:
                matched_levels.append(level)

        if not matched_levels:
            return 0

        return max(matched_levels)
    
    def __calculate_centering_angle(self, tvec):
        tx = float(tvec[0])
        ty = float(tvec[1])
        tz = float(tvec[2])
        distance = math.sqrt(tx * tx + ty * ty + tz * tz)
        if distance < 1e-8:
            return None
        cosine = tz / distance
        # Protect acos from floating-point rounding.
        cosine = max(-1.0, min(1.0, cosine))
        angle_rad = math.acos(cosine)
        return math.degrees(angle_rad)
    
    def __is_checkpoint_candidate(
        self,
        position_level,
        centering_level,
        roll_level
    ):
        if position_level < 1:
            return False

        if centering_level < 1:
            return False

        if roll_level < 1:
            return False
        return True

    
    # def __evaluate_checkpoint(self, checkpoint_target):

    #     checkpoint_id = checkpoint_target['checkpoint_id']

    #     # 1. Read checkpoint data using the correct dictionary keys.
    #     target_position = checkpoint_target['position']
    #     target_quaternion = checkpoint_target['quaternion']

    #     score_bands = checkpoint_target['score_bands']
    #     centering_bands = checkpoint_target['centering_bands']
    #     roll_bands = checkpoint_target['roll_bands']

    #     rospy.loginfo(
    #         "Target Position: %s",
    #         target_position
    #     )

    #     # 2. Stability parameters.
    #     stability_duration = float(
    #         rospy.get_param('~checkpoint_stability_duration', 2.0)
    #     )

    #     max_linear_speed = float(
    #         rospy.get_param('~checkpoint_max_linear_speed', 0.01)
    #     )

    #     max_angular_speed = float(
    #         rospy.get_param('~checkpoint_max_angular_speed', 0.05)
    #     )

    #     rate = rospy.Rate(10)
    #     stable_since = None

    #     rospy.loginfo(
    #         "Evaluating checkpoint %d",
    #         checkpoint_id
    #     )

    #     while not rospy.is_shutdown():

    #         # 3. Check mission time.
    #         if self.__get_remaining_time() <= 0.0:
    #             rospy.logerr(
    #                 "Mission timeout during checkpoint evaluation"
    #             )
    #             return False

    #         # 4. Get latest navigation data.
    #         nav = self.__latest_navigation

    #         if nav is None:
    #             rospy.logwarn_throttle(
    #                 3.0,
    #                 "Checkpoint %d: waiting for navigation data",
    #                 checkpoint_id
    #             )
    #             stable_since = None
    #             rate.sleep()
    #             continue

    #         current_position = nav.pose.pose.position
    #         current_orientation = nav.pose.pose.orientation

    #         # 5. Calculate position distance.
    #         distance = self.__calculate_position_distance(
    #             [
    #                 current_position.x,
    #                 current_position.y,
    #                 current_position.z
    #             ],
    #             target_position
    #         )

    #         position_level = self.__evaluate_bands(
    #             distance,
    #             score_bands,
    #             'radius'
    #         )

    #         # 6. Get latest ArUco marker.
    #         marker = self.__get_latest_marker(checkpoint_id)

    #         if marker is None:
    #             rospy.logwarn_throttle(
    #                 1.0,
    #                 "CP %d WAITING | Marker missing or stale",
    #                 checkpoint_id
    #             )
    #             stable_since = None
    #             rate.sleep()
    #             continue

    #         # 7. Calculate camera centering angle.
    #         centering_angle = self.__calculate_centering_angle(
    #             marker['tvec']
    #         )

    #         centering_level = self.__evaluate_bands(
    #             centering_angle,
    #             centering_bands,
    #             'angle'
    #         )

    #         # 8. Calculate relative roll error.
    #         roll_error = self.__calculate_roll_error(
    #             current_orientation,
    #             target_quaternion
    #         )

    #         if roll_error is None:
    #             stable_since = None
    #             rate.sleep()
    #             continue

    #         roll_level = self.__evaluate_bands(
    #             roll_error,
    #             roll_bands,
    #             'angle'
    #         )

    #         # 9. Check scoring conditions.
    #         candidate = self.__is_checkpoint_candidate(
    #             position_level,
    #             centering_level,
    #             roll_level
    #         )

    #         # 10. Check robot velocity.
    #         linear = nav.twist.linear
    #         angular = nav.twist.angular

    #         linear_speed = math.sqrt(
    #             linear.x**2 + linear.y**2 + linear.z**2
    #         )

    #         angular_speed = math.sqrt(
    #             angular.x**2 + angular.y**2 + angular.z**2
    #         )

    #         is_stable = (
    #             linear_speed <= max_linear_speed
    #             and angular_speed <= max_angular_speed
    #         )

    #         # 11. Log current evaluation.
    #         rospy.loginfo_throttle(
    #             1.0,
    #             "CP %d | distance=%.3f level=%d | "
    #             "centering=%.2f level=%d | "
    #             "roll=%.2f level=%d | "
    #             "linear=%.4f | angular=%.4f"
    #             "candidate=%s | stable=%s",
    #             checkpoint_id,
    #             distance,
    #             position_level,
    #             centering_angle,
    #             centering_level,
    #             roll_error,
    #             roll_level,
    #             linear_speed,
    #             angular_speed,
    #             candidate,
    #             is_stable
    #         )

    #         # 12. Require continuous stability.
    #         if candidate and is_stable:

    #             if stable_since is None:
    #                 stable_since = time.monotonic()

    #             stable_time = time.monotonic() - stable_since

    #             if stable_time >= stability_duration:

    #                 rospy.loginfo(
    #                     "Checkpoint %d evaluation PASS",
    #                     checkpoint_id
    #                 )

    #                 return True

    #         else:
    #             stable_since = None

    #         rate.sleep()

    #     rospy.logwarn(
    #         "Checkpoint %d evaluation interrupted",
    #         checkpoint_id
    #     )

    #     return False

    
    def __evaluate_checkpoint(self, checkpoint_target):

        checkpoint_id = checkpoint_target['checkpoint_id']

        target_position = checkpoint_target['position']
        target_quaternion = checkpoint_target['quaternion']

        score_bands = checkpoint_target['score_bands']
        centering_bands = checkpoint_target['centering_bands']
        roll_bands = checkpoint_target['roll_bands']

        # Stability configuration
        stability_duration = float(
            rospy.get_param('~checkpoint_stability_duration', 2.0)
        )

        max_linear_speed = float(
            rospy.get_param('~checkpoint_max_linear_speed', 0.01)
        )

        max_angular_speed = float(
            rospy.get_param('~checkpoint_max_angular_speed', 0.05)
        )

        rate = rospy.Rate(10)
        stable_since = None

        rospy.loginfo(
            "========== CHECKPOINT %d EVALUATION START ==========",
            checkpoint_id
        )

        while not rospy.is_shutdown():

            # 1. Check mission time
            if self.__get_remaining_time() <= 0.0:
                rospy.logerr(
                    "CP %d: Mission timeout during evaluation",
                    checkpoint_id
                )
                return False

            # 2. Get latest navigation data
            nav = self.__latest_navigation

            if nav is None:
                rospy.logwarn_throttle(
                    2.0,
                    "CP %d: Waiting for navigation data",
                    checkpoint_id
                )
                stable_since = None
                rate.sleep()
                continue

            current_position = nav.pose.pose.position
            current_orientation = nav.pose.pose.orientation

            # 3. Calculate position distance
            distance = self.__calculate_position_distance(
                [
                    current_position.x,
                    current_position.y,
                    current_position.z
                ],
                target_position
            )

            position_level = self.__evaluate_bands(
                distance,
                score_bands,
                'radius'
            )

            # 4. Check marker detection
            marker = self.__get_latest_marker(checkpoint_id)

            if marker is None:
                rospy.logwarn_throttle(
                    1.0,
                    "CP %d: WAITING - Marker missing or stale",
                    checkpoint_id
                )

                stable_since = None
                rate.sleep()
                continue

            # 5. Calculate centering angle
            centering_angle = self.__calculate_centering_angle(
                marker['tvec']
            )

            centering_level = self.__evaluate_bands(
                centering_angle,
                centering_bands,
                'angle'
            )

            # 6. Calculate roll error
            roll_error = self.__calculate_roll_error(
                current_orientation,
                target_quaternion
            )

            if roll_error is None:
                rospy.logwarn_throttle(
                    2.0,
                    "CP %d: Invalid roll calculation",
                    checkpoint_id
                )

                stable_since = None
                rate.sleep()
                continue

            roll_level = self.__evaluate_bands(
                roll_error,
                roll_bands,
                'angle'
            )

            # 7. Check scoring conditions
            candidate = self.__is_checkpoint_candidate(
                position_level,
                centering_level,
                roll_level
            )

            # 8. Check robot velocity
            linear = nav.twist.linear
            angular = nav.twist.angular

            linear_speed = math.sqrt(
                linear.x ** 2 +
                linear.y ** 2 +
                linear.z ** 2
            )

            angular_speed = math.sqrt(
                angular.x ** 2 +
                angular.y ** 2 +
                angular.z ** 2
            )

            is_stable = (
                linear_speed <= max_linear_speed
                and angular_speed <= max_angular_speed
            )

            # 9. Diagnostic log
            rospy.loginfo_throttle(
                1.0,
                "CP %d | "
                "Distance=%.3f Level=%d | "
                "Centering=%.2f Level=%d | "
                "Roll=%.2f Level=%d | "
                "Linear=%.4f | Angular=%.4f | "
                "Candidate=%s | Stable=%s",
                checkpoint_id,
                distance,
                position_level,
                centering_angle if centering_angle is not None else -1.0,
                centering_level,
                roll_error,
                roll_level,
                linear_speed,
                angular_speed,
                candidate,
                is_stable
            )

            # 10. Require continuous stability
            if candidate and is_stable:

                if stable_since is None:
                    stable_since = time.monotonic()

                    rospy.loginfo(
                        "CP %d: Conditions satisfied. Checking stability...",
                        checkpoint_id
                    )

                stable_time = time.monotonic() - stable_since

                rospy.loginfo_throttle(
                    1.0,
                    "CP %d: Stable for %.2f / %.2f seconds",
                    checkpoint_id,
                    stable_time,
                    stability_duration
                )

                if stable_time >= stability_duration:

                    rospy.loginfo(
                        "========== CHECKPOINT %d PASS ==========",
                        checkpoint_id
                    )

                    return True

            else:
                stable_since = None

            rate.sleep()

        rospy.logwarn(
            "CP %d: Evaluation interrupted",
            checkpoint_id
        )

        return False


    def __calculate_roll_error(self, current, target):
        try:
            q_current = [
                float(current.x),
                float(current.y),
                float(current.z),
                float(current.w)
            ]

            q_target = [
                float(target[0]),
                float(target[1]),
                float(target[2]),
                float(target[3])
            ]

            # Validate quaternion values.
            if not all(math.isfinite(v) for v in q_current + q_target):
                return None

            # Normalize both quaternions.
            norm_current = math.sqrt(sum(v*v for v in q_current))
            norm_target = math.sqrt(sum(v*v for v in q_target))

            if norm_current < 1e-8 or norm_target < 1e-8:
                return None

            q_current = [v / norm_current for v in q_current]
            q_target = [v / norm_target for v in q_target]

            # Calculate relative orientation.
            q_error = quaternion_multiply(
                q_target,
                quaternion_inverse(q_current)
            )

            roll, pitch, yaw = euler_from_quaternion(q_error)

            if not math.isfinite(roll):
                return None

            return abs(math.degrees(roll))

        except (ValueError, TypeError, IndexError, AttributeError):
            return None

    
    def __run_user_flow(self, msg):
        try:
            # Step 1: Start mission
            if not self.__notify_mission_start():
                rospy.logerr('Mission start failed')
                return

            # Step 2: Get checkpoint targets
            targets = self.__resolve_all_checkpoint_targets()

            if not targets:
                rospy.logerr('No valid checkpoints. Mission will not be reported finished.')
                return
            
            # Step 3: Process each checkpoint
            for checkpoint_target in targets:
                if rospy.is_shutdown():
                    return

                if self.__get_remaining_time() <= 0.0:
                    rospy.logerr("Mission 5-minute timeout")
                    return

                checkpoint_id = checkpoint_target['checkpoint_id']
                rospy.loginfo("Processing checkpoint %d",checkpoint_id)
                
                # Step 3.1: Move to checkpoint
                if not self.__move_to_checkpoint(checkpoint_target):
                    rospy.logerr("Movement failed: checkpoint %d",checkpoint_id)
                    return
                
                if self.__get_remaining_time() <= 0.0:
                    rospy.logerr("Mission timeout after movement")
                    return
                
                # Step 3.2: Evaluate checkpoint conditions
                if not self.__evaluate_checkpoint(checkpoint_target):
                    rospy.logwarn("Checkpoint conditions not satisfied: %d",checkpoint_id)
                    return
                
                if self.__get_remaining_time() <= 0.0:
                    rospy.logerr("Mission timeout before notification")
                    return
                
                # Step 3.3: Notify server
                if not self.__notify_checkpoint_passed(checkpoint_id):
                     rospy.logerr("Checkpoint passed notification failed: %d",checkpoint_id)
                     return
                rospy.loginfo("Checkpoint %d passed successfully",checkpoint_id)
            # Step 4: Finish mission
            if not rospy.is_shutdown():
                if not self.__notify_mission_finished():
                    rospy.logerr("Mission finished notification failed")
        except Exception as exc:
            rospy.logerr('user flow failed: %s', exc)

    def __callback_start(self, msg):
        if self.__started:
            rospy.logwarn('start callback is already processed')
            return
        self.__started = True
        # Start the 5-minute mission timer.
        self.__mission_deadline = time.monotonic() + 300.0
        rospy.loginfo("Mission timer started: 300 seconds")

        rospy.loginfo('start %s', msg)
        self.__run_user_flow(msg)

    # Optional subscriber callback examples.
    def __callback_nav(self, data):
        # Save the latest navigation message.
        self.__latest_navigation = data
        # Current position.
        position = data.pose.pose.position
        # Current orientation (Quaternion).
        orientation = data.pose.pose.orientation
        
        # Linear velocity.
        linear = data.twist.linear
        # Angular velocity.
        angular = data.twist.angular
        # Acceleration.
        acceleration = data.a
        rospy.loginfo_throttle(
            3.0,
            "Navigation frame: %s",
            data
            # data.pose.header.frame_id
        )

        rospy.loginfo_throttle(
            1.0,
            'NAV | Position: x=%.3f y=%.3f z=%.3f | '
            'Linear velocity: x=%.3f y=%.3f z=%.3f | '
            'Acceleration: x=%.3f y=%.3f z=%.3f',
            position.x,
            position.y,
            position.z,
            linear.x,
            linear.y,
            linear.z,
            acceleration.x,
            acceleration.y,
            acceleration.z
        )
        
    def __get_remaining_time(self):
        if self.__mission_deadline is None:
            return 0.0

        return max(0.0,self.__mission_deadline - time.monotonic())
    
    def __stop_processing(self, request):
        try:
            if self.__action_active:
                self.__command.cancel_goal()
                stopped = self.__command.wait_for_result(
                    rospy.Duration(10.0)
                )
                if not stopped:
                    rospy.logerr(
                        'Could not confirm movement stopped'
                    )
                    return StopProcessingUserNodeResponse(
                        result=StopProcessingUserNodeResponse.ERROR
                    )
            rospy.loginfo('finish processing')
            return StopProcessingUserNodeResponse(result=StopProcessingUserNodeResponse.SUCCESS)
        except Exception as exc:
            rospy.logerr('stop processing failed: %s', exc)
            return StopProcessingUserNodeResponse(result=StopProcessingUserNodeResponse.ERROR)

    def run(self):
        rospy.spin()

if __name__ == '__main__':
    UserTemplate().run()
