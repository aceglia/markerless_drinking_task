import json
import numpy as np
import matplotlib.pyplot as plt
import pickle
import re
import subprocess
import sys
import tempfile
import os

from .camera_converter import CameraConverter
try:
    import cv2
except ImportError:
    pass



class MotionSegmentation:
    def __init__(self, expe_markers, experimental_marker_names, joint_angles=None, joint_names=None, fps=30, side='left'):
        self.expe_markers = expe_markers
        self.experimental_marker_names = experimental_marker_names
        self.joint_angles = joint_angles
        self.side = side
        self.joint_names = joint_names
        self.fps = fps
        self.time = np.arange(expe_markers.shape[-1]) / fps
        self._compute_velocity()

    def _compute_velocity(self):
        self.markers_velocity = np.gradient(self.expe_markers, 1 / self.fps, axis=-1, edge_order=1)
        self.markers_acceleration = np.gradient(self.markers_velocity, 1 / self.fps, axis=-1, edge_order=1)
        self.markers_jerk = np.gradient(self.markers_acceleration, 1 / self.fps, axis=-1, edge_order=1)
        self.markers_jerk_norm = np.linalg.norm(self.markers_jerk, axis=0) * 1e3
        self.markers_acc_norm = np.linalg.norm(self.markers_acceleration, axis=0) * 1e3
        self.markers_speed_norm = np.linalg.norm(self.markers_velocity, axis=0) * 1e3
        if f"{self.side}_wrist" in self.experimental_marker_names:
            self.wrist_marker = self.expe_markers[:, self.experimental_marker_names.index(f"{self.side}_wrist"), :]
            self.wrist_marker_speed_norm = self.markers_speed_norm[self.experimental_marker_names.index(f"{self.side}_wrist"), :]
            self.nose_wrist_dist = np.linalg.norm(
                self.expe_markers[:, self.experimental_marker_names.index("nose"), :] - self.wrist_marker, axis=0
            )
        else:
            marker_r, marker_u = None, None
            marker_list = []
            if f"styl_u_{self.side[0]}" in self.experimental_marker_names:
                styl_u = self.experimental_marker_names.index(f"styl_u_{self.side[0]}")
                marker_u = self.expe_markers[:, styl_u, :]
                marker_list.append(marker_u)
            if f"styl_r_{self.side[0]}" in self.experimental_marker_names:
                styl_r = self.experimental_marker_names.index(f"styl_r_{self.side[0]}")
                marker_r = self.expe_markers[:, styl_r, :]
                marker_list.append(marker_r)
            if len(marker_list) != 0:
                self.wrist_marker = np.nanmean(marker_list, axis=0)
            else:
                if f"hand_{self.side[0]}" in self.experimental_marker_names:
                    hand_idx = self.experimental_marker_names.index(f"hand_{self.side[0]}")
                    self.wrist_marker = self.expe_markers[:, hand_idx, :]
                else:
                    raise ValueError(f"No wrist markers found for side {self.side}. Please provide at least one of the following markers: styl_u_{self.side[0]}, styl_r_{self.side[0]}, hand_{self.side[0]}.")
            self.wrist_marker_speed_norm = np.mean([self.markers_speed_norm[styl_u, :], self.markers_speed_norm[styl_r, :]], axis=0)
            self.nose_wrist_dist = np.linalg.norm(
                self.expe_markers[:, self.experimental_marker_names.index("head_f"), :] - self.wrist_marker, axis=0
            )

        wrist_norm = np.linalg.norm(self.wrist_marker, axis=0)
        self.wrist_velocity = np.gradient(wrist_norm, 1 / 30, axis=-1, edge_order=1)

        self.join_velocity = np.gradient(self.joint_angles, 1 / self.fps, axis=-1, edge_order=1)

    def get_onset_offset(self, threshold=0.05):
        wrist_tmp = abs(self.wrist_velocity)
        if wrist_tmp.size == 0:
            raise ValueError("Cannot detect motion onset/offset from an empty wrist-velocity signal.")
        max_value = np.max(wrist_tmp, axis=0)
        idxs = np.where(wrist_tmp > (threshold * max_value))[0]
        if len(idxs) == 0:
            onset_idx = 0
        else:
            onset_idx = self._find_local_minima(wrist_tmp, idxs[0], window=30, backward=True)
        if len(idxs) == 0:
            offset_idx = len(wrist_tmp) - 1
        else:
            offset_idx = self._find_local_minima(wrist_tmp, idxs[-1], window=30, backward=False)
            
        self.offset_idx = offset_idx
        self.onset_idx = onset_idx
        return onset_idx, offset_idx

    def _find_local_minima(self, data, detection, window=30, backward=True):
        data = np.asarray(data)
        if data.ndim != 1:
            raise ValueError("Local-minima detection expects a one-dimensional signal.")
        if data.size == 0:
            raise ValueError("Cannot find a local minimum in an empty signal.")
        if window < 0:
            raise ValueError("The local-minima search window must be non-negative.")

        signal_size = data.size
        detection = int(np.clip(detection, 0, signal_size - 1))
        window = int(window)

        # check if ascending or descending gradient to find local minima
        trend_start = max(0, detection - 2)
        trend_end = min(signal_size, detection + 2)
        is_ascending = bool(np.all(np.diff(data[trend_start:trend_end]) >= 0))

        if backward:
            search_start = max(0, detection - window)
            data_tmp = data[search_start:detection]
        else:
            search_start = detection
            data_tmp = data[detection:min(signal_size, detection + window)]

        if data_tmp.size < 2:
            return detection

        grad = -np.gradient(data_tmp) if not is_ascending else np.gradient(data_tmp)
        local_minima = np.where(grad < 0)[0]
        if backward:
            if len(local_minima) == 0:
                return search_start
            else:
                return local_minima[-1] + search_start
        else:
            if len(local_minima) == 0:
                return min(signal_size - 1, detection + window)
            else:
                return min(signal_size - 1, local_minima[0] + detection)

    def get_drinking_event(self, threshold=0.15):
        min_dist_idx = np.argmin(self.nose_wrist_dist)
        min_dist = self.nose_wrist_dist[min_dist_idx]
        range = np.max(self.nose_wrist_dist) - np.min(self.nose_wrist_dist)
        threshold = min_dist + threshold * range
        before_threshold_crossing = np.where(self.nose_wrist_dist[:min_dist_idx] > threshold)[0]
        if len(before_threshold_crossing) == 0:
            before_threshold_crossing = 0
        else:
            before_threshold_crossing = before_threshold_crossing[-1]

        after_threshold_crossing = np.where(self.nose_wrist_dist[min_dist_idx + 1 :] > threshold)[0]
        if len(after_threshold_crossing) == 0:
            after_threshold_crossing = len(self.nose_wrist_dist) - 1
        else:
            after_threshold_crossing = after_threshold_crossing[0] + min_dist_idx + 1
        self.drinking_start_idx = before_threshold_crossing
        self.drinking_end_idx = after_threshold_crossing
        return (before_threshold_crossing, after_threshold_crossing)

    def _time_from_idx(self, idx):
        return idx / self.fps

    def _detect_cups_in_worker(self, candidate_image_paths):
        worker_path = os.path.join(os.path.dirname(__file__), "cup_detection_worker.py")
        with tempfile.TemporaryDirectory(prefix="rgbd_cup_detection_") as temp_dir:
            request_path = os.path.join(temp_dir, "request.json")
            result_path = os.path.join(temp_dir, "result.json")
            with open(request_path, "w", encoding="utf-8") as request_file:
                json.dump({"candidate_image_paths": candidate_image_paths}, request_file)

            result = subprocess.run(
                [sys.executable, worker_path, request_path, result_path],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                details = result.stderr.strip() or result.stdout.strip()
                raise RuntimeError(
                    f"Cup-detection worker failed with exit code {result.returncode}: {details}"
                )
            if not os.path.isfile(result_path):
                raise RuntimeError("Cup-detection worker exited without writing its result.")
            with open(result_path, "r", encoding="utf-8") as result_file:
                return json.load(result_file)

    def get_transporting_event(self, threshold=0.15):
        signal_size = self.wrist_marker.shape[-1]
        if signal_size == 0:
            raise ValueError("Cannot detect transport events from an empty wrist-marker signal.")

        center_to_hand_dist_start = np.linalg.norm(self.wrist_marker - self.cup_centers[0].reshape(3, 1), axis=0)
        center_to_hand_dist_end = np.linalg.norm(self.wrist_marker - self.cup_centers[1].reshape(3, 1), axis=0)
        self.cup_center_start_to_end = np.linalg.norm(self.cup_centers[0] - self.cup_centers[1])
        start = int(np.clip(self.onset_idx, 0, signal_size))
        start_end = int(np.clip(self.drinking_start_idx, 0, signal_size))
        end = int(np.clip(self.drinking_end_idx, 0, signal_size))
        end_end = int(np.clip(self.offset_idx, 0, signal_size))
        start_distances = center_to_hand_dist_start[start:start_end]
        end_distances = center_to_hand_dist_end[end:end_end]

        valid_start = np.flatnonzero(np.isfinite(start_distances))
        if valid_start.size == 0:
            idx_start = min(start, signal_size - 1)
        else:
            min_start = np.min(start_distances[valid_start])
            idx_start = np.flatnonzero(
                np.isfinite(start_distances)
                & (start_distances <= min_start + threshold * min_start)
            )
            idx_start = int(idx_start[-1] + start)
            if threshold > 0:
                idx_start = self._find_local_minima(center_to_hand_dist_start, idx_start, window=30, backward=True)

        valid_end = np.flatnonzero(np.isfinite(end_distances))
        if valid_end.size == 0:
            idx_end = min(end, signal_size - 1)
        else:
            min_end = np.min(end_distances[valid_end])
            idx_end = np.flatnonzero(
                np.isfinite(end_distances)
                & (end_distances <= min_end + threshold * min_end)
            )
            idx_end = int(idx_end[0] + end)
            if threshold > 0:
                idx_end = self._find_local_minima(center_to_hand_dist_end, idx_end, window=30, backward=False)
        self.transport_start_idx = idx_start
        self.transport_end_idx = idx_end
        return (idx_start, idx_end)

    def _get_from_img(self, img_paths, camera, cup_offset=0.05):
        color_paths, depth_paths = img_paths
        frame_count = min(len(color_paths), len(depth_paths))
        if frame_count == 0:
            raise ValueError("Cup tracking requires at least one color/depth image pair.")

        candidate_indices = []
        candidate_image_paths = []
        for event in (self.onset_idx, self.offset_idx):
            first_index = max(0, int(event))
            indices = list(range(first_index, min(first_index + 30, frame_count)))
            candidate_indices.append(indices)
            candidate_image_paths.append([color_paths[index] for index in indices])

        detections = self._detect_cups_in_worker(candidate_image_paths)
        if len(detections) != len(candidate_indices):
            raise RuntimeError("Cup-detection worker returned an unexpected number of results.")

        cup_centers = []
        for indices, detection in zip(candidate_indices, detections):
            if detection is None:
                raise RuntimeError("Cup was not detected near a motion event.")
            candidate_index = detection["candidate_index"]
            if not isinstance(candidate_index, int) or not 0 <= candidate_index < len(indices):
                raise RuntimeError("Cup-detection worker returned an invalid image index.")

            frame_index = indices[candidate_index]
            depth_img = cv2.imread(depth_paths[frame_index], cv2.IMREAD_ANYDEPTH)
            if depth_img is None:
                raise FileNotFoundError(f"Could not read depth image: {depth_paths[frame_index]}")
            cup_center = np.asarray(detection["center"], dtype=int)
            center_meters = camera.get_markers_pos_3d(
                cup_center[None], depth_img, 5, depth_in_meter=True, in_pixel=False
            )
            center_meters[-1] += cup_offset
            cup_centers.append(center_meters.reshape(3))

        self.cup_centers = camera.align_with_z(np.asarray(cup_centers).reshape(2, 3))

    def _get_from_marker(self):
        self.cup_centers = [self.expe_markers[:, self.experimental_marker_names.index("cup"), 0], 
                            self.expe_markers[:, self.experimental_marker_names.index("cup"), -1]]


    def get_cup_centers(self, img_paths, camera, cup_offset=0.05):
        if img_paths is None or camera is None:
            self._get_from_marker()
        else:
            self._get_from_img(img_paths, camera, cup_offset=cup_offset)

        return self.cup_centers

    def _reorder_paths(self, img_paths):
        pattern = r"color_(\d+).png"
        img_paths[0].sort(key=lambda x: int(re.search(pattern, x).group(1)))
        pattern = r"depth_(\d+).png"
        img_paths[1].sort(key=lambda x: int(re.search(pattern, x).group(1)))
        return img_paths

    def _get_phase_time(self, idx_stat, idx_end):
        time_start = self._time_from_idx(idx_stat)
        time_end = self._time_from_idx(idx_end)
        return (time_end - time_start)

    def perform_segmentation(
        self,
        threshold_onset=0.05,
        threshold_drinking=0.15,
        threshold_transporting=0.08,
        use_cup_tracking=True,
        img_paths=None,
        camera=None,
    ):
        self.get_onset_offset(threshold=threshold_onset)
        self.get_drinking_event(threshold=threshold_drinking)
        if img_paths is not None:
            img_paths = self._reorder_paths(img_paths)
        self.get_cup_centers(img_paths, camera, cup_offset=0.05)
        self.get_transporting_event(threshold=threshold_transporting)
        reaching_time = self._get_phase_time(self.onset_idx, self.transport_start_idx)
        transporting_one = self._get_phase_time(self.transport_start_idx, self.drinking_start_idx)
        drinking_time = self._get_phase_time(self.drinking_start_idx, self.drinking_end_idx)
        transport_time = self._get_phase_time(self.drinking_end_idx, self.transport_end_idx)
        motion_end = self._get_phase_time(self.transport_end_idx, self.offset_idx)
        self.segmentation_results = {
            "onset_idx": self.onset_idx,
            # "offset_idx": self.offset_idx,
            "drinking_start_idx": self.drinking_start_idx,
            "drinking_end_idx": self.drinking_end_idx,
            # "cup_centers": self.cup_centers if use_cup_tracking else None,
            "transport_start_idx": self.transport_start_idx,
            "transport_end_idx": self.transport_end_idx,
            "return_end": self.offset_idx,
            "t_onset_idx": self.onset_idx / self.fps,
            # "offset_idx": self.offset_idx,
            "t_drinking_start_idx": self.drinking_start_idx / self.fps,
            "t_drinking_end_idx": self.drinking_end_idx / self.fps,
            # "cup_centers": self.cup_centers if use_cup_tracking else None,
            "t_transport_start_idx": self.transport_start_idx / self.fps,
            "t_transport_end_idx": self.transport_end_idx / self.fps,
            "t_return_end": self.offset_idx / self.fps,
            "distance_cup": self.cup_center_start_to_end, 
            "reaching_time": reaching_time,
            "transporting_up_time": transporting_one,
            "drinking_time": drinking_time,
            "transporting_down_time": transport_time,
            "motion_end": motion_end,
            "total_time": self._get_phase_time(self.onset_idx, self.offset_idx),
        }
        return self.segmentation_results
    
    def save(self, filename):
        with open(filename, "wb") as f:
            pickle.dump(self.segmentation_results, f, protocol=pickle.HIGHEST_PROTOCOL)
        import pandas as pd
        df = pd.DataFrame.from_dict(self.segmentation_results, orient='index', columns=['value'])
        df.to_csv(filename.replace('.pkl', '.csv'))
        return True

    def plot(self, save_path=None):
        fps = self.fps
        plt.rcParams['svg.fonttype'] = 'none'
        fig, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
        time = np.arange(self.joint_angles.shape[1]) / fps
        axs[0].set_title("Distance between nose and wrist (mm)")
        axs[0].plot(time, self.nose_wrist_dist * 1e3, label="distance nose-wrist")
        axs[1].set_title("Wrist speed (mm/s)")
        # axs[1].plot(
        #     time, self.markers_speed_norm[experimental_marker_names.index(f"{self.side}_wrist")]
        # )

        axs[1].plot(time, self.wrist_velocity)

        axs[2].set_title("Cup to hand distance (mm)")
        axs[2].plot(
            time,
            np.linalg.norm(self.wrist_marker - self.cup_centers[0].reshape(3, 1), axis=0) * 1e3,
            label="cup to hand start",
        )
        axs[2].plot(
            time, np.linalg.norm(self.wrist_marker - self.cup_centers[1].reshape(3, 1), axis=0) * 1e3, label="cup to hand end"
        )
        axs[2].legend()
        # wrist_acc_norm = np.linalg.norm(wrist_acc, axis=0)
        # motion_energy = np.cumsum(np.sum(self.markers_speed_norm**2, axis=0))
        axs[3].set_title("Elbow_flexion (deg)")
        # axs[3].plot(time, np.linalg.norm(self.expe_markers[:, self.experimental_marker_names.index("left_shoulder")], axis=0), label="left shoulder")
        # axs[3].plot(time, motion_energy, label="left shoulder x")
        elb_flex_name = f'elbow_left_flexion' if self.side == 'left' else f'elbow_flexion'
        axs[3].plot(time, self.joint_angles[self.joint_names.index(elb_flex_name)] * 180 / np.pi, label=elb_flex_name)

        [ax.vlines(time[self.onset_idx], ax.get_ylim()[0], ax.get_ylim()[1], color="red") for ax in axs]       
        [ax.vlines(time[self.offset_idx], ax.get_ylim()[0], ax.get_ylim()[1], color="red") for ax in axs]
        [ax.vlines(time[self.drinking_start_idx], ax.get_ylim()[0], ax.get_ylim()[1], color="green") for ax in axs]
        [ax.vlines(time[self.drinking_end_idx], ax.get_ylim()[0], ax.get_ylim()[1], color="green") for ax in axs]
        [ax.vlines(time[self.transport_start_idx], ax.get_ylim()[0], ax.get_ylim()[1], color="blue") for ax in axs]
        [ax.vlines(time[self.transport_end_idx], ax.get_ylim()[0], ax.get_ylim()[1], color="blue") for ax in axs]

        # put labels: 
        reaching_time = self._get_phase_time(self.onset_idx, self.transport_start_idx)
        transporting_one = self._get_phase_time(self.transport_start_idx, self.drinking_start_idx)
        drinking_time = self._get_phase_time(self.drinking_start_idx, self.drinking_end_idx)
        transport_time = self._get_phase_time(self.drinking_end_idx, self.transport_end_idx)
        motion_end = self._get_phase_time(self.transport_end_idx, self.offset_idx)

        [ax.text(time[self.onset_idx], ax.get_ylim()[1], f"Reaching: \n{reaching_time:.2f}s", color="red", verticalalignment="top") for ax in axs]
        [ax.text(time[self.offset_idx], ax.get_ylim()[1], f"Offset: {motion_end:.2f}s", color="red", verticalalignment="top") for ax in axs]
        [ax.text(time[self.drinking_start_idx], ax.get_ylim()[1], f"Drinking: \n{drinking_time:.2f}s", color="green", verticalalignment="top") for ax in axs]
        [ax.text(time[self.drinking_end_idx], ax.get_ylim()[1], f"Trans.: \n{transport_time:.2f}s", color="green", verticalalignment="top") for ax in axs]
        [ax.text(time[self.transport_start_idx], ax.get_ylim()[1], f"Trans.: \n{transporting_one:.2f}s", color="blue", verticalalignment="top") for ax in axs]
        [ax.text(time[self.transport_end_idx], ax.get_ylim()[1], f"Return: \n{motion_end:.2f}s", color="blue", verticalalignment="top") for ax in axs]

        if save_path is not None:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
        else:
            plt.show(block=True)
        plt.close(fig)


if __name__ == "__main__":
    pickle_file = (
        r"D:\Documents\Programmation\markerless_drinking_task\videos\20260514_112042\annotated\ukf_results.pkl"
    )
    camera_config_file = (
        r"D:\Documents\Programmation\markerless_drinking_task\videos\20260514_112042\camera_config.json"
    )
    res = pickle.load(open(pickle_file, "rb"))
    # fig = plt.figure()
    # ax = fig.add_subplot(projection='3d')
    # ax.scatter(res["keypoints_3d"][..., 0], res["keypoints_3d"][..., 1], res["keypoints_3d"][..., 2], c='r')
    camera = CameraConverter()
    camera.set_intrinsics(camera_config_file)
    camera.set_extrinsics(camera_config_file)
    n_dofs = len(res["dof_names"])
    q = res["q"]
    dq = res["dq"]
    dof_names = res["dof_names"]
    expe_markers = res["experimental_markers"]
    estimated_markers = res["model_markers"]
    model_marker_names = res["model_marker_names"]
    experimental_marker_names = res["experimental_marker_names"]
    segmentation = MotionSegmentation(expe_markers, experimental_marker_names, q, dof_names, side='left')
    segmentation.perform_segmentation(
        threshold_onset=0.08,
        threshold_drinking=0.15,
        threshold_transporting=0.05,
        img_paths=(res["color_image_path"], res["depth_image_path"]),
        camera=camera,
    )
    segmentation.plot()
