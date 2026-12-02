import os

import numpy as np
from .processor import Processor

from ..options import RGBDProcessingOptions

from ..keypoints_processor import Keypoints3DProcessor


class RGBDProcessor(Processor):
    def __init__(self, bag_file_path):
        super().__init__()
        self.bag_file_path = bag_file_path
        self.options = RGBDProcessingOptions()
        self.keypoints_processor = None
        self.fps = 60

    def process_single_file(self, bag_file_path, options_file_path=None, run_kinematics=True):
        if options_file_path is not None and options_file_path != "":
            self.options.from_file(options_file_path)
        base_dir = os.path.join(os.path.dirname(bag_file_path), os.path.splitext(os.path.basename(bag_file_path))[0])
        image_dir = os.path.join(base_dir, "images")
        keypoints_path = os.path.join(base_dir, "results", "keypoints.npy")
        camera_config_path = os.path.join(base_dir, "camera_config.json")
        if not os.path.exists(keypoints_path):
            raise RuntimeError(
                f"Keypoints file not found: {keypoints_path}. Run the RGB-D pose-estimation app first."
            )
        if not os.path.exists(camera_config_path):
            raise RuntimeError(
                f"Camera configuration not found: {camera_config_path}. Run the RGB-D pose-estimation app first."
            )
        self.keypoints_processor = Keypoints3DProcessor()
        self.keypoints_processor.initialize_data(
            keypoints_path, image_dir, camera_config_path, show_pc=False
        )
        self.keypoints_processor.compute_3d_coordinates(track_thorax=True, track_cup=False)
        self.keypoints_processor.post_process(
            apply_smoother=self.options.jump_filtering['enable'],
            smoother_process_noise=self.options.jump_filtering['smooth_process_noise'],
            smoother_measurement_noise=self.options.jump_filtering['smooth_measurement_noise'],
            smoother_nis_threshold=self.options.jump_filtering['smooth_nis_threshold'],
            nose_to_wrist_threshold=self.options.jump_filtering['nose_to_wrist_threshold'],
            save_plot=self.options.jump_filtering['save_plot'],
            output_dir=os.path.join(base_dir, "results"),
        )
        self.keypoints_processor.save(export_trc=True)
        
        if run_kinematics:
            keypoints_3d = self.keypoints_processor.post_process_3d
            names = self.keypoints_processor.keypoints_names
            markers = np.array(keypoints_3d).T

            osim_model = rf'opensim/wu_modified_markerless_{self.keypoints_processor.side}.osim'
            setup_file = r'opensim/scaling_tool_markerless.xml'
            marker_file = os.path.join(base_dir, "results", "keypoints_3d.trc")
            output_model_path = os.path.join(
                base_dir, "results", f"wu_modified_markerless_{self.keypoints_processor.side}_scaled.osim"
            )
            try:
                self._scale_model(osim_model, output_model_path, marker_file, setup_file=setup_file)
                scaled_model = output_model_path
            except Exception as e:
                print(f"Error occurred while scaling the model: {e}")
                scaled_model = osim_model
            
            q = self._compute_kinematics(markers, names, scaled_model, data_rate=self.keypoints_processor.camera.color.fps, output_dir=base_dir + "/results")
            self._compute_segmentation(
                markers,
                names,
                q,
                self.ukf.dof_names,
                self.keypoints_processor.camera.color.fps,
                self.keypoints_processor.side,
                camera=self.keypoints_processor.camera,
                img_paths=(self.keypoints_processor.color_img_path, self.keypoints_processor.depth_img_path),
                threshold_onset=self.options.motion_segmentation['threshold_onset'],
                threshold_drinking=self.options.motion_segmentation['threshold_drinking'],
                threshold_transporting=self.options.motion_segmentation['threshold_transporting'],
                output_dir=os.path.join(base_dir, "results"),
            )