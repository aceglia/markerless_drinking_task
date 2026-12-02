# Markerless Drinking Task

## Conda environments

Create the three environments separately to avoid mixing the GPU inference stack
with the OpenSim applications:

```powershell
conda env create -f environment.yml
conda env create -f environment_rgbd_kinematics.yml
conda env create -f environment_vicon_kinematics.yml
```

`environment.yml` is the RGB-D pose-estimation environment. It also contains
the dependencies for the image-extraction app.

## Apps and processing order

1. Extract RGB-D images if needed: activate `rgbd_pose_estimation` and run
   `python gui_extract_images.py`. The app can load `.db3` recordings directly
   or find them recursively from matching files.
2. Estimate pose from `.db3` recordings: activate `rgbd_pose_estimation` and
   run `python gui_pose_estimation.py`. The model-parameters dialog sets the
   RTMLib mode, ONNX Runtime device, and whether to save annotated images.
   Recordings can also be loaded recursively from matching files. The app
   saves the keypoints, RGB-D images, and camera configuration beside each
   recording.
3. Reconstruct 3D points and estimate RGB-D kinematics: activate
   `rgbd_kinematics` and run `python rgbd_processing_app.py`. Add the `.db3`
   recordings used for pose estimation directly, select a folder, or load them
   from matching files. Optionally choose a YAML options file and toggle
   kinematics computation; this app reads the pose results already saved for
   each recording.
4. Process Vicon data: activate `vicon_kinematics` and run
   `python processing_app.py`. Add calibration C3D files (their paths are not
   listed) and trial C3D files, then optionally select an OpenSim model,
   scaling setup, processing options file, and RGB-D matching file. Vicon
   trials run in parallel; the worker-process selector defaults to four (or
   fewer if the machine reports fewer CPU cores) and is capped by the number
   of trials selected.