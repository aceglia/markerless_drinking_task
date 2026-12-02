import os
import tkinter as tk
import threading
from tkinter import filedialog, messagebox, simpledialog, ttk
from multiprocessing import Pool
import json
import cv2
import numpy as np
import pyrealsense2 as rs
from pathlib import Path

from data_processing.camera_converter import CameraConverter
from .match_file_utils import deduplicate_paths_by_filename, find_matching_db3_files


def process_file(args):
    dir_path, file = args

    print(f"Processing: {file}")
    file_name = Path(file).stem
    bag_path = os.path.join(dir_path, file)

    dir_path = os.path.join(dir_path, file_name)
    tmp_path = os.path.join(dir_path, "images")
    
    os.makedirs(tmp_path, exist_ok=True)
    pipeline = rs.pipeline()

    try:
        config = rs.config()
        rs.config.enable_device_from_file(config, bag_path, repeat_playback=False)

        profile = pipeline.start(config)

        converter = CameraConverter(use_camera=True)
        converter.set_intrinsics(pipeline)
        converter.set_extrinsics(pipeline)

        playback = profile.get_device().as_playback()
        playback.set_real_time(False)

        align = rs.align(rs.stream.color)

        count = 0

        # create a json file to store start and stop
        dict = {"range": [-1, -1]}
        with open(os.path.join(dir_path, "range.json"), "w") as json_file:
            json.dump(dict, json_file, indent=4)

        while True:
            try:
                frames = pipeline.wait_for_frames(1500)
            except RuntimeError:
                break

            frames = align.process(frames)

            frame_number = frames.frame_number

            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            # depth_raw = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            color_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)

            color_path = os.path.join(tmp_path, f"color_{frame_number}.png")

            # depth_path = os.path.join(
            #     tmp_path,
            #     f"depth_{frame_number}.png"
            # )

            if not os.path.exists(color_path):
                cv2.imwrite(color_path, color_image)

            # if not os.path.exists(depth_path):
            #     cv2.imwrite(depth_path, depth_raw)

            # Collect accelerometer data only for first 50 frames
            if count < 50:
                converter.add_accel_frame(frames)

            count += 1

        converter.save_config(os.path.join(dir_path, "camera_config.json"))

        return file, count, None

    except Exception as e:
        return file, 0, str(e)

    finally:
        pipeline.stop()

def process_files(files):
    if len(files) == 1:
        return [process_file((os.path.dirname(files[0]), os.path.basename(files[0])))]

    cpu_count = os.cpu_count()
    num_processes = max(1, cpu_count - 2)

    jobs = [(os.path.dirname(f), os.path.basename(f)) for f in files]

    with Pool(processes=num_processes) as pool:
        results = pool.map(process_file, jobs)

    return results

def process_folder(folder, single_file_path=None):
    files = []
    if folder:
        files.extend(
            os.path.join(current_folder, filename)
            for current_folder, _, filenames in os.walk(folder)
            for filename in filenames
            if filename.lower().endswith(".db3")
        )
    if single_file_path:
        files.append(single_file_path)

    if not files:
        raise RuntimeError("No .db3 files found in the selected folder.")
    return process_files(files)


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("RGB-D Image Extraction")
        self.root.geometry("650x460")
        self.files = []

        ttk.Label(root, text="Select RealSense .db3 recordings:").pack(anchor="w", padx=16, pady=(16, 6))

        file_frame = ttk.Frame(root)
        file_frame.pack(fill="x", padx=16)
        ttk.Button(file_frame, text="Add files", command=self.select_files).pack(side="left")
        ttk.Button(file_frame, text="Add folder", command=self.select_folder).pack(side="left", padx=8)
        ttk.Button(file_frame, text="Clear", command=self.clear_files).pack(side="left")
        ttk.Button(file_frame, text="Load match files", command=self.find_match_files).pack(
            side="right", padx=(8, 0)
        )

        list_frame = ttk.Frame(root)
        list_frame.pack(fill="both", expand=True, padx=16, pady=12)
        scrollbar = ttk.Scrollbar(list_frame)
        scrollbar.pack(side="right", fill="y")
        self.file_list = tk.Listbox(list_frame, yscrollcommand=scrollbar.set)
        self.file_list.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.file_list.yview)

        self.status = tk.StringVar(value="Select one or more .db3 recordings.")
        ttk.Label(root, textvariable=self.status).pack(anchor="w", padx=16, pady=(0, 8))

        self.process_button = ttk.Button(root, text="Extract images", command=self.process)
        self.process_button.pack(padx=16, pady=(0, 16), anchor="e")

    def find_match_files(self):
        match_name = simpledialog.askstring(
            "Match file name",
            "Enter the match file name (default: file_match.txt).\n"
            "Use '*' for partial names, e.g. '*_file_match.txt'.",
            initialvalue="file_match.txt",
            parent=self.root,
        )
        if match_name is None:
            return
        if not match_name:
            match_name = "file_match.txt"
        folder = filedialog.askdirectory(title="Select folder where to look for match files")
        if not folder:
            return

        try:
            files, match_files = find_matching_db3_files(folder, match_name)
        except (OSError, UnicodeError, ValueError) as error:
            messagebox.showerror("Could not load match files", str(error), parent=self.root)
            return
        self._add_files(files)
        self.status.set(f"Found {len(match_files)} match files and loaded {len(files)} recording(s).")

    def select_files(self):
        paths = filedialog.askopenfilenames(
            title="Select RealSense recordings",
            filetypes=(("RealSense DB3 files", "*.db3"), ("All files", "*.*")),
        )
        self._add_files(paths)

    def select_folder(self):
        folder = filedialog.askdirectory(title="Select folder containing .db3 recordings")
        if folder:
            paths = [
                os.path.join(folder, name)
                for name in sorted(os.listdir(folder))
                if name.lower().endswith(".db3") and os.path.isfile(os.path.join(folder, name))
            ]
            self._add_files(paths)

    def _add_files(self, paths):
        unique_files, duplicates = deduplicate_paths_by_filename([*self.files, *paths])
        added_files = unique_files[len(self.files):]
        self.files = unique_files
        for path in added_files:
            self.file_list.insert("end", path)
        duplicate_status = f"; skipped {len(duplicates)} duplicate filename(s)" if duplicates else ""
        self.status.set(f"{len(self.files)} recording(s) selected{duplicate_status}.")

    def clear_files(self):
        self.files.clear()
        self.file_list.delete(0, "end")
        self.status.set("Select one or more .db3 recordings.")

    def process(self):
        if not self.files:
            messagebox.showwarning("No recordings selected", "Select one or more .db3 recordings first.")
            return

        missing_files = [path for path in self.files if not os.path.isfile(path)]
        if missing_files:
            messagebox.showerror("Recording not found", "\n".join(missing_files))
            return

        self.process_button.config(state="disabled")
        self.status.set("Starting image extraction...")
        threading.Thread(target=self._process_files, args=(self.files.copy(),), daemon=True).start()

    def _process_files(self, files):
        try:
            results = process_files(files)
        except Exception as error:
            self.root.after(0, self._processing_failed, str(error))
            return

        successes = [(name, count) for name, count, error in results if error is None]
        failures = [(name, error) for name, _, error in results if error is not None]
        self.root.after(0, self._processing_finished, successes, failures)

    def _processing_failed(self, error):
        self.process_button.config(state="normal")
        self.status.set("Image extraction failed.")
        messagebox.showerror("Image extraction failed", error, parent=self.root)

    def _processing_finished(self, successes, failures):
        self.process_button.config(state="normal")
        self.status.set(f"Finished: {len(successes)} successful, {len(failures)} failed.")
        if failures:
            details = "\n".join(f"{name}: {error}" for name, error in failures)
            messagebox.showwarning(
                "Image extraction completed with errors",
                f"Successful: {len(successes)}\nFailed: {len(failures)}\n\n{details}",
                parent=self.root,
            )
        else:
            messagebox.showinfo(
                "Image extraction finished",
                f"Processed {len(successes)} recording(s).",
                parent=self.root,
            )
