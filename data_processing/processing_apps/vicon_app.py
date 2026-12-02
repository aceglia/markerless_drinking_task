import os
import threading
import tkinter as tk
from multiprocessing import Pool
from tkinter import filedialog, messagebox, ttk

from .match_file_utils import deduplicate_paths_by_filename
from .vicon_processor import _configure_vicon_worker, process_vicon_trial


class ViconProcessingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Vicon Kinematics Evaluation")
        self.root.geometry("720x700")
        self.calibration_files = []
        self.trial_files = []
        self.opensim_model = tk.StringVar()
        self.scaling_setup = tk.StringVar()
        self.options_file = tk.StringVar()
        self.rgbd_match_file = tk.StringVar()
        self.max_workers = max(1, os.cpu_count() or 1)
        self.worker_count = tk.IntVar(value=min(4, self.max_workers))

        ttk.Label(root, text="Select Vicon C3D files:").pack(anchor="w", padx=16, pady=(16, 6))

        calibration_frame = ttk.Frame(root)
        calibration_frame.pack(fill="x", padx=16, pady=(0, 8))
        ttk.Button(
            calibration_frame,
            text="Add calibration files",
            command=self.select_calibration_files,
        ).pack(side="left")
        ttk.Button(
            calibration_frame,
            text="Clear",
            command=self.clear_calibration_files,
        ).pack(side="left", padx=8)
        self.calibration_status = tk.StringVar(value="No calibration files selected.")
        ttk.Label(calibration_frame, textvariable=self.calibration_status).pack(side="left", padx=8)

        trial_frame = ttk.Frame(root)
        trial_frame.pack(fill="x", padx=16)
        ttk.Button(trial_frame, text="Add trial files", command=self.select_trial_files).pack(side="left")
        ttk.Button(trial_frame, text="Clear trials", command=self.clear_trial_files).pack(side="left", padx=8)

        list_frame = ttk.Frame(root)
        list_frame.pack(fill="both", expand=True, padx=16, pady=8)
        scrollbar = ttk.Scrollbar(list_frame)
        scrollbar.pack(side="right", fill="y")
        self.trial_list = tk.Listbox(list_frame, yscrollcommand=scrollbar.set)
        self.trial_list.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.trial_list.yview)

        self._add_optional_file_row(
            root,
            "OpenSim model (optional):",
            self.opensim_model,
            "Select OpenSim model",
            (("OpenSim models", "*.osim"), ("All files", "*.*")),
        )
        self._add_optional_file_row(
            root,
            "Scaling setup tool (optional):",
            self.scaling_setup,
            "Select scaling setup tool",
            (("XML files", "*.xml"), ("All files", "*.*")),
        )
        self._add_optional_file_row(
            root,
            "Processing options (optional):",
            self.options_file,
            "Select Vicon processing options",
            (("YAML files", "*.yaml *.yml"), ("All files", "*.*")),
        )
        self._add_optional_file_row(
            root,
            "RGB-D matching file (optional):",
            self.rgbd_match_file,
            "Select RGB-D matching file",
            (("Text files", "*.txt"), ("All files", "*.*")),
        )

        worker_frame = ttk.Frame(root)
        worker_frame.pack(fill="x", padx=16, pady=(8, 0))
        ttk.Label(worker_frame, text="Worker processes (CPU cores):").pack(side="left")
        ttk.Spinbox(
            worker_frame,
            from_=1,
            to=self.max_workers,
            width=5,
            textvariable=self.worker_count,
        ).pack(side="left", padx=8)

        self.status = tk.StringVar(value="Add calibration files and trial files to begin.")
        ttk.Label(root, textvariable=self.status).pack(anchor="w", padx=16, pady=(8, 8))

        self.process_button = ttk.Button(root, text="Process Vicon trials", command=self.process)
        self.process_button.pack(padx=16, pady=(0, 16), anchor="e")

    def _add_optional_file_row(self, parent, label, variable, title, filetypes):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=16, pady=4)
        ttk.Label(row, text=label, width=28).pack(side="left")
        ttk.Entry(row, textvariable=variable).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(
            row,
            text="Browse",
            command=lambda: self._select_optional_file(variable, title, filetypes),
        ).pack(side="left")

    def _select_optional_file(self, variable, title, filetypes):
        path = filedialog.askopenfilename(title=title, filetypes=filetypes)
        if path:
            variable.set(path)

    def select_calibration_files(self):
        paths = filedialog.askopenfilenames(
            title="Select Vicon calibration C3D files",
            filetypes=(("C3D files", "*.c3d"), ("All files", "*.*")),
        )
        if not paths:
            return
        self.calibration_files, duplicates = deduplicate_paths_by_filename(
            [*self.calibration_files, *paths]
        )
        self._update_calibration_status()
        if duplicates:
            messagebox.showinfo(
                "Duplicate files removed",
                f"Skipped {len(duplicates)} duplicate calibration file name(s).",
                parent=self.root,
            )

    def clear_calibration_files(self):
        self.calibration_files.clear()
        self._update_calibration_status()

    def _update_calibration_status(self):
        count = len(self.calibration_files)
        self.calibration_status.set(
            f"{count} calibration file(s) selected." if count else "No calibration files selected."
        )

    def select_trial_files(self):
        paths = filedialog.askopenfilenames(
            title="Select Vicon trial C3D files",
            filetypes=(("C3D files", "*.c3d"), ("All files", "*.*")),
        )
        self._add_trial_files(paths)

    def _add_trial_files(self, paths):
        self.trial_files, duplicates = deduplicate_paths_by_filename([*self.trial_files, *paths])
        self.trial_list.delete(0, "end")
        for path in self.trial_files:
            self.trial_list.insert("end", path)
        if duplicates:
            messagebox.showinfo(
                "Duplicate files removed",
                f"Skipped {len(duplicates)} duplicate trial file name(s).",
                parent=self.root,
            )
        self.status.set(f"{len(self.trial_files)} trial file(s) selected.")

    def clear_trial_files(self):
        self.trial_files.clear()
        self.trial_list.delete(0, "end")
        self.status.set("Add calibration files and trial files to begin.")

    @staticmethod
    def extract_db3_from_match_files(match_file_path):
        matches = {}
        with open(match_file_path, "r", encoding="utf-8-sig") as match_file:
            vicon_file = None
            db3_file = None
            for line in match_file:
                if "Vicon File Name:" in line:
                    vicon_file = line.split("Vicon File Name:", 1)[1].split(".x2d", 1)[0].strip()
                if "RGBD File Name:" in line:
                    db3_reference = line.split("RGBD File Name:", 1)[1].strip()
                    extension_index = db3_reference.lower().find(".db3")
                    db3_file = (
                        db3_reference[:extension_index].strip()
                        if extension_index >= 0
                        else None
                    )
                if vicon_file and db3_file:
                    db3_path = (
                        db3_file
                        if os.path.isabs(db3_file)
                        else os.path.join(os.path.dirname(match_file_path), db3_file)
                    )
                    matches[os.path.basename(vicon_file)] = os.path.normpath(db3_path)
                    vicon_file = None
                    db3_file = None
        return matches

    def process(self):
        try:
            worker_count = self.worker_count.get()
        except (tk.TclError, ValueError):
            messagebox.showwarning(
                "Invalid worker count",
                "Enter a whole number of worker processes.",
                parent=self.root,
            )
            return
        if not 1 <= worker_count <= self.max_workers:
            messagebox.showwarning(
                "Invalid worker count",
                f"Choose between 1 and {self.max_workers} worker processes.",
                parent=self.root,
            )
            return
        if not self.calibration_files:
            messagebox.showwarning("No calibration files", "Add at least one calibration C3D file.", parent=self.root)
            return
        if not self.trial_files:
            messagebox.showwarning("No trial files", "Add at least one trial C3D file.", parent=self.root)
            return

        selected_files = [*self.calibration_files, *self.trial_files]
        if self.opensim_model.get():
            selected_files.append(self.opensim_model.get())
        if self.scaling_setup.get():
            selected_files.append(self.scaling_setup.get())
        if self.options_file.get():
            selected_files.append(self.options_file.get())
        if self.rgbd_match_file.get():
            selected_files.append(self.rgbd_match_file.get())
        missing_files = [path for path in selected_files if not os.path.isfile(path)]
        if missing_files:
            messagebox.showerror("File not found", "\n".join(missing_files), parent=self.root)
            return

        worker_count = min(worker_count, len(self.trial_files))
        self.process_button.config(state="disabled")
        self.status.set(
            f"Processing {len(self.trial_files)} Vicon trial(s) using {worker_count} worker(s)..."
        )
        threading.Thread(
            target=self._process_files,
            args=(
                self.calibration_files.copy(),
                self.trial_files.copy(),
                self.opensim_model.get(),
                self.scaling_setup.get(),
                self.options_file.get(),
                self.rgbd_match_file.get(),
                worker_count,
            ),
            daemon=True,
        ).start()

    def _process_files(
        self,
        calibration_files,
        trial_files,
        opensim_model,
        scaling_setup,
        options_file,
        rgbd_match_file,
        worker_count,
    ):
        try:
            matching_files = (
                self.extract_db3_from_match_files(rgbd_match_file)
                if rgbd_match_file
                else None
            )
            opensim_model = opensim_model or r"opensim/wu_modified_vicon.osim"
            scaling_setup = scaling_setup or r"opensim/scaling_tool_vicon.xml"
            tasks = [(path, opensim_model, scaling_setup) for path in trial_files]
            with Pool(
                processes=worker_count,
                initializer=_configure_vicon_worker,
                initargs=(calibration_files, options_file or None, matching_files),
            ) as pool:
                pool.map(process_vicon_trial, tasks)
        except Exception as error:
            self.root.after(0, self._processing_failed, str(error))
        else:
            self.root.after(0, self._processing_finished)

    def _processing_failed(self, error):
        self.process_button.config(state="normal")
        self.status.set("Vicon processing failed.")
        messagebox.showerror("Processing failed", error, parent=self.root)

    def _processing_finished(self):
        self.process_button.config(state="normal")
        self.status.set("Vicon processing completed.")
        messagebox.showinfo("Processing finished", "Vicon trials processed successfully.", parent=self.root)
