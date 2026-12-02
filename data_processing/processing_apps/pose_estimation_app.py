import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from ..rtmlib_utils import get_wholebody_model, process_bag_file
from .match_file_utils import deduplicate_paths_by_filename, find_matching_db3_files


class ModelParametersDialog(tk.Toplevel):
    def __init__(self, parent, parameters):
        super().__init__(parent)
        self.title("Pose Model Parameters")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.result = None

        self.mode = tk.StringVar(value=parameters["mode"])
        self.device = tk.StringVar(value=parameters["device"])
        self.save_annotated_images = tk.BooleanVar(value=parameters["save_annotated_images"])

        ttk.Label(self, text="Model mode:").grid(row=0, column=0, padx=12, pady=8, sticky="w")
        ttk.Combobox(
            self,
            textvariable=self.mode,
            values=("balanced", "performance", "lightweight"),
            state="readonly",
        ).grid(row=0, column=1, padx=12, pady=8, sticky="ew")

        ttk.Label(self, text="Device:").grid(row=1, column=0, padx=12, pady=8, sticky="w")
        ttk.Combobox(
            self,
            textvariable=self.device,
            values=("cuda", "cpu"),
            state="readonly",
        ).grid(row=1, column=1, padx=12, pady=8, sticky="ew")

        ttk.Label(self, text="Backend: ONNX Runtime").grid(
            row=2, column=0, columnspan=2, padx=12, pady=8, sticky="w"
        )
        ttk.Checkbutton(
            self,
            text="Save annotated images",
            variable=self.save_annotated_images,
        ).grid(row=3, column=0, columnspan=2, padx=12, pady=8, sticky="w")

        buttons = ttk.Frame(self)
        buttons.grid(row=4, column=0, columnspan=2, padx=12, pady=(4, 12), sticky="e")
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side="right", padx=(8, 0))
        ttk.Button(buttons, text="Apply", command=self._apply).pack(side="right")

        self.columnconfigure(1, weight=1)
        self.wait_window()

    def _apply(self):
        self.result = {
            "mode": self.mode.get(),
            "device": self.device.get(),
            "backend": "onnxruntime",
            "save_annotated_images": self.save_annotated_images.get(),
        }
        self.destroy()


class PoseEstimationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("RGB-D Pose Estimation")
        self.root.geometry("650x460")
        self.files = []
        self.model_parameters = {
            "mode": "balanced",
            "device": "cuda",
            "backend": "onnxruntime",
            "save_annotated_images": False,
        }

        ttk.Label(root, text="Select RealSense .db3 recordings:").pack(anchor="w", padx=16, pady=(16, 6))

        file_frame = ttk.Frame(root)
        file_frame.pack(fill="x", padx=16)
        ttk.Button(file_frame, text="Add files", command=self.select_files).pack(side="left")
        ttk.Button(file_frame, text="Add folder", command=self.select_folder).pack(side="left", padx=8)
        ttk.Button(file_frame, text="Clear", command=self.clear_files).pack(side="left")
        ttk.Button(file_frame, text="Load match files", command=self.find_match_files).pack(
            side="right", padx=(8, 0)
        )
        ttk.Button(file_frame, text="Model parameters", command=self.edit_model_parameters).pack(side="right")

        list_frame = ttk.Frame(root)
        list_frame.pack(fill="both", expand=True, padx=16, pady=12)
        scrollbar = ttk.Scrollbar(list_frame)
        scrollbar.pack(side="right", fill="y")
        self.file_list = tk.Listbox(list_frame, yscrollcommand=scrollbar.set)
        self.file_list.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.file_list.yview)

        self.status = tk.StringVar(value="Select one or more .db3 recordings.")
        ttk.Label(root, textvariable=self.status).pack(anchor="w", padx=16, pady=(0, 8))

        self.process_button = ttk.Button(root, text="Run pose estimation", command=self.process)
        self.process_button.pack(padx=16, pady=(0, 16), anchor="e")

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

    def clear_files(self):
        self.files.clear()
        self.file_list.delete(0, "end")
        self.status.set("Select one or more .db3 recordings.")

    def edit_model_parameters(self):
        dialog = ModelParametersDialog(self.root, self.model_parameters)
        if dialog.result is not None:
            self.model_parameters = dialog.result

    def process(self):
        if not self.files:
            messagebox.showwarning("No recordings selected", "Select one or more .db3 recordings first.")
            return

        missing_files = [path for path in self.files if not os.path.isfile(path)]
        if missing_files:
            messagebox.showerror("Recording not found", "\n".join(missing_files))
            return

        self.process_button.config(state="disabled")
        parameters = self.model_parameters.copy()
        files = self.files.copy()
        self.status.set("Starting pose estimation...")
        threading.Thread(target=self._process_files, args=(files, parameters), daemon=True).start()

    def _process_files(self, files, parameters):
        successes = []
        failures = []
        try:
            model = get_wholebody_model(
                device=parameters["device"],
                backend=parameters["backend"],
                mode=parameters["mode"],
                openpose_skeleton=False,
            )
        except Exception as error:
            failures.extend((path, str(error)) for path in files)
        else:
            for index, path in enumerate(files, start=1):
                self.root.after(
                    0,
                    self.status.set,
                    f"Processing {index}/{len(files)}: {os.path.basename(path)}",
                )
                try:
                    output = process_bag_file(
                        path,
                        model,
                        create_anotated_images=parameters["save_annotated_images"],
                    )
                    if output is None:
                        raise RuntimeError("Pose estimation did not produce output.")
                    successes.append(path)
                except Exception as error:
                    failures.append((path, str(error)))

        self.root.after(0, self._processing_finished, successes, failures)

    def _processing_finished(self, successes, failures):
        self.process_button.config(state="normal")
        self.status.set(f"Finished: {len(successes)} successful, {len(failures)} failed.")
        if failures:
            details = "\n".join(f"{path}: {error}" for path, error in failures)
            messagebox.showwarning(
                "Pose estimation completed with errors",
                f"Successful: {len(successes)}\nFailed: {len(failures)}\n\n{details}",
            )
        else:
            messagebox.showinfo("Pose estimation finished", f"Processed {len(successes)} recording(s).")
