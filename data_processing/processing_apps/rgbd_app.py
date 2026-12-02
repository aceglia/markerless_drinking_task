import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from .match_file_utils import deduplicate_paths_by_filename, find_matching_db3_files
from .rgbd_processor import RGBDProcessor


class RGBDProcessingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("RGB-D 3D Reconstruction and Kinematics")
        self.root.geometry("650x500")
        self.files = []
        self.options_file = tk.StringVar()
        self.run_kinematics = tk.BooleanVar(value=True)
        self.processor = RGBDProcessor(bag_file_path=None)

        ttk.Label(root, text="Select RealSense .db3 recordings:").pack(anchor="w", padx=16, pady=(16, 6))

        file_frame = ttk.Frame(root)
        file_frame.pack(fill="x", padx=16)
        ttk.Button(file_frame, text="Add files", command=self.select_files).pack(side="left")
        ttk.Button(file_frame, text="Add folder", command=self.select_folder).pack(side="left", padx=8)
        ttk.Button(file_frame, text="Clear", command=self.clear_files).pack(side="left")
        ttk.Button(file_frame, text="Load match files", command=self.find_match_files).pack(side="right")

        list_frame = ttk.Frame(root)
        list_frame.pack(fill="both", expand=True, padx=16, pady=12)
        scrollbar = ttk.Scrollbar(list_frame)
        scrollbar.pack(side="right", fill="y")
        self.file_list = tk.Listbox(list_frame, yscrollcommand=scrollbar.set)
        self.file_list.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.file_list.yview)

        options_frame = ttk.Frame(root)
        options_frame.pack(fill="x", padx=16, pady=(0, 8))
        ttk.Label(options_frame, text="Options file (optional):").pack(side="left")
        self.options_entry = ttk.Entry(options_frame, textvariable=self.options_file)
        self.options_entry.pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(options_frame, text="Browse", command=self.select_options_file).pack(side="left")

        ttk.Checkbutton(
            root,
            text="Enable kinematics computation",
            variable=self.run_kinematics,
        ).pack(anchor="w", padx=16, pady=(0, 8))

        self.status = tk.StringVar(value="Select one or more .db3 recordings.")
        ttk.Label(root, textvariable=self.status).pack(anchor="w", padx=16, pady=(0, 8))

        self.process_button = ttk.Button(root, text="Run 3D reconstruction", command=self.process)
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

    def select_options_file(self):
        path = filedialog.askopenfilename(
            title="Select RGB-D processing options",
            filetypes=(("YAML files", "*.yaml *.yml"), ("All files", "*.*")),
        )
        if path:
            self.options_file.set(path)

    def process(self):
        if not self.files:
            messagebox.showwarning("No recordings selected", "Select one or more .db3 recordings first.")
            return

        missing_files = [path for path in self.files if not os.path.isfile(path)]
        if missing_files:
            messagebox.showerror("Recording not found", "\n".join(missing_files), parent=self.root)
            return

        self.process_button.config(state="disabled")
        self.status.set("Starting 3D reconstruction...")
        threading.Thread(
            target=self._process_files,
            args=(self.files.copy(), self.options_file.get(), self.run_kinematics.get()),
            daemon=True,
        ).start()

    def _process_files(self, files, options_file_path, run_kinematics):
        try:
            self.processor.process_trials(
                path_list=files,
                options_file_path=options_file_path,
                run_kinematics=run_kinematics,
            )
        except Exception as error:
            self.root.after(0, self._processing_failed, str(error))
        else:
            self.root.after(0, self._processing_finished)

    def _processing_failed(self, error):
        self.process_button.config(state="normal")
        self.status.set("3D reconstruction failed.")
        messagebox.showerror("Processing failed", error, parent=self.root)

    def _processing_finished(self):
        self.process_button.config(state="normal")
        self.status.set("3D reconstruction completed.")
        messagebox.showinfo("Processing finished", "RGB-D 3D reconstruction completed.", parent=self.root)
