from multiprocessing import freeze_support
import tkinter as tk

from data_processing.processing_apps.pose_estimation_app import PoseEstimationApp


if __name__ == "__main__":
    freeze_support()
    root = tk.Tk()
    PoseEstimationApp(root)
    root.mainloop()
