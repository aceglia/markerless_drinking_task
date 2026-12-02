from multiprocessing import freeze_support
import tkinter as tk

from data_processing.processing_apps.rgbd_app import RGBDProcessingApp


if __name__ == "__main__":
    freeze_support()
    root = tk.Tk()
    RGBDProcessingApp(root)
    root.mainloop()