from multiprocessing import freeze_support
import tkinter as tk

from data_processing.processing_apps.vicon_app import ViconProcessingApp


if __name__ == "__main__":
    freeze_support()
    root = tk.Tk()
    ViconProcessingApp(root)
    root.mainloop()