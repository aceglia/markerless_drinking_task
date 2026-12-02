from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QPushButton,
    QLabel,
    QLineEdit,
    QTextEdit,
    QFileDialog,
    QCheckBox,
    QGridLayout,
)
from PySide6.QtCore import Signal

from .rgbd_processor import RGBDProcessor

class RGBDProcessingApp(QMainWindow):
    processing_failed = Signal(str)
    processing_succeeded = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("RGB-D 3D Reconstruction and Kinematics")
        self.setGeometry(100, 100, 800, 600)
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self._init_layout()
        self.processor = RGBDProcessor(bag_file_path=None)
        self.process_thread = None
        self.processing_failed.connect(self._show_processing_error)
        self.processing_succeeded.connect(self._processing_completed)

    def _init_layout(self):
        file_selection_layout = QGridLayout()

        self.trials_file_label = QLabel("RGB-D Trials (.db3):")
        self.trials_file_input = QTextEdit()
        self.trials_file_input.setReadOnly(True)
        self.trials_file_input.setMaximumHeight(100)
        self.trials_file_browse_button = QPushButton("Browse")
        self.trials_file_browse_button.clicked.connect(self.browse_trials_file)

        file_selection_layout.addWidget(self.trials_file_label, 1, 0)
        file_selection_layout.addWidget(self.trials_file_input, 1, 1)
        file_selection_layout.addWidget(self.trials_file_browse_button, 1, 2)
        self.kinematics_box = QCheckBox("Enable Kinematics Computation")
        self.kinematics_box.setChecked(True)
        file_selection_layout.addWidget(self.kinematics_box, 2, 0, 1, 2)
        self.process_button = QPushButton("Process")
        self.process_button.clicked.connect(self.process_data)
        self.process_button.setEnabled(False)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel_processing)

        self.option_files_label = QLabel("Options File (optional):")
        self.options_file = QLineEdit()
        self.options_file_browse_button = QPushButton("Browse")
        self.options_file_browse_button.clicked.connect(self.browse_options_file)
        file_selection_layout.addWidget(QLabel("Run the pose-estimation app first for these trials."), 3, 0, 1, 4)
        file_selection_layout.addWidget(self.process_button, 4, 0, 1, 4)
        file_selection_layout.addWidget(self.option_files_label, 5, 0)
        file_selection_layout.addWidget(self.options_file, 5, 1)
        file_selection_layout.addWidget(self.options_file_browse_button, 5, 2)

        self.central_widget.setLayout(file_selection_layout)

    def browse_trials_file(self):
        file_path, _ = QFileDialog.getOpenFileNames(
            self, "Select Trials File", "", "RealSense DB3 Files (*.db3);;All Files (*)"
        )
        if file_path:
            self.trials_file_input.clear()
            self.trials_file_input.setText("\n".join(file_path))
            self.check_files_selected()

    def browse_options_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Options File", "", "YAML Files (*.yaml);;All Files (*)")
        if file_path:
            self.options_file.setText(file_path)
            self.processor.options.from_file(file_path)
            self.check_files_selected()

    def cancel_processing(self):
        if self.process_thread and self.process_thread.is_alive():
            self.process_thread.join(timeout=1)
            if self.process_thread.is_alive():
                print("Processing thread is still running. Please wait for it to finish.")
            else:
                print("Processing thread has been terminated.")

    def check_files_selected(self):
        if (
            self.trials_file_input.toPlainText() != ""
        ):
            self.process_button.setEnabled(True)
        else:
            self.process_button.setEnabled(False)

    def _threaded_process_data(self, path_list, options_file_path, run_kinematics):
        try:
            self.processor.process_trials(
                path_list=path_list,
                options_file_path=options_file_path,
                run_kinematics=run_kinematics,
            )
        except Exception as error:
            self.processing_failed.emit(str(error))
        else:
            self.processing_succeeded.emit()
        
    def process_data(self):
        import threading
        self.process_button.setEnabled(False)
        self.process_thread = threading.Thread(
            target=self._threaded_process_data,
            args=(self.trial_files, self.options_file.text(), self.kinematics_box.isChecked()),
            daemon=True,
        )
        self.process_thread.start()

    def _show_processing_error(self, error):
        from PySide6.QtWidgets import QMessageBox

        self.process_button.setEnabled(True)
        QMessageBox.critical(self, "Processing failed", error)

    def _processing_completed(self):
        self.process_button.setEnabled(True)

    def closeEvent(self, event):
        event.accept()

    @property
    def trial_files(self):
        if self.trials_file_input.toPlainText() == "":
            return []
        return self.trials_file_input.toPlainText().split("\n")