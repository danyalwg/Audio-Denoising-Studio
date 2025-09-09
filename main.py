# main.py
# Entry point for the Audio Denoise App

import sys
import os

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QMessageBox
import qdarkstyle

# Ensure src/ is importable when running from project root
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Import GUI after sys.path fix
from src.gui_interface import MainWindow  # noqa: E402


def main():
    # High-DPI friendly
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)

    # Apply QDarkStyle
    try:
        app.setStyleSheet(qdarkstyle.load_stylesheet_pyqt5())
    except Exception as e:
        # Theme failure should not prevent app from running
        QMessageBox.warning(None, "Theme Warning", f"Failed to apply QDarkStyle:\n{e}")

    # Create and show main window
    window = MainWindow(project_root=CURRENT_DIR)
    window.show()

    # Run event loop
    try:
        sys.exit(app.exec_())
    except Exception as e:
        QMessageBox.critical(None, "Fatal Error", f"Application crashed:\n{e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
