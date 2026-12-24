"""Windows entry point for WYLAS Terrain Vision."""

import argparse
from pathlib import Path
import sys


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) == 2 and arguments[0] == "--internal-csf-worker":
        from terrain_ground_cleanup import run_csf_worker

        return run_csf_worker(arguments[1])

    if arguments and arguments[0] == "--course-check":
        from course_check import verify
        return verify(arguments[1:])

    parser = argparse.ArgumentParser(description="WYLAS Terrain Vision")
    parser.add_argument("source", nargs="?", type=Path, help="Project or survey dataset to open")
    parser.add_argument("--version", action="version", version="WYLAS Terrain Vision 0.3.89")
    options = parser.parse_args(arguments)

    root = Path(__file__).resolve().parent
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    app = QApplication([sys.argv[0]])
    app.setOrganizationName("WYLAS")
    app.setApplicationName("Terrain Vision")
    app.setApplicationDisplayName("WYLAS Terrain Vision")
    app.setApplicationVersion("0.3.89")
    app.setWindowIcon(QIcon(str(root / "resources" / "WYLAS.ico")))
    app.setStyle("Fusion")

    from desktop import MainWindow

    window = MainWindow(options.source, setup_on_open=True)
    window.show()
    return app.exec()


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    raise SystemExit(main())
