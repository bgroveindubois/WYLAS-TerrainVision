"""Collect licenses actually present beside the bundled Python distributions."""

from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
import re
import sys


def license_data(root: Path) -> list[tuple[str, str]]:
    names = [line.split("==", 1)[0] for line in (root / "requirements.txt").read_text().splitlines()
             if "==" in line and not line.lstrip().startswith("#")]
    names += ["affine", "attrs", "certifi", "click", "cligj", "click-plugins", "fonttools", "packaging",
              "pyparsing", "typing_extensions", "python-dateutil", "six"]
    datas = []
    for name in dict.fromkeys(names):
        try:
            package = distribution(name)
        except PackageNotFoundError:
            continue
        target = Path("licenses") / f"{name}-{package.version}"
        for relative in package.files or ():
            parts = Path(relative).parts
            if not parts or ".." in parts or not any(re.search(r"copyright|licen[cs]e|copying|notice|authors", part, re.I)
                                                    for part in parts):
                continue
            path = Path(package.locate_file(relative))
            if (path.is_file() and path.suffix.lower() in {"", ".txt", ".md", ".rst", ".html", ".rtf", ".pdf", ".mdown", ".license"}
                    and "__pycache__" not in path.parts and b"\0" not in path.read_bytes()[:1024]):
                datas.append((str(path), str(target / Path(*parts[:-1]))))
    python_license = Path(sys.base_prefix) / "LICENSE.txt"
    if python_license.is_file():
        datas.append((str(python_license), "licenses/Python"))
    extras = root / "resources" / "licenses"
    if extras.is_dir():
        for path in extras.rglob("*"):
            if (path.is_file() and path.suffix.lower() in {"", ".txt", ".md", ".rst", ".html", ".rtf", ".pdf", ".mdown", ".license"}
                    and "__pycache__" not in path.parts and b"\0" not in path.read_bytes()[:1024]):
                datas.append((str(path), str(Path("licenses") / path.relative_to(extras).parent)))
    return datas
