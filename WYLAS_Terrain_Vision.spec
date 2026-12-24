# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
import re

from PyInstaller.utils.hooks import collect_all, collect_delvewheel_libs_directory

from bundle_licenses import license_data


root = Path(SPECPATH)
icon = root / "resources" / "WYLAS.ico"
datas = [(str(icon), "resources"), *license_data(root)]
binaries = []
hidden = ["lazrs", "CSF_3DFin.CSF_3DFin_ext"]

for package in ("rasterio", "pyogrio"):
    package_data, package_binaries, package_imports = collect_all(
        package, filter_submodules=lambda name: not name.startswith(("pyogrio.tests", "rasterio.rio")),
    )
    package_data, package_binaries = collect_delvewheel_libs_directory(
        package, datas=package_data, binaries=package_binaries,
    )
    datas.extend(package_data)
    binaries.extend(package_binaries)
    hidden.extend(package_imports)

for directory, names in {
    ".": ("README.md", "THIRD_PARTY_NOTICES.txt"),
    "resources": ("survey_features.json", "WYLASKeys.lsp"),
}.items():
    for name in names:
        path = root / directory / name
        if path.is_file():
            datas.append((str(path), directory))
import os
grid = Path(os.environ.get("WYLAS_GEOID18_GRID", root / "resources" / "us_noaa_g2018u0.tif"))
if grid.is_file():
    import hashlib
    if hashlib.sha256(grid.read_bytes()).hexdigest() != "fa9a407ac7ee3f5a3694008e4bcd09ce9cc250452f0c3b11700a4960340abce2":
        raise ValueError("GEOID18 grid SHA-256 mismatch")
    datas.append((str(grid), "resources"))

analysis = Analysis(
    [str(root / "main.py")],
    pathex=[str(root)],
    datas=datas,
    binaries=binaries,
    hiddenimports=hidden,
    excludes=["geopandas", "matplotlib", "pandas", "PIL", "pyarrow", "tkinter"],
)

# Qt links to the Windows ICU API. An unrelated ICU installed on the build
# host's PATH can expose a conflicting DLL under that system filename.
analysis.binaries = [
    entry for entry in analysis.binaries
    if not re.fullmatch(r"icu(?:uc|in|dt\d+)\.dll", Path(entry[0]).name, re.IGNORECASE)
]

archive = PYZ(analysis.pure)
exe = EXE(
    archive, analysis.scripts, [], exclude_binaries=True,
    name="WYLAS_Terrain_Vision", icon=str(icon), console=False, upx=False,
    version=str(root / "version_info.txt"),
)
bundle = COLLECT(
    exe, analysis.binaries, analysis.datas, strip=False, upx=False, name="WYLAS_Terrain_Vision",
)
