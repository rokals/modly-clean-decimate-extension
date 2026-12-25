"""Clean Decimate setup, run by Modly: python setup.py '{"python_exe": "...", "ext_dir": "..."}'"""
import json
import platform
import subprocess
import sys
from pathlib import Path


def main():
    info = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    ext_dir = Path(info.get("ext_dir") or Path(__file__).resolve().parent).resolve()
    python = ext_dir / "venv" / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python")
    if not python.is_file():
        subprocess.run([info.get("python_exe") or sys.executable, "-m", "venv", str(ext_dir / "venv")], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "numpy", "scipy", "trimesh", "pymeshlab",
                    "scikit-image"], check=True)
    subprocess.run([str(python), "-c", "import pymeshlab, trimesh, scipy, skimage; print('Clean Decimate is ready')"], check=True)


if __name__ == "__main__":
    main()
