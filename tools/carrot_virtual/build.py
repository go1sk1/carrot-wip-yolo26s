"""Build an isolated, portable folder. Output must be outside this checkout."""
from importlib import metadata
from pathlib import Path
import os
import shutil
import subprocess
import sys


def main():
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    work = Path(sys.argv[1]).resolve()
    if work.is_relative_to(repo):
        raise ValueError("Select an empty directory outside the repository.")
    work.mkdir(exist_ok=False, parents=True)
    os.environ["PYINSTALLER_CONFIG_DIR"] = str(work/"cache")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from panels import carrot_icon
    app = QApplication([])
    icon = work/"Carrot.ico"
    if not carrot_icon().pixmap(128, 128).save(str(icon)):
        raise RuntimeError("Could not create icon")
    command = [sys.executable, "-B", "-m", "PyInstaller", "--windowed", "--onedir", "--noupx",
               "--distpath", str(work/"dist"), "--workpath", str(work/"build"), "--specpath", str(work),
               "--icon", str(icon), "--name", "CarrotVirtualDrive", "--add-data", str(here/"schema")+":schema",
               "--add-data", str(here/"device.py")+":.", "--hidden-import", "_cffi_backend",
               "--hidden-import", "nacl._sodium", "--hidden-import", "capnp.lib.capnp",
               "--exclude-module", "tkinter", "--exclude-module", "matplotlib", "--exclude-module", "pytest",
               "--exclude-module", "IPython", "--exclude-module", "PySide6.QtWebEngineCore",
               "--exclude-module", "scipy", "--exclude-module", "PyQt5", str(here/"main.py")]
    subprocess.run(command, cwd=here, check=True)
    root = work/"dist/CarrotVirtualDrive"
    notices = root/"licenses"
    shutil.copytree(here/"licenses", notices)
    shutil.copyfile(repo/"LICENSE", notices/"carrot-openpilot.txt")
    shutil.copyfile(Path(sys.base_prefix)/"LICENSE.txt", notices/"Python.txt")
    for name in ("av","pycapnp","pillow","zstandard","PySide6_Essentials","shiboken6","paramiko","pynacl",
                 "cryptography","bcrypt","invoke","cffi","pycparser","pyinstaller","numpy"):
        try:
            pkg = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        for f in pkg.files or ():
            if any(x in f.name.lower() for x in ("license", "copying", "notice")):
                p = Path(f.locate())
                if p.is_file() and p.suffix not in (".py", ".pyc"):
                    dst = notices/name
                    dst.mkdir(exist_ok=True)
                    shutil.copyfile(p, dst/p.name)
    shutil.copyfile(here/"README.md", root/"사용법.txt")
    print(root)


if __name__ == "__main__":
    main()
