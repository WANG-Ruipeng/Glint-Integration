"""Windows build and output helpers shared by the GPU experiments."""
from functools import cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dxc():
    if os.environ.get("DXC"):
        return Path(os.environ["DXC"]).resolve(strict=True)
    sdk = Path(os.environ["ProgramFiles(x86)"]) / "Windows Kits/10/bin"
    versions = [p for p in sdk.glob("*/x64/dxc.exe")
                if all(part.isdigit() for part in p.parents[1].name.split("."))]
    if not versions:
        raise RuntimeError("Install the Windows SDK with DXC or set DXC to dxc.exe.")
    return max(versions, key=lambda p: tuple(map(int, p.parents[1].name.split("."))))


@cache
def compiler_environment():
    if os.environ.get("VSCMD_ARG_TGT_ARCH") == "x64":
        return os.environ.copy()
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = subprocess.check_output([finder, "-latest", "-products", "*", "-requires",
                                  "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                  "-property", "installationPath", "-utf8"], encoding="utf-8-sig").strip()
    if not vs:
        raise RuntimeError("Install Visual Studio Build Tools with the x64 C++ workload.")
    setup = Path(vs) / "VC/Auxiliary/Build/vcvars64.bat"
    env = dict(os.environ, GLINT_SETUP=str(setup))
    output = subprocess.check_output(
        'cmd.exe /d /u /c call "%GLINT_SETUP%" >nul && set',
        env=env, encoding="utf-16-le")
    return {k.upper(): v for line in output.splitlines()
            for k, sep, v in [line.partition("=")] if k and sep}


def build(source, exe, flags=(), libs=()):
    source, exe = Path(source).resolve(), Path(exe).resolve()
    exe.parent.mkdir(parents=True, exist_ok=True)
    env = compiler_environment()
    compiler = shutil.which("cl.exe", path=env["PATH"])
    if not compiler:
        raise RuntimeError("Missing cl.exe in the x64 build environment.")
    command = [compiler, "/nologo", "/std:c++17", "/O2", "/EHsc", *flags, source,
               "/Fo" + str(exe.with_suffix(".obj")), "/Fe" + str(exe)]
    if libs:
        command += ["/link", *libs]
    subprocess.run(command, cwd=exe.parent, env=env, check=True)


def preview(path, rgb, exposure=1.0):
    """Exposure and sRGB apply to the PNG only. Preserve linear values for scoring."""
    import numpy as np
    from PIL import Image

    v = np.maximum(np.asarray(rgb, dtype=np.float64)[..., :3] * exposure, 0)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite color in rendered output")
    v = v / (1 + v)
    encoded = np.where(v <= .0031308, 12.92*v, 1.055*v**(1/2.4) - .055)
    Image.fromarray(np.rint(255*encoded).astype("uint8")).save(path)
