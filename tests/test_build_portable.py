"""The build script of the distribution package chooses the packages by following requirements and reads what the
compiled files load. Building the package itself takes a minute and 400 MB, so that is not done here."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform != 'win32' or not (ROOT / '.venv' / 'Lib' / 'site-packages').is_dir(),
                               reason='needs the Windows environment of the project')


@pytest.fixture(scope='module')
def build():
    path = ROOT / 'tools' / 'build_portable.py'
    spec = importlib.util.spec_from_file_location('build_portable', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_the_runtime_gets_what_the_program_needs_and_nothing_development_only(build):
    installed = build.distributions(ROOT / '.venv' / 'Lib' / 'site-packages')
    names = set(build.needed(installed, build.PROJECT))
    for package in ('numpy', 'opencv-python', 'pupil-detectors', 'pye3d', 'matplotlib', 'imageio-ffmpeg', 'pillow', 'msgpack', 'sortedcontainers'):
        assert package in names, package
    assert not names & {'pytest', 'pymupdf', 'reportlab', 'charset-normalizer'}, names
    # With the tests: what pytest needs comes too.
    with_tests = set(build.needed(installed, build.PROJECT, ('dev',)))
    assert with_tests - names == {'pytest', 'iniconfig', 'pluggy', 'exceptiongroup', 'tomli', 'colorama', 'pygments', 'typing-extensions'}, with_tests - names


def test_every_file_of_a_package_is_listed_with_its_record(build):
    site = ROOT / '.venv' / 'Lib' / 'site-packages'
    files = {path.relative_to(site).as_posix() for path in build.distributions(site)['opencv-python'].files()}
    assert {'cv2/cv2.pyd', 'cv2/opencv_videoio_ffmpeg4100_64.dll', 'cv2/__init__.py'} <= files
    assert not any('__pycache__' in name for name in files) and all((site / name).is_file() for name in files)


def test_the_dlls_a_compiled_module_loads_are_read(build):
    site = ROOT / '.venv' / 'Lib' / 'site-packages'
    loaded = [name.lower() for name in build.imported(site / 'pupil_detectors' / 'detector_2d' / 'detector_2d.cp310-win_amd64.pyd')]
    assert 'msvcp140.dll' in loaded and 'vcruntime140_1.dll' in loaded, loaded
    assert 'kernel32.dll' in [name.lower() for name in build.imported(site / 'cv2' / 'cv2.pyd')]
    assert build.VC_RUNTIME.match('MSVCP140.dll') and build.VC_RUNTIME.match('vcruntime140_1.dll')
    assert not build.VC_RUNTIME.match('msvcp140d.dll') and not build.VC_RUNTIME.match('vcruntime140_1d.dll') and not build.VC_RUNTIME.match('KERNEL32.dll')
    assert build.imported(ROOT / 'src' / 'eyetrack' / '__init__.py') == []           # not a program of Windows


def test_the_launchers_start_the_runtime_of_the_package(build):
    for name, text in build.LAUNCHERS.items():
        without_the_example = text.replace('.\\.venv\\Scripts\\python.exe', '')       # what the command window tells to replace
        assert 'set PYTHONUTF8=1' in text and '.venv' not in without_the_example, name
    assert '"runtime\\python.exe" -m eyetrack.studio.app %*' in build.LAUNCHERS['启动.bat']
    assert '"runtime\\python.exe" -m eyetrack.studio.app --synthetic %*' in build.LAUNCHERS['前端预览.bat']
    assert 'set "PATH=%~dp0runtime;%PATH%"' in build.LAUNCHERS['命令行.bat']
