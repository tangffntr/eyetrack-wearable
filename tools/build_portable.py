"""A distribution package of the program for other Windows computers: one zip to unzip and run, nothing to install.

    .venv\\Scripts\\python.exe tools\\build_portable.py [--output ZIP] [--with-tests] [--keep]

The zip holds one folder, ``eyetrack-portable``: the program (``src``, ``configs``, ``calibration``, ``scripts``), the
launchers, the guide, and a ``runtime`` folder with the Python that the project's environment runs on and exactly the
packages the program needs, copied from that environment. A ``python310._pth`` file beside ``runtime\\python.exe`` keeps
the interpreter to that folder whatever Python the other computer has installed or registered (a copied ``python.exe``
without it starts the registered installation instead), so the package runs from any folder, with Chinese characters
and spaces in its path, without a network.

``--with-tests`` adds the tests and pytest, so that the whole suite can be run on the unpacked package with
``runtime\\python.exe -m pytest tests``. A package to hand out is built without. The licenses of everything that is
copied in are collected in ``第三方软件许可``; read ``分发包说明.md`` in the package before giving it to anyone.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import zipfile
from datetime import date
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
NAME = 'eyetrack-portable'
PROJECT = 'eyetrack-offline'            # the program's own distribution in the environment: where the needed packages start
# Of the Python installation: what the program does not need.
SKIP_LIB = ('site-packages', 'test', 'tests', 'idlelib', 'tkinter', 'turtledemo', 'ensurepip', 'lib2to3', 'venv')
SKIP_DLLS = ('_tkinter.pyd', 'tcl86t.dll', 'tk86t.dll', '_test*.pyd')
# Scripts that need libraries the runtime does not have: they build the calibration card and the slides.
SKIP_SCRIPTS = ('build_marker_card.py', 'build_mapping_card.py', 'build_calibration_slides.py', 'simplify_calibration_slides.py', 'verify_calibration_slides.py')
# The C++ runtime of the compiled modules. Windows does not ship it, and the wheel of OpenCV does not carry it, so it
# goes beside python.exe: the copies of the build machine, never a debug build.
VC_RUNTIME = re.compile(r'^(msvcp140|vcruntime140|concrt140)(?!d)(?:_[a-z0-9]+)?(?<!d)\.dll$', re.IGNORECASE)
BINARY = ('.pyd', '.dll', '.exe')
LAUNCHERS = {
    '启动.bat': '''@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 穿戴式眼动控制台
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
if not exist "runtime\\python.exe" (
  echo 这个文件夹不完整：找不到 runtime\\python.exe。请把压缩包完整解压后再试。
  pause
  exit /b 1
)
echo 控制台马上会在浏览器里打开。关闭这个窗口（或在这里按 Ctrl+C）即结束。
echo.
"runtime\\python.exe" -m eyetrack.studio.app %*
if errorlevel 1 pause
''',
    '前端预览.bat': '''@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 穿戴式眼动控制台（无相机试用）
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
if not exist "runtime\\python.exe" (
  echo 这个文件夹不完整：找不到 runtime\\python.exe。请把压缩包完整解压后再试。
  pause
  exit /b 1
)
echo 这是正式程序的“合成画面”模式：不需要接相机，屏幕画面和眼动都由程序生成，
echo 用来熟悉操作流程，也用来确认这台电脑能正常运行程序。页面上会标着“合成画面”。
echo 现场使用时双击“启动.bat”。关闭这个窗口（或在这里按 Ctrl+C）即结束。
echo.
"runtime\\python.exe" -m eyetrack.studio.app --synthetic %*
if errorlevel 1 pause
''',
    '命令行.bat': '''@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 眼动程序命令行
set PYTHONUTF8=1
set PYTHONNOUSERSITE=1
set "PATH=%~dp0runtime;%PATH%"
echo 这个窗口里的 python 就是分发包自带的 Python。README 的命令里，把 .\\.venv\\Scripts\\python.exe 换成 python 即可，例如：
echo     python -m eyetrack.cli --help
echo.
cmd /k
''',
}
CHECK = '''import json, sys
import numpy, cv2, matplotlib, PIL, pupil_detectors, pye3d, imageio_ffmpeg
import eyetrack.studio.app
from eyetrack.studio.live.sources import ffmpeg_path
print(json.dumps({'python': sys.version.split()[0], 'numpy': numpy.__version__, 'opencv': cv2.__version__, 'matplotlib': matplotlib.__version__,
                  'pillow': PIL.__version__, 'ffmpeg': ffmpeg_path(), 'isolated': sys.flags.isolated, 'eyetrack': eyetrack.__file__}, ensure_ascii=False))'''
NOTES = '''# 穿戴式眼动控制台：分发包说明

这是控制台程序的免安装版本，适用于 Windows 10 / 11（64 位）。浏览器用电脑自带的 Edge 或 Chrome。

## 怎么用

1. 把整个文件夹解压或复制到有写权限的地方，例如 `D:\\eyetrack\\`。路径里可以有中文和空格。不要直接在压缩包里运行，也不要放在网络共享或同步盘（OneDrive 一类）的目录里，那样启动会很慢。
2. 双击 `启动.bat`。黑色窗口里打印出地址后，浏览器会自己打开控制台。关闭那个窗口即结束。不需要安装，也不需要联网。
3. 没接相机想先看看：双击 `前端预览.bat`，程序用合成的屏幕画面和眼动走同一套流程。
4. 操作步骤见《部署与现场使用说明.md》。它的第一节“安装”是给源码目录用的，这个包不需要。

## 文件夹里有什么

- `runtime\\`：Python {python} 和程序用到的全部库，自带 ffmpeg.exe。不需要改动。
- `src\\`、`configs\\`、`calibration\\`：程序、配置和标定材料（`calibration\\marker_card_20261205\\` 里是要打印的便携标定卡）。
- `scripts\\`：README 里用到的命令行脚本。生成标定卡片和幻灯片的几个脚本没有带进来，它们另外需要几个库，在源码目录里运行。
- `recordings\\`：放录像。`outputs\\`：结果都写到这里，每次一份。
- `第三方软件许可\\`：包里每个第三方组件的许可证原文和清单。

## 命令行

双击 `命令行.bat`，这个窗口里的 `python` 就是自带的 Python。README 的命令里把 `.\\.venv\\Scripts\\python.exe` 换成 `python` 即可，例如：

    python -m eyetrack.cli --help

## 几点说明

- 换一台电脑：把整个文件夹复制过去就行。程序不写注册表；包外只会在用户目录下建一个 matplotlib 的字体缓存（`%USERPROFILE%\\.matplotlib`），第一次运行时建一次，几秒钟。
- 换新版本：用新的包替换整个文件夹之前，先把 `recordings` 和 `outputs` 里要留的拷出来。
- 不要单独移动 `runtime` 里的文件，也不要把别的 Python 的包装进去。程序的所有计算都在这个 `runtime` 里完成，结果和源码目录里运行时逐字节相同。
- 多处理器的电脑上几件事同时进行；想留出处理器做别的事，在启动前设置环境变量 `EYETRACK_WORKERS` 为进程数（例如 `4`）。

## 分发前请看

包里带着别人的软件，许可证原文都在 `第三方软件许可\\` 里，清单在 `第三方软件许可\\清单.md`。一般只在本单位内部的电脑上安装使用、不向单位以外提供，不算对外分发；要给外面的人之前，其中两件需要先确认：

- **ffmpeg**（`runtime\\Lib\\site-packages\\imageio_ffmpeg\\binaries\\` 里的 `ffmpeg-win-x86_64-v7.1.exe`，gyan.dev 的 essentials 构建）是 **GPL 第 3 版**。对外分发要遵守 GPL，包括提供取得 ffmpeg 源码的方式。
- **pye3d**（三维眼模型）的发行包里，许可证文件写的是 “All Rights Reserved”，元数据里同时标着 MIT 和专有软件。对外分发前要向 Pupil Labs 确认条款。

本包由源码目录里的 `tools\\build_portable.py` 在 {date} 生成，内容对应那一天的源码。
'''


def canonical(name):
    return re.sub(r'[-_.]+', '-', name).lower()


class Distribution:
    """One installed package as its dist-info folder tells it: name, version, what it needs, its license and its files."""

    def __init__(self, folder):
        fields = []
        for line in (folder / 'METADATA').read_text(encoding='utf8').split('\n\n', 1)[0].splitlines():
            if line[:1].isspace() and fields:
                fields[-1][1] += ' ' + line.strip()              # a long value folded onto the next line
            else:
                key, _, value = line.partition(':'); fields.append([key, value.strip()])
        self.folder = folder
        self.name = dict(fields)['Name']; self.version = dict(fields)['Version']
        self.requires = [value for key, value in fields if key == 'Requires-Dist']
        # What the package calls its license, shortly: a few packages put the whole text into the License field.
        stated = next((value for key, value in fields if key == 'License-Expression'), '') or next((value for key, value in fields if key == 'License'), '')
        stated = stated.splitlines()[0].strip() if stated else ''
        self.license = stated[:80] + ('…' if len(stated) > 80 else '')
        self.license += ''.join(' (' + value.rpartition(' :: ')[2] + ')' for key, value in fields if key == 'Classifier' and 'License' in value)

    def files(self):
        """Every file the package installed, as its RECORD lists them, except the compiled caches."""
        with (self.folder / 'RECORD').open(encoding='utf8', newline='') as stream:
            names = [row[0].split('/') for row in csv.reader(stream) if row and not row[0].endswith('/RECORD')]
        return [self.folder.parent.joinpath(*name) for name in names if '__pycache__' not in name]


def distributions(site):
    return {canonical(distribution.name): distribution for distribution in map(Distribution, sorted(site.glob('*.dist-info')))}


def needed(distributions, root, extras=()):
    """``root`` and whatever it needs on this Python, requirements followed; the ``extras`` of the root are active."""
    wanted = {}; seen = set(); pending = [(root, tuple(extras))]
    while pending:
        name, active = pending.pop()
        if (canonical(name), active) in seen: continue
        seen.add((canonical(name), active))
        distribution = distributions.get(canonical(name))
        if distribution is None: raise SystemExit(f'{name} is required but not installed')
        wanted[canonical(name)] = distribution
        for line in distribution.requires:
            requirement = Requirement(line)
            if requirement.marker is None or any(requirement.marker.evaluate({'extra': extra}) for extra in ('', *active)):
                pending.append((requirement.name, tuple(requirement.extras)))
    return wanted


def imported(path):
    """Names of the DLLs that a program or library of Windows (a .pyd, .dll or .exe) loads: what has to be somewhere
    on the other computer."""
    data = Path(path).read_bytes()
    if data[:2] != b'MZ': return []
    pe = struct.unpack_from('<I', data, 0x3c)[0]
    if data[pe:pe + 4] != b'PE\0\0': return []
    optional = pe + 24
    directories = optional + (112 if struct.unpack_from('<H', data, optional)[0] == 0x20b else 96)
    table = optional + struct.unpack_from('<H', data, pe + 20)[0]
    rows = [struct.unpack_from('<IIII', data, table + 40 * n + 8) for n in range(struct.unpack_from('<H', data, pe + 6)[0])]
    def place(rva):                                                  # where in the file an address in memory is
        for size, address, raw_size, raw in rows:
            if address <= rva < address + max(size, raw_size): return rva - address + raw
        raise ValueError(f'{path}: an address that is in no section')
    table = struct.unpack_from('<I', data, directories + 8)[0]      # the import table
    if not table: return []
    names = []; position = place(table)
    while True:
        name = struct.unpack_from('<I', data, position + 12)[0]
        if not name: return names
        start = place(name); names.append(data[start:data.index(b'\0', start)].decode('ascii', 'replace')); position += 20


def copy_runtime(home, runtime, version):
    """The interpreter and its library, from the Python installation the environment is built on. Returns its site-packages."""
    major, minor = version.split('.')[:2]
    for name in ('python.exe', f'python{major}{minor}.dll', 'python3.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'LICENSE.txt'):
        if not (home / name).is_file(): raise SystemExit(f'{home} has no {name}')
        shutil.copy2(home / name, runtime / name)
    shutil.copytree(home / 'DLLs', runtime / 'DLLs', ignore=shutil.ignore_patterns(*SKIP_DLLS, '__pycache__'))
    shutil.copytree(home / 'Lib', runtime / 'Lib', ignore=shutil.ignore_patterns(*SKIP_LIB, '__pycache__'))
    # Only these folders are searched, whatever the computer has installed; with "import site" the site-packages
    # inside Lib are added, and with them the path file below.
    (runtime / f'python{major}{minor}._pth').write_text('Lib\r\nDLLs\r\nimport site\r\n', encoding='utf8')
    site = runtime / 'Lib' / 'site-packages'; site.mkdir()
    # The program is imported from the src folder beside the runtime, so that it finds the folder it works in from itself.
    (site / 'eyetrack-portable.pth').write_text('..\\..\\..\\src\n', encoding='utf8')
    return site


def copy_packages(site, target, wanted):
    """The files of the needed packages into the runtime; the folders of extra DLLs whole, whatever their RECORD says.
    The program's own distribution stays out: it is only a link to the source folder of this computer."""
    for distribution in wanted.values():
        if canonical(distribution.name) == PROJECT: continue
        files = distribution.files()
        libraries = {part for path in files for part in path.relative_to(site).parts[:-1] if part.endswith('.libs')}
        for path in files:
            if not set(path.relative_to(site).parts) & libraries and path.is_file():
                (target / path.relative_to(site)).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, target / path.relative_to(site))
        for name in libraries:
            shutil.copytree(site / name, target / name, dirs_exist_ok=True)


def copy_vc_runtime(runtime):
    """What the runtime loads that neither it nor Windows provides: the C++ runtime, put beside python.exe, where
    every module of the runtime finds it whatever folder it is in and was loaded first. Returns what was copied, and
    what else is expected from Windows."""
    system = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32'
    beside = {path.name.lower() for path in runtime.iterdir()}
    own = {path.name.lower() for path in runtime.rglob('*') if path.suffix.lower() in BINARY}
    copied, windows = [], set()
    pending = [path for path in runtime.rglob('*') if path.suffix.lower() in BINARY]
    while pending:
        following = []
        for path in pending:
            for name in imported(path):
                low = name.lower()
                if low[:7] in ('api-ms-', 'ext-ms-') or name in windows or low in [c.name.lower() for c in copied]: continue
                if low in (beside if VC_RUNTIME.match(name) else own): continue
                found = next((candidate for candidate in system.glob(name) if candidate.is_file()), None)
                if found is None:
                    raise SystemExit(f'{name} is loaded by the runtime but is neither in it nor in {system}')
                if VC_RUNTIME.match(name):
                    shutil.copy2(found, runtime / found.name); copied.append(found); beside.add(low); following.append(runtime / found.name)
                else:
                    windows.add(name)
        pending = following
    return copied, sorted(windows, key=str.lower)


def license_notes(folder, wanted, version, vc_files, python, model=None):
    """The license texts as the packages ship them, and the list of everything that was copied in."""
    folder.mkdir()
    shutil.copy2(python, folder / 'Python-LICENSE.txt')
    rows = []
    for distribution in wanted.values():
        if distribution.name == PROJECT: continue
        base = distribution.folder.parent
        texts = [path for path in distribution.files() if path.is_file() and (path.name.upper().startswith(('LICENSE', 'COPYING', 'NOTICE')) or 'licenses' in path.relative_to(base).parts)]
        where = folder / f'{distribution.name}-{distribution.version}'
        for path in texts:
            (where / path.relative_to(base)).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, where / path.relative_to(base))
        rows.append(f'| {distribution.name} | {distribution.version} | {distribution.license or "（发行包里没有写）"} | {where.name if texts else "没有随包提供"} |')
    model_note = ''
    if model is not None:
        import hashlib
        sha = hashlib.sha256(model.read_bytes()).hexdigest()
        model_note = (f'| YOLO11n 检测模型（models\\yolo11n.onnx，Ultralytics 官方权重 yolo11n.pt 导出，SHA-256 前 16 位 {sha[:16]}） | — |'
                      ' **AGPL-3.0**（权重与导出物都按 AGPL-3.0 提供） | 详见 models\\README.md |')
    lines = ['# 第三方软件许可', '',
             '分发包 `eyetrack-portable` 里带着下面这些软件，都是从打包电脑上的运行环境原样复制的。许可证原文在各自的子文件夹里。',
             '程序自己的代码在 `src\\`，不在此列。', '',
             '| 组件 | 版本 | 许可（发行包里写的） | 许可证原文 |', '|---|---|---|---|',
             f'| Python | {version} | Python 软件基金会许可协议（PSF License） | Python-LICENSE.txt |',
             *rows,
             f'| Microsoft Visual C++ 运行库 | {"、".join(path.name for path in vc_files)} | 微软“可再发行代码”（Redistributable Code），随程序原样分发；取自打包电脑的系统目录 | 微软许可条款见 https://visualstudio.microsoft.com/license-terms/ |',
             '| ffmpeg（imageio-ffmpeg 自带的 ffmpeg-win-x86_64-v7.1.exe，gyan.dev 的 essentials 构建） | 7.1 | GPL 第 3 版。imageio-ffmpeg 自身是 BSD-2 许可，原文在 imageio_ffmpeg-0.6.0 里；'
             ' ffmpeg 的许可见 https://ffmpeg.org/legal.html，构建来源 https://www.gyan.dev/ffmpeg/builds/ | 没有随包提供 |',
             '| OpenCV 4.6（pupil-detectors 自带的 opencv_world460，在 pupil_detectors.libs 里） | 4.6.0 | Apache 2.0；原文同 opencv_python-4.10.0.84 里的 LICENSE.txt | 见 opencv_python-4.10.0.84 |',
             *([model_note] if model_note else []),
             '', '## 分发前请看', '',
             '一般只在本单位内部的电脑上安装使用、不向单位以外提供，不算对外分发。要给外面的人之前，下面各项需要先确认。', '',
             '- **ffmpeg** 是 GPL 第 3 版。对外分发要遵守 GPL，包括提供取得 ffmpeg 源码的方式。',
             '- **pye3d** 的许可证文件写的是 “All Rights Reserved”，元数据里同时标着 MIT 和专有软件，对外分发前要向 Pupil Labs 确认条款。',
             '- **pupil-detectors** 的元数据写的是 MIT，发行包里没有附许可证原文。',
             ('- **YOLO11n 检测模型**是 AGPL-3.0（Ultralytics）。包里有它，等于对外提供了一份 AGPL 作品：要遵守 AGPL，包括提供对应源码（含本程序），'
              '或者向 Ultralytics 购买商业授权。也可以不带模型发包（包里 models 文件夹只有 README），由使用者自己导出。') if model is not None else '', '']
    (folder / '清单.md').write_text('\n'.join(lines), encoding='utf8')


def run(python, arguments, cwd):
    """A command of the runtime, with nothing of this shell's Python settings passed on. Returns (exit code, output)."""
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith('PYTHON')}
    done = subprocess.run([str(python), *arguments], cwd=cwd, capture_output=True, text=True, encoding='utf-8', errors='replace', env=environment)
    return done.returncode, done.stdout + done.stderr


def checked(python, arguments, cwd):
    code, output = run(python, arguments, cwd)
    if code: raise SystemExit(f'{" ".join(arguments)} failed:\n{output[-4000:]}')
    return output


def compile_all(python, folders, cwd):
    """Compile every module of the package beforehand, and checked by content, so that nothing is compiled on the
    other computer and the result does not depend on the file dates surviving the way the zip is unpacked. A file
    protection program that is looking at a just-written file can make one compile fail; those are run again."""
    arguments = ['-m', 'compileall', '-q', '-f', '-j', '0', '--invalidation-mode', 'checked-hash', *folders]
    for attempt in range(5):
        code, output = run(python, arguments, cwd)
        if not code: return
        arguments.remove('-f')                                # what was made is kept, the rest is tried again
    raise SystemExit(f'{" ".join(arguments)} failed:\n{output[-4000:]}')


def build(output, with_tests, keep):
    config = dict(line.split(' = ', 1) for line in (ROOT / '.venv' / 'pyvenv.cfg').read_text(encoding='utf8').splitlines() if ' = ' in line)
    home = Path(config['home']); version = config['version_info']
    if not (home / 'python.exe').is_file(): raise SystemExit(f'The environment was made with {home}, which is not there any more')
    site = ROOT / '.venv' / 'Lib' / 'site-packages'
    staging = ROOT / 'dist' / '.build' / NAME
    shutil.rmtree(staging, ignore_errors=True); staging.mkdir(parents=True)
    print('Python', version, 'from', home, flush=True)

    runtime = staging / 'runtime'; runtime.mkdir()
    packages = copy_runtime(home, runtime, version)
    wanted = needed(distributions(site), PROJECT, ('dev',) if with_tests else ())
    copy_packages(site, packages, wanted)
    print('packages:', ', '.join(f'{d.name} {d.version}' for d in wanted.values() if d.name != PROJECT), flush=True)

    ignore = shutil.ignore_patterns('__pycache__')
    shutil.copytree(ROOT / 'src' / 'eyetrack', staging / 'src' / 'eyetrack', ignore=ignore)
    for name in ('configs', 'calibration'):
        shutil.copytree(ROOT / name, staging / name, ignore=ignore)
    (staging / 'models').mkdir()
    shutil.copy2(ROOT / 'models' / 'README.md', staging / 'models' / 'README.md')
    copied_model = None
    if (ROOT / 'models' / 'yolo11n.onnx').is_file():
        shutil.copy2(ROOT / 'models' / 'yolo11n.onnx', staging / 'models' / 'yolo11n.onnx')
        copied_model = staging / 'models' / 'yolo11n.onnx'
    (staging / 'scripts').mkdir()
    for script in sorted((ROOT / 'scripts').glob('*.py')):
        if script.name not in SKIP_SCRIPTS: shutil.copy2(script, staging / 'scripts' / script.name)
    for name in ('README.md', '部署与现场使用说明.md'):
        shutil.copy2(ROOT / name, staging / name)
    if with_tests:
        shutil.copytree(ROOT / 'tests', staging / 'tests', ignore=ignore)
        (staging / 'tools' / 'uvc_probe').mkdir(parents=True)
        shutil.copy2(ROOT / 'tools' / 'uvc_probe' / 'probe_uvc_cameras.py', staging / 'tools' / 'uvc_probe' / 'probe_uvc_cameras.py')
    for name, text in LAUNCHERS.items():
        (staging / name).write_bytes(text.replace('\n', '\r\n').encode('utf8'))
    for name in ('recordings', 'outputs'):
        (staging / name).mkdir()

    vc_files, windows = copy_vc_runtime(runtime)
    print('C++ runtime copied:', ', '.join(path.name for path in vc_files), flush=True)
    print('expected from Windows:', ', '.join(windows), flush=True)
    license_notes(staging / '第三方软件许可', wanted, version, vc_files, runtime / 'LICENSE.txt', copied_model)

    # Compiled beforehand, and checked by content, so that nothing is compiled on the other computer and the result
    # does not depend on the file dates surviving the way the zip is unpacked.
    python = runtime / 'python.exe'
    compile_all(python, [str(runtime), str(staging / 'src'), str(staging / 'scripts')], staging)
    facts = json.loads(checked(python, ['-c', CHECK], staging).strip().splitlines()[-1])
    print('check:', facts, flush=True)
    (staging / '分发包说明.md').write_text(NOTES.format(python=facts['python'], date=date.today().isoformat()), encoding='utf8')

    count = size = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for item in sorted(staging.rglob('*')):
            name = f'{NAME}/{item.relative_to(staging).as_posix()}'
            if item.is_dir():
                if not any(item.iterdir()): archive.writestr(name + '/', b'')      # an empty folder stays a folder
            else:
                archive.write(item, name); count += 1; size += item.stat().st_size
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_name(output.name + '.sha256').write_text(f'{digest}  {output.name}\n', encoding='utf8')
    if not keep:
        shutil.rmtree(staging, ignore_errors=True)
        try: staging.parent.rmdir()                                  # what is left of dist\.build
        except OSError: pass
    print(f'{output}  {output.stat().st_size / 1e6:.0f} MB, {count} files, {size / 1e6:.0f} MB unpacked\nsha256 {digest}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', help=f'the zip to write (default dist\\{NAME}-<date>.zip)')
    parser.add_argument('--with-tests', action='store_true', help='add the tests and pytest, to run the suite on the unpacked package')
    parser.add_argument('--keep', action='store_true', help='leave the unpacked folder (dist\\.build) behind')
    arguments = parser.parse_args()
    output = Path(arguments.output) if arguments.output else ROOT / 'dist' / f'{NAME}-{date.today():%Y%m%d}{"-tests" if arguments.with_tests else ""}.zip'
    build(output, arguments.with_tests, arguments.keep)


if __name__ == '__main__':
    main()
