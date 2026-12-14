# 穿戴式眼动：离线眼球建模原型

当前实现：索引式MJPEG读取 → `pupil-detectors`二维椭圆 → `pye3d`时序眼模型 → 结果表、视频、诊断图。另有**屏幕目标标定的二维眼—场映射**：从场景录像恢复幻灯片目标，拟合眼位到场景像素的回归，再应用到同一录制的其他时段；不需要屏幕的**移动 ArUco 标记标定**；以及从已有结果渲染的**中文展示预览**（二维瞳孔、三维眼模型、场景注视气泡）。早先的**未标定场景方向叠加Demo**位置由假设投影产生，不是测得的场景注视，也不是经标定的角度/毫米测量。原始录像和报告不被修改。

## 控制台：一个页面完成离线出片和现场实时预览

双击 `启动.bat`，在浏览器里操作，说明见[部署与现场使用说明](部署与现场使用说明.md)。

- **离线处理**：拖入手机录的 zip 或填路径，自动识别是卡片标定还是幻灯片标定，看准确度，确认任务段，生成并在页面里播放视频；需要时再加一个保留整段录像的“标定验证叠加视频”，和一个把识别出的物体框出来的“目标检测叠加视频”。分析的最后会计算**眼动指标**（注视、扫视、疑似眨眼、瞳孔大小、随时间的变化），在顶栏第三个视图“**数据大屏**”里查看；`metrics\` 文件夹里有给其他软件用的 CSV、一份独立打开的 `数据大屏.html` 和一个 Excel 工作簿 `眼动数据.xlsx`（任务段里每一个眼帧的眼动数据加各项指标，页面上点“导出 Excel”即可下载）。勾选“识别画面里的目标”时（需要 `models\yolo11n.onnx`，见 `models\README.md`，AGPL-3.0），会用 OpenCV 自带的神经网络推理在场景画面里找 COCO 的 80 类物体并跟踪，把注视和目标对上，得到每个目标被看的次数、时长、占比和回看次数。每一步都是下面各节命令的子进程，结果在 `outputs\console-<时间>-<录像名>\`。找标定卡片或屏幕目标用多个进程，和眼动检测同时进行；三个视频同时生成。结果与单进程时逐字节相同。
- **现场实时预览**：两路相机经 ffmpeg 采集，全屏检查屏幕，约 47 秒的屏幕标定（13 个目标各停留 3 秒，由页面直接画在屏幕上；窗口里眼相机的每一帧都参与，实时检测没跟上的帧在标定结束后补检），然后全屏显示场景画面和注视气泡。标定结果在 `outputs\live-<时间>\`，录像开关默认关。
- 没接相机时双击 `前端预览.bat`，用合成画面走同一套流程。
- **分发包**：`.\.venv\Scripts\python.exe tools\build_portable.py` 生成 `dist\eyetrack-portable-<日期>.zip`（约 150 MB）。解压后双击 `启动.bat` 就能用，适用于 Windows 10 / 11（64 位），不需要在那台电脑上装 Python、uv 或联网；包里自带 Python、全部依赖和 ffmpeg，结果与源码目录里运行时逐字节相同。对外分发之前先看包里的《分发包说明.md》。
- 代码在 `src/eyetrack/studio/`（服务 `app.py`、离线调度 `offline.py`、实时部分 `live/`）和 `src/eyetrack/web/`；方案与取舍见[实施方案](独立程序实施方案_离线出片与现场实时预览.md)。

## 便携标定：移动 ArUco 标记（不需要屏幕）

- [标定卡 PDF（A4 两页：A6 卡片 + 录制说明）](calibration/marker_card_20261205/便携标定卡_A4_含录制说明.pdf)
- [手机显示用的码](calibration/marker_card_20261205/marker_for_phone.png)
- [使用说明与验证状态](calibration/marker_card_20261205/使用说明.md)

一张印着 ArUco 码的卡片举在眼前约50–60厘米：先走“中心 → 外圈8个”共9个位置，每处停约1.2秒；卡片移出画面约1.5秒后，再走内圈4个点做检验；再移出画面约1.5秒，开始真实任务。标定部分共约23秒，控制在30秒以内。`marker_calibration`逐帧识别码中心，只在码静止约0.3秒的停留段取数，把瞳孔样本与码位置逐个配对，拟合成与屏幕标定相同的二维映射。头不需要完全不动。第一阶段用于拟合，第二阶段只用于验证；码消失1秒以上即划分为新阶段，可用`--breaks`手动指定。流程参数写在`marker_calibration.PROTOCOL`，标定卡上的节奏图由同一组参数生成。

状态：**已在一次真实录制（1796533539296）上跑通，精度和覆盖范围不如幻灯片标定。** 真实录制里识别本身正常；卡片举得低时码被画面底边切掉，无法识别。那次录制没有按卡片顺序走，程序找到10个停留段、8个稳定，用8个点拟合成仿射映射：拟合点上的偏差中位约21像素、最大约47像素，留一交叉验证（每处用其余点重新拟合后预测）中位约37像素、最大约59像素，按举卡55厘米估算约0.8°和1.3°；覆盖画面横向23%–71%、纵向34%–82%；幻灯片标定是3–10像素。盯着不动时估计点很稳（90%落在半径8像素内），几十像素的偏差出在不同停留段之间，原因没有确定。详见[准确度报告](outputs/session-1796533539296-accuracy/准确度报告.md)和“展示预览”一节。合成测试中，码识别360次成功357次、中心误差最大1.31像素；两段无码的真实录像共3532帧零误检；按上述节奏生成的合成录像上13个停留段全部找到并分对阶段。

```powershell
.\.venv\Scripts\python.exe -m eyetrack.cli --config configs\会话配置.json --only-2d --run-name 新的眼数据目录
.\.venv\Scripts\python.exe -m eyetrack.marker_calibration detect --recording UVC-dual-会话编号 --output outputs\新的标记检测目录
.\.venv\Scripts\python.exe -m eyetrack.marker_calibration fit --recording UVC-dual-会话编号 --eye-results outputs\新的眼数据目录 --detections outputs\新的标记检测目录 --output outputs\新的映射目录 --card-distance-cm 55
.\.venv\Scripts\python.exe -m eyetrack.apply_calibration --recording UVC-dual-会话编号 --eye-results outputs\新的眼数据目录 --mapping outputs\新的映射目录\mapping.json --output outputs\新的场景目录 --start 任务段开始秒数 --trail 15 --video real_scene_overlay.mp4
```

输出目录必须不存在。`detect`给出`marker_contact.jpg`；`fit`给出映射、`dwell_overview.jpg`（每个停留段的画面）、`validation_plot.png`、全程叠加视频和含覆盖范围的报告。每处至少停约0.8秒，再短会被丢弃。停留段在瞳孔样本太少、码在段内移动过大、卡面太斜或码太小时被剔除，原因写在报告的停留表里。

### 标定段的准确度报告

标定阶段卡片每停稳一次，码的中心就是佩戴者该看的地方，可以当作注视真值，所以准确度能直接从这段录像算出来。`fit`在映射目录里写出`准确度报告.md`、`accuracy_dwells.csv`（每个停留段一行）、`accuracy_plot.png`和`accuracy_summary.json`。数字分三种口径，另有停留期间估计点自身的散布：

- **拟合点**：参与拟合的位置在最终映射下的偏差，偏乐观。
- **留一交叉验证**：每个拟合点轮流拿出来，用其余点重新拟合后预测它，接近“标定过的范围内、没直接用过的位置”的表现。
- **独立检验点**：按卡片走了第二阶段时，那4个位置从不参与拟合，最接近真实任务里的表现；报告优先引用它，没有时用留一交叉验证。
- **精密度**：停留期间估计点相对其中位位置的散布（50%、90% 的样本所在的半径），它和准确度是两回事。

单位是场景相机原生像素。`--card-distance-cm 55`填举卡距离，得到按针孔模型估算的角度，实际距离在50–60厘米之间时相差约±10%；不填则只有像素。已有映射可以用`accuracy`单独出报告，它会核对眼数据和标记检测文件就是拟合时用的那两个：

```powershell
.\.venv\Scripts\python.exe -m eyetrack.marker_calibration accuracy --recording UVC-dual-会话编号 --eye-results outputs\新的眼数据目录 --detections outputs\新的标记检测目录 --mapping outputs\新的映射目录\mapping.json --output outputs\新的准确度目录 --card-distance-cm 55
```

## 展示预览：三个中文视频

`eyetrack.presentation`从已保存的结果渲染三个视频，不重新检测和拟合，叠加文字全部是中文（专业名词保留英文）：二维是放大三倍的眼图和绿色瞳孔椭圆，检测被拒的帧不画椭圆并写明原因；三维沿用早期模型预览的版式（眼部原图加两个正交投影视图）；场景视频里的注视气泡按星瞳项目实时预览的效果离线复现，包括半透明深色圆盘、琥珀色描边、弹簧式跟随和移动时的拖尾。气泡是显示平滑，不是测量值；画面上统一一种颜色，不区分标定范围内和外推，每个样本的状态记在`gaze_samples.csv`和汇总的`bubble_frames`里。没有有效样本时气泡先变淡再消失，信息栏写明原因。

卡片标定的录制（1796533539296，61.9秒，任务是平板上读题写字和看手机）：

- [二维瞳孔椭圆](outputs/presentation-1796533539296/01_二维瞳孔椭圆.mp4)
- [三维眼模型](outputs/presentation-1796533539296/02_三维眼模型.mp4)
- [场景注视叠加（注视气泡）](outputs/presentation-1796533539296/03_场景注视叠加.mp4)
- [结果说明：卡片标定的实际结果、可靠性与限制](outputs/presentation-1796533539296/结果说明.md)

这是移动标记标定第一次在真实录制上跑通。映射用8个稳定停留点拟合成仿射模型，拟合点上的偏差中位约21像素、最大约47像素，留一交叉验证中位约37像素、最大约59像素；覆盖画面横向23%–71%、纵向34%–82%。场景视频是38.7秒到结束的23.1秒：2855个眼样本里标定范围内42%、外推30%、映射出画19%、检测无效9%；694帧里气泡有148帧不显示，主要是低头看平板和手机的时候。这段没有注视真值，位置精度未知；标定段本身算出的准确度见[最终映射的报告](outputs/session-1796533539296-accuracy/准确度报告.md)和[留出两个位置的报告](outputs/session-1796533539296-accuracy-held-out/准确度报告.md)。

```powershell
.\.venv\Scripts\python.exe -m eyetrack.cli --config configs\session_1796533539296.json --run-name 新的三维结果目录 --no-preview
.\.venv\Scripts\python.exe -m eyetrack.marker_calibration fit --recording UVC-dual-1796533539296 --eye-results outputs\新的三维结果目录 --detections outputs\标记检测目录 --output outputs\新的映射目录 --breaks 61 --card-distance-cm 55
.\.venv\Scripts\python.exe -m eyetrack.presentation --recording UVC-dual-1796533539296 --eye-results outputs\新的三维结果目录 --mapping outputs\新的映射目录\mapping.json --gaze-start 38.7 --output outputs\新的预览目录
```

第一个命令得到带三维结果的眼部数据；`--breaks 61`只适用于这次录制，让全部停留段进入拟合阶段，标记检测的命令见上一节；最后一个命令输出三个视频、每个视频的四张预览图和`presentation_summary.json`。`--gaze-start`、`--gaze-end`选择场景视频的时间范围（相对首个场景帧的秒数）；`--only pupil`、`--only model`、`--only gaze`只重渲一个视频并合并汇总。气泡的`--radius`、`--follow-speed`、`--trail-ms`、`--glow`、`--wobble`默认取星瞳预览的默认值。处理时自动生成的诊断预览（`pupil_overlay.mp4`等）仍是英文低分辨率版。

幻灯片标定的录制（1796464512821，较早一版画面：文字较多，气泡用白色和琥珀色区分状态）：

- [二维瞳孔椭圆](outputs/presentation-1796464512821/01_二维瞳孔椭圆.mp4)
- [三维眼模型](outputs/presentation-1796464512821/02_三维眼模型.mp4)
- [场景注视叠加（注视气泡）](outputs/presentation-1796464512821/03_场景注视叠加.mp4)
- [结果说明：气泡规则、可靠性与限制](outputs/presentation-1796464512821/结果说明.md)

那段真实场景只有8.27秒，248帧里外推194帧、标定范围内只有10帧，位置精度未知。

## 新会话：幻灯片标定 + 真实场景映射（1796464512821）

- [真实场景映射片段（97.2秒至结束）](outputs/session-1796464512821-scene/real_scene_overlay.mp4)
- [结果说明：标定质量、真实场景外推情况与限制](outputs/session-1796464512821-scene/结果说明.md)
- [全程标定叠加视频](outputs/session-1796464512821-mapped/calibrated_scene_overlay.mp4)
- [目标与预测对照图](outputs/session-1796464512821-mapped/validation_plot.png)
- [眼位与标定支持域对照](outputs/session-1796464512821-scene/eye_support_comparison.png)

同一次录制的前段是精简版幻灯片、后段是桌面场景。前段九个标定点全部稳定，采用二阶模型；四个未参与拟合的验证点代表位置偏差中位约7.1像素、最大约10.1像素（原生场景像素），中心复测约7.8像素，明显好于上一组。后段真实场景的映射已生成，但观看桌面时眼位几乎全部超出标定覆盖范围：1013个眼样本中外推782、支持内40、出画80、检测无效111，只能作粗略示意。真实场景没有注视真值，精度未知。

标定点只覆盖场景画面中央约36%×35%（笔记本屏幕本身约占画面一半），要让真实场景映射可靠，标定范围需覆盖观看时的眼位。

```powershell
.\.venv\Scripts\python.exe -m eyetrack.cli --config configs/session_1796464512821.json --only-2d --run-name 新的眼数据目录
.\.venv\Scripts\python.exe scripts\detect_recorded_targets.py --recording UVC-dual-1796464512821 --output outputs\新的目标检测目录
.\.venv\Scripts\python.exe -m eyetrack.calibration --recording UVC-dual-1796464512821 --eye-results outputs\新的眼数据目录 --recovery outputs\新的目标检测目录 --output outputs\新的映射目录
# --start 为屏幕转出画面的时刻（相对首个场景帧的秒数）；换录制后按实际画面调整
.\.venv\Scripts\python.exe -m eyetrack.apply_calibration --recording UVC-dual-1796464512821 --eye-results outputs\新的眼数据目录 --mapping outputs\新的映射目录\mapping.json --output outputs\新的场景目录 --start 97.2 --trail 15 --video real_scene_overlay.mp4
.\.venv\Scripts\python.exe scripts\verify_mapped_session.py --recording UVC-dual-1796464512821 --eye-results outputs\新的眼数据目录 --recovery outputs\新的目标检测目录 --mapped outputs\新的映射目录 --scene outputs\新的场景目录
```

`apply_calibration`不重新拟合：支持域内的样本画黄色实线圆，范围外但仍在画面内的画橙色虚线圆，检测无效或出画不画点，不插值。`--trail`只把过去的估计画成渐隐线，属于显示，不是平滑。`gaze_samples.csv`的`model_spread_px`是所选模型与其他候选模型预测位置的最大两两距离，反映对模型选择的依赖程度，不是精度。当前渲染版式为场景在上、信息栏在下（1280×844），画面不被遮挡。

## 新会话真实标定映射（1796441282847）

- [推荐：保守八点映射叠加视频](outputs/session-1796441282847-mapped-stable/calibrated_scene_overlay.mp4)
- [结果说明、独立验证及限制](outputs/session-1796441282847-mapped-stable/结果说明.md)
- [全部眼帧映射表](outputs/session-1796441282847-mapped-stable/gaze_samples.csv)
- [目标与预测对照图](outputs/session-1796441282847-mapped-stable/validation_plot.png)

本会话完整处理11681眼帧和2843场景帧，从实际场景恢复19段目标。排除不稳定的C3标定点，使用另外8点及训练侧交叉验证选择仿射映射；四个独立验证点未参加拟合。不是此前的猜测方向投影，也不是经过多人/角度真值验证的研究级系统。像素误差与局限请阅读结果说明。

```powershell
.\.venv\Scripts\python.exe -m eyetrack.cli --config configs/session_1796441282847.json --only-2d --run-name 新眼动输出目录
# 目标检测、映射与核验均需显式给出会话输入；必须使用不存在的输出目录
.\.venv\Scripts\python.exe scripts\detect_recorded_targets.py --recording UVC-dual-1796441282847 --output outputs\新目标检测目录
.\.venv\Scripts\python.exe -m eyetrack.calibration --recording UVC-dual-1796441282847 --eye-results outputs\新眼动输出目录 --recovery outputs\新目标检测目录 --output outputs\新映射输出目录
```

该会话的视频由早期版式生成（1280×720，信息叠加在画面上）。

## 标定迁移到新片段（1796457594699）

- [迁移叠加视频](outputs/session-1796457594699-mapped/transferred_calibration_overlay.mp4)
- [结果与范围限制](outputs/session-1796457594699-mapped/结果说明.md)
- [新眼样本与旧标定支持域对照](outputs/session-1796457594699-mapped/calibration_support_comparison.png)

已使用原八点仿射模型处理1661眼帧与403场景帧，用户确认佩戴未调整。新片段大部分眼位置超出旧标定覆盖，403预览帧中250帧投影出画，因此不能称为新片段校准成功。黄色为支持域内估计，橙色虚线为外推，检测无效/出画不显示点。该视频同为早期版式（1280×720）。参数化入口：`python -m eyetrack.apply_calibration --recording <目录> --eye-results <结果目录> --mapping <mapping.json> --output <新目录>`。

## 早期眼球建模结果

- [三维模型视频（推荐先看）](outputs/eye3d-f320-final/preview/model_preview.mp4)
- [二维瞳孔椭圆叠加](outputs/eye3d-f320-final/preview/pupil_overlay.mp4)
- [三维几何静态概览](outputs/eye3d-f320-final/preview/model_geometry_3d.png)
- [逐帧数据](outputs/eye3d-f320-final/samples.csv)
- [本轮结果说明](outputs/eye3d-f320-final/RESULTS.md)
- [假设焦距敏感性](outputs/focal_sensitivity.png)

## 未标定的场景方向Demo

[场景方向叠加视频](outputs/scene-direction-demo/scene_direction_demo.mp4)根据现有三维方向示意点位，视频全程标注未标定。取所有通过检查的方向的中位值为画面中心，假设水平视场90°及近似一致的图像轴方向；不使用目标标签、不拟合真实注视位置、不考虑目标深度。无效三维结果不画点，越界不钳制到画面边缘。眼与场景按同域主机接收时间最近邻关联，记录差值，不声称曝光同步。

```powershell
.\.venv\Scripts\python.exe -m eyetrack.scene_demo --output outputs\another-scene-demo --assumed-hfov 90
```

该视频为1280×720、30 fps的固定帧率展示；按输出时间选择最近场景帧，必要重复，关联记录见对应目录的frame_associations.csv。配置、输入哈希与假设见settings.json。待标定录制完成后，用真实映射替换假设投影。

## 环境与运行

已在Windows x64、Python 3.10.11验证：NumPy 1.26.4、OpenCV 4.10.0.84、pupil-detectors 2.0.2、pye3d 0.3.2。仅安装普通版OpenCV，不同时装headless版。

```powershell
# 工作目录：D:\eyetrack-wearable
uv sync --extra dev --locked
.\.venv\Scripts\python.exe -m pytest -q
# 短片段烟测，输出到新的run目录
.\.venv\Scripts\python.exe -m eyetrack.cli --max-frames 1200 --run-name my-smoke
# 全量处理；省略run-name时自动生成新目录
.\.venv\Scripts\python.exe -m eyetrack.cli
# 不生成视频，只测数据
.\.venv\Scripts\python.exe -m eyetrack.cli --no-preview --focal 240
```

`uv.lock`记录镜像来源与包哈希。当前使用的镜像为阿里云PyPI镜像；清华镜像在本机返回403。所有新结果以独立目录保存，同名run会报错，不覆盖既有运行。未依赖系统pip。

配置见 `configs/eye_experiment.json`。`--focal`参数以像素为单位，不是毫米。240/320/400 px是探索假设，不是镜头测量结果。不要通过哪个参数让动画最好看来选择真实内参。

## 数据和时间约定

输入CSV为 `frame,offset_bytes,size_bytes,host_batch_us,camera_pts_ticks`。按字节索引解码原始320×240 JPEG，不改变算法输入分辨率。

- `timestamp_s`：`(host_batch_us-first_host_batch_us)/1e6`，手机接收时间，不是曝光时间。
- `camera_pts_ticks`：原样保留，未确认频率，不作为秒。
- 同一USB接收批次可能包含两个相同host时间。原始时间不修改；仅pye3d输入时间必要时递增1微秒，并另存 `model_input_timestamp_s`。这是求解器数值约定，不是时间精度。
- 预览按时间采样为30 fps，没有保留每个眼帧。出现较大缺口时不复制图像补帧，播放时间会压缩；科学分析必须读取逐帧时间表。
- 失败检测不沿用上帧点、不插值成有效观测。`failures.csv`还包括初始化、间隙后和其他未通过三维门控的记录，不能将其全部解释成坏帧或眨眼。

## 检测和三维状态

二维输出椭圆采用 `(x,y)`像素中心、两个完整轴长（不是半径）、OpenCV角度。原始图先可选7×7中值滤波，仅用于二维检测，原始帧仍保留。该预处理根据当前素材探索，不是跨被试最优算法。小于20 px的短轴被门控，可能排除真实小瞳孔；更换设备/光照后应重设。

三维适配沿用pye3d原生结果，并分开保存：

- `confidence_3d`：检测结果质量，非眼模型准确率。
- `model_confidence`：pye3d内部参数范围检查（通常为1或0.1），非连续标定精度。
- `sphere_*`、`circle_center_*`、`normal_*`：pye3d眼相机模型坐标。
- `model_yaw_deg=atan2(nx,-nz)`；`model_pitch_deg=atan2(ny,hypot(nx,nz))`，均为诊断角而非个体视觉轴角。
- 坐标保持pye3d投影约定：X向图像右、Y向图像下、Z从相机朝向眼睛；侧视预览为阅读便利把+Z画在上方。

`model_estimate`只表示满足当前的几何、二维/三维质量、内部模型范围和初始时间门控；**不表示稳定性已经独立验证**。5秒是初始化显示门槛，不是自动收敛证明。`post_gap_estimate`表示距离上次有效输入超过0.1秒后首次恢复；后续是否恢复稳定仍需查看图表。

pye3d依赖固定眼模型尺度先验，其折射修正可改变返回球半径。图上约10.4等数值是模型单位，不应当作实测眼球半径。所有绝对角度、深度、瞳孔毫米和视线准确度在无内参/真值条件下均未验证。

## 现场实时叠加：相机探测包

设备不在手边时，用`tools/uvc_probe/`里的探测脚本，请持有设备的一方在接好相机的Windows电脑上运行一次。`probe_uvc_cameras.py`会列出相机与USB连接方式、DirectShow报告的采集格式、每路相机单独打开时的实测（DSHOW与MSMF两种后端）、两路同时采集的结果，以及Media Foundation与DirectShow两种后端之间相机序号的对应关系。每个采集测试在独立的子进程里运行，报告每一步都写入文件，相机驱动崩溃只损失那一个测试并会被记录；默认不保存画面。`给对方的说明.md`是可以直接转交的操作说明，包括需要人工补记的信息。这个包本身只采集信息，不做叠加。摄像头本身的参数和Windows上的采集实测已有另一份资料：《智能眼镜双摄参数与实测数据汇总.docx》（2026年12月2日整理）。其中记录：场景相机是“HBVCAM Camera”（USB 0BDA:0567），眼相机是“USB Camera”（USB 0C45:6366），两路都是USB 2.0高速、总线供电、等时传输；用FFmpeg的DirectShow输入在同一台Windows电脑上两路同时录制60秒，场景1920×1080、MJPEG读回30.00帧/秒，眼320×240、MJPEG读回120.07帧/秒。该文档没有记录帧间隔抖动、重复帧、采集延迟，也没有说明用的是哪台电脑，没有用OpenCV打开过相机。探测脚本会按USB编号认出这两路相机。

## 主要文件

- `src/eyetrack/recording.py`：索引与读取审计。
- `src/eyetrack/detection.py`：成熟检测器适配和质量门控。
- `src/eyetrack/model3d.py`：按时序拟合、结果字段和状态。
- `src/eyetrack/cli.py`：批处理与可追溯输出。
- `src/eyetrack/diagnostics.py`：视频、模型示意和诊断曲线。
- `src/eyetrack/scene_targets.py`：从场景帧恢复屏幕平面与圆环目标。
- `src/eyetrack/mapping.py`：眼位到场景像素的模型与训练侧交叉验证。
- `src/eyetrack/calibration.py`：目标驻留配对、稳定窗口、拟合并验证映射。
- `src/eyetrack/apply_calibration.py`：把已保存的映射应用到录制或其一段时间范围，按支持域标记状态并渲染。
- `src/eyetrack/marker.py`：ArUco 码的生成与检测（亚像素中心）。
- `src/eyetrack/marker_calibration.py`：移动标记标定，`detect`逐帧识别，`fit`切分停留段、配对、拟合并验证，同时写出标定段的准确度报告；`accuracy`对已有映射单独重算准确度。
- `src/eyetrack/presentation.py`：三个中文展示预览，从已保存的结果渲染；含星瞳式的注视气泡（仅显示平滑）。
- `src/eyetrack/zh.py`：用Pillow在OpenCV画面上写中文。
- `tools/build_portable.py`：生成分发包 `dist\eyetrack-portable-<日期>.zip`，自带Python和依赖，解压即用。
- `tools/uvc_probe/probe_uvc_cameras.py`：独立的UVC相机探测脚本，不依赖本项目代码，在连接相机的Windows电脑上运行；说明在`tools/uvc_probe/给对方的说明.md`。
- `scripts/build_marker_card.py`：生成标定卡 PDF 和手机图片，并自检 PDF 上的码可识别。
- `scripts/check_marker_detector.py`：在真实场景帧上合成码，统计不同尺寸、倾斜、模糊下的识别率。
- `scripts/detect_recorded_targets.py`：对全部场景帧检测目标并切分驻留段。
- `scripts/verify_mapped_session.py`：核验视频、关联表与哈希，输出支持域对照图。
- `scripts/compare_detector.py`：固定抽样参数对照，不是准确率评测。
- `scripts/run_sensitivity.py`：用最终run相同二维观测回放240/400 px焦距。
- `scripts/summarize_results.py`：以共同有效帧比较方向。
- `scripts/render_results.py`：读取已保存结果重新渲染，不重拟合。

重渲染示例（输出路径必须不存在）：

```powershell
.\.venv\Scripts\python.exe scripts\render_results.py outputs\eye3d-f320-final --output outputs\new-preview
```

`outputs/baseline-f320`是早期默认检测基线；其模型门控较宽，不作为最终推荐输出。`outputs/eye3d-f320-final/preview`为校正显示布局后的推荐预览。数据均未通过人工真值精度评测。

## 下一步

1. 便携标定卡做过一次真实录制（1796533539296），但那次没有按卡片顺序走，也没有独立的检验阶段，准确度只能靠留一交叉验证（中位约37像素、最大约59像素）。下一步按卡片顺序再录一段（约23秒，每处停稳，卡片移出画面后再走检验位置），得到4个独立检验位置的偏差；要标定低处的眼位（低头看桌面），卡片位置需保证整个码在画面内。
2. 几十像素的偏差出在不同停留段之间，原因没有确定：可能是每处停留时眼睛落在黑方块内的位置不同、眼镜在录制中移位、或卡片距离变化带来的视差。之前“注视目标偏大、停留期间散布大”的推断与实测不符（停留期间90%的估计点落在半径8像素内）。下一步可以在同一段录制里把同一位置重复停留两三次、保持卡片距离不变，并在刚戴上和戴了几分钟后各标定一次，来区分这三种来源；给码中心加一个不影响识别的小点是否有帮助，也要这样验证。
3. 对比真实任务里的估计点与实际看过的物体；需要更严格的检验时，录制“看指定物体”的片段并记录物体。
4. 标注覆盖正常睁眼、半闭眼、离轴和反光的代表帧，评测误检与漏检；快速转头时当前检测会大量丢失，不要只对比检出率。
5. 补眼相机内参，验证模型参数敏感性和重佩戴影响；多距离使用需要验证视差，不能只扩大一个平面的回归范围。
6. 现场把注视实时叠加到大屏：本机实测，场景帧解码加瞳孔检测每帧约27毫秒，够用；但注视气泡用CPU画太慢（1280×720每帧31–78毫秒，超过30帧/秒的预算），要交给显卡画（浏览器WebGL，星瞳的气泡就是）。两路UVC相机在Windows上同时采集已由《智能眼镜双摄参数与实测数据汇总.docx》用FFmpeg验证过，这是目前唯一实测可行的采集方式；OpenCV、延迟和抖动还没有测，演示前在演示用的电脑上跑一次`tools/uvc_probe/`的探测脚本。

## 许可证注意

依赖并非统一许可。pupil-detectors和pye3d的旧发行元数据、当前源码与依赖可能存在不同条款。当前安装包仅用于本地研究原型；后续分发软件前应按锁定发行包检查许可证、NOTICE和第三方组件。参见项目可行性方案中的许可分析。未把依赖源码复制到本项目。

分发包（`tools/build_portable.py`）会把依赖原样带进去，所以2026-12-07按已安装的发行包核对过一遍，原文收集在包里的 `第三方软件许可\`：pye3d 0.3.2 的许可证文件写的是 “All Rights Reserved”，元数据同时标着 MIT 和专有软件；pupil-detectors 2.0.2 标的是 MIT，没有附原文；imageio-ffmpeg 自带的 ffmpeg（gyan.dev 的 essentials 构建 7.1）是 GPL 第 3 版；OpenCV、NumPy、Pillow、matplotlib 等是宽松许可。在自己单位内部的电脑上安装使用，一般不算对外分发；对外分发前要先确认 pye3d 和 ffmpeg 两项。
