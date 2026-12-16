# 检测模型

这一页说明目标检测用的模型文件。**模型文件不放进 git 仓库**（见 `.gitignore`），每台电脑上放一份在这里：

```
models\yolo11n.onnx
```

缺这个文件时，离线分析会跳过目标检测并在运行记录里说明，指标和视频照常出。

## 这是什么

| 项 | 值 |
|---|---|
| 模型 | Ultralytics **YOLO11n**，目标检测，COCO 的 80 类 |
| 文件 | `yolo11n.onnx`，静态输入 640×640，输出 `(1, 84, 8400)` |
| 大小 | 约 10.7 MB |
| 许可 | **AGPL-3.0**（Ultralytics YOLO11 的权重和导出物都按 AGPL-3.0 提供）。对外分发整套程序时要遵守它的条款（提供源码，或向 Ultralytics 购买商业授权） |
| 用它的方式 | 项目自带 OpenCV 的 DNN 模块直接推理，不需要安装 Ultralytics |
| 输入 | 640×640 的 **RGB 图，像素值除以 255 变成 0–1**（和 Ultralytics 自己的推理一样）。**导出的 ONNX 里没有除以 255 这一步，要自己在喂图之前做。** 漏了这一步，网络会把桌面上的东西几乎都认成 cell phone，置信度还接近 1（2026-12-16 之前的结果就是这样错的） |

当前文件的 SHA-256：

```
cf61415c169e9fe01aeef3a3808f7da82a69d5dbe2b581664e4dc31829368b65
```

## 怎么得到这份文件

两个办法，二选一：

**办法一（推荐）：用官方权重现导出一次。** 在装了 Python 3.10+ 的电脑上：

```
python -m venv 一个临时环境
临时环境\Scripts\python.exe -m pip install ultralytics
临时环境\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolo11n.pt').export(format='onnx', imgsz=640, opset=13, dynamic=False)"
```

导出会先从 GitHub 下载官方权重 `yolo11n.pt`，然后在当前目录写出 `yolo11n.onnx`，把它移到 `models\` 里。

**注意**：不要直接下载 Ultralytics 发布页上的现成 `yolo11n.onnx`——那份是按动态形状导出的，本项目用的 OpenCV 4.10 读不进去（Concat 节点报错）。要按上面 `dynamic=False` 的参数自己导出。

**办法二：从已有这份文件的同事那里拷一份**，核对上面的 SHA-256。

## 换模型

`python -m eyetrack.objects detect --model 路径` 可以指定别的 YOLO11 导出物（比如 `yolo11s.onnx`，更大更准更慢）。控制台的离线流程固定用 `models\yolo11n.onnx`。
