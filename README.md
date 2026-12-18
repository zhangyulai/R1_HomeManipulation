# R1 Home Manipulation · 人形机器人家庭取送仿真

**Unitree R1 EDU · MuJoCo · Python · V6.0**

[V6 源码占比](#代码与数据)　**Python 98.6%** · HTML 1.2% · Shell 0.2%

[下载单次取送视频（1080p，3 分 24 秒）](https://github.com/zhangyulai/R1_HomeManipulation/releases/download/v6.0.0/v6_arrival.mp4) · [完整录像与实验数据](https://github.com/zhangyulai/R1_HomeManipulation/releases/tag/v6.0.0) · [一键下载](#下载实验数据)

> 帮我找一罐可乐，送到客厅茶几上。

R1 从空地图起步，边走边观察房间。找到可乐后，它根据目标位置选择手臂，用腕部相机修正夹爪的位置，夹起可乐并穿过有人走动的通道。到达客厅后，它在茶几上找到空位，放下可乐，撤回手臂，再次观察以确认送达。

[快速开始](#快速开始) · [切换住宅](#切换住宅) · [录制与回放](#录制与回放) · [实验结果](#实验结果) · [复核与测试](#复核与测试) · [常见问题](#常见问题)

![R1 在厨房用右手夹起可乐，左侧显示局部地图和点云，右侧显示头部与双腕视角](outputs/images/v6_arrival.png)

*开发任务 `610007` 的抓取画面。右侧从上到下是头部、左腕和右腕。左侧地图来自机器人在这次任务中获得的观测。*

项目研究双足行走、视觉定位和接触抓取如何协同工作。在同一开放式住宅模板的 10 个布局变体中，首轮独立取送成功 **96/100**。另有两次连续任务，各完成 20 趟。项目只在 MuJoCo 中运行，无需真机、ROS 2 或 Unitree SDK。

## 快速开始

### 只看演示

下载到本地后，用浏览器打开下列页面。查看住宅对照不需要安装 Python。视频和实验页面需要保留工程内的相对路径。

| 想看什么 | 打开什么 | 可以看到什么 |
| --- | --- | --- |
| 十个住宅布局 | [v6_layouts.html](v6_layouts.html) | 切换全屋、客厅和餐厅机位，放大图片，复制指定场景的启动命令 |
| 探索、抓取与地图 | [v6.html](v6.html) | 按章节看录像，在“盲测与地图”中切换户型、筛选失败记录、回看站位，旋转三维点云 |
| 两名行人和临时封路 | [拥堵时间轴](outputs/reports/v6_crowd_timeline.html) | 对照机器人持物、等待、恢复通行的时间 |
| 遮挡与物品换位 | [视觉证据](outputs/reports/v6_clutter.html) | 查看不同观察位置的相机画面与目标检测结果 |

如果只想核对数据，可先看[实验记录](PROGRESS.md)和[逐次结果表](outputs/reports/v6_trials.csv)。完整录像文件较大，若本地没有 MP4，仍可按下文运行新的仿真。

### 准备环境

> [!IMPORTANT]
> 当前版本校验工程的真实绝对路径，要求工作目录为 `/home/zyl/EmbodiedProjects/R1_HomeManipulation`。请在有权限的环境中将工程放到这个路径，或将工程目录挂载到容器内的同一路径。只修改 `PROJECT_ROOT` 或创建软链接无法完成迁移。请勿覆盖已有工程。

| 环境 | 使用要求 |
| --- | --- |
| 操作系统与解释器 | Ubuntu 22.04，Linux x86_64，`/usr/bin/python3` 为 CPython 3.10，包含 `venv` 模块 |
| 物理与推理 | MuJoCo 3.17.0、PyTorch 2.8.0 CPU 版。物理积分和检测推理在 CPU 上执行 |
| 图形 | 能创建 OpenGL / EGL 上下文的驱动。交互窗口还需要可用的图形桌面和 GLFW。离屏执行也会渲染传感器图像 |
| 录像与页面测试 | 录制、验片使用 FFmpeg、ffprobe、libx264 和 DejaVu 字体。自动化网页测试使用 Google Chrome |
| 依赖安装 | 首次安装需要联网访问 PyPI 和 PyTorch CPU 软件源。主环境与 MJLab 依赖分别由 [requirements.txt](requirements.txt) 和 [mjlab_requirements.txt](scripts/mjlab_requirements.txt) 锁定 |

首次从 GitHub 获取项目时，在目标目录尚未创建、父目录可写的情况下执行以下命令。已有本地工程可跳过克隆。

```bash
git clone https://github.com/zhangyulai/R1_HomeManipulation.git /home/zyl/EmbodiedProjects/R1_HomeManipulation
```

先确认已经取得 `assets/`、`configs/`、`checkpoints/` 以及任务清单。默认示例读取 [v6_development.json](outputs/reports/v6_development.json)，正式编号读取 [v6_plan.json](outputs/reports/v6_plan.json)。**请保留 `outputs/reports/` 中的任务输入。**

```bash
cd /home/zyl/EmbodiedProjects/R1_HomeManipulation
pwd -P
/usr/bin/python3 --version
bash scripts/setup.sh
bash scripts/run_v6.sh --smoke --refined
```

两个启动脚本会在找不到 `.venv/bin/python` 时自动调用安装脚本。安装脚本在工程内创建 `.venv`，单独安装 `.venv/mjlab` 的依赖，并检查版本。正常的离屏预览会输出 `Preview frames 2`。这一步只检查场景加载和渲染，完整取送还需要运行下一步。

### 第一次取送

有图形桌面时，推荐使用带调速功能的窗口。下面的命令会在“深窗书屋”中启动取送，完成后停在结果画面，按 `Esc` 退出。

```bash
bash scripts/run_v6_live.sh --case 610007 --refined --speed 4
```

无桌面环境中，可以跳过窗口和录像，直接运行相同的任务。

```bash
bash scripts/run_v6.sh --fast --case 610007 --refined \
  --request '帮我找一罐可乐，送到客厅茶几上'
```

在本项目的测试环境中，这条命令输出 `RESULT True None 204.32 []`。四项依次是整趟是否通过、失败原因、仿真秒数和首个环境碰撞记录。`204.32` 表示机器人经历的时间，实际等待时间取决于机器和运行模式。

### 选择运行模式

| 目的 | 在项目根目录执行 |
| --- | --- |
| 实时观察，尽量跟随仿真时钟 | `bash scripts/run_v6_live.sh --speed 1` |
| 尽快看完一趟 | `bash scripts/run_v6_live.sh --speed max --refined` |
| 无窗口，只看结果 | `bash scripts/run_v6.sh --fast --refined` |
| 保存观测与轨迹，稍后录制 | `bash scripts/run_v6.sh --capture --name take01` |
| 从执行到视频一次完成 | `bash scripts/run_v6.sh --record --name take02` |

`scripts/run_v6.sh` 也保留了原来的 `--live` 入口。`--live`、`--fast`、`--smoke`、`--capture` 和 `--record` 互斥。调速参数和下表中的倍速快捷键适用于 `scripts/run_v6_live.sh`。

### 窗口操作

| 按键或参数 | 作用 |
| --- | --- |
| `+` / `-` | 逐档加速或减速 |
| `R` / `M` | 回到 1 倍速 / 取消主动限速 |
| `Space` / `Esc` | 暂停或继续 / 退出窗口 |
| `6` / `7` / `8` | 头部 / 左腕 / 右腕相机 |
| `F` / `H` | 恢复跟随视角 / 开关状态文字 |
| 左键拖动、右键拖动、滚轮 | 旋转、平移、缩放 |
| `--speed` | 可选 `0.5`、`1`、`2`、`4`、`8`、`max`，默认 `4` |
| `--fps 30` | 限制显示刷新率，范围 10 到 60。物理积分仍为 500 Hz |
| `--exit-on-success` | 任务成功后自动关闭窗口 |

窗口中 `target` 是目标倍速，`actual` 是近期实测倍速。在配有 GeForce RTX 4060 Laptop GPU 的测试机上，默认任务使用隐藏窗口计时，4 倍速用时约 54 秒，`max` 用时约 42 秒。两次都执行了 102,160 个物理步。这是本机观测，其他机器的渲染和推理耗时会不同。

## 切换住宅

不传 `--case` 时，两个入口都选 `610007`。想看不同户型，可以先对照下面三张由 MuJoCo 渲染的初始俯视图，再切换编号。

| 深窗书屋 · `610007` | 横厅小筑 · `610013` | 窄面长厅 · `610050` |
| :---: | :---: | :---: |
| ![深窗书屋俯视图](outputs/images/v6_layout_610007.webp) | ![横厅小筑俯视图](outputs/images/v6_layout_610013.webp) | ![窄面长厅俯视图](outputs/images/v6_layout_610050.webp) |

外墙凹进、玄关开口、书房进深、沙发朝向和餐桌位置会变化。十个布局共用家具资源、开放式主通道和相似的功能分区。控制器也利用了工作台长边和横向人流等结构信息。这里的成功率适用于这组住宅，尚不能推断在独立厨房、多间卧室或任意陌生住宅中的表现。

| 户型 | 开发示例 | 户型 | 开发示例 |
| --- | --- | --- | --- |
| 深窗书屋 | `610007` | 窄面长厅 | `610050` |
| 横厅小筑 | `610013` | 错层窗湾 | `610064` |
| 西侧内院 | `610020` | 东南转厅 | `610070` |
| 折角客厅 | `610034` | 横向书廊 | `610080` |
| 双凹玄关 | `610043` | 收进式书房 | `610090` |

上表选择的都是可乐任务，便于比较布局。`610000–610099` 是开发任务，`600000–600099` 是首轮评测任务。每组每十个连续编号对应同一户型，编号还决定起点、朝向、物品和扰动条件。两组使用不同的采样种子。

```bash
# 换到窄面长厅，取消预览限速
bash scripts/run_v6_live.sh --case 610050 --speed max --refined

# 指定苹果，由控制器选择手臂
bash scripts/run_v6_live.sh --case 610013 --arm auto --refined \
  --request '帮我找苹果，送到客厅茶几上'
```

- `--request` 使用[有限关键词解析](v6/cli.py)，支持可乐、杯子、水瓶、纸盒和苹果。一次指定一件物品，目标为客厅桌面。省略时使用任务预设。
- `--arm auto` 允许控制器选择手臂。`left` 和 `right` 会限制可达性搜索，指定的手臂可能无法完成某个姿态下的抓取。
- `--refined` 开启根据已知失败调整的绕行、放置和腕部修正策略。复现首轮条件时应省略该开关，保留原始物品和自动选臂。

## 机器人如何完成取送

R1 EDU 使用自由浮动基座，双脚与地面接触。机身 26 个驱动关节包括双腿 12 轴、腰部 2 轴、双臂 10 轴和头部 2 轴。两只 Dex1-1 平行夹爪再增加 4 个滑动关节，共 30 个执行器。

| 环节 | 实际做法 | 代码入口 |
| --- | --- | --- |
| 感知 | 头部与对称安装的双腕相机提供 960 × 540 RGB-D。利用轻量 YOLO、颜色、几何拟合和已知尺寸估计物品类别与位置 | [相机](vision/camera.py) · [检测器](vision/yolo.py) · [场景感知](field/perception.py) |
| 定位与建图 | 融合模拟 IMU、编码器和足底支撑信息。将深度像素反投影为空间点，维护局部地图和语义地标 | [里程计](field/localization.py) · [地图优化](v6/core/mapping/slam.py) |
| 探索与通行 | 根据观测寻找工作区，在 7 cm 栅格上规划路线，评估站位和身体扫过的空间。持物穿行时根据移动障碍决定等待或继续 | [任务导航](v6/navigator.py) · [路径规划](v6/core/mapping/navigation.py) |
| 手臂与抓取 | 每臂 5 自由度，阻尼最小二乘 IK 优先满足三维位置与两项姿态约束。靠近目标时，所选腕部以 10 Hz 提供视觉修正，IK 以 50 Hz 更新 | [手臂 IK](controllers/arm_ik.py) · [腕部视觉](v6/core/perception/wrist.py) |
| 行走与接触 | 模型控制器结合腿部残差策略维持步态。每 2 ms 更新电机控制与接触积分，物品依靠夹指接触和摩擦被搬运 | [全身控制](controllers/whole_body.py) · [步态残差](training/policy.py) · [夹爪](controllers/gripper.py) |
| 放置与确认 | 再次观测目标桌面，选择可放置区域，下降、卸力、松爪、撤臂，检查目标物和最终站立状态 | [任务流程](field/mission.py) · [评分条件](v6/core/mapping/benchmark.py) |

**传感器与仿真状态的边界。** 感知入口会去掉相机的仿真世界外参，再通过里程计与关节状态重建观测坐标。底层动力学控制、接触检查和独立评分会读取 MuJoCo 状态。网页上的全屋对齐地图用于事后复核，首轮取送从空地图开始。

## 录制与回放

| 完整数据中的视频路径 | 时长 | 内容 |
| --- | ---: | --- |
| `outputs/videos/v6_arrival.mp4` | 03:24 | `610007` 单次取可乐。右臂持物 6.71 m，放置误差 2.94 mm |
| `outputs/videos/v6_relay.mp4` | 39:38 | 在已建图住宅 `8510` 连续完成 20 趟取送。显示任务进度、夹指力和桌面接触 |

![连续取送中的夹持状态、任务进度及三路相机](outputs/images/v6_relay.png)

两段 MP4 都按 **1920 × 1080、30 FPS、1 倍仿真时间**导出。仿真先记录 500 Hz 电机指令和 50 Hz 状态，再按视频时间戳插值重绘。机器人在任务中的等待会保留，计算机处理视觉和编码花费的额外时间不会拉长视频。

右下角三路画面按每帧关节姿态渲染。控制器只在需要时取样。以[可乐任务核验](outputs/reports/v6_arrival_audit.json)为例，控制使用了 60 帧头部图像和 11 帧右腕图像，左腕画面仅供观看。

### 录制一次新任务

```bash
# 先执行取送，保存成功轨迹、控制流和传感器数据
bash scripts/run_v6.sh --case 610007 --refined --capture --name my_can

# 按名称复核，再生成 MP4
bash scripts/run_v6.sh audit my_can
bash scripts/run_v6.sh film my_can
```

也可用 `bash scripts/run_v6.sh --record --refined --name my_take` 一次完成执行和录制。直接运行 `bash scripts/run_v6.sh` 也会录制，使用时间戳命名。单次任务名称以小写字母开头，最多 33 个字符，可包含小写字母、数字和下划线。再次采集时换一个未使用的名称。

| 位置 | 以 `my_can` 为例 |
| --- | --- |
| `outputs/reports/` | `v6_my_can.json` 保存任务结果，`v6_my_can_audit.json` 保存复核，`v6_my_can_video.json` 保存视频信息 |
| `outputs/maps/v6_my_can/` | `map.npz`、`places.json`、`slam.npz` |
| `outputs/sensors/` | `v6_my_can.npz` 保存控制器用到的传感器观测 |
| `outputs/traces/` | `v6_my_can.npz` 保存轨迹，`v6_my_can_controls.npy` 保存逐步电机指令 |
| `outputs/videos/` 和 `outputs/images/` | `v6_my_can.mp4` 与 `v6_my_can.png` |

### 连续执行 20 趟

连续任务只初始化一次。控制器按照[预先生成的物品顺序](outputs/reports/v6_relay_plan.json)送出物品，再反向取回。`relay` 从已建图住宅出发，`newrelay` 在另一套外墙布局中从空地图出发。两者均为独立的长时间仿真实验。

```bash
# 二选一，任务名称需未使用
bash scripts/run_v6.sh relay --name run01
bash scripts/run_v6.sh newrelay --name run02
```

省略 `--name` 会自动命名。连续任务的名称最多 17 个字符，以小写字母开头，后续只允许小写字母和数字。请为控制流和轨迹预留足够磁盘空间。上述命令运行物理仿真，不会自动导出长视频。

## 实验结果

### 首轮独立取送

评测预先固定了 10 个布局，每个布局 10 个任务。机器人在可通行区域的不同位置和朝向起步。每次任务从空地图开始，途中有一名移动行人。五类物品各出现 20 次，其中 20 个任务预设首次空抓，用于检验恢复能力。

<!-- v6:results:start -->

| 首轮指标 | 结果 | 统计口径 |
| --- | ---: | --- |
| 整趟送达 | **96/100** | 每个预先固定的任务计一次，保留失败 |
| 视觉确认 | 98/100 | 观察到的目标类别与指令一致 |
| 首次空抓后的送达 | 20/20 | 预设空抓的任务子集，已计入首轮 |
| 平均放置误差 | 1.09 mm | 仅统计成功任务 |
| 碰撞与失稳 | 1 趟环境碰撞 | 人机接触 0 步，跌倒 0 次，掉落 0 次 |
| 可达地面召回率 | 最低 99.936% | 独立扫描 10 户，逐户计算 |

<!-- v6:results:end -->

| 目标 | 可乐 | 杯子 | 水瓶 | 纸盒 | 苹果 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首轮送达 | 17/20 | 19/20 | 20/20 | 20/20 | 20/20 |

**送达判定**要求识别指定物品、完成抓取和带载通行、放置误差小于 30 mm、释放后再次目视确认并站稳。评分还检查碰撞、跌倒、掉落、腕部反馈和行人接触。成功的 96 趟中，左手完成 51 趟，右手完成 45 趟。

**独立建图**另行运行。以 7 cm 栅格中的可达地面为分母，统计机器人实际标记为可通行的格子。该指标衡量地面覆盖，不能用来推断物体识别准确率。十次扫描生成的地图未用于首轮取送。

[评测协议](outputs/reports/v6_protocol.json) · [原始汇总](outputs/reports/v6_results.json) · [逐次明细 CSV](outputs/reports/v6_trials.csv) · [各户型结果](PROGRESS.md)

### 失败案例与复测

| 首轮任务 | 失败位置 | `--refined` 的调整 |
| --- | --- | --- |
| [600015](outputs/reports/v6_trial_600015.json)、[600079](outputs/reports/v6_trial_600079.json) | 探索时找不到安全的过渡站位 | 从已观察到的通道端点外短距离绕行，再扫描和规划 |
| [600044](outputs/reports/v6_trial_600044.json) | 放置后撤臂时指垫擦碰桌面 | 选择放置区域时为撤臂保留更多空间 |
| [600089](outputs/reports/v6_trial_600089.json) | 闭爪前腕部测量与末端位置仍有偏差 | 将水平残差分次反馈给 IK，保留闭爪误差门槛 |

四个失败任务在同条件复测中均送达。其中 [600089 的复测](outputs/reports/v6_retest_600089.json)仍记录了 3 个手指支撑异常采样。修正使用了已知失败信息，四次复测不替换首轮结果。当前数据不足以估计改进版在新任务上的总体成功率。

### 连续任务与专项测试

| 实验 | 结果 | 条件与原始证据 |
| --- | ---: | --- |
| 已建图住宅，连续取送 | 20/20 | [2,377.60 秒，一次初始化](outputs/reports/v6_relay_repeat_verify.json) |
| 新住宅，空地图连续取送 | 20/20 | [2,349.36 秒，一次初始化](outputs/reports/v6_newrelay_main_verify.json) |
| 双行人与临时封路 | 20/20 | [五个已知布局，单独计分](outputs/reports/v6_crowd_verify.json) |
| 遮挡与物品换位 | 4/4 | [每次重置场景，保留跨次观测记忆](outputs/reports/v6_clutter_verify.json) |

连续任务的每一行代表一次完整运行。已建图组第一次执行在第 19 趟后中断，保留了[中断记录](outputs/reports/v6_relay_interrupted.json)和[控制流前缀比对](outputs/reports/v6_relay_prefix.json)。表中成绩与长视频来自重新开始后完整执行的 20 趟。另一次持续封路对照中，机器人持物等待 27.84 秒后超时，未完成送达。

## 复核与测试

以下命令按用途分组。`inspect` 核对现有记录，不会重新运行 100 次取送。`campaign` 按原清单补齐缺失的任务，并保留已存在的结果。电机回放和逐帧验片需要完整数据，耗时更长。

```bash
# 检查首轮记录、地图和事后复测
bash scripts/run_v6.sh inspect
bash scripts/run_v6.sh retest --check

# 在原始失败条件与修正策略之间做对照
bash scripts/run_v6.sh --case 600089 --fast
bash scripts/run_v6.sh --case 600089 --fast --refined
```

`600089` 是已知失败案例。未启用 `--refined` 的对照命令可能以 `incomplete run` 退出，这个结果本身就是复现实验的一部分。

<details>
<summary>完整数据复核命令</summary>

```bash
# 重放单次任务和连续任务
bash scripts/run_v6.sh audit arrival
bash scripts/run_v6.sh relay_verify --name repeat
bash scripts/run_v6.sh newrelay_verify --name main

# 复核专项测试与录像
bash scripts/run_v6.sh crowd_verify --check
bash scripts/run_v6.sh clutter_verify --check
bash scripts/run_v6.sh test_page
bash scripts/run_v6.sh verify --decode
```

[综合核验记录](outputs/reports/v6_verify.json)关联了报告、视频帧时间戳和文件摘要。`verify --decode` 会解码两段视频并检查时间连续性。完整核验还需要中断时留下的 `outputs/traces/v6_relay_main.ctrl.part`，请保留该文件。

</details>

<details>
<summary>窗口、相机与夹爪开发测试</summary>

```bash
(
  source ./runtime.env
  python -m unittest discover -s tests -p 'test_live_speed.py' -v
  python -m v6.pinch_scan
)
```

窗口测试检查倍速控制、暂停、传感器延迟和三路相机渲染。没有图形桌面时，桌面测试会跳过。夹爪诊断使用 40 个各 0.6 秒的局部闭合片段，不计入完整取送成功率。

</details>

## 代码与数据

首页的源码占比按 V6 项目文件的字节数计算，排除第三方依赖和 4 个自动生成的 HTML 展示页。统计范围包括 284 个 Python 文件、手写的 `v6/viewer.html` 和 5 个 Shell 脚本，共 1,818,975 字节。

| 路径 | 用途 |
| --- | --- |
| [scripts/run_v6.sh](scripts/run_v6.sh) · [scripts/run_v6_live.sh](scripts/run_v6_live.sh) | 任务、录制、核验入口与独立的倍速窗口 |
| [v6/house.py](v6/house.py) · [v6/reset.py](v6/reset.py) | 生成住宅布局，筛选可行的起点和朝向 |
| [v6/trial.py](v6/trial.py) · [v6/retest.py](v6/retest.py) | 组装单次任务，按需启用复测控制器 |
| [v6/relay.py](v6/relay.py) · [v6/newrelay.py](v6/newrelay.py) | 已建图与首次到访的连续任务 |
| [v6/capture.py](v6/capture.py) · [v6/film.py](v6/film.py) · [v6/marathon.py](v6/marathon.py) | 采集、单次重绘与长视频导出 |
| `assets/`、`simulation/`、`configs/` | 机器人 MJCF、家具与材质、场景构建和控制参数 |
| `vision/`、`field/`、`autonomy/`、`v6/core/` | 视觉、定位、语义地图、路径规划和共用模块 |
| `controllers/`、`manipulation/`、`whole_table/` | 全身控制、抓取动作与桌面操作 |
| `training/`、`checkpoints/` | 训练代码及部署权重。步态使用 `leg_policy.npz`，检测使用 `tabletop_yolo.pt` |

演示可直接加载已有权重。想了解训练过程，可阅读[腿部残差 PPO 记录](outputs/reports/training.md)、[合成图像训练脚本](training/tabletop_yolo.py)与[检测器训练记录](outputs/reports/yolo.json)。继续训练可能更新权重，建议使用独立副本并保留原始实验数据。

部分原始报告保留了历史模块名以核对哈希。对应的代码与输入位于 `v6/core/` 和 `assets/v6/`，见[路径映射](scripts/layout.py)及[文件清单](v6/manifest.json)。

### 下载实验数据

主分支已包含运行新任务所需的机器人模型、住宅资源、权重、任务输入和报告。复核原始记录或观看录像时，请在仓库根目录使用 Python 3.10 或更高版本运行[下载脚本](scripts/fetch_v6_data.py)。它仅使用标准库，可以在安装仿真环境之前运行。

```bash
# 按需选择一条下载命令
python3 scripts/fetch_v6_data.py --arrival    # 仅下载约 185 MB 的单次取送 MP4
python3 scripts/fetch_v6_data.py --videos     # 单次与连续 20 趟的两段 MP4
python3 scripts/fetch_v6_data.py --evidence   # 电机轨迹、传感器数据和中断记录
python3 scripts/fetch_v6_data.py --all        # 以上全部，共 39 个文件

# 完整下载后离线复核
python3 scripts/fetch_v6_data.py --check
```

[GitHub Release v6.0.0](https://github.com/zhangyulai/R1_HomeManipulation/releases/tag/v6.0.0) 中的长视频和实验归档按顺序分卷。完整下载约 4.56 GB，建议预留 10 GB 空间供下载与合并使用。脚本会根据[数据清单](release-data.json)校验分卷和还原文件的大小与 SHA-256，将结果放回原始目录。网络中断时可重试同一命令，已完成的分卷可以复用。遇到同名且校验不符的本地文件时，脚本会停止并保留原文件。

### 数据分发

- **运行新任务**需要工程源码、模型、资产、权重、对应的任务 JSON 和依赖环境。已有 MP4 不参与控制。
- **浏览演示**需要保留网页、图片、报告和视频之间的相对路径。只有观看包时可打开 `v6.html`，不包含可运行的 Python 环境。
- **复核原始实验**需要匹配版本的 `outputs/` 下的 `reports/`、`maps/`、`traces/`、`sensors/`、`videos/` 和 `images/`。大文件单独分发时，下载后放回工程内相应的 `outputs/` 子目录。
- **维护说明**在 `README.md` 中直接编辑正文。`bash scripts/run_v6.sh report` 只刷新本文标记内的指标表，并重新生成 `PROGRESS.md`。已发布版本按文件摘要核验，修改文档或源码后需要重新核验发布版本。

## 常见问题

| 现象 | 排查方式 |
| --- | --- |
| 反复启动都是同一个房间 | 默认编号固定为 `610007`。用 `--case 610013` 切换户型。长视频中的 20 趟始终在同一套住宅内执行 |
| `Wrong project root` 或 `Unexpected working directory` | 运行 `pwd -P`，核对真实目录和[路径保护](scripts/safety.py)。检查工程是否通过链接指向别处 |
| 缺少依赖或无法导入 MJLab | 在工程根目录重新执行 `bash scripts/setup.sh`。直接调用 Python 模块前，先在子 shell 中加载 `source ./runtime.env` |
| `Failed to make the EGL context current` 或旧窗口退出异常 | 先运行 `bash scripts/run_v6.sh --smoke`。若离屏正常，改用 `scripts/run_v6_live.sh`，它让窗口与 RGB-D 共用图形上下文。若离屏也失败，检查显卡驱动及 EGL 是否可用 |
| 实时窗口比视频慢 | 在线任务需要等待视觉、规划和物理计算。使用 `--speed max` 或降低 `--fps`。原速视频只按仿真时钟推进 |
| 找不到地图、录像或校验文件 | 检查数据目录和报告版本。只下载源码时不能完整复核原始录像和电机轨迹 |
| `choose a new name` | 原名称已有关联的报告或传感器文件。重新采集时使用新的 `--name`，只需导出视频时使用 `film` 加已有名称 |

## 资源与许可

- [机器人模型来源与改动](outputs/reports/robot_sources.md)记录 Unitree R1、Dex1-1、双腕相机安装和物理参数。上游许可见 [Unitree ROS](third_party/unitree_ros/LICENSE) 与 [SONIC](third_party/sonic/LICENSE)。
- [住宅资产来源](outputs/reports/home_sources.md)、[家具清单](assets/furniture/library.json)和[材质署名](assets/furniture/nerv_textures_house3_ATTRIBUTION.md)记录了家具、厨房部件及纹理的出处。
- [训练与控制参考](outputs/reports/training_sources.md)列出步态控制和训练相关资源。

本仓库尚未声明项目自有代码的统一许可证。第三方代码、模型和素材各自保留原许可与署名要求。
