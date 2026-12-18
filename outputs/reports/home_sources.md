# V6 住宅资产来源与署名

V6 的住宅由 [house.py](../../v6/house.py) 生成，所需网格与材质保留在项目内。

## 上游实查与使用范围

| 来源和版本 | 查看及复用 | 许可 |
|---|---|---|
| [Yanshi-Robotics/nerv-assets](https://github.com/Yanshi-Robotics/nerv-assets/tree/cb90a9398b30c5750b50e0f715b925f75cad3355) | apt、house、scenes/apt/layout.py、interactivity.py、decor、tools/make_house.py、check_scene.py、walkthrough.py 和 docs/interactions。实际下载、转换、标定、分解、构建并运行检查 | 源码 MIT，Jeff Liu；第三方素材另列 |
| [Stanford-TML/homebody](https://github.com/Stanford-TML/homebody/tree/d7eb20834024f0fdbf2b8357fb55e8bbd01610cf) | 检查 assets/real2sim/src_kitchen 的 scene、physics、semantics、task_scene，以及 src/homebody/skills、导航辅助、搬运与 tools/check_manipulation.py。参考将场景物理、任务语义和技能评估分离的做法。未载入其 G1 策略、厨房网格或在线模型服务 | 源码 Apache-2.0，第三方素材见其 THIRD_PARTY_NOTICES |
| [RoboCasa](https://github.com/robocasa/robocasa/tree/8471065f52d088a0070d310c0d6ed599d099089e) | 检查厨房布局和资源下载脚本。经 NERV 从 NVIDIA 公共镜像按类获取厨房电器 | 源码 MIT，资源许可单列 |

源代码均在 third_party 下按需检出。原版 NERV 构建输出的 Go2 与 G1 仅供上游检查与提取电器树，R1 任务未包含其机器人。

## 资产与署名

- [NVIDIA PhysicalAI Robotics Manipulation Objects Kitchen MJCF](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF) 的 fixtures_lightwheel，RoboCasa / Lightwheel，按上游声明为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。取 Refrigerator031、RangeHood002、Sink001、Stove001 共 28 个零件。经 NERV 转换为 OBJ，调整坐标、分组、材质、图集分辨率和摆放。交互扩展保留原始碰撞、关节与限位，采用本住宅的纹理路径及渲染分组。
- [Poly Haven 木地板](https://polyhaven.com/a/wooden_floor_01) 由 Charlotte Baglioni 扫描，Rico Cilliers 处理，CC0。原始 2K 图留在 assets/textures/wooden_floor_01.jpg。对木纹分片、错缝、调整色调并叠加环境遮蔽。天空来自 Poly Haven 的 kloofendal_48d_partly_cloudy_puresky，经 NERV 切为六面。窗外楼体使用其立面贴图。
- 家具、盆栽、灯具及花瓶用 Poly Haven 的 CC0 模型。保留来源、作者、模型 ID、标定尺寸和每份 OBJ 的摘要于 [library.json](../../assets/furniture/library.json)。餐椅减面后的 UV 有拉伸，改用棕色皮革材质。发财树资源原包含四株，选用一株的两组网格。原版完整[家具名录](../../assets/furniture/nerv_decor_ATTRIBUTION.md)还列有未使用的床及床头柜，实际清单以 library.json 为准。
- 上游 [MIT 文本](../../assets/furniture/nerv_LICENSE)、[窗景署名](../../assets/furniture/nerv_textures_house3_ATTRIBUTION.md)、[ambientCG 材质锁文件](../../assets/furniture/nerv_textures_house3_materials.lock.json)保存在项目内。墙灰、织物、深橡木、大理石等材质来自该 CC0 纹理集，按需转换分辨率。

## 实际处理与复现

首次准备在 third_party/nerv-assets 下运行 python -m decor.fetch --only dining_chair。另 13 份 Poly Haven 模型调用相同模块的 fetch_one 并按键合并锁文件。书房方案未下载 Objaverse 卧室两件。随后依次运行以下上游命令。

```bash
python -m decor.robocasa
python -m decor.calibrate
python -m decor.hulls
python tools/make_house.py --scene apt
python tools/check_scene.py --scene apt
```

上游标定 59 份网格，最大发现 3.3 cm 的 plant_a 来源尺寸偏差。首次检查发现稀疏检出缺 pale_oak、limestone、linen 和其他时段天空盒，已从相同提交补齐并按 Git blob 摘要核对。复测通过全部 29 项。见项目日志 logs/nerv_fetch.log、nerv_parallel.log、nerv_robocasa.log、nerv_calibrate.log、nerv_hulls.log、nerv_build.log、nerv_check.log 和 nerv_check2.log。这些检查针对上游 apt。R1 场景由独立验证脚本检查。

常规渲染 geomgroup 为 1 1 1 0 1 1。组 3 隐藏碰撞体，组 4 控制顶棚，组 5 控制远景。所有正式图像使用 MuJoCo 原生渲染器。当前版本没有 3DGS 或离线路径追踪。
