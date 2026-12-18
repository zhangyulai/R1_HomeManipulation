# R1 EDU 机器人和夹持模型

在项目根目录加载 `source ./runtime.env`。执行 `python -m scripts.build_robot` 生成模型并校验，与现有输出不一致时保留原文件并报错。增加 `--references` 可下载用于比对的 LeRobot 资料。构建脚本仅从固定版本补齐缺少的源文件，逐项核对 [SHA-256 清单](../../assets/robots/source_hashes.json)。

## 上游资源和改动

* [Unitree ROS R1](https://github.com/unitreerobotics/unitree_ros/tree/42af0795621533717003885bdcbe1c88266a1ce4/robots/r1_description) 和 [Dex1-1](https://github.com/unitreerobotics/unitree_ros/tree/42af0795621533717003885bdcbe1c88266a1ce4/robots/dexterous_hand_description/dex1_1) 提供 URDF 与原始 STL，见 [BSD-3-Clause](../../third_party/unitree_ros/LICENSE)。本体 26 轴的角度与力矩限幅均按 URDF 关节名核对。速度额定值记录在配置中，建模程序没有逐步改写速度状态。
* [SONIC R1 模型](https://github.com/Jay-Ye/GR00T-WholeBodyControl-R1/blob/9acf090c028c576f760997643f7082b3bc54c65a/gear_sonic/data/assets/robot_description/mjcf/r1.xml) 提供浮动基座、连杆树、原始惯量和执行器顺序。比对了仿真脚本中的关节索引，按官方 URDF 收紧了头部力矩上限。仓库的[项目许可](../../third_party/sonic/LICENSE)与权重许可分开，机器人构建无需下载 SONIC 权重。
* 对照 [LeRobot G1 构建脚本](https://huggingface.co/lerobot/unitree-g1-mujoco/blob/b00f8b114c3d5d98b44b7ad0285d631af73f4bc5/build_gripper_model.py) 和[双夹爪 MJCF、URDF、场景与网格](https://huggingface.co/lerobot/unitree-g1-mujoco/tree/b00f8b114c3d5d98b44b7ad0285d631af73f4bc5/assets)，沿用两指反向滑动、分指力驱动、腕部相机布局。R1 使用自己的腕部坐标和碰撞体，夹爪质量、惯量及网格取自 Unitree。LeRobot 参考文件中的 LICENSE 与 NOTICE 对应 HIW500 部分。

## 机载相机

[双腕相机生成器](../../scripts/wrist_modules.py) 用圆角外壳、前窗、光圈、镜片、安装座、紧固件和支架构造两套仿真相机组件。每套组件提供一路 MuJoCo RGB-D 画面。相机与可见主镜片共用 MJCF frame，镜片正前端和光心对齐。左右支座对称安装在各自夹爪基座上，位于纵向中心线，两侧光心均在基座局部 (49, 0, 71) mm。两者均随相应腕关节转动。外观几何不额外施加质量和接触，未模拟相机壳碰撞或真实线路。可在[取送录像](../videos/v6_arrival.mp4)右下角查看两腕视角。

## 模型检查

原始本体 28.835659 kg，安装双夹爪后 29.542556 kg，单爪 0.549278 kg。无固定基座和显式排除碰撞对，保留自碰撞。

* [关节表](../../configs/robot.yaml)按执行器排列。0–25 为两腿各 6 轴、腰 2 轴、两臂各 5 轴、头 2 轴，26–29 为左、右各 2 个滑块。含自由基座时 nq=37、nv=36、nu=30。左指下标在 qpos 中为 26、27，右指为 33、34，头部为 35、36。
* 双脚各用一个 188 × 71 × 24 mm 支撑盒。左右足底中心在各自踝部 roll 坐标系内均为 (40, 0, −53.25) mm。腿腰与上身分别采用 0.014、0.004 转子等效惯量和 0.15、0.08 黏性阻尼。全身增益见 [whole_body.py](../../controllers/whole_body.py)。
* 截去腕壳局部 X 超过 66 mm 的原掌部分，同步移除重复碰撞。保留部分按凸包体积比和均匀密度估算质量与惯量。左右夹爪基座刚接，TCP 在腕部局部 +X 181 mm 处。各指沿 ±Y 开合，外移 1 mm 对齐夹持面，单指行程由 URDF 的 41 校至 42.5 mm。实测碰撞面间距为 0、66、85 mm。每片接触盒为 52 × 12 × 29 mm，滑动摩擦系数 1.55，采用四维接触。
* [夹爪控制](../../controllers/gripper.py)将目标宽度均分给两指，PD 增益 1150 N/m 与 13 N·s/m。闭合力指令默认 16 N、可设上限 27 N，单指电机饱和上限 30 N。行程、驱动力、摩擦和阻尼为仿真选值，未经实机标定。头部、左腕、右腕三台 RGB-D 相机参与视觉抓取。两腕镜头均朝各自夹爪安装，垂直视场各为 87°，双臂在观察姿势下可共同看到操作区。其余五个相机负责外部观察。

## 夹指外观复核

每个手指只显示 Unitree 原版 STL，已去掉四块附加的深色矩形面板。原版夹指内面有约 1° 的斜度，将两指视觉网格分别绕局部 Z 轴旋转 −1° 和 +1°，同步校正安装位置，使内壁与接触面平齐。关节、滑块、惯量、碰撞体及摩擦参数保持不变。
