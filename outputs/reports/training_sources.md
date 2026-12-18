# R1 步态、全身控制与渲染参考

核对范围是仓库指定版本中的源文件、说明、模型定义、部署参数与一个 ONNX 文件。仅摘取了研究需要的文件。每个仓库的 `files.json` 保留完整上游文件清单和 Git 对象摘要。运行 `python -m training.audit` 可离线复查本地 37 份文件，并将 SHA-256、关节顺序、部署参数和神经网络接口写入 [training_sources.json](training_sources.json)。没有执行这些仓库中的部署程序，也没有上传本机文件。

## 适配结论

| 来源 | 位置与许可 | 关节与策略 | 项目中的处理 |
|---|---|---|---|
| [Unitree RL MJLab](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/9a8e1313c762e7f21ca9543950c8323a7d24e230) | `third_party/mjlab`，Apache-2.0 | 24 个旋转关节。平地部署配置为 83 维观测、24 维动作、50 Hz | 参考平地任务注册、关节位置残差、接触、滑动和速度奖励。采用公共 MJLab 管理器。 |
| [Syszhao / Unitree_R1_WALK](https://github.com/Syszhao/Unitree_R1_WALK/tree/7577ea61a88cddd7e7a05f2ef217e24de2760dd1) | `third_party/walk`，`LICENCE` 为 Apache-2.0 | Isaac Lab 的 26 自由度全身策略，ONNX 输入 [1,435]、输出 [1,26]，50 Hz | 全身输出包含腰部、手臂和头部，与本项目分层控制冲突。仅分析权重图结构和参数。 |
| 本项目 | `training/`、`controllers/` | 26 个机器人关节与 4 个指关节，145 维观测、12 维腿部动作、50 Hz | 腿部通过名义步态与 PPO 残差共同控制。腰、头、手臂和夹爪单独受控。 |

### Unitree 的 R1 平地任务

查阅了 `README.md`、`setup.py`、`requirements/runtime.txt`、`src/assets/robots/unitree_r1/{xmls/r1.xml,r1_constants.py}`、`src/tasks/velocity/velocity_env_cfg.py`、`src/tasks/velocity/config/r1/{__init__,env_cfgs,rl_cfg}.py`、`mdp/rewards.py` 和 `deploy/robots/r1/config/policy/velocity/v0/params/deploy.yaml`。原仓库使用 `python scripts/train.py Unitree-R1-Flat` 形式启动训练。该固定版本的文件树中没有 R1 ONNX 或 PyTorch 预训练策略文件。

XML 有一个自由基座和 24 个旋转关节，缺头部俯仰与偏航。XML 自身没有预定义驱动器。Python 配置按关节名添加 24 个位置执行器。项目验证了这 24 个关节名称与本地前 24 个电机顺序相同。官方部署编号中存在间隔，因而本项目按名称和 MuJoCo 的传动目标索引读取关节。

| 官方关节组 | Kp | Kd | 力矩上限 / N·m | 动作缩放 / rad |
|---|---:|---:|---:|---:|
| 髋、膝、腰 | 100 | 2 | 60 | 0.15 |
| 踝 | 40 | 2 | 50 | 0.3125 |
| 肩俯仰与外展 | 40 | 2 | 60 | 0.375 |
| 肩偏航、肘、腕 | 20 | 1 | 33 | 0.4125 |

平地 Actor 去除地形扫描，保留角速度、投影重力、速度指令、步态相位、24 关节相对位置与速度以及上一动作。部署配置保留 1 帧，各项输入比例为 1，训练配置启用观测归一化。原始 PPO 使用 512、256、128 隐层和 ELU，采样 24 步，学习率初值 0.001，熵系数 0.01，折扣 0.99，GAE 0.95，裁剪 0.2。上游固定了 MJLab 1.6.0、MuJoCo 3.11.0、Torch 2.9.1。实际本机软件组合与训练参数见 [训练报告](training.md)。

### 可下载的 26 自由度权重

查阅了 `third_party/walk` 里的 `README.md`、`source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/r1/26dof/velocity_env_cfg.py`，以及 `logs/rsl_rl/unitree_r1_26dof_velocity/2026-02-09_15-06-57/` 下 `params/{deploy,agent,env}.yaml` 与 `exported/policy.onnx`。原仓库使用 `python scripts/rsl_rl/train.py --task Unitree-R1-26dof-Velocity`。图文件通过 ONNX 解析器检查，禁止加载外部数据。

每项保留 5 帧。单帧含 3 维基座角速度、3 维投影重力、3 维指令，以及 26 维相对位置、相对速度和上一动作。角速度乘 0.2，关节速度乘 0.05，其余输入比例为 1，`empirical_normalization` 关闭。动作按独立的关节顺序乘 0.25 rad 再加默认姿态。单腿 Kp 为 [80,80,60,80,20,20]，Kd 为 [3,3,2,4,3,3]。具体映射见 JSON 中 `published_onnx.joint_ids_map`。该权重没有上肢 IK 跟踪误差或夹爪状态输入，直接截断到腿部会改变训练时全身闭环。因此本项目重新训练独立腿部残差。

## 其他参考

- [HANDOFF](https://github.com/lzyang2000/HANDOFF/tree/6454ae8811f31ed722e561cb0ca7c1e432ac7ca8) 位于 `third_party/handoff`。阅读了 README、依赖、`src/wbc_mjlab` 下命令、奖励、DAgger/PPO 配置及 teacher slot。该版本采用 MJLab v1.4.0 和 G1 29 自由度模型，结合速度、身体高度和双腕空间目标，以多教师蒸馏训练混合专家学生。这里只参考了协调上肢目标与步态观测的思路。未发现明确的仓库许可，未将其源码或权重集成进控制器。
- [MuGS](https://github.com/Renforce-Dynamics/MuGS/tree/df1203176cf34c55aa2bb7269411f83484ce3905) 位于 `third_party/mugs`。阅读了 `gaussian_sensor.py`、`rendering.py` 和 `hybrid_rendering_real_gs.py`。相机与高斯场需要统一世界坐标系和尺度，静态背景与动态前景还需按深度遮挡。`LICENSE` 及 `pyproject.toml` 标注 Apache-2.0 和 MJLab-3DGS-VLA Contributors，README 末尾写有 MIT，二者不一致。本项目未复用其实现或资产。
- [DISCOVERSE](https://github.com/discoverse-dev/DISCOVERSE/tree/d67f47c084aba0e0cf422a8725235f8b9238655a) 位于 `third_party/discoverse`，MIT，© 2025 Yufei Jia。阅读了 README、包配置和 `discoverse/envs/simulator.py`，了解其在 MuJoCo 物理循环之外接入可选高斯渲染器的方式。没有找到与本住宅相同几何、尺度和机位的高斯资产。项目以共享物理坐标的住宅 Mesh 展示。
- 实际导入的 [MJLab](https://github.com/mujocolab/mjlab/tree/v1.6.0) 是项目内 `.venv/mjlab` 安装的 1.6.0 版，包附 Apache-2.0 许可。`third_party/mjlab` 中保存的是 Unitree RL MJLab 的参考文件，两者用途不同。

运行时无需访问这些 Git 仓库。`training/sources.py` 支持显式路径按已记录的 Git 提交下载单个文件，写入前校验 Git blob 摘要，保留本地改动。
