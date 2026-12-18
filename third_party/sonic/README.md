# SONIC R1

SONIC v1.1 finetuned for the 26-DOF Unitree R1. The 100,000-step checkpoint includes three fused ONNX policies and a split encoder/decoder for native deployment. The robot-reference example runs on a Linux CPU using the synthetic standing motion in this repository. [Model weights and terms](https://huggingface.co/Jay-Ye/SONIC_R1)

We developed SONIC R1 for our Z-sight project. If you find this controller useful in your research, please consider citing both [our Z-sight paper](https://junjieye.com/Z-sight/) and the [original SONIC paper](https://arxiv.org/abs/2511.07820).

## Run the standing example

Use Git LFS and Python 3.11 on Linux. Accept the access conditions on the model page, then authenticate with a Hugging Face account that has read access. From a machine with access to this GitHub repository, run:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Jay-Ye/GR00T-WholeBodyControl-R1.git
cd GR00T-WholeBodyControl-R1
git lfs pull --include='gear_sonic/data/assets/robot_description/urdf/r1/meshes/**,gear_sonic_deploy/reference/r1_stand/**'
python3.11 -m venv .venv-r1
source .venv-r1/bin/activate
python -m pip install 'huggingface_hub>=1,<2' 'onnxruntime==1.22.1' 'mujoco==3.15.0' scipy
hf auth login
hf download Jay-Ye/SONIC_R1 --local-dir gear_sonic_deploy/policy/r1 \
  'exports/100000/provenance.json' 'exports/100000/model/r1_runtime_config.json' \
  'exports/100000/model/exported/model_step_100000_g1.onnx' 'validation/r1_deployment_contract.json'
python -m r1_port.tools.simulate
```

The example checks the fused model hash, applies joint targets through PD control and advances MuJoCo four times per 50 Hz policy tick. It prints simulated time, final pelvis height and maximum tilt. The included reference lasts 100 ticks (2 seconds). The export suffix `g1` is NVIDIA's name for the robot-reference encoder. Its R1 policy produces 26 actions, including head pitch and yaw.

## Native controller on a 26-DOF R1

We have tested SONIC R1 on a physical Unitree R1.

Use an x86-64 Linux NVIDIA GPU host with CUDA, TensorRT 10.13, ONNX Runtime C++ and an Ethernet connection to the R1. Follow the dependency setup in the [deployment installation guide](docs/source/getting_started/installation_deploy.md), using this checkout. From the repository root, fetch the SDK libraries and the split policy:

```bash
git lfs pull --include='gear_sonic_deploy/thirdparty/unitree_sdk2/**,gear_sonic_deploy/reference/r1_stand/**'
hf download Jay-Ye/SONIC_R1 --local-dir gear_sonic_deploy/policy/r1 \
  'exports/100000/model/exported/model_step_100000_encoder.onnx' \
  'exports/100000/model/exported/model_step_100000_decoder.onnx'
cd gear_sonic_deploy
```

Support the robot, have the physical stop available, verify exclusive low-level control and measure the forward-facing head pitch and yaw in radians on the actual robot. Set `R1_INTERFACE` to the robot-facing NIC, and `HEAD_PITCH` and `HEAD_YAW` to those measured angles. Then run:

```bash
./deploy.sh --robot r1 --r1-head-neutral "${HEAD_PITCH:?}" "${HEAD_YAW:?}" "${R1_INTERFACE:?}"
```

After confirmation the native controller enters INIT and ramps toward the nominal pose. In keyboard mode, `]` starts policy control, `T` plays the reference and `O` requests stop. The native R1 profile selects the v1.1 observations and the standing clip, leaves the G1 planner unloaded and holds the head at the measured neutral. The Python MuJoCo example evaluates the raw 26-output policy.

## Training and attribution

The R1 finetune recipe is `gear_sonic/config/exp/manager/universal_token/all_modes/sonic_r1_v1_1_finetune.yaml`. It inherits NVIDIA's SONIC v1.1 architecture and uses compatible pretrained tensors. To resume or evaluate the released checkpoint in Isaac Lab, supply your own paired R1 and SMPL motions and override the dataset locations in the saved configuration. The R1 evaluation override is `+evaluation=r1`. [Upstream training guide](docs/source/user_guide/training.md)

The Unitree model source revision is recorded in the URDF. Its meshes and robot description carry the [Unitree BSD license](gear_sonic/data/assets/robot_description/urdf/r1/LICENSE). The project and model terms are in [LICENSE](LICENSE).

[NVIDIA GR00T-WholeBodyControl upstream README](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/README.md)

## Citation

```bibtex
@article{ye2026zsight,
  title  = {Z-sight: Unifying Vision-Language-Action and Latent World Modeling},
  author = {Ye, Junjie and Zhao, Yiqi and Xu, Muchen and Wang, Celina Shiyu and
            Dong, Hao and Ge, Ruohai and Xue, Rong and Kolligs, Benjamin J and
            Dutt, Aditya and Nagavalli, Sasanka and Samad, Nassim A. and
            Sukhatme, Gaurav S. and Deshmukh, Jyotirmoy V. and Wang, Yue and
            Guo, Yuliang},
  journal = {arXiv preprint arXiv:2611.24940},
  year   = {2026}
}

@article{luo2025sonic,
    title={SONIC: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control},
    author={Luo, Zhengyi and Yuan, Ye and Wang, Tingwu and Li, Chenran and Chen, Sirui and Casta\~neda, Fernando and Cao, Zi-Ang and Li, Jiefeng and Minor, David and Ben, Qingwei and Da, Xingye and Ding, Runyu and Hogg, Cyrus and Song, Lina and Lim, Edy and Jeong, Eugene and He, Tairan and Xue, Haoru and Xiao, Wenli and Wang, Zi and Yuen, Simon and Kautz, Jan and Chang, Yan and Iqbal, Umar and Fan, Linxi and Zhu, Yuke},
    journal={arXiv preprint arXiv:2511.07820},
    year={2025}
}
```
