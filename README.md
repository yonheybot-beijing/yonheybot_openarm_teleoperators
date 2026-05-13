# yonheybot_openarm_teleoperators
openarm 实时遥操作以及主从遥操作采集 LeRobot 数据集，供后续训练和部署使用。


本项目用于把 OpenArm 双臂机械臂接入 Hugging Face LeRobot 生态。代码中实现了 LeRobot 的 `Robot` 和 `Teleoperator` 接口，可以完成实时遥操作、数据采集、LeRobot 数据集生成，以及后续策略训练。

## 项目结构

```text
.
├── record.py                         # 使用物理 leader arm 采集 LeRobot 数据集
├── teleop.py                         # 实时遥操作，不保存数据
├── read_parquet.py                   # 读取 LeRobot parquet 数据的示例脚本
├── robots/openarm_follower/          # follower 机械臂适配 LeRobot Robot 接口
├── teleoperators/openarm_leader/     # leader 机械臂适配 LeRobot Teleoperator 接口
├── model/openarm_description.urdf    # OpenArm URDF，用于重力补偿/运动学
├── typings/                          # openarm_can、pinocchio 的类型提示
└── lerobot_openarm-main/             # 嵌套副本，包含额外的 camera teleop 示例
```

核心文件：

- `robots/openarm_follower/openarm_follower.py`：控制真实 OpenArm follower 双臂。
- `teleoperators/openarm_leader/openarm_leader.py`：读取 OpenArm leader 双臂关节位置。
- `teleop.py`：把 leader 的关节位置实时发送给 follower。
- `record.py`：在遥操作过程中同步保存 observation、action、相机图像和任务描述。

## 环境准备

建议使用 Python 3.12 和 `uv` 管理环境。当前项目的 `pyproject.toml` 中写的是 `requires-python = ">=3.12"`，因此采集、遥操作和基于本项目代码的部署都推荐使用 Python 3.12。

如果需要和 ROS 环境集成，需要注意 ROS 2 Humble 等常见 ROS 环境通常使用 Python 3.10。此时建议将 ROS 代码和本项目代码分成两个环境或两个进程：ROS 侧使用 Python 3.10，本项目的 LeRobot/OpenArm 侧使用 Python 3.12，再通过 topic、service、文件或其他 IPC 方式通信。不要直接把 ROS 和本项目强行放进同一个 Python 环境，除非已经确认所有依赖都兼容。

```bash
git clone https://github.com/umeow0716/lerobot_openarm.git
cd lerobot_openarm
uv sync
source .venv/bin/activate
```

如果没有安装 `uv`，请先参考官方安装文档：

```text
https://docs.astral.sh/uv/getting-started/installation/
```

项目主要依赖：

- `lerobot[all]`
- `openarm-can`
- `pinocchio`
- `python-dotenv`
- `huggingface_hub`

## 硬件和 CAN 准备

运行代码前，请确认：

1. OpenArm 机械臂已经上电。
2. 急停、限位、工作空间已经确认安全。
3. CAN 设备已经连接到主机。
4. CAN interface 名称与代码配置一致。

默认端口配置如下：

```text
leader right arm:   can0
leader left arm:    can1
follower right arm: can2
follower left arm:  can3
```

如果你的设备不是这些名字，需要修改：

- `record.py`
- `teleop.py`
- `robots/openarm_follower/config_openarm_follower.py`
- `teleoperators/openarm_leader/config_openarm_leader.py`

启动 CAN：

```bash
cd ~/openarm_can/setup
sudo ./my_arm
```

## 使用前必须检查的配置

### 1. URDF 路径

`record.py` 和 `teleop.py` 中目前有硬编码路径：

```python
model_path='/home/csl/lerobot_openarm/model/openarm_description.urdf'
```

如果项目路径不同，请改成当前机器上的实际路径，例如：

```python
model_path='/path/to/lerobot_openarm/model/openarm_description.urdf'
```

### 2. 相机编号

`record.py` 中默认相机配置：

```python
OpenCVCameraConfig(index_or_path=4, width=640, height=480, fps=FPS)
```

如果采集不到画面，需要检查相机编号。常见编号可能是 `0`、`2`、`4`。可以用系统工具或一个简单 OpenCV 脚本确认。

### 3. Hugging Face Token

`record.py` 会读取环境变量 `HF_TOKEN` 并登录 Hugging Face：

获取 token 的流程：

1. 打开 Hugging Face 官网：

```text
https://huggingface.co/
```

2. 登录你的 Hugging Face 账号。
3. 点击右上角头像，进入 `Settings`。
4. 在左侧菜单进入 `Access Tokens`。
5. 点击 `Create new token`。
6. Token 类型建议选择 `Fine-grained`，并至少给目标数据集仓库写入权限；如果只是快速测试，也可以使用有写入权限的 token。
7. 创建后复制 token。注意 token 只会完整显示一次，请妥善保存。

设置临时环境变量：

```bash
export HF_TOKEN=your_huggingface_token
```

或者在项目根目录创建 `.env` 文件：

```text
HF_TOKEN=your_huggingface_token
```

确认是否设置成功：

```bash
echo $HF_TOKEN
```

### 4. 数据集 repo_id

`record.py` 中默认写的是：

```python
repo_id="trash/trash"
```

正式采集前请改成自己的 Hugging Face 数据集仓库，例如：

```python
repo_id="your_name/openarm_task_001"
```

## 实时遥操作

实时遥操作不会保存数据，只做 leader 到 follower 的关节映射。

```bash
source .venv/bin/activate
python teleop.py
```

运行逻辑：

1. 连接 follower 双臂。
2. 连接 leader 双臂。
3. 循环读取 leader 关节角。
4. 将关节角作为 action 发送给 follower。
5. 按 `Ctrl+C` 退出并关闭电机。

建议第一次运行时让机械臂远离人和障碍物，并准备好急停。

## 数据采集

采集脚本：

```bash
source .venv/bin/activate
python record.py
```

`record.py` 中的关键参数：

```python
NUM_EPISODES = 3
FPS = 30
EPISODE_TIME_SEC = 10
RESET_TIME_SEC = 2
TASK_DESCRIPTION = "My task description"
```

含义：

- `NUM_EPISODES`：采集 episode 数量。
- `FPS`：采集频率。
- `EPISODE_TIME_SEC`：每个 episode 的时长。
- `RESET_TIME_SEC`：两次采集之间用于复位环境的时间。
- `TASK_DESCRIPTION`：任务文本描述，会写入 LeRobot 数据集。

采集流程：

1. 登录 Hugging Face。
2. 初始化相机、leader、follower。
3. 创建 LeRobot 数据集。
4. 使用 LeRobot 的 `record_loop()` 采集 action 和 observation。
5. 每个 episode 结束后调用 `dataset.save_episode()`。
6. 全部结束后调用 `dataset.push_to_hub()` 上传数据集。

## 训练策略

采集好数据后，可以使用 LeRobot 的训练命令训练策略。README 中原始示例为：

```bash
lerobot-train \
    --policy.path=lerobot/smolvla_base \
    --dataset.repo_id=ethanCSL/20260120-must-success \
    --batch_size=16 \
    --steps=20000 \
    --output_dir=outputs/train/svla_multiblock \
    --job_name=my_smolvla_training \
    --policy.device=cuda \
    --wandb.enable=false \
    --policy.repo_id=20260120-must-success \
    --rename_map='{"observation.images.right_camera": "observation.images.camera1", "observation.images.left_camera": "observation.images.camera2", "observation.images.body_camera": "observation.images.camera3"}'
```

使用时需要把 `--dataset.repo_id` 改成你实际上传的数据集。

如果你的相机字段只有 `right_camera`，不要直接照抄三相机的 `rename_map`，应根据数据集实际字段调整。

## 查看采集数据

可以参考：

```bash
python read_parquet.py
```

注意：`read_parquet.py` 里也有硬编码 parquet 路径，运行前要改成你本机实际的 episode 文件路径。

## 相机遥操作方案

嵌套目录 `lerobot_openarm-main/` 中包含一个额外方案：

```bash
cd lerobot_openarm-main
python record_camera_teleop.py
```

它使用 RealSense + MediaPipe + CasADi IK，不需要物理 leader arm。大致流程是：

```text
RealSense RGB-D
-> MediaPipe 人体/手部关键点
-> 估计左右手腕 3D 位姿
-> CasADi + Pinocchio 求逆解
-> 输出 OpenArm 左右臂关节角
```

该方案需要额外依赖：

- `mediapipe`
- `pyrealsense2`
- `casadi`
- `numpy-quaternion`

这些依赖在嵌套目录的 `pyproject.toml` 的 `camera-teleop` group 中。

## 安全注意事项

1. 第一次运行必须低速、空载、远离人员。
2. 运行前确认 leader 和 follower 的左右臂对应关系正确。
3. 确认 `can0/can1/can2/can3` 没有接反。
4. 确认 URDF 和真实机械臂结构一致，否则重力补偿可能异常。
5. `send_action()` 会直接给电机发送 MIT 控制指令，错误 action 可能导致突然运动。
6. 如果机械臂姿态不合理，先断电或急停，不要继续运行脚本调试。
7. 录制数据前先用 `teleop.py` 短时间验证控制方向和夹爪方向。
8. 如果相机画面卡住或延迟很大，先降低 FPS 或分辨率。
9. `record.py` 会删除 `/home/csl/.cache/huggingface/lerobot`，如果不是这台机器的路径，请修改或删除这行。
10. 当前项目没有自动化测试，主要依赖真实硬件手动验证。

## 常见问题

### 找不到 CAN 设备

检查：

```bash
sudo ip link
```

确认 `can0` 到 `can3` 是否存在。如果不存在，需要先启动 CAN 配置脚本。

### 找不到 URDF

修改 `model_path` 为实际路径：

```python
model_path='/your/path/model/openarm_description.urdf'
```

### 相机打不开

修改 `OpenCVCameraConfig(index_or_path=...)` 中的相机编号。

### 上传 Hugging Face 失败

检查：

```bash
echo $HF_TOKEN
```

并确认 `repo_id` 有写入权限。

### README 里的部署脚本找不到

原 README 提到了：

```bash
python deploy_ACT.py
python deploy_smolvla.py
```

但当前工作区没有看到这两个文件。如果需要部署训练好的 policy，需要补充对应部署脚本，或参考 LeRobot 官方的 policy inference/record replay 流程接入 `OpenArmFollower.send_action()`。

## 推荐使用顺序

1. 安装依赖：`uv sync`
2. 修改路径：URDF、相机编号、Hugging Face repo_id
3. 启动 CAN：`sudo ./my_arm`
4. 单独测试遥操作：`python teleop.py`
5. 短时间采集：把 `NUM_EPISODES` 和 `EPISODE_TIME_SEC` 调小
6. 检查数据：读取 parquet 或用 LeRobot 工具查看数据集
7. 大规模采集
8. 训练 policy
9. 编写/补充部署脚本

## 上传到 GitHub

如果这是一个新的本地项目，可以按下面流程上传到 GitHub。

先在 GitHub 网站创建一个空仓库，例如：

```text
https://github.com/your_name/lerobot_openarm
```

然后在项目根目录执行：

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/your_name/lerobot_openarm.git
git push -u origin main
```

如果本地已经是 git 仓库，只需要确认远端地址后推送：

```bash
git remote -v
git remote add origin https://github.com/your_name/lerobot_openarm.git
git push -u origin main
```

上传前建议检查：

1. 不要提交 `.venv/`、缓存目录、训练输出目录。
2. 不要提交 `.env`、Hugging Face token、私钥等敏感信息。
3. 确认 `.gitignore` 已经覆盖常见缓存和大文件。
4. 大模型权重、采集视频、大型数据集建议放 Hugging Face Hub，不建议直接提交到 GitHub。
5. README 中的路径、CAN 端口、相机编号应说明为示例，使用者需要按自己的机器修改。

## 开源许可证与公司使用注意事项

本项目基于以下开源仓库修改：

```text
https://github.com/umeow0716/lerobot_openarm/tree/main
```

当前仓库根目录的 `LICENSE` 是 MIT License。MIT License 通常允许使用、复制、修改、合并、发布、分发、再授权和销售软件副本，但需要保留原始版权声明和许可证文本。

为了降低公司内部二次分发、后续商用或盈利使用时的合规风险，建议做到：

1. 保留原始 `LICENSE` 文件，不要删除原作者版权信息。
2. 在 README 中说明本项目基于原开源项目修改，并附上原仓库链接。
3. 公司内部修改建议新增 `NOTICE` 或 `CHANGES.md`，记录修改内容、修改时间和维护者。
4. 如果公司要对外发布或商用交付，先让公司法务确认许可证和第三方依赖是否满足合规要求。
5. 检查 Python 依赖的许可证，不只看本仓库许可证；`lerobot`、`openarm-can`、`pinocchio`、`mediapipe`、`pyrealsense2` 等依赖也需要纳入开源合规审查。
6. 不要把 Hugging Face token、私钥、客户数据、内部路径、内部模型权重提交到 GitHub。
7. 如果公司对外发布修改版，建议在 README 中明确哪些部分是公司修改，避免让用户误以为全部由原作者维护。
8. 如果后续产品涉及真实机械臂控制，还需要额外关注硬件安全、免责声明、用户手册和责任边界，开源许可证本身不能替代产品安全合规。

推荐在公司仓库中补充类似说明：

```text
This project is based on the open-source lerobot_openarm project:
https://github.com/umeow0716/lerobot_openarm/tree/main
Original license: MIT License.
Original copyright notice is retained in LICENSE.
Company-specific changes are documented in CHANGES.md.
```
