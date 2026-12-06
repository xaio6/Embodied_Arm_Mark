# HorizonArm 3.0 Python SDK

这个开发包用于通过 Python 调用 HorizonArm Mark 标准版 3.0 的各项能力。用户可以从现成示例开始，先运行一个完整功能，再把其中的连接、控制、视觉或 AI 代码组合到自己的项目中。

需要查询每个 SDK 的用途、构造参数、方法、返回值和调用关系时，请查看 [Embodied_SDK 开发指南](Embodied_SDK/README.md) 和 [完整 API 参考](Embodied_SDK/API_REFERENCE.md)。

## 可以用它实现什么

| 想实现的功能 | 开发包提供的能力 | 建议先运行的示例 |
|---|---|---|
| 读取电机状态并控制单个关节 | 连接、使能、停止、位置、速度、力矩、回零和状态读取 | `example/01_quickstart/quickstart_guide.py` |
| 让多个关节同时开始运动 | 多电机位置、速度与回零同步控制 | `example/02_motion_control/control_sdk_examples/multi_motor_sync_example.py` |
| 控制完整机械臂动作 | 关节运动、笛卡尔运动、预设动作和运动状态 | `example/01_quickstart/sdk_quickstart.py` |
| 控制夹爪抓紧和松开 | 夹爪连接、张开、闭合及力矩控制 | `example/02_motion_control/test_gripper_torque.py` |
| 接入按钮、传感器、指示灯或电磁阀 | 数字输入、数字输出、状态监控和流程联动 | `example/02_motion_control/control_sdk_examples/io_control_example.py` |
| 使用 Joy-Con 遥操作机械臂 | 关节、笛卡尔、末端姿态、夹爪和双臂控制入口 | `example/02_motion_control/control_sdk_examples/joycon_control_example.py` |
| 同时控制两台机械臂 | 双串口连接、双臂目标限位校验、并行运动和统一停止 | `example/02_motion_control/dual_arm_control_example.py` |
| 根据已保存的动作点重复执行任务 | 读取、检查并执行示教程序 | `example/02_motion_control/teaching_programming_example.py` |
| 回放完整拖拽轨迹 | 完整样本、时间顺序、关节限位校验和实时回放 | `example/02_motion_control/drag_trajectory_replay_example.py` |
| 识别目标并抓取或跟随 | 像素抓取、YOLO 自动目标、平面跟随、坐标转换和 IK | `example/03_vision_grasp/yolo_follow_example.py` |
| 完成相机及手眼标定 | 棋盘格采集、相机内参、现场手眼数据求解和结果另存 | `example/03_vision_grasp/camera_calibration_example.py` |
| 读取 RGB-D 数据并计算三维位置 | 深度相机接入、内参、深度坐标转换 | `example/03_vision_grasp/depth_camera_test.py` |
| 调用文本、图像和语音模型 | LLM、图像/视频理解、ASR、TTS 和多模态对话 | `example/04_ai_sdk/ai_sdk_examples/` |
| 用自然语言发起机器人任务 | 指令输入、任务进度、动作回调、完成结果和会话控制 | `example/05_embodied_intelligence/embodied_sdk_examples/` |
| 开发自己的 Web 具身智能页面 | 状态接口、任务提交、后台执行、进度事件和结果查询 | `example/05_embodied_intelligence/embodied_sdk_examples/04_web_embodied_server.py` |
| 记录物体并查询空间信息 | 目标观测、物体记忆、位置查询、测量和扫描 | `example/06_world_model/` |
| 不连接真机预览机械臂动作 | MuJoCo 关节控制、预设动作和数字孪生 | `example/07_simulation/mujoco_control.py` |
| 编排视觉、动作、夹爪和等待步骤 | 配方校验、资源检查、可取消执行器和设备 provider 接入 | `example/09_automation/automation_recipe_example.py` |

完整的 50 个示例及其用途见[示例功能导航](docs/00_start_here/EXAMPLE_INDEX.md)。每个示例的运行条件、命令和成功现象见[示例实操表](docs/00_start_here/EXAMPLE_ACCEPTANCE_MATRIX.md)。

## 示例代码能不能用于自己的项目

可以，但应按示例类型使用：

- **入门示例**展示从导入 SDK、连接设备到调用功能的完整流程，适合复制为自己程序的起点。
- **功能示例**包含交互菜单、参数说明、错误处理和多种用法，适合按功能拆出需要的代码。
- **检查示例**用于确认环境、配置、运动学或接口是否正常，不是最终业务程序。
- **调试工具**用于查看底层状态或校准设备，不能直接当作自动化任务使用。

建议先完整运行最接近目标的示例，确认硬件与配置正确，再删除交互菜单、保留连接和功能调用部分，封装成自己的函数。不要只复制几行调用而忽略设备释放、停止处理、限位和异常处理。

## 第一次使用

进入 `Horizon_Arm3.0_python_sdk` 目录，运行下方命令。SDK 的 core 随包提供 Python 源码。首次使用相关功能时，程序会按需创建日志或运行数据目录。交付包不包含历史日志或数据库。

### 1. 准备 Python 环境

已验证环境为 Windows 10/11 64 位和 CPython 3.12.9。建议使用 Python 3.12 虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

开发包可以放在任意磁盘和目录。所有示例都从开发包根目录运行，不需要修改为某台电脑的固定路径。

### 2. 先做不连接硬件的检查

```powershell
python example/00_basic_checks/00_sdk_import_check.py
python example/00_basic_checks/01_motion_sdk_minimal.py
python example/00_basic_checks/02_ai_config_check.py
python example/00_basic_checks/03_example_catalog_check.py
```

这四个脚本不会驱动机械臂，用来确认 SDK、运动控制入口、AI 配置和全部示例语法正常。

### 3. 根据目标选择学习路线

- 想控制电机或机械臂：从[运动控制](docs/02_motion_control/README.md)开始。
- 想做识别、跟随或抓取：从[视觉抓取](docs/03_vision_grasp/README.md)开始。
- 想接入大模型、视觉模型或语音：从[AI 能力](docs/04_ai_sdk/README.md)开始。
- 想让自然语言调用机械臂能力：先分别跑通运动、视觉和 AI，再学习[具身智能](docs/05_embodied_intelligence/README.md)。
- 想先在电脑中观察动作：从[仿真](docs/07_simulation_and_tools/README.md)开始。
- 想组合示教器动作、视觉任务和夹爪流程：从[自动化任务](docs/09_automation/README.md)开始。

## 常用功能示例

### 控制一台电机

先运行五分钟入门程序：

```powershell
python example/01_quickstart/quickstart_guide.py
```

程序会引导输入串口和电机 ID，并展示连接、状态读取和小幅运动。需要位置、速度、力矩、回零、参数读取等完整功能时，继续运行：

```powershell
python example/02_motion_control/control_sdk_examples/motor_usage_example.py
```

### 控制完整机械臂

```powershell
python example/01_quickstart/sdk_quickstart.py
```

这个示例展示完整的连接和控制结构，包括多个电机、运动参数、关节运动与笛卡尔运动。它适合作为机械臂应用程序的代码骨架。

### 多电机同步运动

```powershell
python example/02_motion_control/control_sdk_examples/multi_motor_sync_example.py
```

该示例包含多电机连接、同步位置、同步速度和同步回零。更完整的协议诊断与参数读取见 `example/02_motion_control/test_multi_motor_sync.py`。

### 视觉抓取与跟随

先检查相机和深度接口：

```powershell
python example/03_vision_grasp/depth_camera_test.py
```

再运行完整视觉功能示例：

```powershell
python example/02_motion_control/control_sdk_examples/visual_grasp_example.py
```

这个示例展示系统自检、相机与标定配置、像素点抓取、检测框抓取和视觉跟随。实际抓取前必须使用当前机械臂对应的相机标定、DH、TCP 和安全高度。

### AI 与多模态

在 `config/aisdk_config.yaml` 中填写自己的服务商、模型和 API Key，然后按需要选择：

```powershell
python example/04_ai_sdk/ai_sdk_examples/LLM_usage.py
python example/04_ai_sdk/ai_sdk_examples/multimodal_usage_example.py
python example/04_ai_sdk/ai_sdk_examples/asr_usage_example.py
python example/04_ai_sdk/ai_sdk_examples/tts_usage_example.py
python example/04_ai_sdk/ai_sdk_examples/smart_multimodal_voice_chat_demo.py
```

这些示例分别覆盖文字问答、图片与视频理解、语音转文字、文字转语音，以及“语音提问图片并语音回答”的组合流程。

### 自然语言机器人任务

```powershell
python example/05_embodied_intelligence/embodied_sdk_examples/00_embodied_config_check.py
python example/05_embodied_intelligence/embodied_sdk_examples/01_embodied_minimal_dialogue.py
python example/05_embodied_intelligence/embodied_sdk_examples/02_embodied_stream_callbacks.py
python example/05_embodied_intelligence/embodied_sdk_examples/03_web_api_client.py
python example/05_embodied_intelligence/embodied_sdk_examples/04_web_embodied_server.py --check
```

最小对话示例默认只显示配置和调用入口，只有显式传入 `--run` 才执行指令。Web API 客户端用于连接正在运行的上位机服务；最小 Web 系统展示如何用 SDK 实现页面、后台任务、进度和结果查询，默认使用仿真控制模式。自然语言任务必须调用已经单独验证过的安全动作，不能让模型直接生成底层电机命令。

### 物体记忆与空间查询

```powershell
python example/06_world_model/world_model_quick_test.py --image 图片路径
python example/06_world_model/world_model_memory_query_test.py apple
python example/06_world_model/world_model_scan_test.py --image 图片路径 --dry-run --points 3
```

这些示例展示从图片或相机发现目标、记录观测结果、查询最近出现位置，以及在不驱动机械臂的情况下检查扫描流程。

### MuJoCo 仿真

```powershell
python example/07_simulation/mujoco_control.py
```

运行后会打开机械臂仿真窗口，可观察关节目标、预设姿态和运动效果。仿真适合学习接口和检查动作逻辑，但不能替代真实机械臂的限位、负载、碰撞与急停验证。

## 在自己的代码中调用

推荐从公开入口导入：

```python
from Embodied_SDK import MotionSDK

motion = MotionSDK()
print(motion.get_motion_params())
```

主要入口：

| Python 入口 | 能完成的工作 |
|---|---|
| `MotionSDK` | 关节运动、笛卡尔运动、状态读取和预设动作 |
| `VisualGraspSDK` | 目标坐标转换、视觉定位和抓取 |
| `FollowGraspSDK` | 连续识别目标并控制机械臂跟随 |
| `AISDK` | 文本、图像、视频、语音识别和语音合成 |
| `EmbodiedSDK` | 自然语言任务、会话、回调和具身执行 |
| `JoyconSDK` | Joy-Con 遥操作 |
| `IOSDK` | 数字输入输出和外设联动 |
| `ZDTGripperSDK` | 夹爪控制与状态读取 |
| `DigitalTwinSDK` | MuJoCo 机械臂仿真 |
| `create_motor_controller` | 创建单电机或多电机底层控制实例 |

从其他项目调用时，应保留完整的 `Embodied_SDK/` 和 `config/`。

## 配置文件分别控制什么

| 文件或目录 | 用途 |
|---|---|
| `config/motor_config.json` | 电机 ID、方向、减速比和通信参数 |
| `config/dh_parameters_config.json` | 机械臂几何参数和关节限位 |
| `config/calibration_parameter.json` | 相机与手眼标定 |
| `config/aisdk_config.yaml` | 文本、视觉、语音模型和用户自己的 API Key |
| `config/models/yolo/` | 目标检测模型和模型登记信息 |
| `config/teaching_program/` | 可重复执行的示教动作 |
| `config/vision_tasks/` | 视觉任务配置 |
| `config/urdf/` | 机械臂模型、MuJoCo 文件和网格 |

机械臂型号、DH、关节限位、电机方向、减速比、零位、TCP 和标定数据必须与实际设备一致，不能从其他型号复制或凭经验填写。

## 安全要求

- 第一次连接真机时，先确认实体急停和断电手段可用。
- 未确认电机方向、零位、减速比和关节限位前，不要执行多轴轨迹。
- 先用单轴、小角度验证，再运行完整机械臂动作。
- 相机、串口和夹爪不要被多个程序同时占用。
- 视觉抓取前必须复核标定、TCP、安全高度和工作空间。
- AI 生成的任务必须经过动作白名单和安全检查。

详细说明见[安装与安全](docs/01_installation_and_config/README.md)。遇到问题可查看[故障排查](docs/08_reference/troubleshooting.md)和[API 参考](docs/08_reference/api_reference.md)。
