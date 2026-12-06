# HorizonArm 3.0 Python SDK 开发指南

`Embodied_SDK` 是 Horizon 机械臂面向 Python 二次开发提供的公开接口包，可用于独立脚本、Web 后端、ROS2 节点和算法验证程序。

本目录包含高层 API（`HorizonArmSDK`、`MotionSDK`、`EmbodiedSDK` 等）以及核心子包 `Horizon_Core/`。每个公开类、构造参数、方法、返回值和调用关系见 [API_REFERENCE.md](API_REFERENCE.md)。

## 从哪个 SDK 开始

| 开发目标 | 推荐入口 | 典型用途 |
| --- | --- | --- |
| 统一管理多项能力 | `HorizonArmSDK` | 同时使用运动、视觉、手柄、IO 和仿真 |
| 关节或笛卡尔运动 | `MotionSDK` | 读取关节角、运动、预设动作 |
| 夹爪开合 | `ZDTGripperSDK` | 独立控制夹爪和闭合超时自动张开 |
| 点选或框选抓取 | `VisualGraspSDK` | 把图像目标转换为抓取动作 |
| 目标跟随 | `FollowGraspSDK` | YOLO 或手动框选目标的连续视觉伺服 |
| 自动化任务 | `AutomationExecutor` | 串联示教、视觉、夹爪、等待和放置步骤 |
| 自然语言任务 | `EmbodiedSDK` | 对话、规划、执行和任务会话管理 |
| 大模型、语音、多模态 | `AISDK` | LLM、ASR、TTS、图片或视频理解 |
| Joy-Con 控制 | `JoyconSDK` | 单臂、双臂、姿态控制和按键映射 |
| ESP32 IO | `IOSDK` | DI、DO、脉冲、中断和状态读取 |
| RGB-D 相机 | `create_depth_camera` | 奥比中光或用户自定义帧源 |
| 无实机验证 | `DigitalTwinSDK` | MuJoCo 运动仿真 |
| 世界状态与记忆 | `Embodied_SDK.world_model` | 对象记忆、感知和扫描调度 |

只需要一项能力时，建议直接创建对应子 SDK。`HorizonArmSDK` 会同时初始化多个子模块，适合已经准备好完整运行环境的应用。

边界约定：
- 顶层 `Embodied_SDK/*.py` 主要放对外 SDK；
- `Embodied_SDK/Horizon_Core/core/embodied_core/` 主要放具身内部执行链路；
- 业务侧关节、笛卡尔、夹爪控制请优先走 `MotionSDK` / `VisualGraspSDK` / `ZDTGripperSDK`；
- `embodied_func.py`、`internal_motion_executor.py`、`gateway.get_embodied_module()` 属于内部能力面，不建议作为业务层直接控制入口。

## 使用方式

将**仓库根目录**加入 `PYTHONPATH`（或从项目根运行脚本），例如：

```python
from Embodied_SDK import HorizonArmSDK, Horizon_Core
from Embodied_SDK.Horizon_Core import gateway
```

- 推荐业务代码优先通过 `Embodied_SDK` 暴露的 SDK 类访问能力。
- `gateway` 更适合核心模块扩展、内部接线或高级集成场景，不建议直接把业务层运动指令下发到具身内部短名函数。
- 完整上位机工程还需同级目录下的 `Main_UI/`、`config/` 等；若仅做算法/控制二次开发，可按需只拷贝本目录及 `config/`。

### 首次运行

开发包解压后应保留 `Embodied_SDK/`、`config/`、`example/` 和依赖文件的相对位置。

先从开发包根目录运行导入检查：

```powershell
python example/00_basic_checks/00_sdk_import_check.py
```

然后运行只读取状态的最小示例，再进行小范围实机动作：

```powershell
python example/00_basic_checks/01_motion_sdk_minimal.py
```

### 最小运动代码

```python
from Embodied_SDK import MotionSDK, close_all_shared_interfaces

motion = MotionSDK()
motion.bind_motors(motors)  # motors 是已经连接的 {电机ID: 控制器} 字典

try:
    current = motion.get_joint_angles()
    target = current.copy()
    target[5] += 5.0
    if not motion.move_joints(target, duration=2.0):
        raise RuntimeError("关节运动未完成")
finally:
    close_all_shared_interfaces()
```

串口、波特率、电机编号和目标角度必须使用设备实际配置。首次实机测试应保持人员可随时断电，并在已确认的安全姿态下使用小角度、低速度动作。

### 自动化配方

`AutomationExecutor` 可以依次运行示教器任务、视觉任务、夹爪、等待和放置步骤。动作或视觉步骤的 `resource` 必须来自已经保存的资源文件，不能只填写一个名称。

调用 `validate_recipe(recipe, config_dir)` 或 `AutomationExecutor.run(recipe, config_dir)` 时，应传入包含 `teaching_program/` 和 `vision_tasks/` 的配置目录。资源为空、文件不存在或未提供配置目录时，SDK 会在执行任何动作前返回错误。

### 夹爪闭合保护

`ZDTGripperSDK` 的 `close()` 和 `clamp()` 默认在闭合 30 秒后自动张开。该功能位于 SDK 底层，因此上位机、具身智能、遥控和用户代码都会生效。

需要延长时，可在创建控制器时传入 `close_timeout_s`，或在运行中调用 `set_close_timeout()`；仅接受正数秒数，不设业务上限：

```python
gripper = ZDTGripperSDK(motor=motors[7], close_timeout_s=45)
gripper.set_close_timeout(60)
gripper.close()
```

## LeRobot 边界

当前仓库不包含 LeRobot 训练和部署源码。`data/lerobot/` 仅作为数据与标定输出入口，不应把外部 LeRobot 环境依赖安装进主上位机环境。

## 示例代码导航

| 功能 | 示例位置 |
| --- | --- |
| 公开接口导入检查 | `example/00_basic_checks/00_sdk_import_check.py` |
| 最小运动控制 | `example/00_basic_checks/01_motion_sdk_minimal.py` |
| SDK 快速入门 | `example/01_quickstart/sdk_quickstart.py` |
| 电机、IO、手柄、视觉和仿真 | `example/02_motion_control/control_sdk_examples/` |
| RGB-D 相机 | `example/03_vision_grasp/depth_camera_test.py` |
| LLM、ASR、TTS 和多模态 | `example/04_ai_sdk/ai_sdk_examples/` |
| 具身智能 | `example/05_embodied_intelligence/embodied_sdk_examples/` |
| 世界模型 | `example/06_world_model/` |
| MuJoCo | `example/07_simulation/mujoco_control.py` |

建议按 `example/README.md` 的顺序学习：示例展示完整流程，[API_REFERENCE.md](API_REFERENCE.md) 解释每个调用。

## 常见问题

- 找不到 `Embodied_SDK`：从开发包根目录运行，或把该目录加入 `PYTHONPATH`。
- 缺少 DLL、PYD 或函数：确认开发包完整解压，不要单独复制封装文件，并使用开发包要求的 Python 位数。
- 串口被占用：关闭上位机或其他控制进程，并在退出前调用 `close_all_shared_interfaces()`。
- 运动返回 `False`：检查电机连接、绑定字典、目标可达性、限位和急停状态，不要通过扩大关节限位处理失败。
- 视觉抓取偏差：检查相机、标定文件、分辨率、深度来源和机械臂配置是否属于同一套硬件。
