# Embodied_SDK API 参考

本文列出 `Embodied_SDK` 当前公开的 Python 接口。示例中的端口、相机编号和动作目标必须按实际设备修改。

## 导入方式

```python
from Embodied_SDK import (
    HorizonArmSDK, MotionSDK, ZDTGripperSDK,
    VisualGraspSDK, FollowGraspSDK,
    AutomationExecutor, EmbodiedSDK, AISDK,
    JoyconSDK, IOSDK, DigitalTwinSDK,
)

from Embodied_SDK.depth_camera import create_depth_camera
from Embodied_SDK.world_model import ObjectMemory, PerceptionEngine
```

## 通用约定

- 关节角度单位为度。
- 笛卡尔位置和偏移量单位以当前机械臂配置及标定链路为准。
- 动作接口返回 `True` 表示调用完成，返回 `False` 表示动作未完成或被底层拒绝。
- 硬件连接、配置错误和任务失败可能抛出异常，程序应使用 `try/finally` 释放设备。
- 标记为“兼容”或“废弃”的接口只用于旧代码迁移。

## HorizonArmSDK：统一入口

```python
HorizonArmSDK(motors: dict[int, object], *, camera_id: int = 0)
```

| 参数或属性 | 类型 | 说明 |
| --- | --- | --- |
| `motors` | `dict[int, object]` | 已连接的电机控制器字典，键为电机 ID |
| `camera_id` | `int` | OpenCV 相机编号 |
| `motion` | `MotionSDK` | 运动控制 |
| `vision` | `VisualGraspSDK` | 视觉抓取 |
| `follow` | `FollowGraspSDK` | 目标跟随 |
| `embodied` | `EmbodiedSDK` | 自然语言任务 |
| `joycon` | `JoyconSDK` | Joy-Con 控制 |
| `io` | `IOSDK` | ESP32 IO |
| `digital_twin` | `DigitalTwinSDK` | MuJoCo 仿真 |

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `update_motors(motors)` | `None` | 重新绑定电机，并同步更新相关子模块 |
| `set_camera_id(camera_id)` | `None` | 更新视觉与跟随模块的相机编号 |

## MotionSDK：机械臂运动

### 设备和运行参数

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `MotionSDK()` | 实例 | 创建未绑定电机的运动 SDK |
| `bind_motors(motors, use_motor_config=True, reducer_ratios=None, directions=None)` | `None` | 绑定真实电机；默认读取当前电机配置 |
| `unbind_motors()` | `None` | 清除真实电机绑定 |
| `set_motion_params(max_speed=80, acceleration=40, deceleration=40)` | `None` | 设置当前运行态运动参数 |
| `get_motion_params()` | `dict` | 返回当前速度、加速度和减速度等参数 |
| `get_joint_angles()` | `list[float]` | 返回六轴当前输出角度 |

`reducer_ratios`、`directions` 只用于明确的硬件适配。已有配置可用时保持 `use_motor_config=True`，不要自行猜测参数。

### 运动方法

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `move_joints(joint_angles, duration=None)` | `bool` | 六轴关节绝对运动，目标应包含 6 个角度 |
| `move_joints_servo(joint_angles, duration=None, realtime_follow=False)` | `bool` | 下发最新关节目标，供连续视觉伺服使用 |
| `move_cartesian(position, orientation=None, duration=None)` | `bool` | 末端笛卡尔运动，内部执行逆运动学求解 |
| `execute_preset_action(name, speed="normal")` | `bool` | 按名称执行已配置的预设动作 |

目标不可达、未绑定电机、触发限位或底层执行失败时，动作可能返回 `False`。

### 相机和抓取运行态

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `set_camera_id(camera_id)` | `None` | 设置视觉链路使用的相机编号 |
| `set_current_camera_frame(frame)` | `None` | 更新当前 RGB 图像 |
| `set_current_depth_frame(depth_frame)` | `None` | 更新当前深度图 |
| `set_current_camera_observation(frame=..., depth_frame=..., intrinsics=..., source=..., timestamp=...)` | `None` | 一次更新完整相机观测 |
| `get_current_camera_observation()` | `dict` | 返回当前缓存的相机观测 |
| `set_grasp_params(...)` | `None` | 更新抓取姿态、TCP 偏移、深度来源和相机配置 |
| `get_grasp_params()` | `dict` | 返回当前抓取参数 |

`set_grasp_params()` 支持 `yaw`、`pitch`、`roll`、`use_dynamic_pose`、`tcp_offset_x/y/z`、`grasp_mode`、`grasp_depth`、`visual_profile`、`visual_camera_mode`、`calibration_profile`、`depth_camera_provider`、`depth_camera_rgb_index`、`depth_sampling` 和 `depth_invalid_fallback`。

这些参数必须与当前机械臂构型、相机和标定文件配套。固定姿态使用 `use_dynamic_pose=False`，动态姿态使用 `True`。

### 夹爪和底层辅助入口

| 方法或函数 | 返回 | 说明 |
| --- | --- | --- |
| `bind_claw_controller(controller)` | `None` | 绑定夹爪控制器 |
| `control_claw(action)` | `bool` | 通过已绑定控制器执行动作；新项目优先使用 `ZDTGripperSDK` |
| `get_claw_params()` | `dict` | 返回当前夹爪运行参数 |
| `set_claw_params(**kwargs)` | `None` | 废弃兼容入口 |
| `get_command_builder()` | 类 | 返回底层命令构建器，普通业务无需使用 |
| `create_motor_controller(*args, **kwargs)` | 电机控制器 | 创建 `ZDTMotorController` |
| `setup_logging(level)` | `None` | 配置 SDK 日志级别 |
| `close_all_shared_interfaces()` | `None` | 关闭共享接口，退出时调用 |
| `get_shared_interface_info()` | 对象 | 返回共享接口诊断信息 |
| `get_function_codes()` | 类 | 返回底层功能码常量 |

## ZDTGripperSDK：夹爪

```python
ZDTGripperSDK(
    *, motor=None, port=None, baudrate=115200, motor_id=7,
    close_timeout_s=None, on_close_timeout=None,
)
```

传入 `motor` 时复用已有控制器；否则通过端口参数创建夹爪连接。`close_timeout_s=None` 使用默认 30 秒。

| 方法或属性 | 返回 | 说明 |
| --- | --- | --- |
| `connect()` / `disconnect()` | `None` | 连接或断开由本实例创建的夹爪电机 |
| `is_connected()` | `bool` | 当前连接状态 |
| `close_timeout_s` | `float` | 当前闭合超时秒数 |
| `set_close_timeout(timeout_s)` | `float` | 设置有限正数秒数并返回生效值 |
| `cancel_close_timeout()` | `None` | 取消本次闭合计时 |
| `clamp(current_ma=..., slope_ma_s=1000)` | `None` | 夹紧，到时自动张开 |
| `close(current_ma=...)` | `None` | `clamp()` 的兼容名称 |
| `open(current_ma=..., slope_ma_s=1000, settle_s=0.0)` | `None` | 执行张开流程 |
| `read_physical_state()` | `dict` | 读取夹爪物理开合状态 |

`on_close_timeout` 是可选回调，用于自动张开后更新界面或日志。

## VisualGraspSDK：视觉抓取

```python
vision = VisualGraspSDK(camera_id=0)
vision.bind_motors(motors)
```

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `bind_motors(...)` | `None` | 绑定真实机械臂，约定与 `MotionSDK.bind_motors()` 一致 |
| `set_motion_params(...)` | `None` | 设置抓取运动参数 |
| `set_camera_id(camera_id)` | `None` | 切换相机 |
| `set_grasp_params(**kwargs)` | `None` | 更新抓取姿态、偏移、深度和标定配置 |
| `grasp_at_pixel(u, v)` | `bool` | 抓取图像像素点对应的位置 |
| `grasp_at_bbox(x1, y1, x2, y2)` | `bool` | 使用矩形框中心作为抓取点 |

调用抓取前必须完成相机标定，并确保输入坐标属于当前帧的原始分辨率坐标系。

## FollowGraspSDK：目标跟随

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `FollowGraspSDK(camera_id=0)` | 实例 | 创建跟随 SDK |
| `configure_follow(...)` | `None` | 设置类别、置信度、平面模式、周期、最小框和 XY 补偿 |
| `set_follow_compensation(scale_x, scale_y, offset_x, offset_y)` | `None` | 更新跟随坐标补偿 |
| `init_manual_target(frame, x1, y1, x2, y2)` | `bool` | 用当前帧矩形区域初始化手动跟踪器 |
| `follow_step(frame, target_class=None, conf_thres=None)` | `bool` | 执行一次检测、跟踪和伺服更新 |
| `start_follow_grasp(...)` | `None` | 启动内部采集与跟随线程 |
| `stop_follow_grasp()` | `None` | 停止内部线程 |
| `is_following()` | `bool` | 返回内部线程是否运行 |

自有相机循环使用 `follow_step()`；让 SDK 自己打开相机使用 `start_follow_grasp()`。

高级辅助函数：

| 函数 | 说明 |
| --- | --- |
| `resolve_planar_follow_target(...)` | 将目标世界坐标转换为平面跟随末端目标 |
| `select_follow_solution_with_limit_tolerance(...)` | 从逆解中选择接近当前姿态且满足限位容差的解 |
| `smooth_follow_joint_target(...)` | 对连续关节目标执行死区和跳变平滑 |
| `shortest_signed_joint_diff(...)` | 计算角度环绕下的最短有符号差值，从 `follow_servo` 导入 |

普通应用应使用 `FollowGraspSDK`，不要借助辅助函数绕过机械臂限位。

## AutomationExecutor：自动化执行器

`validate_recipe(recipe, config_dir)` 返回错误字符串列表，空列表表示结构和资源引用通过校验。`schema` 必须为 `horizon.mark.automation.recipe.v2`。

| 步骤类型 | 参数或资源 | provider 方法 |
| --- | --- | --- |
| `action` | `resource`，来自 `config/teaching_program/` | `run_teaching_program(resource, step)` |
| `vision` | `resource`，来自 `config/vision_tasks/` | `run_vision_task(resource, step)` |
| `place` | `resource`，来自 `config/teaching_program/` | `run_place(step)` |
| `gripper_open` | 无 | `open_gripper()` |
| `gripper_close` | 无 | `close_gripper()` |
| `grasp_ready` | 无 | `move_grasp_ready()` |
| `home` | 无 | `move_home()` |
| `initial` | 无 | `move_initial()` |
| `safe_retract` | 无 | `safe_retract(step)` |
| `wait` | `seconds`，非负数 | 无 |

provider 方法可以返回 `bool`、`(ok, message)`、`{"ok": bool, "message": str}` 或 `{"success": bool, "message": str}`。

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `AutomationExecutor(provider, status_callback=None)` | 实例 | 绑定设备实现和可选状态回调 |
| `run(recipe, config_dir=None)` | `dict` | 成功返回 `ok`、`completed_steps` 和 `name` |
| `cancel(emergency=False)` | `None` | 请求停止；急停时调用 provider 的 `emergency_stop()` |

状态回调签名为 `callback(stage, payload)`，阶段包括 `started`、`step_started`、`step_finished` 和 `finished`。执行失败抛出 `AutomationExecutionError`，主动取消抛出 `AutomationCancelled`。

## AISDK：大模型、语音和多模态

| 方法 | 关键参数 | 说明 |
| --- | --- | --- |
| `chat(prompt, provider="alibaba", model="qwen-turbo", **kwargs)` | `stream`、`use_context` 等 | 文本对话 |
| `asr(mode, provider="alibaba", **kwargs)` | `file`、`microphone`、`stream`、`keyword` | 语音识别 |
| `tts(text, mode="speaker", provider="alibaba", **kwargs)` | `file`、`speaker`、`stream` | 语音合成 |
| `multimodal(prompt, mode, provider="alibaba", **kwargs)` | `image`、`video`、`multiple_images` | 图片或视频理解 |
| `smart_chat(...)` | LLM 与 TTS provider | 文本回答并播报 |
| `smart_multimodal_chat(...)` | 图片或视频参数 | 多模态回答并播报 |
| `smart_voice_chat(...)` | 录音、LLM、TTS 参数 | 语音输入到语音回答 |
| `smart_multimodal_voice_chat(...)` | 录音和视觉参数 | 语音与视觉联合对话 |

返回结构由 provider 和是否流式输出决定。密钥、服务地址和默认模型应通过 AI 配置文件设置，不要写死在业务代码中。

`DepthEstimationSDK` 是 AI 深度估计入口，输入输出方式见 `example/04_ai_sdk/ai_sdk_examples/depth_estimation_examples.py`。

## EmbodiedSDK：具身智能

```python
EmbodiedSDK(
    *, provider="alibaba", model="qwen-turbo",
    control_mode="real_only", config_path=None,
)
```

`control_mode` 支持 `real_only`、`simulation_only` 和 `both`。

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `run_nl_instruction(instruction)` | `dict` | 完成理解、规划和执行 |
| `run_nl_instruction_stream(..., action_handler=None, progress_handler=None, completion_handler=None)` | `None` | 通过回调接收动作、进度和完成事件 |
| `execute_instruction(instruction)` | `dict` | 旧入口，兼容现有代码 |
| `try_handle_memory_query(instruction)` | `dict` 或 `None` | 尝试只用本地记忆回答 |
| `get_available_functions()` | `dict[str, str]` | 当前功能及说明 |
| `get_available_actions()` | `dict[str, list[str]]` | 动作分类和名称 |
| `clear_history()` | `None` | 清空任务历史 |
| `get_history()` / `get_dialogue_history()` | `list[dict]` | 返回任务或对话历史 |
| `get_history_count()` / `get_dialogue_history_count()` | `int` | 返回相应历史数量 |
| `get_active_task_session_payload()` | `dict` | 当前任务会话状态 |
| `has_active_task_session()` | `bool` | 是否有活动任务 |
| `is_waiting_user_within_active_session()` | `bool` | 是否等待用户确认 |
| `cancel_active_task_session(reason="")` | `bool` | 取消活动任务 |
| `set_emergency_stop_flag(flag)` | `None` | 设置全局急停标志 |
| `clear_emergency_stop_flag()` | `None` | 清除急停标志 |
| `emergency_stop()` | `None` | 触发全局急停 |

`high_level_planner` 和 `middle_level_parser` 是高级只读属性，普通业务代码使用公开指令方法即可。

## JoyconSDK：手柄控制

### 连接和模式

| 方法 | 返回或作用 |
| --- | --- |
| `bind_arm(motors, ...)` | 绑定主机械臂 |
| `set_arm2(motors, ..., preferred_side="left")` | 绑定副机械臂 |
| `attach_can_force_gripper_from_motors(motors)` | 从电机字典挂载夹爪，返回 `bool` |
| `set_claw_controller_arm2(controller)` | 给副机械臂绑定夹爪控制器 |
| `connect_joycon()` | 返回 `(left_ok, right_ok)` |
| `connect_left_joycon()` | 仅连接左手柄 |
| `set_single_left_control_enabled(enabled)` | 开关单左手柄基础控制映射 |
| `is_single_left_control_enabled()` | 返回单左手柄控制是否启用 |
| `disconnect_joycon()` | 断开手柄 |
| `start_control()` / `stop_control()` | 启动或停止控制线程 |
| `pause_control()` / `resume_control()` | 暂停或恢复输入响应 |
| `emergency_stop()` | 停止已绑定电机并置位急停 |
| `toggle_mode()` | 在关节与笛卡尔控制间切换 |
| `set_mode_cartesian()` / `set_mode_joint()` | 直接选择控制模式 |
| `set_attitude_mode(mode)` / `get_attitude_mode()` | 设置或读取姿态模式实现 |
| `enable_attitude(mode="joint")` / `disable_attitude_mode()` | 启用或退出姿态控制 |
| `enable_attitude_mode()` | 按当前所选实现启用姿态模式的兼容入口 |
| `set_attitude_mode2_enabled(enabled)` | 在启用姿态模式前开关模式 2 |
| `set_dual_attitude_enabled(enabled)` | 开关双臂姿态模式 |
| `set_dual_arm_binding(right_arm_index, left_arm_index)` | 设置左右手柄对应机械臂 |
| `set_preferred_side(side)` | 设置主臂监听侧 |
| `move_to_joycon_start_pose(force=False)` | 移动到配置定义的接管起始姿态 |
| `move_to_home()` | 移动到软件定义的 home 姿态 |
| `home_to_hardware_zero()` | 移动到驱动器保存的硬件零位 |

### 参数、状态和按键

| 方法或属性 | 说明 |
| --- | --- |
| `increase_speed()` / `decrease_speed()` | 调整速度等级 |
| `set_stick_deadzone(deadzone)` | 设置摇杆死区 |
| `configure_cartesian(...)` | 配置位置、旋转步长和最大速度 |
| `configure_joint(...)` | 配置角度步长、速度和加减速度 |
| `configure_speed_levels(...)` | 配置速度等级数组 |
| `configure_workspace(...)` | 配置工作空间限制 |
| `set_joint_limits(limits=None)` | 设置六轴限位，必须使用已确认参数 |
| `params` / `joint_limits` / `workspace_limits` | 当前控制参数和限制 |
| `get_left_joycon_status()` / `get_right_joycon_status()` | 按键、摇杆、电池和 IMU 状态 |
| `get_input_status()` | 左右手柄原始输入 |
| `get_status()` / `get_status_arm2()` | 主臂或副臂控制状态 |
| `get_frequency_diagnostics()` | 控制循环频率诊断 |
| `set_right_stick_callback(callback)` | 设置右摇杆按下回调，兼容旧的数据采集接线 |
| `set_r_zr_callback(callback)` | 设置 R 与 ZR 组合键回调，兼容旧的数据采集接线 |
| `clear_data_collection_callbacks()` | 清除旧的数据采集回调 |
| `configure_data_collection_triggers(...)` | 配置录制与保存退出触发键 |
| `get_data_collection_triggers()` | 返回当前数据采集触发键配置 |
| `configure_button_mapping(...)` | 配置通用按键映射 |
| `clear_button_mapping()` / `get_button_mapping()` | 清除或读取映射 |
| `register_button_action_handler(name, handler)` | 注册自定义动作处理器 |
| `unregister_button_action_handler(name)` | 删除自定义动作处理器 |

`configure_gripper_angles()` 是废弃兼容入口，当前夹爪不使用角度参数。

## IOSDK：ESP32 IO

```python
io = IOSDK(port="COM3", baudrate=115200, timeout=1.0)
```

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `connect()` / `disconnect()` | `bool` / `None` | 连接或断开 ESP32 |
| `read_di_states()` | `list[bool]` 或 `None` | 读取 8 路 DI |
| `read_di(pin)` | `bool` 或 `None` | 读取 `0-7` 中的一路 DI |
| `set_do(pin, state)` | `bool` | 设置一路 DO |
| `set_do_all(states)` | `bool` | 一次设置 8 路 DO |
| `read_do_states()` | `list[bool]` 或 `None` | 读取全部 DO |
| `pulse_do(pin, duration=0.1)` | `bool` | 输出指定秒数的脉冲 |
| `reset_all_do()` | `bool` | 全部 DO 复位为低电平 |
| `get_version()` | `str` 或 `None` | 读取固件版本 |
| `get_status()` | `dict` 或 `None` | 读取控制器状态 |
| `configure_di_pullup(pin, enable)` | `bool` | 配置 DI 上拉 |
| `configure_di_interrupt(pin, mode)` | `bool` | 配置 DI 中断模式 |
| `read_interrupt_status()` | `list[int]` 或 `None` | 返回触发中断的 DI 编号 |

## 深度相机

`create_depth_camera(camera_type="orbbec", **kwargs)` 返回统一的 `BaseDepthCamera` 接口。`camera_type="external"` 时可通过 `ExternalDepthCamera` 接入用户提供的 RGB 和深度回调。

公开类型：`BaseDepthCamera`、`CameraIntrinsics`、`CameraType`、`DepthCameraConfig`、`DepthCameraFactory`、`ExternalDepthCamera`、`OrbbecCamera` 和 `OrbbecFrame`。

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `connect()` / `disconnect()` | `bool` / `None` | 启动或停止相机 |
| `read_rgb()` | NumPy 图像或 `None` | 读取 RGB 帧 |
| `read_depth()` | NumPy 深度图或 `None` | 读取深度帧 |
| `get_intrinsics()` | `CameraIntrinsics` | 返回相机内参 |

## DigitalTwinSDK：MuJoCo 仿真

```python
sim = DigitalTwinSDK(
    model_path="config/urdf/mjmodel.xml",
    enable_viewer=True,
    preset_actions_path="config/embodied_config/preset_actions.json",
)
```

| 方法 | 返回 | 说明 |
| --- | --- | --- |
| `start_simulation()` / `stop_simulation()` | `bool` / `None` | 启动或停止仿真 |
| `is_running()` | `bool` | 仿真是否运行 |
| `get_status()` | `SimulationStatus` | 返回运行状态快照 |
| `set_motion_params(...)` / `get_motion_params()` | `None` / `dict` | 设置或读取仿真运动参数 |
| `move_joints(angles, duration=None)` | `bool` | 仿真关节运动，不影响实机 |
| `move_cartesian(position, orientation=None, duration=None)` | `bool` | 仿真末端运动和 IK |
| `set_joint_angles(angles)` | `bool` | 直接设置仿真角度，不做规划 |
| `get_joint_angles()` | `list[float]` 或 `None` | 读取仿真角度 |
| `execute_preset_action(name, speed="normal")` | `bool` | 执行仿真预设动作 |
| `clear_trajectory()` | `bool` | 清空显示轨迹 |

## 世界模型

| 导出 | 用途 |
| --- | --- |
| `ObjectMemory` | 保存和更新被感知对象 |
| `MemoryQuery` | 查询对象记忆 |
| `PerceptionEngine` | 处理当前感知结果 |
| `HybridPerceptionEngine` | 融合多种感知来源 |
| `MultimodalPerceptionEngine` | 处理多模态感知输入 |
| `PerceptionDrainWorker` | 后台消费感知队列 |
| `ScanScheduler` | 调度主动扫描 |
| `SelfModel` | 保存机械臂自身状态 |
| `EventEngine` / `EventType` | 发布和分类世界模型事件 |
| `default_world_model_db_path` | 返回默认世界模型数据库路径 |

先运行 `example/06_world_model/` 中的快速测试，再按具体类的构造签名接入。

## 错误处理模板

```python
from Embodied_SDK import close_all_shared_interfaces

try:
    # 创建 SDK、连接设备并执行任务。
    ...
except KeyboardInterrupt:
    print("用户停止任务")
except Exception as exc:
    print(f"执行失败：{exc}")
finally:
    close_all_shared_interfaces()
```

视觉跟随、自动化和具身智能还应在 `finally` 中停止相应线程或活动任务，避免后台任务继续使用相机和串口。
