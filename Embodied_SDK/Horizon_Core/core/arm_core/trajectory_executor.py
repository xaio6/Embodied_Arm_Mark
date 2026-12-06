#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
空间轨迹执行器
负责笛卡尔轨迹和关节空间轨迹的规划、求解和速度同步计算
"""

import numpy as np
import time
from typing import List, Tuple, Optional, Dict, Any


def _should_log(log_dict: dict, key: str, interval: float = 2.0) -> bool:
    """检查是否应该输出日志（频率控制）"""
    current_time = time.time()
    if key not in log_dict or current_time - log_dict[key] >= interval:
        log_dict[key] = current_time
        return True
    return False


class CartesianTrajectoryExecutor:
    """笛卡尔空间轨迹执行器"""
    
    def __init__(self, kinematics, cartesian_interpolator, motor_config_manager, ik_solver=None):
        """
        初始化轨迹执行器
        
        Args:
            kinematics: 运动学计算器
            cartesian_interpolator: 笛卡尔空间插补器
            motor_config_manager: 电机配置管理器
            ik_solver: 逆运动学解选择器（可选，用于调用外部的select_closest_solution）
        """
        self.kinematics = kinematics
        self.cartesian_interpolator = cartesian_interpolator
        self.motor_config_manager = motor_config_manager
        self.ik_solver = ik_solver
        
        # 速度平滑滤波器（减少抖动）
        self.previous_speeds = [0.0] * 6  # 上一次的速度
        self.speed_filter_alpha = 0.2  # 低通滤波系数（0-1，越小越平滑）
        
        # 角度平滑处理
        self._last_motor_angles = {}  # 每个电机的上一次角度
        
        # 轨迹执行状态
        self.trajectory_points = []
        self.current_index = 0
        self.is_executing = False
        self.last_generation_error = ""
        self._boundary_snap_count = 0
        
    def plan_cartesian_trajectory(self, start_position: np.ndarray, start_orientation: np.ndarray,
                                end_position: np.ndarray, end_orientation: np.ndarray,
                                max_linear_velocity: float = 50.0, max_angular_velocity: float = 30.0,
                                max_linear_acceleration: float = 100.0, max_angular_acceleration: float = 60.0) -> bool:
        """
        规划笛卡尔空间轨迹
        
        Args:
            start_position: 起始位置 [x, y, z] mm
            start_orientation: 起始姿态 [yaw, pitch, roll] 度
            end_position: 结束位置 [x, y, z] mm  
            end_orientation: 结束姿态 [yaw, pitch, roll] 度
            max_linear_velocity: 最大线性速度 mm/s
            max_angular_velocity: 最大角速度 deg/s
            max_linear_acceleration: 最大线性加速度 mm/s²
            max_angular_acceleration: 最大角加速度 deg/s²
            
        Returns:
            bool: 规划是否成功
        """
        try:
            # ✅ 欧拉角“等价表示”消歧（最短角差）：
            # 在 ZYX 欧拉表示下，同一姿态可对应多组角度（尤其在 ±180° 附近）。
            # 若 end_orientation 发生等价跳变（例如 roll: -180° <-> +180°），
            # 直接插补会被认为要转“360°大圈” → 轨迹时长/点数暴增 → ESP 一次性下发容易触发 0x7003。
            # 这里将 end_orientation 归一化为“相对 start_orientation 的最短角差”，不改变目标姿态，仅避免大圈。
            def _wrap180(d: float) -> float:
                x = (float(d) + 180.0) % 360.0 - 180.0
                return 180.0 if x == -180.0 else x

            try:
                s = np.array(start_orientation, dtype=float).reshape(3)
                e = np.array(end_orientation, dtype=float).reshape(3)
                for k in range(3):
                    e[k] = s[k] + _wrap180(e[k] - s[k])
                end_orientation = e
            except Exception:
                # 若形状异常则保持原值（宁可不修复也不引入新异常）
                pass

            # 构建路径点（保持姿态不变或线性插值）
            waypoints = [
                (start_position, start_orientation),
                (end_position, end_orientation)
            ]
            
            # 规划笛卡尔轨迹（使用用户设置的参数）
            success = self.cartesian_interpolator.plan_trajectory(
                waypoints=waypoints,
                max_linear_velocity=max_linear_velocity,
                max_angular_velocity=max_angular_velocity,
                max_linear_acceleration=max_linear_acceleration,
                max_angular_acceleration=max_angular_acceleration
            )
            
            if not success:
                print("❌ 笛卡尔轨迹规划失败")
                return False
            
            print(f"✅ 笛卡尔轨迹规划成功，总时长: {self.cartesian_interpolator.duration:.2f}秒")
            return True
            
        except Exception as e:
            print(f"❌ 笛卡尔轨迹规划异常: {e}")
            return False
    
    def generate_trajectory_points(self, current_joint_angles: List[float], 
                                 dt: float = 0.02) -> List[Dict[str, Any]]:
        """
        生成轨迹点序列
        
        Args:
            current_joint_angles: 当前关节角度
            dt: 控制周期（秒）
            
        Returns:
            List[Dict]: 轨迹点列表，每个点包含时间、关节角度和速度信息
        """
        try:
            self.last_generation_error = ""
            self._boundary_snap_count = 0
            total_time = self.cartesian_interpolator.duration
            t = 0.0
            
            # 收集所有时刻的关节角度和速度
            trajectory_points = []
            previous_joint_angles = np.array(current_joint_angles.copy())
            
            print(f"📐 开始收集笛卡尔轨迹点（带速度前馈）...")
            
            sample_times = []
            while t <= total_time:
                sample_times.append(t)
                t += dt
            if not sample_times or abs(sample_times[-1] - total_time) > 1e-9:
                sample_times.append(total_time)

            for t in sample_times:
                # 获取当前时刻的笛卡尔状态（包括速度）
                pos, orient, lin_vel, ang_vel, _, _ = self.cartesian_interpolator.get_cartesian_states(t)
                
                # 构造目标变换矩阵
                target_transform = self._pose_to_transform(pos.tolist(), orient.tolist())
                
                # 逆运动学求解
                solutions = self.kinematics.inverse_kinematics(target_transform, return_all=True)
                
                if not solutions:
                    self.last_generation_error = f"轨迹 {t:.2f} 秒处没有逆运动学解"
                    print(f"❌ {self.last_generation_error}")
                    return []

                # 只选择限位内且与上一时刻连续的解。禁止为了凑齐轨迹
                # 在没有合法解时退回越限解，避免上传阶段才突然拒绝。
                best_solution = self._select_best_ik_solution(solutions, previous_joint_angles)
                if best_solution is None:
                    best_solution = self._select_verified_boundary_solution(
                        solutions,
                        previous_joint_angles,
                        target_transform,
                    )
                if best_solution is None:
                    detail = self._describe_ik_limit_rejection(solutions)
                    self.last_generation_error = (
                        f"轨迹 {t:.2f} 秒处没有关节限位内的逆运动学解"
                        + (f"：{detail}" if detail else "")
                    )
                    print(f"❌ {self.last_generation_error}")
                    return []

                # 计算关节速度（用于速度前馈）
                if t > 0 and len(trajectory_points) > 0:
                    last_joints = trajectory_points[-1]['joints']
                    joint_velocities = (best_solution - last_joints) / dt
                else:
                    joint_velocities = np.zeros(6)

                trajectory_points.append({
                    'time': t,
                    'joints': best_solution.copy(),
                    'velocities': joint_velocities
                })
                previous_joint_angles = best_solution
            
            if len(trajectory_points) < 2:
                print("❌ 轨迹点不足，无法执行")
                return []
            
            print(f"✅ 收集到 {len(trajectory_points)} 个轨迹点")
            if self._boundary_snap_count:
                print(
                    "IK边界数值残差复核完成: "
                    f"{self._boundary_snap_count} 个采样点吸附到配置限位"
                )
            
            # 重置速度滤波器和角度历史
            self.previous_speeds = [0.0] * 6
            self._last_motor_angles.clear()
            
            self.trajectory_points = trajectory_points
            self.current_index = 0
            self.is_executing = True
            
            return trajectory_points
            
        except Exception as e:
            self.last_generation_error = f"{type(e).__name__}: {e}"
            print(f"❌ 轨迹点生成失败: {e}")
            return []

    def _describe_ik_limit_rejection(self, solutions: List) -> str:
        limits = getattr(self.kinematics, "joint_limits", None)
        if not isinstance(limits, (list, tuple)) or len(limits) < 6:
            return ""
        best = None
        for solution in solutions or []:
            try:
                values = np.array(solution, dtype=float).reshape(-1)[:6]
            except Exception:
                continue
            violations = []
            excess_total = 0.0
            for index, value in enumerate(values):
                wrapped = (float(value) + 180.0) % 360.0 - 180.0
                minimum, maximum = float(limits[index][0]), float(limits[index][1])
                if wrapped < minimum:
                    excess = minimum - wrapped
                elif wrapped > maximum:
                    excess = wrapped - maximum
                else:
                    continue
                excess_total += excess
                violations.append(
                    f"J{index + 1}={wrapped:.3f}°，限位[{minimum:.3f}°, {maximum:.3f}°]"
                )
            if violations and (best is None or excess_total < best[0]):
                best = (excess_total, violations)
        return "；".join(best[1]) if best is not None else ""

    def _select_verified_boundary_solution(
        self,
        solutions: List,
        reference_angles: np.ndarray,
        target_transform: np.ndarray,
        boundary_tolerance_deg: float = 0.05,
        position_tolerance_mm: float = 0.25,
        orientation_tolerance_deg: float = 0.05,
    ) -> Optional[np.ndarray]:
        """Accept tiny analytical IK residue only after forward-pose verification."""
        limits = getattr(self.kinematics, "joint_limits", None)
        if not isinstance(limits, (list, tuple)) or len(limits) < 6:
            return None

        try:
            reference = np.array(reference_angles, dtype=float).reshape(-1)[:6]
            target = np.array(target_transform, dtype=float).reshape(4, 4)
        except Exception:
            return None

        accepted = []
        for solution in solutions or []:
            try:
                raw = np.array(solution, dtype=float).reshape(-1)[:6]
            except Exception:
                continue
            if raw.size != 6 or not np.all(np.isfinite(raw)):
                continue

            projected = []
            snapped = False
            valid = True
            for index, value in enumerate(raw):
                minimum = float(limits[index][0])
                maximum = float(limits[index][1])
                turns = range(-2, 3)
                equivalents = [float(value) + 360.0 * turn for turn in turns]
                candidates = [
                    candidate
                    for candidate in equivalents
                    if minimum - boundary_tolerance_deg
                    <= candidate
                    <= maximum + boundary_tolerance_deg
                ]
                if not candidates:
                    valid = False
                    break
                candidate = min(
                    candidates,
                    key=lambda item: abs(item - float(reference[index])),
                )
                if candidate < minimum:
                    candidate = minimum
                    snapped = True
                elif candidate > maximum:
                    candidate = maximum
                    snapped = True
                projected.append(candidate)

            if not valid or not snapped:
                continue

            candidate = np.array(projected, dtype=float)
            try:
                actual = np.array(
                    self.kinematics.forward_kinematics(candidate.tolist()),
                    dtype=float,
                ).reshape(4, 4)
            except Exception:
                continue

            position_error = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
            relative_rotation = target[:3, :3].T @ actual[:3, :3]
            cosine = float(
                np.clip((np.trace(relative_rotation) - 1.0) / 2.0, -1.0, 1.0)
            )
            orientation_error = float(np.degrees(np.arccos(cosine)))
            if (
                position_error > position_tolerance_mm
                or orientation_error > orientation_tolerance_deg
            ):
                continue

            distance = float(np.linalg.norm(candidate - reference))
            accepted.append(
                (distance, candidate, position_error, orientation_error)
            )

        if not accepted:
            return None
        accepted.sort(key=lambda item: item[0])
        _, candidate, position_error, orientation_error = accepted[0]
        self._boundary_snap_count += 1
        if self._boundary_snap_count == 1:
            print(
                "IK边界数值残差已验证吸附: "
                f"位置误差={position_error:.4f}mm, "
                f"姿态误差={orientation_error:.4f}°"
            )
        return candidate
    
    def get_next_motor_commands(self, current_output_angles: List[float], 
                              speed_setting: int) -> Tuple[List[Dict], Dict[str, Any]]:
        """
        获取下一个控制周期的电机命令
        
        Args:
            current_output_angles: 当前输出端角度
            speed_setting: 速度设置
            
        Returns:
            Tuple[List[Dict], Dict]: (电机命令列表, 执行信息)
        """
        if not self.is_executing or self.current_index >= len(self.trajectory_points):
            return [], {'finished': True}
        
        try:
            dt = 0.02  # 20ms控制周期，与生成轨迹时保持一致
            
            # 获取当前轨迹点
            point = self.trajectory_points[self.current_index]
            joint_angles = point['joints']
            joint_velocities = point.get('velocities', np.zeros(6))
            
            # 获取下一个点（如果存在）
            if self.current_index < len(self.trajectory_points) - 1:
                next_point = self.trajectory_points[self.current_index + 1]
                next_angles = next_point['joints']
            else:
                # 最后一个点，目标就是当前点
                next_angles = joint_angles
            
            # 计算每个关节在当前规划步长内需要移动的角度差
            # 这里完全基于规划轨迹（joint_angles -> next_angles），
            # 确保理论时间尺度只由轨迹决定，而不是由当前跟随误差反向“调节”。
            angle_deltas = []
            for j in range(6):
                delta = abs(next_angles[j] - joint_angles[j])
                angle_deltas.append(delta)
            
            # 找出最大角度差（决定同步时间的关节）
            max_delta = max(angle_deltas) if max(angle_deltas) > 0.01 else 0.01
            
            # === 基于“统一时间尺度”的方式计算本规划步的目标速度 ===
            # 思路：
            #   1. 假设本规划步在时间 T 内完成；
            #   2. 希望最大电机RPM不超过 speed_setting；
            #   3. 对每个关节，有：delta_j(°) * reducer_ratio_j / (6 * T) <= speed_setting；
            #   4. 因此 T >= max_j [ delta_j * reducer_ratio_j / (6 * speed_setting) ]。
            #   最终取一个满足上述条件、且不小于 dt 的 T，然后反推各关节的 RPM。
            # 对于笛卡尔直线运动，速度主要由笛卡尔参数控制，
            # 这里将电机端RPM上限固定为电机能力上限（约束在安全范围内），
            # 不再额外受上位机的speed_setting限制，避免用户调高线速度却被RPM上限“吃掉”。
            max_allowed_speed = 3000
            min_T = dt  # 不允许比控制周期更短
            segment_T = min_T
            if max_allowed_speed > 0:
                for j in range(6):
                    if angle_deltas[j] <= 0.005:
                        continue
                    reducer_ratio_tmp = self.motor_config_manager.get_motor_reducer_ratio(j + 1)
                    # 该关节在速度上限下完成本步所需的最短时间
                    t_j = (angle_deltas[j] * reducer_ratio_tmp) / (6.0 * max_allowed_speed)
                    if t_j > segment_T:
                        segment_T = t_j
            # 允许略大于理论最小时间，以减少过大RPM
            if segment_T < min_T:
                segment_T = min_T

            # 构建电机命令数据
            motor_commands = []
            sync_speeds = []  # 记录同步速度
            
            for j in range(6):
                motor_id = j + 1
                
                # 计算电机角度
                # 笛卡尔直线运行优先保证几何精度，这里不再对角度做额外平滑处理，
                # 直接采用当前规划出的目标角度，避免“先前后抖一下再纠正”的现象。
                raw_angle = self._get_actual_angle(joint_angles[j], motor_id)
                actual_angle = raw_angle
                
                # 计算同步速度（确保所有关节在 segment_T 时间内到达下一规划点）+ 平滑处理
                if angle_deltas[j] > 0.005:  # 降低阈值，更精细控制
                    reducer_ratio_tmp = self.motor_config_manager.get_motor_reducer_ratio(motor_id)
                    # 输出端角速度(°/s)
                    output_speed_deg_per_sec = angle_deltas[j] / segment_T if segment_T > 1e-6 else 0.0
                    # 转换为电机端速度并转RPM
                    motor_speed_deg_per_sec = output_speed_deg_per_sec * reducer_ratio_tmp
                    raw_speed = motor_speed_deg_per_sec / 6.0
                    
                    # 速度平滑滤波（低通滤波器）
                    # filtered_speed = α * new_speed + (1-α) * old_speed
                    filtered_speed = (self.speed_filter_alpha * raw_speed + 
                                    (1 - self.speed_filter_alpha) * self.previous_speeds[j])
                    
                    # 限制速度范围，避免超出电机能力
                    min_speed = 8   # 降低最小速度减少低速抖动
                    max_speed = max_allowed_speed

                    sync_speed = max(min_speed, min(filtered_speed, max_speed))
                    
                    # 更新历史速度
                    self.previous_speeds[j] = sync_speed
                else:
                    # 几乎不动的关节，逐渐减速到最小值
                    sync_speed = max(8, self.previous_speeds[j] * 0.9)
                    self.previous_speeds[j] = sync_speed
                
                sync_speeds.append(f"J{j+1}:{sync_speed:.0f}RPM")
                
                # 构建电机命令数据
                motor_commands.append({
                    'motor_id': motor_id,
                    'position': actual_angle,
                    'speed': int(sync_speed)
                })
            
            # 计算自适应控制周期
            avg_speed = sum([cmd['speed'] for cmd in motor_commands]) / len(motor_commands)
            # 为了降低总线压力、提高通信稳定性，这里整体放慢发送频率
            if avg_speed > 150:
                next_interval = 25  # 25ms
            elif avg_speed > 50:
                next_interval = 30  # 30ms
            else:
                next_interval = 40  # 40ms
            
            # 执行信息
            execution_info = {
                'finished': False,
                'progress': (self.current_index / len(self.trajectory_points)) * 100,
                'sync_speeds': sync_speeds,
                'angle_deltas': [f'J{i+1}:{d:.3f}°' for i, d in enumerate(angle_deltas)],
                'max_delta': max_delta,
                'avg_speed': avg_speed,
                'next_interval': next_interval,
                'target_joint_angles': joint_angles.tolist()
            }
            
            # 增加索引
            self.current_index += 1
            
            return motor_commands, execution_info
            
        except Exception as e:
            print(f"❌ 获取电机命令失败: {e}")
            self.is_executing = False
            return [], {'finished': True, 'error': str(e)}
    
    def stop_execution(self):
        """停止轨迹执行"""
        self.is_executing = False
        self.current_index = 0
        print("🛑 笛卡尔轨迹执行已停止")
    
    def reset(self):
        """重置执行器状态"""
        self.trajectory_points.clear()
        self.current_index = 0
        self.is_executing = False
        self.previous_speeds = [0.0] * 6
        self._last_motor_angles.clear()
    
    def _pose_to_transform(self, position: List[float], orientation: List[float]) -> np.ndarray:
        """将位置和欧拉角转换为4x4变换矩阵"""
        # 位置向量
        pos = np.array(position)
        
        # 欧拉角转旋转矩阵（ZYX顺序）
        yaw, pitch, roll = np.deg2rad(orientation)
        
        # 计算旋转矩阵
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        cp = np.cos(pitch)
        sp = np.sin(pitch)
        cr = np.cos(roll)
        sr = np.sin(roll)
        
        R = np.array([
            [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
            [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
            [-sp, cp*sr, cp*cr]
        ])
        
        # 构造4x4变换矩阵
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = pos
        
        return T
    
    def _select_best_ik_solution(self, solutions: List, reference_angles: np.ndarray) -> Optional[np.ndarray]:
        """选择最佳逆运动学解（连续性优先），并在返回前应用关节限位/角度归一化。

        这是“笛卡尔旋转/姿态插补不乱跳”的关键：IK 通常有多解，若每个点都取第一个解，
        解的枚举顺序一旦变化就会出现“支路跳变”→ 关节大幅突变 → 末端乱甩/缩成一团。
        """
        if not solutions:
            return None

        # ---- 优先使用运动学模块自带的“最近解”选择器（考虑±180边界） ----
        try:
            if hasattr(self.kinematics, "select_closest_solution"):
                ref_list = reference_angles.tolist() if isinstance(reference_angles, np.ndarray) else list(reference_angles)
                r = self.kinematics.select_closest_solution(solutions, ref_list)
                if isinstance(r, dict) and r.get("normalized", None) is not None:
                    cand = np.array(r["normalized"], dtype=float)
                    # 严格关节限位筛一下（若超限则继续走后备逻辑）
                    try:
                        if hasattr(self.kinematics, "check_joint_limits") and self.kinematics.check_joint_limits(cand.tolist()):
                            return cand
                    except Exception:
                        return cand
        except Exception:
            pass

        # ---- 后备：内部“最接近 reference”的选择（带限位筛选 + 周期角差） ----
        try:
            ref = np.array(reference_angles, dtype=float).reshape(-1)
        except Exception:
            ref = np.array([0, 0, 0, 0, 0, 0], dtype=float)

        def _wrap_deg(a: float) -> float:
            # 映射到 (-180, 180]
            x = (float(a) + 180.0) % 360.0 - 180.0
            return 180.0 if x == -180.0 else x

        best = None
        best_dist = float("inf")

        # 只接受满足关节限位的候选；没有合法解时由调用方停止整条轨迹。
        for require_limits in (True,):
            best = None
            best_dist = float("inf")
            for sol in solutions:
                if sol is None:
                    continue
                try:
                    s = np.array(sol, dtype=float).reshape(-1)
                except Exception:
                    continue
                if s.size < 6:
                    continue

                # 只取前6轴，并做角度归一化
                s6 = np.array([_wrap_deg(v) for v in s[:6]], dtype=float)

                if require_limits:
                    try:
                        if hasattr(self.kinematics, "check_joint_limits") and (not self.kinematics.check_joint_limits(s6.tolist())):
                            continue
                    except Exception:
                        # 无法检查限位就当作通过
                        pass

                # 计算周期角差距离（最小化“跨 ±180”误判）
                d2 = 0.0
                for j in range(6):
                    diff = abs(_wrap_deg(s6[j] - ref[j]))
                    if diff > 180.0:
                        diff = 360.0 - diff
                    d2 += diff * diff

                if d2 < best_dist:
                    best_dist = d2
                    best = s6

            if best is not None:
                return np.array(best, dtype=float)

        return None
    
    def _get_actual_angle(self, output_angle: float, motor_id: int) -> float:
        """根据减速比和方向设置计算实际发送给电机的角度"""
        # 获取对应电机的减速比和方向
        reducer_ratio = self.motor_config_manager.get_motor_reducer_ratio(motor_id)
        direction = self.motor_config_manager.get_motor_direction(motor_id)
        
        # 示教器中用户输入的总是输出端角度，需要乘以减速比得到电机端角度
        # 然后应用方向修正：正向=1，反向=-1
        motor_angle = output_angle * reducer_ratio * direction
        
        return motor_angle
    
    def _smooth_angle_transition(self, target_angle: float, motor_id: int) -> float:
        """
        平滑角度过渡，减少突变导致的抖动
        
        Args:
            target_angle: 目标角度
            motor_id: 电机ID
            
        Returns:
            平滑处理后的角度
        """
        if motor_id not in self._last_motor_angles:
            self._last_motor_angles[motor_id] = target_angle
            return target_angle
        
        last_angle = self._last_motor_angles[motor_id]
        angle_diff = target_angle - last_angle
        
        # 限制单步最大角度变化（减少抖动）
        max_step = 50  # 最大单步角度变化（度）
        
        if abs(angle_diff) > max_step:
            # 如果变化太大，分步进行
            if angle_diff > 0:
                smoothed_angle = last_angle + max_step
            else:
                smoothed_angle = last_angle - max_step
        else:
            smoothed_angle = target_angle
        
        # 更新历史角度
        self._last_motor_angles[motor_id] = smoothed_angle
        
        return smoothed_angle
    
    @property
    def is_finished(self) -> bool:
        """检查轨迹是否执行完成"""
        return not self.is_executing or self.current_index >= len(self.trajectory_points)
    
    @property
    def progress(self) -> float:
        """获取执行进度（0-100）"""
        if not self.trajectory_points:
            return 0.0
        return (self.current_index / len(self.trajectory_points)) * 100


class JointSpaceTrajectoryExecutor:
    """关节空间轨迹执行器"""
    
    def __init__(self, joint_interpolator, motor_config_manager):
        """
        初始化关节空间轨迹执行器
        
        Args:
            joint_interpolator: 关节空间插补器
            motor_config_manager: 电机配置管理器
        """
        self.joint_interpolator = joint_interpolator
        self.motor_config_manager = motor_config_manager
        
        # 速度平滑滤波器（减少抖动）
        self.previous_speeds = [0.0] * 6  # 上一次的速度
        self.speed_filter_alpha = 0.2  # 低通滤波系数（0-1，越小越平滑）
        
        # 日志频率控制
        self._log_times = {}
        
        # 角度平滑处理
        self._last_motor_angles = {}  # 每个电机的上一次角度
        
        # 轨迹执行状态
        self.trajectory_points = []
        self.current_index = 0
        self.is_executing = False
    
    def plan_joint_trajectory(self, waypoints: List[np.ndarray], 
                            max_velocity: Optional[np.ndarray] = None,
                            max_acceleration: Optional[np.ndarray] = None) -> bool:
        """
        规划关节空间轨迹
        
        Args:
            waypoints: 关节角度路径点列表
            max_velocity: 最大速度限制 (deg/s)
            max_acceleration: 最大加速度限制 (deg/s²)
            
        Returns:
            bool: 规划是否成功
        """
        try:
            # 设置默认速度和加速度限制（如果没有提供）
            if max_velocity is None:
                max_velocity = np.array([30, 30, 30, 45, 45, 45])  # deg/s
            if max_acceleration is None:
                max_acceleration = np.array([60, 60, 60, 90, 90, 90])  # deg/s²
            
            # 规划关节空间轨迹
            success = self.joint_interpolator.plan_trajectory(
                waypoints=waypoints,
                max_velocity=max_velocity,
                max_acceleration=max_acceleration
            )
            
            if not success:
                print("❌ 关节空间轨迹规划失败")
                return False
            
            if _should_log(self._log_times, 'plan_success', 2.0):
                print(f"✅ 关节空间轨迹规划成功，总时长: {self.joint_interpolator.duration:.2f}秒")
            return True
            
        except Exception as e:
            print(f"❌ 关节空间轨迹规划异常: {e}")
            return False
    
    def generate_trajectory_points(self, dt: float = 0.02) -> List[Dict[str, Any]]:
        """
        生成关节空间轨迹点序列
        
        Args:
            dt: 控制周期（秒）
            
        Returns:
            List[Dict]: 轨迹点列表，每个点包含时间、关节角度和速度信息
        """
        try:
            total_time = self.joint_interpolator.duration
            t = 0.0
            
            # 收集所有时刻的关节角度和速度
            trajectory_points = []
            
            if _should_log(self._log_times, 'collect_start', 3.0):
                print(f"📐 开始收集关节空间轨迹点...")
            
            sample_times = []
            while t <= total_time:
                sample_times.append(t)
                t += dt
            if not sample_times or abs(sample_times[-1] - total_time) > 1e-9:
                sample_times.append(total_time)

            for t in sample_times:
                # 获取当前时刻的关节状态
                positions, velocities, accelerations = self.joint_interpolator.get_joint_states(t)
                
                trajectory_points.append({
                    'time': t,
                    'joints': positions.copy(),
                    'velocities': velocities.copy(),
                    'accelerations': accelerations.copy()
                })
            
            if len(trajectory_points) < 2:
                print("❌ 轨迹点不足，无法执行")
                return []
            
            if _should_log(self._log_times, 'collect_success', 3.0):
                print(f"✅ 收集到 {len(trajectory_points)} 个关节轨迹点")
            
            # 重置速度滤波器和角度历史
            self.previous_speeds = [0.0] * 6
            self._last_motor_angles.clear()
            
            self.trajectory_points = trajectory_points
            self.current_index = 0
            self.is_executing = True
            
            return trajectory_points
            
        except Exception as e:
            print(f"❌ 关节轨迹点生成失败: {e}")
            return []
    
    def get_next_motor_commands(self, speed_setting: int) -> Tuple[List[Dict], Dict[str, Any]]:
        """
        获取下一个控制周期的电机命令（关节空间）
        
        Args:
            speed_setting: 速度设置
            
        Returns:
            Tuple[List[Dict], Dict]: (电机命令列表, 执行信息)
        """
        if not self.is_executing or self.current_index >= len(self.trajectory_points):
            return [], {'finished': True}
        
        try:
            dt = 0.02  # 20ms控制周期
            
            # 获取当前轨迹点
            point = self.trajectory_points[self.current_index]
            joint_angles = point['joints']
            joint_velocities = point.get('velocities', np.zeros(6))
            
            # 获取下一个点（如果存在）
            if self.current_index < len(self.trajectory_points) - 1:
                next_point = self.trajectory_points[self.current_index + 1]
                next_angles = next_point['joints']
            else:
                # 最后一个点，目标就是当前点
                next_angles = joint_angles
            
            # 计算每个关节需要移动的角度差
            angle_deltas = []
            for j in range(6):
                delta = abs(next_angles[j] - joint_angles[j])
                angle_deltas.append(delta)
            
            # 找出最大角度差（决定同步时间的关节）
            max_delta = max(angle_deltas) if max(angle_deltas) > 0.01 else 0.01
            
            # 构建电机命令数据
            motor_commands = []
            sync_speeds = []  # 记录同步速度
            
            for j in range(6):
                motor_id = j + 1
                
                # 计算电机角度并进行平滑处理
                raw_angle = self._get_actual_angle(joint_angles[j], motor_id)
                actual_angle = self._smooth_angle_transition(raw_angle, motor_id)
                
                # 获取减速比
                reducer_ratio = self.motor_config_manager.get_motor_reducer_ratio(motor_id)
                
                # 计算同步速度（确保所有关节同时到达）+ 平滑处理
                if angle_deltas[j] > 0.005:  # 降低阈值，更精细控制
                    # 计算该关节的输出端角速度（度/秒）
                    output_speed_deg_per_sec = angle_deltas[j] / dt
                    
                    # 转换为电机端速度（考虑减速比）
                    motor_speed_deg_per_sec = output_speed_deg_per_sec * reducer_ratio
                    
                    # 转换为RPM（度/秒 -> RPM: 除以6）
                    raw_speed = motor_speed_deg_per_sec / 6.0
                    
                    # 速度平滑滤波（低通滤波器）
                    filtered_speed = (self.speed_filter_alpha * raw_speed + 
                                    (1 - self.speed_filter_alpha) * self.previous_speeds[j])
                    
                    # 限制速度范围，避免超出电机能力
                    # 同样使用 speed_setting 作为每轴最大RPM，并放宽上限至 3000RPM，
                    # 避免在大减速比下某些关节过早被 500RPM 限制住而拖慢整体轨迹
                    min_speed = 8   # 降低最小速度减少低速抖动
                    max_speed = max(8, min(3000, speed_setting))
                    
                    # 限制速度变化率（防止突变导致的抖动）
                    max_speed_change = 80  # 最大速度变化RPM
                    speed_diff = abs(filtered_speed - self.previous_speeds[j])
                    if speed_diff > max_speed_change:
                        if filtered_speed > self.previous_speeds[j]:
                            filtered_speed = self.previous_speeds[j] + max_speed_change
                        else:
                            filtered_speed = self.previous_speeds[j] - max_speed_change
                    
                    sync_speed = max(min_speed, min(filtered_speed, max_speed))
                    
                    # 更新历史速度
                    self.previous_speeds[j] = sync_speed
                else:
                    # 几乎不动的关节，逐渐减速到最小值
                    sync_speed = max(8, self.previous_speeds[j] * 0.9)
                    self.previous_speeds[j] = sync_speed
                
                sync_speeds.append(f"J{j+1}:{sync_speed:.0f}RPM")
                
                # 构建电机命令数据
                motor_commands.append({
                    'motor_id': motor_id,
                    'position': actual_angle,
                    'speed': int(sync_speed)
                })
            
            # 计算自适应控制周期
            avg_speed = sum([cmd['speed'] for cmd in motor_commands]) / len(motor_commands)
            # 为了降低总线压力、提高通信稳定性，这里整体放慢发送频率
            if avg_speed > 150:
                next_interval = 25  # 25ms
            elif avg_speed > 50:
                next_interval = 30  # 30ms
            else:
                next_interval = 40  # 40ms
            
            # 执行信息
            execution_info = {
                'finished': False,
                'progress': (self.current_index / len(self.trajectory_points)) * 100,
                'sync_speeds': sync_speeds,
                'angle_deltas': [f'J{i+1}:{d:.3f}°' for i, d in enumerate(angle_deltas)],
                'max_delta': max_delta,
                'avg_speed': avg_speed,
                'next_interval': next_interval,
                'target_joint_angles': joint_angles.tolist()
            }
            
            # 增加索引
            self.current_index += 1
            
            return motor_commands, execution_info
            
        except Exception as e:
            print(f"❌ 获取关节电机命令失败: {e}")
            self.is_executing = False
            return [], {'finished': True, 'error': str(e)}
    
    def stop_execution(self):
        """停止轨迹执行"""
        self.is_executing = False
        self.current_index = 0
        print("🛑 关节空间轨迹执行已停止")
    
    def reset(self):
        """重置执行器状态"""
        self.trajectory_points.clear()
        self.current_index = 0
        self.is_executing = False
        self.previous_speeds = [0.0] * 6
        self._last_motor_angles.clear()
    
    def get_next_motor_commands(self, current_time: float, 
                                       speed_setting: int) -> Tuple[List[Dict], Dict[str, Any]]:
        """
        获取关节空间插补的电机命令
        
        Args:
            current_time: 当前时间（秒，用于兼容性但不再用于核心逻辑）
            speed_setting: 速度设置
            
        Returns:
            Tuple[List[Dict], Dict]: (电机命令列表, 执行信息)
        """
        # 使用与笛卡尔插补一致的完成检测机制
        if not self.is_executing or self.current_index >= len(self.trajectory_points):
            return [], {'finished': True}
        
        try:
            # 获取当前轨迹点的目标关节角度（与笛卡尔插补一致的方式）
            point = self.trajectory_points[self.current_index]
            target_joint_angles = point['joints']
            
            # 构建电机命令数据
            motor_commands = []
            
            for j in range(6):
                motor_id = j + 1
                
                # 获取目标关节角度
                target_angle = target_joint_angles[j]
                
                # 将输出端角度转换为电机端角度
                motor_angle = self._get_actual_angle(target_angle, motor_id)
                
                # 构建电机命令数据（与笛卡尔插补一致）
                motor_commands.append({
                    'motor_id': motor_id,
                    'position': motor_angle,
                    'speed': speed_setting
                })
            
            # 执行信息（与笛卡尔插补一致的格式）
            execution_info = {
                'finished': False,
                'progress': (self.current_index / len(self.trajectory_points)) * 100,
                'target_joint_angles': target_joint_angles.tolist(),
                'next_interval': 20  # 固定20ms控制周期
            }
            
            # 增加索引（关键：与笛卡尔插补一致的递增机制）
            self.current_index += 1
            
            return motor_commands, execution_info
            
        except Exception as e:
            print(f"❌ 获取关节电机命令失败: {e}")
            self.is_executing = False
            return [], {'finished': True, 'error': str(e)}
    
    def _get_actual_angle(self, output_angle: float, motor_id: int) -> float:
        """根据减速比和方向设置计算实际发送给电机的角度"""
        # 获取对应电机的减速比和方向
        reducer_ratio = self.motor_config_manager.get_motor_reducer_ratio(motor_id)
        direction = self.motor_config_manager.get_motor_direction(motor_id)
        
        # 示教器中用户输入的总是输出端角度，需要乘以减速比得到电机端角度
        # 然后应用方向修正：正向=1，反向=-1
        motor_angle = output_angle * reducer_ratio * direction
        
        return motor_angle
    
    def _smooth_angle_transition(self, target_angle: float, motor_id: int) -> float:
        """
        平滑角度过渡，减少突变导致的抖动
        
        Args:
            target_angle: 目标角度
            motor_id: 电机ID
            
        Returns:
            平滑处理后的角度
        """
        if motor_id not in self._last_motor_angles:
            self._last_motor_angles[motor_id] = target_angle
            return target_angle
        
        last_angle = self._last_motor_angles[motor_id]
        angle_diff = target_angle - last_angle
        
        # 限制单步最大角度变化（减少抖动）
        max_step = 50  # 最大单步角度变化（度）
        
        if abs(angle_diff) > max_step:
            # 如果变化太大，分步进行
            if angle_diff > 0:
                smoothed_angle = last_angle + max_step
            else:
                smoothed_angle = last_angle - max_step
        else:
            smoothed_angle = target_angle
        
        # 更新历史角度
        self._last_motor_angles[motor_id] = smoothed_angle
        
        return smoothed_angle
    
    @property
    def is_finished(self) -> bool:
        """检查轨迹是否执行完成"""
        return not self.is_executing or self.current_index >= len(self.trajectory_points)
    
    @property
    def progress(self) -> float:
        """获取执行进度（0-100）"""
        if not self.trajectory_points:
            return 0.0
        return (self.current_index / len(self.trajectory_points)) * 100
