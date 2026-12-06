# -*- coding: utf-8 -*-
"""
通用配置管理器
提供统一的配置文件读取、保存和管理功能
"""

import os
import json
import sys
import copy
import builtins
from pathlib import Path
from typing import Dict, Any, Optional
from PyQt5.QtWidgets import QMessageBox


def _safe_print(*args, **kwargs) -> None:
    """GUI/重定向 stdout 下 print 可能 OSError(WinError 1)，不得反向污染配置读写结果。"""
    try:
        builtins.print(*args, **kwargs)
    except (OSError, UnicodeEncodeError, ValueError):
        pass

DEFAULT_PARAMETER_CONFIG_FILENAME = "all_parameter_config.json"
DEPTH_PARAMETER_CONFIG_FILENAME = "all_parameter_config-depth.json"
DEFAULT_CALIBRATION_CONFIG_FILENAME = "calibration_parameter.json"
DEPTH_CALIBRATION_CONFIG_FILENAME = "calibration_parameter-depth.json"

# 交付版默认关闭 Orbbec 等真实深度相机方案，避免双配置文件与 active_profile 干扰单目参数。
REAL_DEPTH_CAMERA_SUPPORTED = False


def resolve_config_dir(*, prefer_project_when_not_frozen: bool = True) -> str:
    """解析运行时应使用的配置目录。

    规则：
    - 源码运行（非 frozen）：优先使用项目内 ./config（避免被外部环境变量影响导致读写分叉）
    - 打包运行（frozen）：优先使用外置目录 HORIZONARM_CONFIG_DIR，其次 HORIZON_DATA_DIR/config
    - 最后兜底：项目内 ./config
    """
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # .../Embodied_SDK/Horizon_Core/core/config_manager.py -> Embodied_SDK 根目录
        sdk_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
        repo_root = os.path.dirname(sdk_root)
        candidate_config_dirs = [
            os.path.join(sdk_root, "config"),
            os.path.join(repo_root, "config"),
        ]

        def _dir_has_param_json(d: str) -> bool:
            if not d or not os.path.isdir(d):
                return False
            return os.path.isfile(os.path.join(d, DEFAULT_PARAMETER_CONFIG_FILENAME)) or os.path.isfile(
                os.path.join(d, DEPTH_PARAMETER_CONFIG_FILENAME)
            )

        if prefer_project_when_not_frozen and (not getattr(sys, "frozen", False)):
            for cd in candidate_config_dirs:
                if _dir_has_param_json(cd):
                    return os.path.abspath(cd)
            # Source runs must stay inside the current project.  Returning the
            # parent repo config here makes missing local files look like
            # a parent repository's config directory, which is both confusing
            # and wrong for an independently copied SDK workspace.
            return os.path.abspath(os.path.join(sdk_root, "config"))

        env_dir = os.environ.get("HORIZONARM_CONFIG_DIR", "").strip()
        if env_dir and os.path.isdir(env_dir):
            return env_dir

        data_root = os.environ.get("HORIZON_DATA_DIR", "").strip()
        if data_root:
            candidate = os.path.join(data_root, "config")
            if os.path.isdir(candidate):
                return candidate

        for cd in candidate_config_dirs:
            if _dir_has_param_json(cd):
                return os.path.abspath(cd)
        return os.path.abspath(os.path.join(repo_root, "config"))
    except Exception:
        # 极端兜底：回到相对路径（仍可能受 cwd 影响，但尽量不崩）
        return os.path.join("config")


def normalize_visual_camera_mode(mode: Any, default: str = "stereo") -> str:
    """统一视觉相机模式表达，兼容历史字段和值。"""
    text = str(mode or "").strip().lower()
    if text in ("depth_camera", "depth", "real_depth", "real_depth_camera", "真实深度相机", "真实深度"):
        return "depth_camera"
    if text in ("mono", "single", "single_camera", "单目"):
        return "mono"
    if text in ("stereo", "双目", "双目(左右拼接)", "双目(右侧)"):
        return "stereo"
    return str(default or "stereo")


def is_depth_camera_mode(mode: Any) -> bool:
    return normalize_visual_camera_mode(mode) == "depth_camera"


def get_visual_profile_name(camera_mode: Any = None, *, prefer_depth: bool = False) -> str:
    """根据视觉相机模式选择常规/深度配置方案名。"""
    if prefer_depth or is_depth_camera_mode(camera_mode):
        return "depth"
    return "default"


def resolve_parameter_config_path(
    profile: str = "default",
    *,
    prefer_project_when_not_frozen: bool = True,
) -> str:
    config_root = resolve_config_dir(prefer_project_when_not_frozen=prefer_project_when_not_frozen)
    use_depth = REAL_DEPTH_CAMERA_SUPPORTED and str(profile or "").strip().lower() == "depth"
    filename = DEPTH_PARAMETER_CONFIG_FILENAME if use_depth else DEFAULT_PARAMETER_CONFIG_FILENAME
    return os.path.join(config_root, filename)


def resolve_calibration_config_path(
    profile: str = "default",
    *,
    prefer_project_when_not_frozen: bool = True,
) -> str:
    config_root = resolve_config_dir(prefer_project_when_not_frozen=prefer_project_when_not_frozen)
    use_depth = REAL_DEPTH_CAMERA_SUPPORTED and str(profile or "").strip().lower() == "depth"
    filename = DEPTH_CALIBRATION_CONFIG_FILENAME if use_depth else DEFAULT_CALIBRATION_CONFIG_FILENAME
    return os.path.join(config_root, filename)


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base if isinstance(base, dict) else {})
    for key, value in (overlay or {}).items():
        if key in {"inherits", "description"}:
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read_json_file(path: str) -> Dict[str, Any]:
    try:
        if not path or not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _resolve_inherited_path(config_file_path: str, inherited: Any) -> str:
    inherited_text = str(inherited or "").strip()
    if not inherited_text:
        return ""
    inherited_path = Path(inherited_text)
    if not inherited_path.is_absolute():
        inherited_path = Path(config_file_path).resolve().parent / inherited_path
    return str(inherited_path.resolve())


def _load_config_with_inheritance(config_file_path: str) -> Dict[str, Any]:
    data = _read_json_file(config_file_path)
    inherited = data.get("inherits") if isinstance(data, dict) else None
    if not inherited:
        return data
    parent_path = _resolve_inherited_path(config_file_path, inherited)
    parent = _load_config_with_inheritance(parent_path) if parent_path else {}
    return _deep_merge(parent, data)


class ConfigManager:
    """通用配置管理器类"""
    
    def __init__(self, config_file_path: str = None):
        """
        初始化配置管理器
        
        Args:
            config_file_path: 配置文件路径，默认为项目根目录下的 config/all_parameter_config.json
        """
        self._dynamic_profile_default = config_file_path is None
        if config_file_path is None:
            config_file_path = resolve_parameter_config_path("default", prefer_project_when_not_frozen=True)
        
        self.config_file_path = config_file_path
        self._config_cache = None  # 配置缓存

    def _refresh_dynamic_path(self) -> None:
        if not getattr(self, "_dynamic_profile_default", False):
            return
        try:
            current = resolve_parameter_config_path("default", prefer_project_when_not_frozen=True)
            if current != self.config_file_path:
                self.config_file_path = current
                self._config_cache = None
        except Exception:
            pass
    
    def load_config(self, use_cache: bool = True) -> Dict[str, Any]:
        """
        从配置文件加载完整配置
        
        Args:
            use_cache: 是否使用缓存，默认为 True
            
        Returns:
            完整的配置字典
        """
        try:
            self._refresh_dynamic_path()
            # 如果启用缓存且缓存存在，直接返回缓存
            if use_cache and self._config_cache is not None:
                return copy.deepcopy(self._config_cache)
            
            if not os.path.exists(self.config_file_path):
                _safe_print(f"⚠️ 配置文件不存在: {self.config_file_path}")
                return {}
            
            config = _load_config_with_inheritance(self.config_file_path)
            
            # 更新缓存
            if use_cache:
                self._config_cache = copy.deepcopy(config)
            
            _safe_print(f"✅ 成功加载配置文件: {self.config_file_path}")
            return copy.deepcopy(config)
            
        except Exception as e:
            _safe_print(f"❌ 加载配置文件失败: {e}")
            return {}
    
    def save_config(self, config: Dict[str, Any], backup: bool = True) -> bool:
        """
        保存完整配置到文件
        
        Args:
            config: 要保存的配置字典
            backup: 是否创建备份，默认为 True
            
        Returns:
            是否保存成功
        """
        try:
            self._refresh_dynamic_path()
            # 创建目录（如果不存在）
            os.makedirs(os.path.dirname(self.config_file_path), exist_ok=True)
            
            # # 创建备份
            # if backup and os.path.exists(self.config_file_path):
            #     backup_path = self.config_file_path + '.backup'
            #     try:
            #         import shutil
            #         shutil.copy2(self.config_file_path, backup_path)
            #         print(f"📁 配置备份已创建: {backup_path}")
            #     except Exception as backup_error:
            #         print(f"⚠️ 创建备份失败: {backup_error}")
            
            # 保存配置
            with open(self.config_file_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            
            # 更新缓存
            self._config_cache = copy.deepcopy(_load_config_with_inheritance(self.config_file_path))
            
            return True
            
        except Exception as e:
            _safe_print(f"❌ 保存配置文件失败: {e}")
            return False
    
    def get_module_config(self, module_name: str) -> Dict[str, Any]:
        """
        获取指定模块的配置
        
        Args:
            module_name: 模块名称（如 'vision_grasp', 'embodied_intelligence' 等）
            
        Returns:
            模块配置字典
        """
        try:
            config = self.load_config()
            module_config = config.get(module_name, {})
            return module_config
            
        except Exception as e:
            _safe_print(f"❌ 获取模块配置失败 [{module_name}]: {e}")
            return {}
    
    def save_module_config(self, module_name: str, module_config: Dict[str, Any]) -> bool:
        """
        保存指定模块的配置
        
        Args:
            module_name: 模块名称
            module_config: 模块配置字典
            
        Returns:
            是否保存成功
        """
        try:
            # 读取现有完整配置
            config = self.load_config()
            config[module_name] = module_config
            success = self.save_config(config)
            
            return success
            
        except Exception as e:
            _safe_print(f"❌ 保存模块配置失败 [{module_name}]: {e}")
            return False
    
    def get_config_value(self, module_name: str, key_path: str, default_value: Any = None) -> Any:
        """
        获取指定路径的配置值
        
        Args:
            module_name: 模块名称
            key_path: 配置键路径，使用点号分隔（如 'camera.device_id'）
            default_value: 默认值
            
        Returns:
            配置值
        """
        try:
            module_config = self.get_module_config(module_name)
            
            # 解析键路径
            keys = key_path.split('.')
            value = module_config
            
            for key in keys:
                if isinstance(value, dict) and key in value:
                    value = value[key]
                else:
                    return default_value
            
            return value
            
        except Exception as e:
            _safe_print(f"❌ 获取配置值失败 [{module_name}.{key_path}]: {e}")
            return default_value
    
    def set_config_value(self, module_name: str, key_path: str, value: Any) -> bool:
        """
        设置指定路径的配置值
        
        Args:
            module_name: 模块名称
            key_path: 配置键路径，使用点号分隔（如 'camera.device_id'）
            value: 要设置的值
            
        Returns:
            是否设置成功
        """
        try:
            module_config = self.get_module_config(module_name)
            
            # 解析键路径
            keys = key_path.split('.')
            current = module_config
            
            # 创建嵌套字典结构
            for key in keys[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]
            
            # 设置最终值
            current[keys[-1]] = value
            
            # 保存模块配置
            return self.save_module_config(module_name, module_config)
            
        except Exception as e:
            _safe_print(f"❌ 设置配置值失败 [{module_name}.{key_path}]: {e}")
            return False
    
    def clear_cache(self):
        """清除配置缓存"""
        self._config_cache = None
        _safe_print("🧹 配置缓存已清除")
    
    def validate_config(self, config: Dict[str, Any], schema: Dict[str, Any] = None) -> bool:
        """
        验证配置格式
        
        Args:
            config: 要验证的配置
            schema: 验证模式（可选）
            
        Returns:
            是否验证通过
        """
        try:
            # 基础验证：确保是字典
            if not isinstance(config, dict):
                return False
            
            # 如果提供了模式，进行详细验证
            if schema:
                # 这里可以添加更复杂的模式验证逻辑
                pass
            
            return True
            
        except Exception as e:
            _safe_print(f"❌ 配置验证失败: {e}")
            return False
    
    def export_config(self, export_path: str, module_names: Optional[list] = None) -> bool:
        """
        导出配置到指定文件
        
        Args:
            export_path: 导出文件路径
            module_names: 要导出的模块名列表，None 表示导出全部
            
        Returns:
            是否导出成功
        """
        try:
            config = self.load_config()
            
            if module_names:
                # 只导出指定模块
                export_config = {name: config.get(name, {}) for name in module_names}
            else:
                # 导出全部配置
                export_config = config
            
            with open(export_path, 'w', encoding='utf-8') as f:
                json.dump(export_config, f, indent=2, ensure_ascii=False)
            
            _safe_print(f"📤 配置导出成功: {export_path}")
            return True
            
        except Exception as e:
            _safe_print(f"❌ 配置导出失败: {e}")
            return False
    
    def import_config(self, import_path: str, merge: bool = True) -> bool:
        """
        从指定文件导入配置
        
        Args:
            import_path: 导入文件路径
            merge: 是否与现有配置合并，False 表示完全替换
            
        Returns:
            是否导入成功
        """
        try:
            with open(import_path, 'r', encoding='utf-8') as f:
                import_config = json.load(f)
            
            if merge:
                # 合并配置
                existing_config = self.load_config()
                existing_config.update(import_config)
                final_config = existing_config
            else:
                # 替换配置
                final_config = import_config
            
            success = self.save_config(final_config)
            
            if success:
                _safe_print(f"📥 配置导入成功: {import_path}")
            
            return success
            
        except Exception as e:
            _safe_print(f"❌ 配置导入失败: {e}")
            return False


# 创建全局配置管理器实例
config_manager = ConfigManager()


def get_config_manager() -> ConfigManager:
    """获取全局配置管理器实例"""
    return config_manager
