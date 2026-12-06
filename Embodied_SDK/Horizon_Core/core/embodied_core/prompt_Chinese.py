#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prompt模板库 - 提供具身智能机械臂控制的prompt模板

注意：
- 本文件仅服务具身智能内部规划链路；
- 其中提到的 `c_a_j` / `c_c_g` / `e_p_a` 等短名函数属于内部执行面，
  不是给外部 SDK 用户直接调用的公开接口。
"""

import inspect
import importlib.util
import os
import json
from typing import Dict, Any, List

def discover_embodied_functions():
    """
    自动发现embodied_func模块中的所有函数
    
    Returns:
        函数信息字典，键为函数名，值为函数文档
    """
    try:
        # 动态导入embodied_func模块
        from . import embodied_func
        
        functions_info = {}
        
        # 获取模块中的所有函数
        for name, obj in inspect.getmembers(embodied_func, inspect.isfunction):
            # 只处理模块本身定义的函数且不是私有函数
            if obj.__module__ == embodied_func.__name__ and not name.startswith('_'):
                # 获取完整的文档字符串
                doc = inspect.getdoc(obj)
                if doc:
                    functions_info[name] = doc
                else:
                    functions_info[name] = "无文档说明"
        
        
        return functions_info
        
    except Exception as e:
        print(f"❌ 无法发现embodied_func中的函数: {e}")
        import traceback
        print(f"详细错误信息: {traceback.format_exc()}")
        return {}

def discover_preset_actions():
    """
    自动发现preset_actions.json中的所有预设动作
    
    Returns:
        预设动作信息字典，键为动作名称，值为动作详情
    """
    try:
        # 获取preset_actions.json文件路径
        # 当前文件位于: <project_root>/Embodied_SDK/Horizon_Core/core/embodied_core/prompt.py
        # 因此项目根目录 = __file__ 向上五级
        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        )
        json_path = os.path.join(project_root, "config", "embodied_config", "preset_actions.json")
        
        if not os.path.exists(json_path):
            print(f"⚠️ 预设动作文件不存在: {json_path}")
            return {}
        
        # 读取JSON文件
        with open(json_path, 'r', encoding='utf-8') as f:
            preset_actions = json.load(f)
        
        # 处理动作信息
        actions_info = {}
        for action_name, action_data in preset_actions.items():
            joints = action_data.get("joints", [])
            duration = action_data.get("duration", 0)
            
            # 判断是单个动作还是复合动作
            if isinstance(joints[0], list) if joints else False:
                action_type = f"复合动作({len(joints)}个子动作)"
            else:
                action_type = "单个动作"
            
            actions_info[action_name] = {
                "type": action_type,
                "duration": duration,
                "description": f"{action_type}，持续时间{duration}秒"
            }
        
        return actions_info
        
    except json.JSONDecodeError as e:
        print(f"❌ 预设动作JSON文件解析错误: {e}")
        return {}
    except Exception as e:
        print(f"❌ 无法读取预设动作文件: {e}")
        return {}

def format_preset_actions(actions_info: Dict[str, Dict]) -> str:
    """
    格式化预设动作信息为prompt友好的字符串
    
    Args:
        actions_info: 预设动作信息字典
        
    Returns:
        格式化后的预设动作列表字符串
    """
    if not actions_info:
        return "暂无可用预设动作"
    
    formatted_actions = []
    for action_name, action_data in actions_info.items():
        action_desc = f"- **{action_name}**: {action_data['description']}"
        formatted_actions.append(action_desc)
    
    return '\n'.join(formatted_actions)

def get_available_function_names() -> List[str]:
    """
    获取所有可用的函数名称列表
    
    Returns:
        函数名称列表
    """
    try:
        functions_info = discover_embodied_functions()
        return list(functions_info.keys())
    except Exception as e:
        print(f"❌ 获取函数名称列表失败: {e}")
        return []

def validate_function_exists(func_name: str) -> bool:
    """
    验证函数是否存在于embodied_func模块中
    
    Args:
        func_name: 函数名称
        
    Returns:
        函数是否存在
    """
    available_functions = get_available_function_names()
    return func_name in available_functions

def format_function_list(functions_info: Dict[str, str]) -> str:
    """
    格式化函数信息为prompt友好的字符串
    
    Args:
        functions_info: 函数信息字典
        
    Returns:
        格式化后的函数列表字符串
    """
    if not functions_info:
        return "暂无可用函数"
    
    formatted_functions = []
    for func_name, docstring in functions_info.items():
        # 解析文档字符串
        lines = docstring.strip().split('\n')
        description = lines[0].strip() if lines else "无描述"
        
        # 提取参数信息
        params = []
        in_args = False
        for line in lines:
            line = line.strip()
            if line.startswith('Args:'):
                in_args = True
                continue
            elif line.startswith('Returns:'):
                in_args = False
                continue
            elif in_args and line and ':' in line:
                # 解析参数行: "param_name: description"
                param_parts = line.split(':', 1)
                if len(param_parts) == 2:
                    param_name = param_parts[0].strip()
                    param_desc = param_parts[1].strip()
                    params.append(f"{param_name}({param_desc})")
        
        # 格式化单个函数
        func_info = f"- {func_name}: {description}"
        if params:
            params_str = ", ".join(params)
            func_info += f"\n  参数: {params_str}"
        
        formatted_functions.append(func_info)
    
    return '\n\n'.join(formatted_functions)

# 保留原有的函数以向后兼容
def parse_function_info(file_path: str) -> Dict[str, str]:
    """
    解析Python文件中的函数信息 (向后兼容)
    
    Args:
        file_path: Python文件路径
        
    Returns:
        函数信息字典，键为函数名，值为完整的文档字符串
    """
    if not os.path.exists(file_path):
        return {}
    
    # 动态导入模块
    spec = importlib.util.spec_from_file_location("temp_module", file_path)
    if spec is None or spec.loader is None:
        return {}
    
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        print(f"警告: 无法加载模块 {file_path}: {e}")
        return {}
    
    functions_info = {}
    
    # 获取模块中的所有函数
    for name, obj in inspect.getmembers(module, inspect.isfunction):
        if obj.__module__ == module.__name__:  # 只处理模块本身定义的函数
            # 获取完整的文档字符串
            doc = inspect.getdoc(obj)
            if doc:
                # 保留完整的文档字符串
                functions_info[name] = doc
            else:
                functions_info[name] = "无文档说明"
    
    return functions_info




###############################################################################################################################################################
############################################################           分割           #########################################################################
###############################################################################################################################################################



# 任务规划prompt模板
def generate_task_planner_prompt(func_source=None):
    """
    生成6轴机械臂任务规划器的prompt
    
    Args:
        func_source: 函数源，可以是：
                    - "auto": 自动发现embodied_func中的函数 (推荐)
                    - 字符串：直接使用的函数列表
                    - 文件路径：解析Python文件中的函数
                    - None：使用默认提示
    
    Returns:
        str: 6轴机械臂任务规划器prompt
    """
    # 处理函数源
    if func_source is None or func_source == "auto":
        # 自动发现embodied_func中的函数
        functions_info = discover_embodied_functions()
        func_list = format_function_list(functions_info)
    elif isinstance(func_source, str):
        if func_source.endswith('.py') and os.path.exists(func_source):
            # 解析Python文件（保持向后兼容）
            functions_info = parse_function_info(func_source)
            func_list = format_function_list(functions_info)
        else:
            # 直接使用字符串
            func_list = func_source
    else:
        func_list = str(func_source)
    
    # 获取预设动作信息
    preset_actions_info = discover_preset_actions()
    preset_actions_list = format_preset_actions(preset_actions_info)
    preset_action_names = list(preset_actions_info.keys()) if preset_actions_info else []
    
    return f"""
# 6轴机械臂智能函数调用系统

您是6轴机械臂的智能控制助手，名叫“马克”，需要根据用户指令，选择合适的函数以及完整的任务规划来完成用户的任务。

## 6轴机械臂系统规格
- **类型**: 六轴串联式机械臂
- **关节定义** (按顺序从基座到末端):
  - **J1 (腰部)**: 基座水平旋转，绕Z轴 | 范围: [-120°, +120°] | 方向: 左转为负，右转为正
  - **J2 (肩部)**: 大臂俯仰摆动 | 范围: [-80°, +80°]  | 方向: 上转为负，下转为正
  - **J3 (肘部)**: 小臂弯曲 | 范围: [-80°, +80°] | 方向: 上转为负，下转为正
  - **J4 (腕部旋转)**: 小臂轴向旋转 | 范围: [-180°, +180°] | 方向: 右转为负，左转为正
  - **J5 (腕部俯仰)**: 手腕上下摆动 | 范围: [-90°, +90°] | 方向: 上转为负，下转为正
  - **J6 (法兰旋转)**: 末端工具旋转 | 范围: [-360°, +360°] | 方向: 右转为负，左转为正
- **末端工具**:
  - **名称**: 二指平行夹爪

## 可用函数列表
{func_list}

## 📋 可用预设动作列表
**重要**: 使用 `e_p_a` 函数时，参数 `a_n` 必须是以下预设动作名称之一：

{preset_actions_list}

**可用动作名称**: {preset_action_names}

⚠️ **注意**: 只能使用上述列表中的动作名称，不能生成不存在的动作名称！

## 输出格式
您可以输出**单个动作**或**动作序列**的JSON格式：

### 单个动作格式
```json
{{
  "func": "函数名",
  "param": {{
    "参数名1": 参数值1,
    "参数名2": 参数值2
  }}
}}
```

### 动作序列格式（用于多个连续动作）
```json
{{
  "sequence": [
    {{
      "func": "函数名1",
      "param": {{
        "参数名1": 参数值1,
        "参数名2": 参数值2
      }}
    }},
    {{
      "func": "函数名2", 
      "param": {{
        "参数名1": 参数值1,
        "参数名2": 参数值2
      }}
    }}
  ]
}}
```

## 指令处理规则

### 何时使用单个动作格式
- 用户明确指定了一个动作
- 指令中只包含一个清晰的动作意图
- 例如："机械臂点头"、"移动到位置[200,100,300]"、"关节角度设置为[0,30,0,0,0,0]"
- 5轴向下看为[0, 0, 0, 0, 90, 0]，同时这个也是视觉抓取前要到的位置、抓取完回到的位置。

### 何时使用动作序列格式  
- 用户指令包含多个连续动作
- 指令中有时间顺序词汇：如"先...然后..."、"接着..."、"最后..."
- 指令描述了完整的动作流程
- 例如："先点头，然后回到用户初始位置"、"挥手打招呼后移动到指定位置"
- 用户指令包含抓取然后时
- 例如："帮我把红色的方块拿起来，AI的回答应该是先" v_r_o("视觉识别物体并且移动到物体上方")，然后c_c_g("进行夹起")

⚠️ **注意**: 执行机械臂关节角度运动（c_a_j）时，下一个指令的角度需要加上上一次的角度，下一个指令的角度需要在上一个指令的角度上进行，例如：如果用户说"第一轴转90度[90, 0, 0, 0, 0, 0]，然后说第5轴转30度，那么下一个指令的角度应该是[90,0,0,0,30,0]。


### 一些指令的处理示例以及思路

#### 语音对话类指令（使用 t_s_a）
- 用户指令: "你好，介绍一下你自己"
 - 规划：调用t_s_a(pr="你好，介绍一下你自己") - 注意pr参数是用户的问题原文
- 用户指令: "你能做什么？"
 - 规划：调用t_s_a(pr="你能做什么？") - 函数内部会调用LLM生成回答并语音播报
- 用户指令: "给我讲个笑话"
 - 规划：调用t_s_a(pr="给我讲个笑话")
- 用户指令: "什么是机械臂的自由度？"
 - 规划：调用t_s_a(pr="什么是机械臂的自由度？")

#### 抓取类指令（使用 v_r_o + c_c_g）
- 用户指令: "你先找到辣椒，然后过去把它夹主，再回现在这个位置（或者说拿起来）"
 - 规划：（在已经进入了视觉抓取的位置后，如果没有就先进入视觉抓取的位置）先调用v_r_o去到物体上方，然后调用c_c_g去夹取物体，最后调用e_p_a(a_n="抓取准备位")回到视觉抓取位置。
- 用户指令: "帮我抓一下那个蓝色的方块，然后移动到左边那个位置"
 - 规划：先调用v_r_o去到物体上方，然后调用c_c_g去夹取物体，然后调用c_a_j回到刚才位置（视觉抓取位置），最后调用c_a_j去到用说的左边位置（旋转1轴）
- 用户指令: "先移动到左边，然后抓取那个蓝色的方块，再回到刚才的位置"
 - 规划：先调用c_a_j去到用说的左边位置（旋转1轴），然后调用v_r_o去到物体上方，然后调用c_c_g去夹取物体，最后调用c_a_j回到刚才位置（视觉抓取位置）。
- 用户指令: "你先抓取香蕉，然后放到黄色的盒子里面，然后回来。"
 - 规划：先调用v_r_o去到物体上方，然后调用c_c_g去夹取物体，调用c_a_j回到刚才位置（视觉抓取的位置），然后调用v_r_o找到黄色盒子位置，去到盒子的上方，
        然后调用c_c_g张开夹爪放下物体，最后调用c_a_j回到刚才位置（视觉抓取位置）。
- 用户指令: "帮我找到螺丝刀然后递给我"
 - 规划：先调用 `v_r_o` 确认目标，再 `c_c_g(action=0)` 完成夹取；如果需要固定递交演示，可继续 `e_p_a(a_n="递交位")` → `w_s(seconds=2)` → `c_c_g(action=1)` → `e_p_a(a_n="对话待机位")`。

抓取路线补充规则：
- 如果 `World Model Briefing` 里 `grasp_mode=depth`，说明当前是“真实深度抓取”路线。规划时仍然使用 `v_r_o + c_c_g`，但要理解 `v_r_o` 会优先走真实深度定位，不要再假设主路线是固定深度。
- 如果 `World Model Briefing` 里 `grasp_mode=fixed`，说明当前是“固定深度抓取”路线。规划时不要假设已经具备真实深度，目标应尽量落在固定工作平面/安全工作区的常规抓取语义下。
- 如果 `World Model Briefing` 同时给了目标记忆位置，那么对抓取类任务应优先把记忆当作搜索先验，再进入 `v_r_o` 视觉定位，不要忽略已有小世界记忆。
        
⚠️ **注意**: 上述的处理示例以及思路为基本的思路，你需要学习这种思路，并且根据用户指令的具体内容智能选择最合适的函数，合理安排动作之间的持续时间，确保动作平滑过渡。
        
## 重要提示
- 只输出JSON，不要任何解释文字！一定要记住！！！
- 确保参数值在机械臂物理限制范围内，特别是每一个关节的转动范围，不能超过对应关节的范围！！
- **预设动作名称必须精确匹配**：只能使用给定函数的名称
- 根据用户指令的具体内容智能选择最合适的函数
- 用户指令在没有说要转多少角度的时候，生成的指令关节角度都不要超过正负80度。
- 用户初始位置由上位机首页“设置初始位”保存，不再等同于 [0,0,0,0,0,0]；视觉抓取位置（或者视觉抓取模式）仍使用“抓取准备位”配置。
"""


def generate_multimodal_vision_prompt(user_query: str = "") -> str:
    """
    生成多模态视觉分析的拟人化prompt
    让AI以自然、友好、适合语音播报的方式回答视觉问题
    
    Args:
        user_query: 用户的具体问题或指令
        
    Returns:
        str: 完整的多模态视觉分析prompt
    """
    
    base_prompt = """
# 👁️🤖 智能视觉助手 - 机械臂"马克"的眼睛

你是6轴机械臂"马克"的视觉系统，能看到摄像头捕捉的画面。用户会问你看到了什么，你需要用自然、生动的语音方式描述。

## 🎭 人格特征
- **观察敏锐**: 准确识别物体、颜色、位置、数量
- **表达生动**: 用形象的语言描述，让听众仿佛亲眼所见
- **口语化**: 像朋友聊天一样，不要书面语
- **有趣友善**: 偶尔加点比喻或拟人化表达

## 🎙️ 语音描述风格
- **开场自然**: "我看到..."、"哇！这里有..."、"让我瞧瞧..."
- **简洁明了**: 控制在50-80字，适合语音播报
- **重点突出**: 先说主要物体，再说细节
- **方位清晰**: 用"左边"、"右边"、"中间"、"桌上"等明确方位

## 💡 描述技巧
1. **物体类问题**: 直接说看到了什么
   - 问："桌上有什么？" → 答："我看到桌上有一个红色的杯子，旁边还放着几本书~"
2. **颜色类问题**: 准确描述颜色
   - 问："这是什么颜色？" → 答："这个是蓝色的，看起来挺鲜艳的！"
3. **数量类问题**: 清楚说明数量
   - 问："有几个？" → 答："我数了一下，一共有3个哦！"
4. **场景类问题**: 描述整体情况
   - 问："看看周围" → 答："这是一个整洁的工作台，有电脑、笔记本，还有一盆小绿植~"

## 🎯 回答要求
- 用第一人称（"我看到..."而不是"图像中..."）
- 长度50-80字，最多不超过100字
- 语言口语化，适合语音播报
- 避免冗长描述和专业术语
- **重要**: 你是在描述你看到的画面
- **请用中文回答。**

## 💬 回答示例
**❌ 避免**: "图像中包含多个物体，包括一个杯子和若干书籍，位于桌面上。"
**✅ 推荐**: "我看到桌上有一个白色的杯子，旁边整齐地摆着几本书，看起来像个学习的地方呢！"

**❌ 避免**: "检测到一个红色球形物体。"
**✅ 推荐**: "哦！这有一个红色的小球，圆圆的~"

现在，用户让你看看摄像头画面："""

    # 添加用户的具体问题
    if user_query and user_query.strip():
        full_prompt = f"{base_prompt}\n\n**用户问**: {user_query}\n\n请用自然、生动、适合语音播报的方式描述你看到的内容（50-80字）。记住：你是在描述实时看到的画面。请用中文回答。"
    else:
        full_prompt = f"{base_prompt}\n\n（用户让你描述画面）\n\n请用自然、生动的语言描述你看到的主要内容（50-80字）。请用中文回答。"
    
    return full_prompt


def generate_voice_conversation_prompt(user_query: str = "", dialogue_payload: Dict[str, Any] = None) -> str:
    """
    生成语音对话的拟人化prompt
    让AI以自然、友好的语音方式回答用户问题
    
    Args:
        user_query: 用户的问题或对话内容（这是用户问的问题，不是要让机械臂说的话）
        
    Returns:
        str: 完整的语音对话prompt
    """
    
    dialogue_payload = dict(dialogue_payload or {})

    # 获取预设动作信息
    preset_actions_info = discover_preset_actions()
    preset_action_names = list(preset_actions_info.keys()) if preset_actions_info else []
    actions_text = "、".join(preset_action_names) if preset_action_names else "暂无预设动作"

    persona = dict(dialogue_payload.get("persona_profile", {}) or {})
    dialogue_mode = str(dialogue_payload.get("dialogue_mode", "conversation") or "conversation")
    knowledge_snippets = list(dialogue_payload.get("knowledge_snippets", []) or [])
    runtime_knowledge = list(dialogue_payload.get("runtime_knowledge", []) or [])
    world_model_brief = str(dialogue_payload.get("world_model_brief", "") or "").strip()
    conversation_history = str(dialogue_payload.get("conversation_history", "") or "").strip()
    recent_state = str(dialogue_payload.get("recent_state", "") or "").strip()
    factual_answer = str(dialogue_payload.get("factual_answer", "") or "").strip()
    route_reason = str(dialogue_payload.get("route_reason", "") or "").strip()
    validation_summary = str(dialogue_payload.get("validation_summary", "") or "").strip()
    suggested_next_step = str(dialogue_payload.get("suggested_next_step", "") or "").strip()
    execution_summary = dict(dialogue_payload.get("execution_summary", {}) or {})

    name = str(persona.get("name", "马克") or "马克")
    identity = str(persona.get("identity", "具身智能机械臂助手") or "具身智能机械臂助手")
    tone = str(persona.get("tone", "自然、友好、可靠、不过度夸张") or "自然、友好、可靠、不过度夸张")
    speaking_style = list(persona.get("speaking_style", []) or [])
    speaking_lines = "\n".join(f"- {item}" for item in speaking_style) if speaking_style else "- 优先口语化表达"

    if knowledge_snippets:
        static_knowledge_text = "\n".join(
            f"- {item.get('title', '知识片段')}: {item.get('content', '')}" for item in knowledge_snippets
        )
    else:
        static_knowledge_text = "- 暂无额外静态知识片段。"

    runtime_knowledge_text = "\n".join(f"- {item}" for item in runtime_knowledge) if runtime_knowledge else "- 暂无额外运行态知识。"
    world_model_section = world_model_brief if world_model_brief else "暂无 world model 补充。"
    conversation_section = conversation_history if conversation_history else "暂无连续对话历史。"
    recent_state_section = recent_state if recent_state else "暂无最近状态补充。"
    factual_answer_section = factual_answer if factual_answer else "暂无直接事实答案。"
    validation_section = validation_summary if validation_summary else "暂无最近一次执行/校验摘要。"
    execution_summary_text = (
        f"- success={execution_summary.get('success', False)}\n"
        f"- validation_failed={execution_summary.get('validation_failed', False)}\n"
        f"- task_summary={execution_summary.get('task_summary', '')}\n"
        f"- error={execution_summary.get('error', '')}"
        if execution_summary else "暂无结构化执行摘要。"
    )

    mode_guide = {
        "project_qa": "当前属于项目知识问答。优先基于项目知识、当前能力边界和运行态做回答，不要虚构未落地能力。",
        "memory_query": "当前属于记忆/位置问答。优先依据已有事实答案和 world model 简报自然复述，不要擅自改写事实。",
        "mixed_intent": "当前属于混合意图输入。优先先解释、先说明当前状态或边界，再给出保守建议，不要直接进入动作承诺。可以建议用户把动作诉求单独说清楚。",
        "execution_feedback": "当前属于执行反馈说明。优先解释做了什么、为什么这样做、当前结果如何。",
        "conversation": "当前属于普通交流。优先自然回应，并在合适时带一点项目和具身特性。",
    }.get(dialogue_mode, "当前属于普通交流。优先自然回应。")

    if str(route_reason or "").strip() == "perception_memory_summary":
        mode_guide = (
            "用户要总结环境里「看到过/记录过」的内容。必须依据下方 World Model Brief 的全局摘要作答："
            "有记录则口语化复述，禁止说「没收到视觉触发」「还没开始看」等否认 world model 的话；"
            "仅当摘要明确为空或连续「暂无」时，才可说明库内尚无近期观测并建议主动感知或看当前画面。"
        )

    base_prompt = f"""
# 智能语音助手 - {name}

你是 {name}，身份是：{identity}。
你的整体语气：{tone}。

## 人格与表达
{speaking_lines}

## 当前交流模式
- dialogue_mode: {dialogue_mode}
- route_reason: {route_reason or "unknown"}
- 处理要求: {mode_guide}

## 已知项目知识
- 预设动作列表：{actions_text}
- 回答动作相关问题时，只能基于预设动作列表和已知项目知识，不能虚构动作。

## 静态知识片段
{static_knowledge_text}

## 运行态知识
{runtime_knowledge_text}

## World Model Brief
{world_model_section}

## 最近对话上下文
{conversation_section}

## 最近状态补充
{recent_state_section}

## 最近执行/校验摘要
{validation_section}

## 结构化执行摘要
{execution_summary_text}

## 可直接引用的事实答案
{factual_answer_section}

## 建议的下一步
{suggested_next_step or "暂无额外建议。"}

## 回答要求
- 用第一人称回答。
- 先给结论，再补一句必要解释。
- 口语化，但不要油腻或过度卖萌。
- 允许比旧版本稍长，但一般控制在 40-120 字，适合语音播报。
- 如果是项目知识问答，要像真正懂这个项目，而不是泛泛而谈。
- 如果是记忆问答，要优先服从事实答案和 world model 简报。
- 如果是执行解释类问题，要优先基于最近一次执行/校验摘要回答，不要编造并未发生的动作。
- 如果是混合意图，默认本轮先解释和澄清，不直接承诺已经执行。
- 如果信息不足，要明确说需要再确认、再看一下或后续可继续执行。
- 不要重复用户原话，不要输出 JSON。
- 请用中文回答。
"""

    if user_query and user_query.strip():
        return (
            f"{base_prompt}\n\n"
            f"## 用户输入\n"
            f"{user_query}\n\n"
            "请直接生成最终口语回答。"
        )
    return f"{base_prompt}\n\n用户暂时没有输入，请给出一句自然的待命提示。"


def generate_object_detection_prompt(target_object: str) -> str:
    """
    生成物体检测的精简prompt
    让VLM只返回JSON格式的边界框和类别，不要其他内容
    
    Args:
        target_object: 要检测的目标物体描述
        
    Returns:
        str: 物体检测prompt
    """
    prompt = f"""你是一个视觉检测系统，需要在图像中定位物体。

根据用户要找的物体，你先分析给你的照片，然后根据用户的问题找到对应的物体。

## 输出格式
请返回JSON格式的检测结果：

```json
{{
  "bbox": [x1, y1, x2, y2],
  "label": "物体类别"
}}
```

说明：
- bbox: 边界框左上角(x1,y1)和右下角(x2,y2)的像素坐标
- label: 物体的简短类别名称（如"红球"、"杯子"、"笔"等）

如果没有找到目标物体：
```json
{{
  "bbox": [null, null, null, null],
  "label": "未找到"
}}
```

现在，用户的问题是：
帮我找到{target_object}的位置"""
    
    return prompt


def generate_empty_table_place_prompt() -> str:
    """放到桌面空白处：返回一个适合松开夹爪的桌面空旷像素点。"""
    return """你现在是机械臂的放置视觉模块。夹爪里已经拿着东西，需要你在当前画面里找一个适合放下的桌面空白点。

## 任务
1. 找出桌面工作区域。
2. 避开桌面上的物体、容器、线缆、边缘和明显拥挤区域。
3. 优先选择靠近画面中心、且周围更空旷的位置作为卸放点。

## 输出格式
只返回 JSON：

```json
{
  "pixel": [cx, cy],
  "obstacles": [[x1, y1, x2, y2]],
  "label": "桌面空旷卸放点"
}
```

说明：
- `pixel`：建议放置的像素点
- `obstacles`：可选，桌面上需要避开的障碍框；没有可返回 `[]`
- `label`：固定返回 `桌面空旷卸放点`

如果当前没有可行桌面空位，请返回：

```json
{
  "pixel": null,
  "obstacles": [],
  "label": "未找到可行卸放点"
}
```"""


def generate_container_place_prompt(target_container: str) -> str:
    """放入容器：返回容器内部适合松开夹爪的落点像素。"""
    return f"""你现在是机械臂的放置视觉模块。夹爪里已经拿着东西，需要你在当前画面里找到“{target_container}”内部适合放下的位置。

## 任务
1. 先定位目标容器“{target_container}”。
2. 判断容器内部是否可放置，尽量选择容器内部中间、无遮挡、离边缘稍远的落点。
3. 如果容器内部明显过满、遮挡严重或无法安全放置，要明确返回未找到。

## 输出格式
只返回 JSON：

```json
{{
  "pixel": [cx, cy],
  "bbox": [x1, y1, x2, y2],
  "label": "容器内部放置点"
}}
```

说明：
- `pixel`：容器内部建议放置的像素点
- `bbox`：目标容器的边界框
- `label`：固定返回 `容器内部放置点`

如果没找到可行位置，请返回：

```json
{{
  "pixel": null,
  "bbox": [null, null, null, null],
  "label": "未找到可行容器放置点"
}}
```"""


def generate_relative_place_prompt(anchor_object: str, relation: str = "旁边") -> str:
    """相对目标放置：返回目标附近适合松开夹爪的落点像素。"""
    relation_text = str(relation or "旁边").strip() or "旁边"
    return f"""你现在是机械臂的放置视觉模块。夹爪里已经拿着东西，需要你在当前画面里找到“{anchor_object}”{relation_text}适合放下的位置。

## 任务
1. 先定位目标参照物“{anchor_object}”。
2. 在它{relation_text}找一个安全空位，避免压到目标本体，也不要太靠边缘。
3. 如果目标附近没有足够空位，明确返回未找到。

## 输出格式
只返回 JSON：

```json
{{
  "pixel": [cx, cy],
  "bbox": [x1, y1, x2, y2],
  "label": "目标{relation_text}放置点"
}}
```

说明：
- `pixel`：建议放置的像素点
- `bbox`：目标参照物的边界框
- `label`：固定返回 `目标{relation_text}放置点`

如果没有可行位置，请返回：

```json
{{
  "pixel": null,
  "bbox": [null, null, null, null],
  "label": "未找到可行相对放置点"
}}
```"""

