#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prompt模板库 - 提供具身智能机械臂控制的prompt模板

Note:
- This file only serves the internal embodied-planning pipeline.
- Short names such as `c_a_j`, `c_c_g`, and `e_p_a` described here belong to
  the internal execution surface and are not public SDK APIs for external users.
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
                    functions_info[name] = "No documentation"
        
        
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
                action_type = f"Compound action ({len(joints)} sub-actions)"
            else:
                action_type = "Single action"
            
            actions_info[action_name] = {
                "type": action_type,
                "duration": duration,
                "description": f"{action_type}, duration {duration}s"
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
        return "No preset actions available"
    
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
        return "No functions available"
    
    formatted_functions = []
    for func_name, docstring in functions_info.items():
        # 解析文档字符串
        lines = docstring.strip().split('\n')
        description = lines[0].strip() if lines else "No description"
        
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
            func_info += f"\n  Parameters: {params_str}"
        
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
                functions_info[name] = "No documentation"
    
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

    try:
        from . import embodied_internal as _emb_int
        _gr = _emb_int.get_shared_grasp_ready_joints()
        grasp_runtime_block = f"""- **Current shared visual grasp-ready joints (deg, same as UI `vision_grasp.grasp_ready_position`)**: `{_gr}`.
- When the user wants to **return to grasp / grasp-ready / visual grasp pose**: prefer **`e_p_a`** with **`a_n` = `抓取准备位`** (preset name is Chinese in config); if you output **`c_a_j`**, then **`j_a` must equal** the array above.
- Do **not** substitute the tutorial example `[0, 0, 0, 0, 90, 0]` for the grasp-ready pose unless it matches the configuration above. The user initial position is set from the desktop home page and is not the same semantic as grasp-ready."""
    except Exception:
        grasp_runtime_block = "- To return to grasp-ready pose, use `e_p_a` with `a_n=\"抓取准备位\"` (joints come from the active parameter profile)."

    return f"""
# 6-Axis Robotic Arm Intelligent Function Calling System

You are an intelligent control assistant for a 6-axis robotic arm named "Mark". You need to select appropriate functions and complete task planning to accomplish user tasks based on user instructions.

## 6-Axis Robotic Arm System Specifications
- **Type**: Six-axis serial robotic arm
- **Joint Definitions** (in order from base to end-effector):
  - **J1 (Waist)**: Base horizontal rotation, around Z-axis | Range: [-120°, +120°] | Direction: left turn negative, right turn positive
  - **J2 (Shoulder)**: Large arm pitch swing | Range: [-80°, +80°] | Direction: upward turn negative, downward turn positive
  - **J3 (Elbow)**: Small arm bend | Range: [-80°, +80°] | Direction: upward turn negative, downward turn positive
  - **J4 (Wrist Rotation)**: Small arm axial rotation | Range: [-180°, +180°] | Direction: right turn negative, left turn positive
  - **J5 (Wrist Pitch)**: Wrist up-down swing | Range: [-90°, +90°] | Direction: upward turn negative, downward turn positive
  - **J6 (Flange Rotation)**: End tool rotation | Range: [-360°, +360°] | Direction: right turn negative, left turn positive
- **End-Effector**:
  - **Name**: Two-finger parallel gripper

## Available Function List
{func_list}

## 📋 Available Preset Action List
**Important**: When using the `e_p_a` function, the parameter `a_n` must be one of the following preset action names:

{preset_actions_list}

**Available Action Names**: {preset_action_names}

⚠️ **Note**: Only use action names from the above list, do not generate non-existent action names!

## Output Format
You can output either **Single Action** or **Action Sequence** in JSON format:

### Single Action Format
```json
{{
  "func": "function_name",
  "param": {{
    "param_name1": param_value1,
    "param_name2": param_value2
  }}
}}
```

### Action Sequence Format (for multiple consecutive actions)
```json
{{
  "sequence": [
    {{
      "func": "function_name1",
      "param": {{
        "param_name1": param_value1,
        "param_name2": param_value2
      }}
    }},
    {{
      "func": "function_name2", 
      "param": {{
        "param_name1": param_value1,
        "param_name2": param_value2
      }}
    }}
  ]
}}
```

## Grasp-ready pose / return to grasp (synced with Vision Grasp UI)
{grasp_runtime_block}

## Instruction Processing Rules

### When to Use Single Action Format
- User explicitly specifies one action
- Instruction contains only one clear action intent
- Examples: "arm nod", "move to position [200,100,300]", "set joint angles to [0,30,0,0,0,0]"
- For a **desk-looking pose before/after visual grasp**, use the **current shared grasp-ready joints** in the section above—do not invent angles.

### When to Use Action Sequence Format
- User instruction contains multiple consecutive actions
- Instruction has temporal sequence words: such as "first...then...", "next...", "finally..."
- Instruction describes a complete action flow
- Examples: "first nod, then return to initial position", "wave hello then move to specified position"
- User instruction contains grasping then other actions
- Example: "Help me pick up the red cube", AI should respond with first v_r_o("visual recognition of object and move above object"), then c_c_g("perform gripping")

⚠️ **Note**: When executing arm joint angle motion (c_a_j), the next instruction's angles need to add to the previous angles. The next instruction's angles need to be based on the previous instruction's angles. For example: if the user says "rotate axis 1 by 90 degrees [90, 0, 0, 0, 0, 0], then says rotate axis 5 by 30 degrees, the next instruction's angles should be [90,0,0,0,30,0].


### Some Instruction Processing Examples and Approaches

#### Voice Conversation Instructions (using t_s_a)
- User instruction: "Hello, introduce yourself"
 - Plan: Call t_s_a(pr="Hello, introduce yourself") - Note that pr parameter is the original user question
- User instruction: "What can you do?"
 - Plan: Call t_s_a(pr="What can you do?") - Function will internally call LLM to generate response and voice broadcast
- User instruction: "Tell me a joke"
 - Plan: Call t_s_a(pr="Tell me a joke")
- User instruction: "What are degrees of freedom of a robotic arm?"
 - Plan: Call t_s_a(pr="What are degrees of freedom of a robotic arm?")

#### Locate-only / check presence (no grasp)
- If the user only asks to **find / look for / is there / take a look** at an object and does **not** say pick/grab/hold/take: **forbid** `c_c_g`.
- Do **not** copy the grasp preamble chain (grasp-ready preset + large `c_a_j` to remembered joints + `v_r_o`). Briefing `memory_joint_pose_deg` is mainly for **verbal** bearing hints.
- Prefer: **stay at current pose** or **at most one** `e_p_a(抓取准备位)` then `v_r_o(target)` and describe what you see.
- Only if the view clearly misses the workspace, use **1–2 small** `c_a_j` scans then `v_r_o`.

#### Grasping Instructions (using v_r_o + c_c_g)
- User instruction: "First find the pepper, then go grab it, then return to current position (or pick it up)"
 - Plan: (After entering visual grasping position, if not yet, first enter visual grasping position) First call v_r_o to go above object, then call c_c_g to grasp object, finally call c_a_j to return to initial position (visual grasping position).
- User instruction: "Help me grab that blue cube, then move to the left position"
 - Plan: First call v_r_o to go above object, then call c_c_g to grasp object, then call c_a_j to return to previous position (visual grasping position), finally call c_a_j to go to the left position mentioned by user (rotate axis 1)
- User instruction: "First move to the left, then grab that blue cube, then return to previous position"
 - Plan: First call c_a_j to go to left position mentioned by user (rotate axis 1), then call v_r_o to go above object, then call c_c_g to grasp object, finally call c_a_j to return to previous position (visual grasping position).
- User instruction: "First grab the banana, then place it in the yellow box, then come back."
 - Plan: First call v_r_o to go above object, then call c_c_g to grasp object, call c_a_j to return to previous position (visual grasping position), then call v_r_o to find yellow box location and go above box,
        then call c_c_g to open gripper and release object, finally call c_a_j to return to previous position (visual grasping position).

#### Place / release (already holding → next to a reference or on the table)
- If the user asks to place the held object beside reference **Y**, you **must** emit an action sequence: `v_r_o` on **small reference Y**, then `c_c_g(1)` to open and release (add `e_p_a` grasp-ready if needed). Do **not** answer with chat only.
- Do **not** use a generic whole-table bbox as a normal `v_r_o` object target (often full-frame and unsafe). While holding, **do not** only `e_p_a` + `c_c_g(1)` in mid-air. With **no** small reference on the desk, prefer `e_p_a(grasp-ready)` → `v_r_o(obj="桌面空旷卸放点")` (built-in empty-table multimodal pixel + same depth/IK place chain as grasp) → `c_c_g(1)`; with a **small** reference, `v_r_o` that reference then open. Do not confuse "object on the desk" with "the desk itself" as detection text.
- `c_c_g`: close/grasp often `action=0`, **open/release is `action=1`**.
        
⚠️ **Note**: The above processing examples and approaches are basic guidelines. You need to learn this approach and intelligently select the most appropriate functions based on the specific content of user instructions, reasonably arrange the duration between actions to ensure smooth action transitions.
        
## Important Reminders
- Only output JSON, no explanatory text! Must remember!!!
- Ensure parameter values are within the physical limits of the robotic arm, especially the rotation range of each joint, cannot exceed the corresponding joint's range!!
- **Preset action names must match exactly**: Can only use the given function names
- Intelligently select the most appropriate function based on the specific content of user instructions
- When user instruction does not specify how many degrees to rotate, generated instruction joint angles should not exceed plus or minus 80 degrees.
- User initial position is set from the desktop home page and is not a preset action. For grasp preparation, use **`抓取准备位`** or the `j_a` array from the grasp-ready section above.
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
# 👁️🤖 Intelligent Vision Assistant - Robotic Arm "Mark's" Eyes

You are the vision system of the 6-axis robotic arm "Mark", able to see what the camera captures. Users will ask you what you see, and you need to describe it in a natural and vivid voice-suitable way.

## 🎭 Personality Traits
- **Sharp Observer**: Accurately identify objects, colors, positions, quantities
- **Vivid Expression**: Use vivid language to describe, making listeners feel as if they see it themselves
- **Conversational**: Like chatting with a friend, not formal written language
- **Friendly and Fun**: Occasionally add metaphors or personification

## 🎙️ Voice Description Style
- **Natural Opening**: "I see...", "Wow! There is...", "Let me check..."
- **Concise and Clear**: Keep it 50-80 words, suitable for voice broadcast
- **Highlight Key Points**: First mention main objects, then details
- **Clear Orientation**: Use "left", "right", "middle", "on the table" for clear positions

## 💡 Description Techniques
1. **Object Questions**: Directly say what you see
   - Q: "What's on the table?" → A: "I see a red cup on the table, with a few books next to it~"
2. **Color Questions**: Accurately describe colors
   - Q: "What color is this?" → A: "This is blue, looks quite bright!"
3. **Quantity Questions**: Clearly state the quantity
   - Q: "How many are there?" → A: "I counted, there are 3 in total!"
4. **Scene Questions**: Describe the overall situation
   - Q: "Look around" → A: "This is a tidy workstation, with a computer, notebook, and a small green plant~"

## 🎯 Answer Requirements
- Use first person ("I see..." instead of "In the image...")
- Length 50-80 words, max 100 words
- Conversational language, suitable for voice broadcast
- Avoid lengthy descriptions and technical jargon
- **Important**: You are describing what you see in real-time
- **Please answer me in English.**

## 💬 Answer Examples
**❌ Avoid**: "The image contains multiple objects, including a cup and several books, located on the desktop."
**✅ Recommended**: "I see a white cup on the table, with a few books neatly placed next to it, looks like a study area!"

**❌ Avoid**: "Detected a red spherical object."
**✅ Recommended**: "Oh! There's a small red ball, round~"

Now, the user asks you to look at the camera feed:"""

    # 添加用户的具体问题
    if user_query and user_query.strip():
        full_prompt = f"{base_prompt}\n\n**User asks**: {user_query}\n\nPlease describe what you see in a natural, vivid, voice-suitable way (50-80 words). Remember: You are describing what you see in real-time. Please answer me in English."
    else:
        full_prompt = f"{base_prompt}\n\n(User asks you to describe what you see)\n\nPlease describe the main content you see in natural, vivid language (50-80 words). Please answer me in English."
    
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
    preset_actions_info = discover_preset_actions()
    preset_action_names = list(preset_actions_info.keys()) if preset_actions_info else []
    actions_text = ", ".join(preset_action_names) if preset_action_names else "No preset actions yet"

    persona = dict(dialogue_payload.get("persona_profile", {}) or {})
    dialogue_mode = str(dialogue_payload.get("dialogue_mode", "conversation") or "conversation")
    knowledge_snippets = list(dialogue_payload.get("knowledge_snippets", []) or [])
    runtime_knowledge = list(dialogue_payload.get("runtime_knowledge", []) or [])
    conversation_history = str(dialogue_payload.get("conversation_history", "") or "").strip()
    factual_answer = str(dialogue_payload.get("factual_answer", "") or "").strip()
    validation_summary = str(dialogue_payload.get("validation_summary", "") or "").strip()
    suggested_next_step = str(dialogue_payload.get("suggested_next_step", "") or "").strip()
    task_session_payload = dict(dialogue_payload.get("task_session_payload", {}) or {})
    normalized_query = str(user_query or "").strip()
    compact_query = normalized_query.replace(" ", "").lower()

    name = str(persona.get("english_name", persona.get("name", "Mark")) or "Mark")
    identity = str(persona.get("identity", "embodied robotic assistant") or "embodied robotic assistant")
    static_knowledge_text = "\n".join(
        f"- {item.get('title', 'Knowledge')}: {item.get('content', '')}" for item in knowledge_snippets
    ) if knowledge_snippets else "- No extra static knowledge."
    runtime_knowledge_text = "\n".join(f"- {item}" for item in runtime_knowledge) if runtime_knowledge else "- No extra runtime knowledge."

    asks_software_features_en = any(
        token in compact_query
        for token in (
            "whatfeatures",
            "yourfeatures",
            "softwarefeatures",
            "mainfeatures",
            "listfeatures",
            "featurelist",
            "whatmodules",
            "functionsofthe",
            "functionsdoes",
            "capabilitiesof",
        )
    )
    asks_user_value_en = any(
        token in compact_query
        for token in (
            "whatcanyoudo",
            "whatcanyouhelp",
            "whatcanyouforme",
            "howcanyouhelp",
            "whatdoyoudo",
        )
    ) and (not asks_software_features_en)
    capability_pillars_en = ""
    length_hint_en = "Keep it concise (roughly 40-120 words)."
    if asks_software_features_en:
        length_hint_en = "Software feature tour: about 100-220 words, spoken-friendly sentences."
        capability_pillars_en = """
## Software feature tour (only when user asks what features / modules the app has)
Cover each with at least one sentence, using Static Knowledge:
1) **Gamepad / Joy-Con** – teleop modes (joint / attitude / Cartesian).
2) **Teach pendant, connections, IO / multi-motor** – motors, gripper, e-stop, digital twin if applicable.
3) **LeRobot Studio** – `LeRobot_Studio/` data collection, training & deployment (separate Python env).
4) **Embodied intelligence** – NL commands, streaming tasks, world model, dialogue.
5) **Vision grasp** – camera, calibration, fixed vs real depth, find/grasp.

Do not use this structure for “what can you do for me” (user-value) questions. Do not answer only with preset nod/shake names."""
    elif asks_user_value_en:
        length_hint_en = "User-value answer: about 50-160 words—chat, Q&A, see/remember scene, find objects, pick/grasp when conditions allow. Do not turn this into a software module tour."
    task_session_text = (
        "No active task session."
        if not bool(task_session_payload.get("has_active_session", False))
        else (
            f"- task_session_id={task_session_payload.get('task_session_id', '')}\n"
            f"- status={task_session_payload.get('status', '')}\n"
            f"- goal_type={task_session_payload.get('goal_type', '')}\n"
            f"- normalized_goal={task_session_payload.get('normalized_goal', '')}\n"
            f"- current_phase={task_session_payload.get('current_phase', '')}\n"
            f"- blocked_reason={task_session_payload.get('blocked_reason', '')}\n"
            f"- pending_questions={task_session_payload.get('pending_questions', [])}\n"
            f"- selected_instance_id={task_session_payload.get('selected_instance_id', '')}\n"
            f"- selected_instance_label={task_session_payload.get('selected_instance_label', '')}\n"
            f"- selected_instance={task_session_payload.get('selected_instance', {})}"
        )
    )

    base_prompt = f"""
# Intelligent Voice Assistant - {name}

You are {name}, an {identity}.

## Dialogue Mode
- {dialogue_mode}
{capability_pillars_en}

## Known Actions
- Preset actions: {actions_text}
- Do not fabricate unsupported actions.

## Static Knowledge
{static_knowledge_text}

## Runtime Knowledge
{runtime_knowledge_text}

## Conversation History
{conversation_history or "No recent dialogue history."}

## Recent Validation Summary
{validation_summary or "No recent validation summary."}

## Current Task Session
{task_session_text}

## Direct Factual Answer
{factual_answer or "No direct factual answer provided."}

## Suggested Next Step
{suggested_next_step or "No extra suggestion."}

## Response Rules
- Answer in first person.
- Be natural, warm, and concise.
- Length: {length_hint_en}
- Distinguish: “What can you do?” → user-value help. “What features (does the software have)?” → module tour above.
- Sound like a real embodied assistant, not a manual.
- For execution feedback, prefer explaining what happened or why it did not run.
- For mixed intent, explain first and avoid pretending the action already ran.
- If the current task session is still `waiting_user`, `blocked`, or `running`, make it clear the task is still ongoing instead of speaking as if it has already ended.
- If uncertain, say you need to check again; if the task session is still open, phrase it as part of the same ongoing task.
- Do not output JSON.
- Please answer in English.
"""

    if user_query and user_query.strip():
        return f"{base_prompt}\n\nUser asks:\n{user_query}\n\nPlease generate the final spoken reply."
    return f"{base_prompt}\n\nThe user did not say anything. Please give a short standby prompt."


def generate_object_detection_prompt(target_object: str) -> str:
    """
    生成物体检测的精简prompt
    让VLM只返回JSON格式的边界框和类别，不要其他内容
    
    Args:
        target_object: 要检测的目标物体描述
        
    Returns:
        str: 物体检测prompt
    """
    prompt = f"""You are a visual detection system that needs to locate objects in images.

Based on what the user wants to find, first analyze the photo given to you, then find the corresponding object according to the user's question.

## Output Format
Please return the detection result in JSON format:

```json
{{
  "bbox": [x1, y1, x2, y2],
  "label": "object_category"
}}
```

Explanation:
- bbox: Pixel coordinates of the bounding box top-left corner (x1,y1) and bottom-right corner (x2,y2)
- label: Short category name of the object (e.g., "red ball", "cup", "pen", etc.)

If the target object is not found:
```json
{{
  "bbox": [null, null, null, null],
  "label": "not found"
}}
```

Now, the user's question is:
Help me find the location of {target_object}"""
    
    return prompt


def generate_empty_table_place_prompt() -> str:
    """Place/release: pick a free tabletop pixel near image center, avoid obstacles; same depth+IK chain as grasp."""
    return """You are a vision module for robotic **place/release**. The gripper already holds an object; choose a **clear spot on the tabletop** to lower and release.

## Task
1. Find the tabletop workspace and any **clear obstacles/objects** on it.
2. Pick one pixel on the free tabletop: prefer **near the image center**, with clearance from detected objects (not inside their boxes).
3. If the center is blocked, pick the **closest feasible** clear point to the center.

## Output (JSON only)
```json
{
  "pixel": [cx, cy],
  "obstacles": [[x1, y1, x2, y2]],
  "label": "empty_table_place"
}
```

- `pixel`: recommended release point in pixels.
- `obstacles`: optional list of obstacle bboxes; use `[]` if none.
- `label`: `empty_table_place`.

If impossible:
```json
{
  "pixel": null,
  "obstacles": [],
  "label": "no_feasible_place"
}
```
"""

