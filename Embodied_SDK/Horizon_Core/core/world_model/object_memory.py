# -*- coding: utf-8 -*-
"""
Object Memory - 物体记忆

使用 SQLite 存储世界状态：物体、位置、时间、历史。
单目阶段：position_x/y 存像素中心，position_z 存 0。
双目阶段：position_x/y/z 存真实 3D 坐标。
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional


def _get_memory_dir() -> str:
    """获取 memory 目录路径。"""
    if getattr(sys, "frozen", False):
        data_root = os.environ.get("HORIZON_DATA_DIR", "").strip()
        if data_root:
            return os.path.join(data_root, "memory")
        return os.path.join(os.path.dirname(sys.executable), "memory")
    data_root = os.environ.get("HORIZON_DATA_DIR", "").strip()
    if data_root:
        return os.path.join(data_root, "memory")
    # 开发态：与 embodied 配置同源，避免 cwd 漂移写到「另一个」memory/world_model.db
    try:
        from Embodied_SDK.Horizon_Core.core.embodied_core import demo_config

        root = os.path.abspath(demo_config.get_project_root())
        return os.path.join(root, "memory")
    except Exception:
        return os.path.join(os.path.abspath(os.getcwd()), "memory")


def _ensure_memory_dir() -> str:
    """确保 memory 目录存在，返回路径。"""
    path = _get_memory_dir()
    os.makedirs(path, exist_ok=True)
    return path


def default_world_model_db_path() -> str:
    """返回默认世界模型数据库路径。"""
    return os.path.join(_ensure_memory_dir(), "world_model.db")


class ObjectMemory:
    """
    物体记忆 - 基于 SQLite 的世界状态存储。

    表结构：
    - objects: 物体当前状态
    - object_history: 位置历史
    - events: 事件日志（预留）
    """

    def __init__(self, db_path: Optional[str] = None):
        """
        Args:
            db_path: SQLite 数据库路径。若为 None，则使用 memory/world_model.db
        """
        if db_path is None:
            db_path = default_world_model_db_path()
        self.db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._local = threading.local()
        self._usual_locations: Dict[str, str] = {}  # name -> scene_label
        self._batch_depth = 0
        self._init_db()
        try:
            rd = int(str(os.environ.get("WORLD_MODEL_RETENTION_DAYS", "") or "30").strip() or "30")
        except Exception:
            rd = 30
        self.prune_stale_data(retention_days=max(1, min(rd, 3650)))

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
            if self._conn is None:
                self._conn = conn
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA busy_timeout=5000")
            except Exception:
                pass
        return conn

    def _get_batch_depth(self) -> int:
        return max(0, int(getattr(self._local, "batch_depth", 0) or 0))

    def _set_batch_depth(self, value: int) -> None:
        self._local.batch_depth = max(0, int(value))

    def begin_batch(self) -> None:
        depth = self._get_batch_depth() + 1
        self._set_batch_depth(depth)
        self._batch_depth = depth

    def end_batch(self) -> None:
        depth = self._get_batch_depth()
        if depth <= 0:
            self._batch_depth = 0
            self._set_batch_depth(0)
            return
        depth -= 1
        self._set_batch_depth(depth)
        self._batch_depth = depth
        if depth == 0:
            try:
                self._get_conn().commit()
            except Exception:
                pass

    def _commit_if_needed(self) -> None:
        if self._get_batch_depth() > 0:
            return
        self._get_conn().commit()

    def _init_db(self) -> None:
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS objects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT,
                first_seen TEXT,
                last_seen TEXT,
                position_x REAL,
                position_y REAL,
                position_z REAL,
                scene_label TEXT,
                usual_location TEXT
            );
            CREATE TABLE IF NOT EXISTS object_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                object_id TEXT,
                timestamp TEXT,
                x REAL, y REAL, z REAL,
                FOREIGN KEY(object_id) REFERENCES objects(id)
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT,
                object_id TEXT,
                object_name TEXT,
                viewpoint_id TEXT,
                scan_round_id TEXT,
                session_id TEXT,
                payload TEXT,
                timestamp TEXT
            );
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                object_id TEXT,
                object_name TEXT,
                confidence REAL,
                scene_sector TEXT,
                viewpoint_id TEXT,
                scan_round_id TEXT,
                session_id TEXT,
                image_center_json TEXT,
                bbox_json TEXT,
                robot_joint_state_json TEXT,
                camera_pose_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_objects_name ON objects(name);
            CREATE INDEX IF NOT EXISTS idx_history_object ON object_history(object_id);
            CREATE INDEX IF NOT EXISTS idx_observations_object_name ON observations(object_name);
            CREATE INDEX IF NOT EXISTS idx_observations_round ON observations(scan_round_id);
        """)
        self._ensure_column(conn, "observations", "depth_mm", "REAL")
        self._ensure_column(conn, "observations", "camera_source", "TEXT")
        self._ensure_column(conn, "observations", "object_position_json", "TEXT")
        self._ensure_column(conn, "observations", "camera_point_json", "TEXT")
        self._ensure_column(conn, "observations", "session_id", "TEXT")
        self._ensure_column(conn, "observations", "semantic_attrs_json", "TEXT")
        self._ensure_column(conn, "observations", "multimodal_payload_json", "TEXT")
        self._ensure_column(conn, "observations", "auxiliary_payload_json", "TEXT")
        self._ensure_column(conn, "observations", "landmark_hint", "TEXT")
        self._ensure_column(conn, "observations", "support_surface", "TEXT")
        self._ensure_column(conn, "observations", "instance_label", "TEXT")
        self._ensure_column(conn, "observations", "canonical_name", "TEXT")
        self._ensure_column(conn, "events", "object_name", "TEXT")
        self._ensure_column(conn, "events", "viewpoint_id", "TEXT")
        self._ensure_column(conn, "events", "scan_round_id", "TEXT")
        self._ensure_column(conn, "events", "session_id", "TEXT")
        self._commit_if_needed()

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, column_type: str) -> None:
        """为旧数据库补齐新增列。"""
        cur = conn.execute(f"PRAGMA table_info({table})")
        existing = {str(row["name"]) for row in cur.fetchall()}
        if column in existing:
            return
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")

    def update_object(
        self,
        obj_id: str,
        name: str,
        position: tuple,
        timestamp: Optional[str] = None,
        scene_label: Optional[str] = None,
        category: Optional[str] = None,
    ) -> None:
        """
        更新或插入物体记录。

        Args:
            obj_id: 物体唯一 ID（如 "cup_001"）
            name: 物体名称（如 "cup"）
            position: (x, y) 或 (x, y, z)，单目阶段用 (px, py, 0)
            timestamp: ISO 格式时间戳，None 则用当前时间
            scene_label: 场景标签（如 "desk_left", "tea_table"）
            category: 类别
        """
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        x = float(position[0])
        y = float(position[1])
        z = float(position[2]) if len(position) >= 3 else 0.0

        conn = self._get_conn()
        usual = self._usual_locations.get(name) or ""

        cur = conn.execute(
            "SELECT id, first_seen FROM objects WHERE id = ?",
            (obj_id,),
        )
        row = cur.fetchone()
        if row:
            conn.execute(
                """
                UPDATE objects SET
                    name=?, category=?, last_seen=?, position_x=?, position_y=?, position_z=?,
                    scene_label=?, usual_location=?
                WHERE id=?
                """,
                (name, category or "", timestamp, x, y, z, scene_label or "", usual, obj_id),
            )
        else:
            conn.execute(
                """
                INSERT OR REPLACE INTO objects (id, name, category, first_seen, last_seen,
                    position_x, position_y, position_z, scene_label, usual_location)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (obj_id, name, category or "", timestamp, timestamp, x, y, z, scene_label or "", usual),
            )

        conn.execute(
            "INSERT INTO object_history (object_id, timestamp, x, y, z) VALUES (?, ?, ?, ?, ?)",
            (obj_id, timestamp, x, y, z),
        )
        self._commit_if_needed()

    def get_object(self, name: str) -> Optional[Dict]:
        """
        按名称查询物体（模糊匹配，返回最近更新的一条）。

        Returns:
            包含 id, name, position, last_seen, scene_label 等的 dict，未找到返回 None
        """
        conn = self._get_conn()
        cur = conn.execute(
            """
            SELECT id, name, category, first_seen, last_seen,
                   position_x, position_y, position_z, scene_label, usual_location
            FROM objects WHERE name LIKE ? OR name = ?
            ORDER BY last_seen DESC LIMIT 1
            """,
            (f"%{name}%", name),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def get_object_by_id(self, obj_id: str) -> Optional[Dict]:
        """按实例 ID 获取物体。"""
        conn = self._get_conn()
        cur = conn.execute(
            """
            SELECT id, name, category, first_seen, last_seen,
                   position_x, position_y, position_z, scene_label, usual_location
            FROM objects WHERE id = ?
            LIMIT 1
            """,
            (str(obj_id or ""),),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def get_all(self) -> Dict[str, Dict]:
        """返回所有物体，key 为 obj_id。"""
        conn = self._get_conn()
        cur = conn.execute(
            "SELECT id, name, category, first_seen, last_seen, position_x, position_y, position_z, scene_label, usual_location FROM objects"
        )
        return {r["id"]: self._row_to_dict(r) for r in cur.fetchall()}

    def get_objects_in_scene(self, scene_label: str) -> List[Dict]:
        """按场景标签查询物体列表。"""
        conn = self._get_conn()
        cur = conn.execute(
            "SELECT id, name, category, first_seen, last_seen, position_x, position_y, position_z, scene_label, usual_location FROM objects WHERE scene_label = ?",
            (scene_label,),
        )
        return [self._row_to_dict(r) for r in cur.fetchall()]

    def get_position_history(self, obj_id: str, limit: int = 10) -> List[Dict]:
        """获取物体位置历史。"""
        conn = self._get_conn()
        cur = conn.execute(
            "SELECT timestamp, x, y, z FROM object_history WHERE object_id = ? ORDER BY timestamp DESC LIMIT ?",
            (obj_id, limit),
        )
        return [
            {"timestamp": r["timestamp"], "x": r["x"], "y": r["y"], "z": r["z"]}
            for r in cur.fetchall()
        ]

    def set_usual_location(self, name: str, location: str) -> None:
        """设置物体常用位置（如 "desk_right"）。"""
        self._usual_locations[name] = location
        conn = self._get_conn()
        conn.execute("UPDATE objects SET usual_location = ? WHERE name = ?", (location, name))
        self._commit_if_needed()

    def get_usual_location(self, name: str) -> Optional[str]:
        """获取物体常用位置。"""
        loc = self._usual_locations.get(name)
        if loc:
            return loc
        obj = self.get_object(name)
        return (obj.get("usual_location") or None) if obj else None

    def get_summary(self) -> str:
        """
        生成供 LLM 注入的文本摘要。

        Returns:
            格式化的物体列表与位置信息
        """
        all_objs = self.get_all()
        if not all_objs:
            return "（暂无物体记录）"
        lines = []
        for oid, obj in all_objs.items():
            scene = obj.get("scene_label") or "未知"
            lines.append(f"- {obj.get('name', oid)}：位置 {scene}，最后看到 {obj.get('last_seen', '')[:19]}")
        return "\n".join(lines)

    def add_observation(self, record: Dict[str, Any]) -> None:
        """
        追加一条观测记录。

        观测记录用于绑定「检测结果 + 机械臂自身姿态 + 视点」。
        """
        conn = self._get_conn()
        conn.execute(
            """
            INSERT INTO observations (
                timestamp, object_id, object_name, confidence, scene_sector,
                viewpoint_id, scan_round_id, session_id, image_center_json, bbox_json,
                robot_joint_state_json, camera_pose_json, depth_mm, camera_source,
                object_position_json, camera_point_json, semantic_attrs_json,
                multimodal_payload_json, auxiliary_payload_json, landmark_hint,
                support_surface, instance_label, canonical_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.get("timestamp", datetime.now().isoformat()),
                record.get("object_id", ""),
                record.get("object_name", ""),
                float(record.get("confidence", 0.0) or 0.0),
                record.get("scene_sector", ""),
                record.get("viewpoint_id", ""),
                record.get("scan_round_id", ""),
                record.get("session_id", ""),
                json.dumps(record.get("image_center", []), ensure_ascii=False),
                json.dumps(record.get("bbox", []), ensure_ascii=False),
                json.dumps(record.get("robot_joint_state", {}), ensure_ascii=False),
                json.dumps(record.get("camera_pose_in_base", {}), ensure_ascii=False),
                float(record.get("depth_mm", 0.0) or 0.0),
                str(record.get("camera_source", "") or ""),
                json.dumps(record.get("object_position", []), ensure_ascii=False),
                json.dumps(record.get("camera_point", []), ensure_ascii=False),
                json.dumps(record.get("semantic_attrs", {}), ensure_ascii=False),
                json.dumps(record.get("multimodal_payload", {}), ensure_ascii=False),
                json.dumps(record.get("auxiliary_payload", {}), ensure_ascii=False),
                str(record.get("landmark_hint", "") or ""),
                str(record.get("support_surface", "") or ""),
                str(record.get("instance_label", "") or ""),
                str(record.get("canonical_name", "") or ""),
            ),
        )
        self._commit_if_needed()

    def add_event(self, event: Dict[str, Any]) -> None:
        """追加一条世界模型事件记录。"""
        conn = self._get_conn()
        conn.execute(
            """
            INSERT INTO events (
                event_type, object_id, object_name, viewpoint_id,
                scan_round_id, session_id, payload, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(event.get("event_type", "") or ""),
                str(event.get("object_id", "") or ""),
                str(event.get("object_name", "") or ""),
                str(event.get("viewpoint_id", "") or ""),
                str(event.get("scan_round_id", "") or ""),
                str(event.get("session_id", "") or ""),
                json.dumps(event.get("payload", {}), ensure_ascii=False),
                str(event.get("timestamp", datetime.now().isoformat()) or datetime.now().isoformat()),
            ),
        )
        conn.commit()

    def get_recent_observations(
        self,
        *,
        limit: int = 20,
        object_name: Optional[str] = None,
        object_id: Optional[str] = None,
        scan_round_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """获取最近观测记录，可按物体名过滤。"""
        conn = self._get_conn()
        if object_id and scan_round_id and session_id:
            cur = conn.execute(
                """
                SELECT * FROM observations
                WHERE object_id = ? AND scan_round_id = ? AND session_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (object_id, scan_round_id, session_id, int(limit)),
            )
        elif object_id and scan_round_id:
            cur = conn.execute(
                """
                SELECT * FROM observations
                WHERE object_id = ? AND scan_round_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (object_id, scan_round_id, int(limit)),
            )
        elif object_id and session_id:
            cur = conn.execute(
                """
                SELECT * FROM observations
                WHERE object_id = ? AND session_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (object_id, session_id, int(limit)),
            )
        elif object_id:
            cur = conn.execute(
                """
                SELECT * FROM observations
                WHERE object_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (object_id, int(limit)),
            )
        elif object_name and scan_round_id and session_id:
            cur = conn.execute(
                """
                SELECT * FROM observations
                WHERE (object_name LIKE ? OR object_name = ?)
                  AND scan_round_id = ? AND session_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (f"%{object_name}%", object_name, scan_round_id, session_id, int(limit)),
            )
        elif object_name and scan_round_id:
            cur = conn.execute(
                """
                SELECT * FROM observations
                WHERE (object_name LIKE ? OR object_name = ?)
                  AND scan_round_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (f"%{object_name}%", object_name, scan_round_id, int(limit)),
            )
        elif object_name and session_id:
            cur = conn.execute(
                """
                SELECT * FROM observations
                WHERE (object_name LIKE ? OR object_name = ?)
                  AND session_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (f"%{object_name}%", object_name, session_id, int(limit)),
            )
        elif object_name:
            cur = conn.execute(
                """
                SELECT * FROM observations
                WHERE object_name LIKE ? OR object_name = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (f"%{object_name}%", object_name, int(limit)),
            )
        elif scan_round_id and session_id:
            cur = conn.execute(
                """
                SELECT * FROM observations
                WHERE scan_round_id = ? AND session_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (scan_round_id, session_id, int(limit)),
            )
        elif scan_round_id:
            cur = conn.execute(
                """
                SELECT * FROM observations
                WHERE scan_round_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (scan_round_id, int(limit)),
            )
        elif session_id:
            cur = conn.execute(
                """
                SELECT * FROM observations
                WHERE session_id = ?
                ORDER BY timestamp DESC LIMIT ?
                """,
                (session_id, int(limit)),
            )
        else:
            cur = conn.execute(
                "SELECT * FROM observations ORDER BY timestamp DESC LIMIT ?",
                (int(limit),),
            )
        rows = cur.fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["image_center"] = self._safe_json_loads(item.pop("image_center_json", "[]"), default=[])
            item["bbox"] = self._safe_json_loads(item.pop("bbox_json", "[]"), default=[])
            item["robot_joint_state"] = self._safe_json_loads(item.pop("robot_joint_state_json", "{}"), default={})
            item["camera_pose_in_base"] = self._safe_json_loads(item.pop("camera_pose_json", "{}"), default={})
            item["object_position"] = self._safe_json_loads(item.pop("object_position_json", "[]"), default=[])
            item["camera_point"] = self._safe_json_loads(item.pop("camera_point_json", "[]"), default=[])
            item["semantic_attrs"] = self._safe_json_loads(item.pop("semantic_attrs_json", "{}"), default={})
            item["multimodal_payload"] = self._safe_json_loads(item.pop("multimodal_payload_json", "{}"), default={})
            item["auxiliary_payload"] = self._safe_json_loads(item.pop("auxiliary_payload_json", "{}"), default={})
            results.append(item)
        return results

    def get_candidate_instances(self, object_name: str, *, limit: int = 8) -> List[Dict[str, Any]]:
        """基于最近观测提取候选实例，供歧义澄清使用。"""
        rows = self.get_recent_observations(limit=max(20, int(limit) * 6), object_name=object_name)
        grouped: Dict[str, Dict[str, Any]] = {}
        for item in rows:
            instance_id = str(item.get("object_id", "") or "").strip()
            if not instance_id:
                continue
            if instance_id in grouped:
                continue
            grouped[instance_id] = {
                "id": instance_id,
                "name": str(item.get("object_name", "") or ""),
                "canonical_name": str(item.get("canonical_name", "") or item.get("object_name", "") or ""),
                "instance_label": str(item.get("instance_label", "") or item.get("object_name", "") or ""),
                "scene_sector": str(item.get("scene_sector", "") or ""),
                "depth_mm": float(item.get("depth_mm", 0.0) or 0.0),
                "timestamp": str(item.get("timestamp", "") or ""),
                "scan_round_id": str(item.get("scan_round_id", "") or ""),
                "viewpoint_id": str(item.get("viewpoint_id", "") or ""),
                "semantic_attrs": dict(item.get("semantic_attrs", {}) or {}),
                "landmark_hint": str(item.get("landmark_hint", "") or ""),
                "support_surface": str(item.get("support_surface", "") or ""),
            }
            if len(grouped) >= int(limit):
                break
        return list(grouped.values())

    def get_recent_events(
        self,
        *,
        limit: int = 20,
        object_name: Optional[str] = None,
        event_type: Optional[str] = None,
        scan_round_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """获取最近事件记录。"""
        conn = self._get_conn()
        clauses: List[str] = []
        params: List[Any] = []
        if object_name:
            clauses.append("(object_name LIKE ? OR object_name = ?)")
            params.extend([f"%{object_name}%", object_name])
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type)
        if scan_round_id:
            clauses.append("scan_round_id = ?")
            params.append(scan_round_id)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        cur = conn.execute(
            f"SELECT * FROM events {where} ORDER BY timestamp DESC LIMIT ?",
            params,
        )
        results: List[Dict[str, Any]] = []
        for row in cur.fetchall():
            item = dict(row)
            item["payload"] = self._safe_json_loads(item.get("payload", "{}"), default={})
            results.append(item)
        return results

    def get_previous_scan_round_id(self, current_scan_round_id: str, *, session_id: Optional[str] = None) -> Optional[str]:
        """获取当前轮次之前最近一轮的 scan_round_id。"""
        conn = self._get_conn()
        if session_id:
            cur = conn.execute(
                """
                SELECT scan_round_id
                FROM observations
                WHERE scan_round_id != ? AND scan_round_id != '' AND session_id = ?
                GROUP BY scan_round_id
                ORDER BY MAX(timestamp) DESC
                LIMIT 1
                """,
                (str(current_scan_round_id or ""), str(session_id or "")),
            )
        else:
            cur = conn.execute(
                """
                SELECT scan_round_id
                FROM observations
                WHERE scan_round_id != ? AND scan_round_id != ''
                GROUP BY scan_round_id
                ORDER BY MAX(timestamp) DESC
                LIMIT 1
                """,
                (str(current_scan_round_id or ""),),
            )
        row = cur.fetchone()
        if row is None:
            return None
        return str(row["scan_round_id"] or "") or None

    def _row_to_dict(self, row: sqlite3.Row) -> Dict:
        d = dict(row)
        d["position"] = (d.get("position_x", 0), d.get("position_y", 0), d.get("position_z", 0))
        return d

    def _safe_json_loads(self, text: str, *, default: Any) -> Any:
        try:
            return json.loads(text or "")
        except Exception:
            return default

    def prune_stale_data(self, *, retention_days: int = 7) -> Dict[str, int]:
        """自动清理保留期之前的数据库数据，避免记忆库无限膨胀。"""
        days = max(1, int(retention_days or 7))
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        conn = self._get_conn()
        stats = {
            "object_history": 0,
            "observations": 0,
            "events": 0,
            "objects": 0,
        }
        try:
            self.begin_batch()
            stats["object_history"] = int(
                conn.execute(
                    "DELETE FROM object_history WHERE timestamp != '' AND timestamp < ?",
                    (cutoff,),
                ).rowcount or 0
            )
            stats["observations"] = int(
                conn.execute(
                    "DELETE FROM observations WHERE timestamp != '' AND timestamp < ?",
                    (cutoff,),
                ).rowcount or 0
            )
            stats["events"] = int(
                conn.execute(
                    "DELETE FROM events WHERE timestamp != '' AND timestamp < ?",
                    (cutoff,),
                ).rowcount or 0
            )
            stats["objects"] = int(
                conn.execute(
                    "DELETE FROM objects WHERE last_seen != '' AND last_seen < ?",
                    (cutoff,),
                ).rowcount or 0
            )
        finally:
            self.end_batch()
        return stats

    def close(self) -> None:
        """关闭数据库连接。"""
        if self._conn:
            self._conn.close()
            self._conn = None
