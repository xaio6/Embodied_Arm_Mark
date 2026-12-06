#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""无密钥天气查询服务。"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

try:
    import requests
except Exception:  # pragma: no cover - 运行环境兜底
    requests = None


class WeatherService:
    """优先使用国内天气源获取东莞当前天气。"""

    DISPLAY_CITY_NAME = "东莞"
    TARGET_LOCATION_HINT = "东莞市状元路附近"
    DONGGUAN_CITY_CODE = "101281601"
    TENCENT_WEATHER_URL = (
        "https://wis.qq.com/weather/common"
        "?source=pc&weather_type=observe&province=广东省&city=东莞市"
    )
    WEATHER_CN_SK_URL = f"https://d1.weather.com.cn/sk_2d/{DONGGUAN_CITY_CODE}.html"

    def get_current_weather(self, city_name: str = "东莞") -> Dict[str, Any]:
        if requests is None:
            return {
                "success": False,
                "city": city_name,
                "weather_text": "",
                "summary": "",
                "error": "requests_unavailable",
            }
        try:
            current = self._get_from_tencent()
            source = "tencent_wis"
            if not current:
                current = self._get_from_weather_cn()
                source = "weather_com_cn"
            if not current:
                raise RuntimeError("no_weather_source_available")
            return self._build_weather_payload(city_name=city_name, current=current, source=source)
        except Exception as e:
            return {
                "success": False,
                "city": city_name,
                "weather_text": "",
                "summary": "",
                "error": str(e),
            }

    def get_forecast_weather(self, city_name: str = "东莞", *, day_offset: int = 1) -> Dict[str, Any]:
        if requests is None:
            return {
                "success": False,
                "city": city_name,
                "weather_text": "",
                "summary": "",
                "error": "requests_unavailable",
            }
        offset = max(0, int(day_offset or 0))
        if offset == 0:
            return self.get_current_weather(city_name)
        try:
            forecast = self._get_forecast_from_weather_cn(day_offset=offset)
            if not forecast:
                raise RuntimeError("no_forecast_source_available")
            return self._build_forecast_payload(city_name=city_name, forecast=forecast, source="weather_com_cn")
        except Exception as e:
            return {
                "success": False,
                "city": city_name,
                "weather_text": "",
                "summary": "",
                "error": str(e),
            }

    def _get_from_tencent(self) -> Optional[Dict[str, Any]]:
        response = requests.get(
            self.TENCENT_WEATHER_URL,
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()
        payload = response.json() if hasattr(response, "json") else {}
        observe = dict(payload.get("data", {}).get("observe", {}) or {})
        if not observe or not observe.get("weather"):
            return None
        return {
            "weather_text": str(observe.get("weather") or "").strip(),
            "temperature_c": self._to_number(observe.get("degree")),
            "humidity": self._to_number(observe.get("humidity")),
            "wind_speed_kmh": None,
            "wind_text": self._format_wind_power(observe.get("wind_power")),
            "precipitation_mm": self._to_number(observe.get("precipitation")),
            "pressure_hpa": self._to_number(observe.get("pressure")),
            "update_time": str(observe.get("update_time") or "").strip(),
            "raw": observe,
        }

    def _get_from_weather_cn(self) -> Optional[Dict[str, Any]]:
        response = requests.get(
            self.WEATHER_CN_SK_URL,
            timeout=8,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://www.weather.com.cn/",
            },
        )
        response.raise_for_status()
        response.encoding = "utf-8"
        payload = self._extract_js_object(response.text, "var dataSK=")
        if not payload or not payload.get("weather"):
            return None
        return {
            "weather_text": str(payload.get("weather") or "").strip(),
            "temperature_c": self._to_number(payload.get("temp")),
            "humidity": self._to_number(str(payload.get("SD") or "").replace("%", "")),
            "wind_speed_kmh": self._parse_weather_cn_speed(payload.get("wse")),
            "wind_text": self._format_weather_cn_speed(payload.get("wse")),
            "precipitation_mm": self._to_number(payload.get("rain")),
            "pressure_hpa": self._to_number(payload.get("qy")),
            "update_time": str(payload.get("time") or "").strip(),
            "raw": payload,
        }

    def _get_forecast_from_weather_cn(self, *, day_offset: int = 1) -> Optional[Dict[str, Any]]:
        response = requests.get(
            f"https://www.weather.com.cn/weather/{self.DONGGUAN_CITY_CODE}.shtml",
            timeout=8,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://www.weather.com.cn/",
            },
        )
        response.raise_for_status()
        response.encoding = "utf-8"
        forecasts = self._extract_weather_cn_forecast_list(response.text)
        idx = max(0, int(day_offset or 0))
        if idx >= len(forecasts):
            return None
        return forecasts[idx]

    def _build_weather_payload(
        self,
        city_name: str,
        current: Dict[str, Any],
        source: str,
    ) -> Dict[str, Any]:
        display_city = city_name or self.DISPLAY_CITY_NAME
        weather_text = str(current.get("weather_text") or "天气状况未知").strip() or "天气状况未知"
        temperature = current.get("temperature_c")
        humidity = current.get("humidity")
        summary_parts = [f"{display_city}当前{weather_text}"]
        if temperature is not None:
            summary_parts.append(f"气温大约{temperature}摄氏度")
        if humidity is not None:
            summary_parts.append(f"湿度约{humidity}%")
        return {
            "success": True,
            "city": display_city,
            "location_hint": self.TARGET_LOCATION_HINT,
            "weather_text": weather_text,
            "temperature_c": temperature,
            "humidity": humidity,
            "wind_speed_kmh": current.get("wind_speed_kmh"),
            "wind_text": str(current.get("wind_text") or "").strip(),
            "precipitation_mm": current.get("precipitation_mm"),
            "pressure_hpa": current.get("pressure_hpa"),
            "update_time": current.get("update_time"),
            "source": source,
            "summary": "，".join(summary_parts) + "。",
        }

    def _build_forecast_payload(
        self,
        city_name: str,
        forecast: Dict[str, Any],
        source: str,
    ) -> Dict[str, Any]:
        display_city = city_name or self.DISPLAY_CITY_NAME
        day_label = str(forecast.get("day_label") or "明天").strip() or "明天"
        weather_text = str(forecast.get("weather_text") or "天气状况未知").strip() or "天气状况未知"
        high_temp = forecast.get("high_temp_c")
        low_temp = forecast.get("low_temp_c")
        summary_parts = [f"{day_label}{weather_text}"]
        if high_temp is not None and low_temp is not None:
            summary_parts.append(f"最高气温大约{high_temp}摄氏度")
            summary_parts.append(f"最低气温大约{low_temp}摄氏度")
        elif high_temp is not None:
            summary_parts.append(f"气温大约{high_temp}摄氏度")
        return {
            "success": True,
            "city": display_city,
            "location_hint": self.TARGET_LOCATION_HINT,
            "day_label": day_label,
            "weather_text": weather_text,
            "temperature_c": high_temp,
            "low_temperature_c": low_temp,
            "humidity": None,
            "wind_text": str(forecast.get("wind_text") or "").strip(),
            "source": source,
            "summary": "，".join(summary_parts) + "。",
        }

    @staticmethod
    def _extract_js_object(text: str, prefix: str) -> Dict[str, Any]:
        if not text:
            return {}
        start = text.find(prefix)
        if start < 0:
            return {}
        start += len(prefix)
        end = text.find(";", start)
        if end < 0:
            end = len(text)
        snippet = text[start:end].strip()
        if not snippet:
            return {}
        try:
            return dict(json.loads(snippet))
        except Exception:
            return {}

    @staticmethod
    def _extract_weather_cn_forecast_list(text: str) -> list[Dict[str, Any]]:
        if not text:
            return []
        block_match = re.search(r'<ul class="t clearfix">(.*?)</ul>', text, re.S)
        if not block_match:
            return []
        block = block_match.group(1)
        items = re.findall(r"<li\b.*?>.*?</li>", block, re.S)
        out = []
        for item in items:
            day_text = WeatherService._extract_html_text(item, r"<h1>(.*?)</h1>")
            weather_text = WeatherService._extract_html_attr_or_text(item, r'<p[^>]*class="wea"[^>]*?(?:title="([^"]*)")?[^>]*>(.*?)</p>')
            high_text = WeatherService._extract_html_text(item, r"<span>(.*?)</span>")
            low_text = WeatherService._extract_html_text(item, r"<i>(.*?)</i>")
            wind_text = WeatherService._extract_html_text(item, r'<p[^>]*class="win"[^>]*>.*?<i>(.*?)</i>.*?</p>')
            out.append(
                {
                    "day_label": WeatherService._normalize_day_label(day_text),
                    "weather_text": weather_text,
                    "high_temp_c": WeatherService._to_number(high_text),
                    "low_temp_c": WeatherService._to_number(low_text),
                    "wind_text": WeatherService._clean_html_text(wind_text),
                }
            )
        return out

    @staticmethod
    def _extract_html_text(text: str, pattern: str) -> str:
        match = re.search(pattern, text, re.S)
        if not match:
            return ""
        return WeatherService._clean_html_text(match.group(1))

    @staticmethod
    def _extract_html_attr_or_text(text: str, pattern: str) -> str:
        match = re.search(pattern, text, re.S)
        if not match:
            return ""
        primary = WeatherService._clean_html_text(match.group(1) or "")
        if primary:
            return primary
        return WeatherService._clean_html_text(match.group(2) or "")

    @staticmethod
    def _clean_html_text(text: str) -> str:
        raw = re.sub(r"<[^>]+>", "", str(text or ""))
        return raw.replace("&nbsp;", " ").strip()

    @staticmethod
    def _normalize_day_label(text: str) -> str:
        raw = WeatherService._clean_html_text(text)
        if "明天" in raw:
            return "明天"
        if "后天" in raw:
            return "后天"
        return raw or "这天"

    @staticmethod
    def _to_number(value: Any) -> Optional[float]:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        match = re.search(r"-?\d+(?:\.\d+)?", text)
        if not match:
            return None
        number = float(match.group(0))
        return int(number) if number.is_integer() else round(number, 1)

    @staticmethod
    def _parse_wind_power(value: Any) -> Optional[float]:
        text = str(value or "").strip()
        if not text:
            return None
        nums = [float(item) for item in re.findall(r"\d+(?:\.\d+)?", text)]
        if not nums:
            return None
        if len(nums) == 1:
            return nums[0]
        return round(sum(nums) / len(nums), 1)

    @staticmethod
    def _parse_weather_cn_speed(value: Any) -> Optional[float]:
        return WeatherService._to_number(value)

    @staticmethod
    def _format_wind_power(value: Any) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        return f"风力约{text}级"

    @staticmethod
    def _format_weather_cn_speed(value: Any) -> str:
        speed = WeatherService._to_number(value)
        if speed is None:
            return ""
        return f"风速约{speed}公里每小时"
