#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试火山引擎实时对话配置参数
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from handlers.volcengine_realtime.realtime_handler_volcengine import VolcengineRealtimeConfig, HandlerVolcengineRealtime

def test_config():
    """测试配置参数"""
    print("=== 测试火山引擎实时对话配置参数 ===")
    
    # 创建默认配置
    config = VolcengineRealtimeConfig()
    
    print(f"\n基础配置:")
    print(f"  App ID: {config.app_id}")
    print(f"  API URL: {config.api_url}")
    
    print(f"\nASR配置:")
    print(f"  格式: {config.format}")
    print(f"  采样率: {config.rate}")
    print(f"  语言: {config.language}")
    print(f"  停止说话判断时间: {config.end_smooth_window_ms}ms")
    
    print(f"\nTTS配置:")
    print(f"  启用: {config.tts_enabled}")
    print(f"  音频格式: {config.tts_audio_format}")
    print(f"  采样率: {config.tts_sample_rate}")
    print(f"  发音人: {config.tts_speaker}")
    
    print(f"\nDialog配置:")
    print(f"  机器人名称: {config.bot_name}")
    print(f"  系统角色: {config.system_role}")
    print(f"  说话风格: {config.speaking_style}")
    print(f"  对话ID: '{config.dialog_id}'")
    
    print(f"\n位置配置:")
    print(f"  经度: {config.location_longitude}")
    print(f"  纬度: {config.location_latitude}")
    print(f"  城市: {config.location_city}")
    print(f"  国家: {config.location_country}")
    print(f"  国家代码: {config.location_country_code}")
    
    print(f"\n安全审核配置:")
    print(f"  严格审核: {config.strict_audit}")
    print(f"  审核回复: {config.audit_response}")
    
    print(f"\n联网搜索配置:")
    print(f"  启用联网搜索: {config.enable_volc_websearch}")
    print(f"  搜索类型: {config.volc_websearch_type}")
    print(f"  搜索结果数量: {config.volc_websearch_result_count}")
    print(f"  无结果回复: {config.volc_websearch_no_result_message}")
    
    print(f"\n限流配置:")
    print(f"  QPM限制: {config.qpm_limit}")
    print(f"  TPM限制: {config.tpm_limit}")
    
    # 测试handler的辅助方法
    print(f"\n=== 测试Handler辅助方法 ===")
    handler = HandlerVolcengineRealtime()
    handler.config = config
    
    location_config = handler._build_location_config()
    print(f"\n位置配置构建结果:")
    for key, value in location_config.items():
        print(f"  {key}: {value}")
    
    dialog_extra_config = handler._build_dialog_extra_config()
    print(f"\n对话额外配置构建结果:")
    for key, value in dialog_extra_config.items():
        print(f"  {key}: {value}")
    
    print(f"\n=== 测试自定义配置 ===")
    # 测试自定义配置
    custom_config = VolcengineRealtimeConfig(
        bot_name="小助手",
        system_role="你是一个专业的AI助手",
        speaking_style="你说话简洁明了",
        location_longitude=116.4074,
        location_latitude=39.9042,
        location_city="北京",
        location_province="北京市",
        strict_audit=True,
        enable_volc_websearch=True,
        volc_websearch_api_key="test_key",
        end_smooth_window_ms=1000
    )
    
    handler.config = custom_config
    
    custom_location = handler._build_location_config()
    print(f"\n自定义位置配置:")
    for key, value in custom_location.items():
        print(f"  {key}: {value}")
    
    custom_extra = handler._build_dialog_extra_config()
    print(f"\n自定义对话额外配置:")
    for key, value in custom_extra.items():
        print(f"  {key}: {value}")
    
    print(f"\n=== 测试完成 ===")

if __name__ == "__main__":
    test_config()