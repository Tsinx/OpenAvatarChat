#!/usr/bin/env python3
"""
测试Manual VAD状态转换逻辑

这个脚本用于测试manual VAD handler在record_on状态变化时
是否正确发送开始/停止信号。
"""

import sys
import os
import time
import numpy as np
from unittest.mock import Mock

# 添加项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from handlers.vad.mamual_vad.vad_handler_mamual import ManualVADHandler, ManualVADConfigModel
from chat_engine.contexts.session_context import SessionContext, SharedStates
from chat_engine.data_models.session_info_data import SessionInfoData

def create_mock_session_context(session_id: str = "test_session"):
    """创建模拟的session context"""
    session_info = SessionInfoData(session_id=session_id)
    shared_states = SharedStates()
    shared_states.record_on = False  # 初始状态为false
    
    session_context = Mock()
    session_context.session_info = session_info
    session_context.shared_states = shared_states
    
    return session_context

def create_test_audio_data(duration_ms: int = 1000, sample_rate: int = 16000):
    """创建测试音频数据"""
    num_samples = int(duration_ms * sample_rate / 1000)
    # 创建简单的正弦波作为测试音频
    t = np.linspace(0, duration_ms/1000, num_samples)
    audio_data = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    return audio_data.tobytes()

def test_manual_vad_state_transitions():
    """测试manual VAD的状态转换"""
    print("=== 开始测试Manual VAD状态转换 ===")
    
    # 1. 创建handler和context
    handler = ManualVADHandler()
    config = ManualVADConfigModel()
    
    # 加载handler（虽然manual VAD不需要实际模型）
    handler.load()
    
    # 创建session context
    session_context = create_mock_session_context()
    
    # 创建VAD context
    vad_context = handler.create_context(session_context, config)
    
    print(f"初始状态: record_on={session_context.shared_states.record_on}")
    print(f"初始previous_record_on={vad_context.previous_record_on}")
    
    # 2. 测试状态转换: false -> true (开始录音)
    print("\n--- 测试状态转换: false -> true ---")
    session_context.shared_states.record_on = True
    
    # 创建测试音频数据
    test_audio = create_test_audio_data(1000)  # 1秒音频
    
    # 处理音频，应该检测到状态变化并发送开始信号
    result = handler.handle(vad_context, test_audio)
    
    print(f"处理结果: {result}")
    print(f"当前状态: record_on={session_context.shared_states.record_on}")
    print(f"当前previous_record_on={vad_context.previous_record_on}")
    
    # 3. 继续处理几帧音频（状态保持true）
    print("\n--- 测试状态保持: true -> true ---")
    for i in range(3):
        test_audio = create_test_audio_data(500)  # 0.5秒音频
        result = handler.handle(vad_context, test_audio)
        print(f"帧 {i+1} 处理结果: {result}")
        time.sleep(0.1)  # 模拟实际处理间隔
    
    # 4. 测试状态转换: true -> false (停止录音)
    print("\n--- 测试状态转换: true -> false ---")
    session_context.shared_states.record_on = False
    
    # 处理音频，应该检测到状态变化并发送停止信号
    test_audio = create_test_audio_data(1000)  # 1秒音频
    result = handler.handle(vad_context, test_audio)
    
    print(f"处理结果: {result}")
    print(f"当前状态: record_on={session_context.shared_states.record_on}")
    print(f"当前previous_record_on={vad_context.previous_record_on}")
    
    # 5. 继续处理几帧音频（状态保持false）
    print("\n--- 测试状态保持: false -> false ---")
    for i in range(2):
        test_audio = create_test_audio_data(500)  # 0.5秒音频
        result = handler.handle(vad_context, test_audio)
        print(f"帧 {i+1} 处理结果: {result}")
        time.sleep(0.1)
    
    # 6. 再次测试开始转换
    print("\n--- 再次测试状态转换: false -> true ---")
    session_context.shared_states.record_on = True
    test_audio = create_test_audio_data(1000)
    result = handler.handle(vad_context, test_audio)
    print(f"处理结果: {result}")
    
    # 清理
    handler.destroy_context(vad_context)
    
    print("\n=== Manual VAD状态转换测试完成 ===")

def test_config_model():
    """测试配置模型"""
    print("\n=== 测试ManualVADConfigModel ===")
    
    config = ManualVADConfigModel()
    print(f"默认配置:")
    print(f"  start_delay: {config.start_delay}")
    print(f"  end_delay: {config.end_delay}")
    print(f"  buffer_look_back: {config.buffer_look_back}")
    print(f"  speech_padding: {config.speech_padding}")
    
    # 测试自定义配置
    custom_config = ManualVADConfigModel(
        start_delay=1000,
        end_delay=3000,
        buffer_look_back=512,
        speech_padding=256
    )
    print(f"\n自定义配置:")
    print(f"  start_delay: {custom_config.start_delay}")
    print(f"  end_delay: {custom_config.end_delay}")
    print(f"  buffer_look_back: {custom_config.buffer_look_back}")
    print(f"  speech_padding: {custom_config.speech_padding}")

if __name__ == "__main__":
    try:
        test_config_model()
        test_manual_vad_state_transitions()
        print("\n✅ 所有测试完成！")
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)