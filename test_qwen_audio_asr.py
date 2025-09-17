#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen Audio ASR 测试脚本
测试qwen-audio-asr模型的性能，与qwen3-asr-flash对比
"""

import os
import time
import dashscope
from pathlib import Path


def test_qwen_audio_asr():
    """测试Qwen Audio ASR语音识别功能"""
    
    # 检查API Key
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("错误: 请设置环境变量 DASHSCOPE_API_KEY")
        return False
    
    # 音频文件路径
    audio_file = r"D:\Projects\OpenAvatarChat\src\handlers\volcengine_realtime\volcengine_official_example\whoareyou.wav"
    
    # 检查音频文件是否存在
    if not Path(audio_file).exists():
        print(f"错误: 音频文件不存在: {audio_file}")
        return False
    
    print(f"开始测试 Qwen Audio ASR")
    print(f"音频文件: {audio_file}")
    print("-" * 50)
    
    # 构建请求消息
    messages = [

        {
            "role": "user",
            "content": [
                {"audio": audio_file},
            ]
        }
    ]
    
    # 开始计时
    start_time = time.time()
    
    try:
        # 调用API
        print("正在调用 Qwen Audio ASR API...")
        response = dashscope.MultiModalConversation.call(
            api_key=api_key,
            model="qwen-audio-asr",
            messages=messages,
            result_format="message"
        )
        
        # 结束计时
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        print(f"API调用完成，耗时: {elapsed_time:.2f} 秒")
        print("-" * 50)
        
        # 解析响应
        if response.status_code == 200:
            print("✅ API调用成功!")
            
            # 提取识别结果
            choices = response.output.get("choices", [])
            if choices:
                message = choices[0].get("message", {})
                content = message.get("content", [])
                if content:
                    recognized_text = content[0].get("text", "")
                    print(f"识别结果: {recognized_text}")
            
            # 显示使用统计
            usage = response.output.get("usage", {})
            if usage:
                print(f"输入tokens: {usage.get('input_tokens', 0)}")
                print(f"输出tokens: {usage.get('output_tokens', 0)}")
                if 'seconds' in usage:
                    print(f"服务端处理时长: {usage.get('seconds', 0)} 秒")
            
            return True
            
        else:
            print(f"❌ API调用失败!")
            print(f"状态码: {response.status_code}")
            print(f"错误代码: {response.code}")
            print(f"错误信息: {response.message}")
            return False
            
    except Exception as e:
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"❌ 发生异常，耗时: {elapsed_time:.2f} 秒")
        print(f"异常信息: {str(e)}")
        return False


def compare_models():
    """对比两个模型的性能"""
    print("=" * 60)
    print("🔄 模型性能对比测试")
    print("=" * 60)
    
    models = [
        {"name": "qwen-audio-asr", "display": "Qwen Audio ASR"},
        {"name": "qwen3-asr-flash", "display": "Qwen3 ASR Flash"}
    ]
    
    results = {}
    
    for model_info in models:
        model_name = model_info["name"]
        display_name = model_info["display"]
        
        print(f"\n🎯 测试 {display_name}")
        print("-" * 40)
        
        # 测试3次取平均值
        times = []
        success_count = 0
        
        for i in range(3):
            print(f"   第 {i+1}/3 次测试...", end=" ")
            
            start_time = time.time()
            success = test_single_model(model_name)
            elapsed_time = time.time() - start_time
            
            if success:
                times.append(elapsed_time)
                success_count += 1
                print(f"✅ {elapsed_time:.2f}s")
            else:
                print(f"❌ 失败")
        
        if times:
            avg_time = sum(times) / len(times)
            results[display_name] = {
                'avg_time': avg_time,
                'success_rate': success_count / 3,
                'times': times
            }
            print(f"   平均耗时: {avg_time:.2f}s")
            print(f"   成功率: {success_count}/3")
        else:
            results[display_name] = {
                'avg_time': None,
                'success_rate': 0,
                'times': []
            }
    
    # 显示对比结果
    print("\n" + "=" * 60)
    print("📊 对比结果")
    print("=" * 60)
    
    for model_name, result in results.items():
        if result['avg_time']:
            print(f"{model_name}:")
            print(f"   平均响应时间: {result['avg_time']:.2f}s")
            print(f"   成功率: {result['success_rate']*100:.1f}%")
            print(f"   时间范围: {min(result['times']):.2f}s - {max(result['times']):.2f}s")
        else:
            print(f"{model_name}: 测试失败")
        print()


def test_single_model(model_name):
    """测试单个模型"""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    audio_file = r"D:\Projects\OpenAvatarChat\src\handlers\volcengine_realtime\volcengine_official_example\whoareyou.wav"
    
    messages = [
        {
            "role": "system",
            "content": [{"text": ""}]
        },
        {
            "role": "user",
            "content": [{"audio": audio_file}]
        }
    ]
    
    try:
        if model_name == "qwen3-asr-flash":
            response = dashscope.MultiModalConversation.call(
                api_key=api_key,
                model=model_name,
                messages=messages,
                result_format="message",
                asr_options={
                    "enable_lid": True,
                    "enable_itn": False
                }
            )
        else:
            response = dashscope.MultiModalConversation.call(
                api_key=api_key,
                model=model_name,
                messages=messages,
                result_format="message"
            )
        
        return response.status_code == 200
        
    except Exception:
        return False


def main():
    """主函数"""
    print("=" * 60)
    print("🎯 Qwen Audio ASR 语音识别测试")
    print("=" * 60)
    
    # 单独测试qwen-audio-asr
    success = test_qwen_audio_asr()
    
    print("\n" + "=" * 60)
    if success:
        print("✅ qwen-audio-asr 测试完成 - 成功")
    else:
        print("❌ qwen-audio-asr 测试完成 - 失败")
    
    # 进行模型对比
    compare_models()


if __name__ == "__main__":
    main()