#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3 ASR Flash 性能测试脚本
分析语音识别API的性能瓶颈和优化建议
"""

import os
import time
import statistics
import dashscope
from pathlib import Path
import wave
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed


def get_audio_info(audio_file):
    """获取音频文件信息"""
    try:
        with wave.open(audio_file, 'rb') as wav_file:
            frames = wav_file.getnframes()
            sample_rate = wav_file.getframerate()
            duration = frames / sample_rate
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            
            return {
                'duration': duration,
                'sample_rate': sample_rate,
                'channels': channels,
                'sample_width': sample_width,
                'file_size': Path(audio_file).stat().st_size
            }
    except Exception as e:
        return {'error': str(e)}


def single_asr_test(audio_file, test_id=1):
    """单次ASR测试"""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    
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
    
    # 详细计时
    start_time = time.time()
    
    try:
        response = dashscope.MultiModalConversation.call(
            api_key=api_key,
            model="qwen3-asr-flash",
            messages=messages,
            result_format="message",
            asr_options={
                "enable_lid": True,
                "enable_itn": False
            }
        )
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        if response.status_code == 200:
            # 提取识别结果
            choices = response.output.get("choices", [])
            text = ""
            if choices:
                content = choices[0].get("message", {}).get("content", [])
                if content:
                    text = content[0].get("text", "")
            
            # 获取服务端处理时间
            usage = response.output.get("usage", {})
            server_time = usage.get("seconds", 0)
            
            return {
                'test_id': test_id,
                'success': True,
                'total_time': elapsed_time,
                'server_time': server_time,
                'network_time': elapsed_time - server_time,
                'text': text,
                'tokens': usage.get('output_tokens', 0)
            }
        else:
            return {
                'test_id': test_id,
                'success': False,
                'total_time': elapsed_time,
                'error': f"{response.code}: {response.message}"
            }
            
    except Exception as e:
        end_time = time.time()
        return {
            'test_id': test_id,
            'success': False,
            'total_time': end_time - start_time,
            'error': str(e)
        }


def performance_test(audio_file, num_tests=5):
    """性能测试"""
    print(f"🔍 开始性能测试 (共{num_tests}次)")
    print("-" * 60)
    
    # 获取音频信息
    audio_info = get_audio_info(audio_file)
    if 'error' not in audio_info:
        print(f"📁 音频文件信息:")
        print(f"   时长: {audio_info['duration']:.2f} 秒")
        print(f"   采样率: {audio_info['sample_rate']} Hz")
        print(f"   声道数: {audio_info['channels']}")
        print(f"   文件大小: {audio_info['file_size'] / 1024:.1f} KB")
        print("-" * 60)
    
    results = []
    
    # 串行测试
    print("📊 串行测试:")
    for i in range(num_tests):
        print(f"   测试 {i+1}/{num_tests}...", end=" ")
        result = single_asr_test(audio_file, i+1)
        results.append(result)
        
        if result['success']:
            print(f"✅ {result['total_time']:.2f}s (服务端: {result['server_time']:.2f}s)")
        else:
            print(f"❌ 失败: {result['error']}")
    
    # 分析结果
    successful_results = [r for r in results if r['success']]
    
    if successful_results:
        total_times = [r['total_time'] for r in successful_results]
        server_times = [r['server_time'] for r in successful_results]
        network_times = [r['network_time'] for r in successful_results]
        
        print("\n📈 性能统计:")
        print(f"   成功率: {len(successful_results)}/{num_tests} ({len(successful_results)/num_tests*100:.1f}%)")
        print(f"   总耗时 - 平均: {statistics.mean(total_times):.2f}s, 最小: {min(total_times):.2f}s, 最大: {max(total_times):.2f}s")
        print(f"   服务端 - 平均: {statistics.mean(server_times):.2f}s, 最小: {min(server_times):.2f}s, 最大: {max(server_times):.2f}s")
        print(f"   网络延迟 - 平均: {statistics.mean(network_times):.2f}s, 最小: {min(network_times):.2f}s, 最大: {max(network_times):.2f}s")
        
        # 计算实时率 (RTF - Real Time Factor)
        if 'duration' in audio_info:
            avg_total_time = statistics.mean(total_times)
            rtf = avg_total_time / audio_info['duration']
            print(f"   实时率 (RTF): {rtf:.2f}x (越小越好，<1.0为实时)")
        
        # 识别结果
        if successful_results[0]['text']:
            print(f"   识别结果: {successful_results[0]['text']}")
    
    return results


def concurrent_test(audio_file, num_concurrent=3):
    """并发测试"""
    print(f"\n🚀 并发测试 ({num_concurrent}个并发请求):")
    print("-" * 60)
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=num_concurrent) as executor:
        futures = [executor.submit(single_asr_test, audio_file, i+1) for i in range(num_concurrent)]
        results = []
        
        for i, future in enumerate(as_completed(futures)):
            result = future.result()
            results.append(result)
            if result['success']:
                print(f"   请求 {result['test_id']}: ✅ {result['total_time']:.2f}s")
            else:
                print(f"   请求 {result['test_id']}: ❌ {result['error']}")
    
    total_concurrent_time = time.time() - start_time
    successful_results = [r for r in results if r['success']]
    
    if successful_results:
        avg_individual_time = statistics.mean([r['total_time'] for r in successful_results])
        print(f"\n   并发总时间: {total_concurrent_time:.2f}s")
        print(f"   平均单个请求时间: {avg_individual_time:.2f}s")
        print(f"   并发效率: {avg_individual_time/total_concurrent_time:.2f}x")


def optimization_suggestions(results, audio_info):
    """优化建议"""
    print("\n💡 优化建议:")
    print("-" * 60)
    
    successful_results = [r for r in results if r['success']]
    if not successful_results:
        print("   无法提供建议 - 所有测试都失败了")
        return
    
    avg_total_time = statistics.mean([r['total_time'] for r in successful_results])
    avg_server_time = statistics.mean([r['server_time'] for r in successful_results])
    avg_network_time = statistics.mean([r['network_time'] for r in successful_results])
    
    # 网络延迟分析
    if avg_network_time > 1.0:
        print("   🌐 网络延迟较高 (>1.0s):")
        print("      - 检查网络连接质量")
        print("      - 考虑使用更近的服务节点")
        print("      - 优化网络配置")
    
    # 服务端处理时间分析
    if avg_server_time > 1.5:
        print("   ⚙️ 服务端处理时间较长 (>1.5s):")
        print("      - 音频文件可能较大，考虑压缩")
        print("      - 尝试调整asr_options参数")
        print("      - 考虑音频预处理")
    
    # 音频文件优化
    if 'duration' in audio_info:
        if audio_info['duration'] > 10:
            print("   🎵 音频文件较长:")
            print("      - 考虑分段处理")
            print("      - 使用流式识别")
        
        if audio_info['file_size'] > 1024 * 1024:  # 1MB
            print("   📦 音频文件较大:")
            print("      - 降低采样率 (如16kHz)")
            print("      - 使用更高效的编码格式")
            print("      - 考虑音频压缩")
    
    # 实时率建议
    if 'duration' in audio_info:
        rtf = avg_total_time / audio_info['duration']
        if rtf > 1.0:
            print(f"   ⏱️ 实时率过高 ({rtf:.2f}x):")
            print("      - 当前无法实现实时处理")
            print("      - 考虑使用更快的模型")
            print("      - 优化音频预处理流程")


def main():
    """主函数"""
    print("=" * 70)
    print("🎯 Qwen3 ASR Flash 性能分析测试")
    print("=" * 70)
    
    # 检查API Key
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("❌ 错误: 请设置环境变量 DASHSCOPE_API_KEY")
        return
    
    # 音频文件路径
    audio_file = r"D:\Projects\OpenAvatarChat\src\handlers\volcengine_realtime\volcengine_official_example\whoareyou.wav"
    
    if not Path(audio_file).exists():
        print(f"❌ 错误: 音频文件不存在: {audio_file}")
        return
    
    # 执行性能测试
    results = performance_test(audio_file, num_tests=5)
    
    # 执行并发测试
    concurrent_test(audio_file, num_concurrent=3)
    
    # 获取音频信息并提供优化建议
    audio_info = get_audio_info(audio_file)
    optimization_suggestions(results, audio_info)
    
    print("\n" + "=" * 70)
    print("✅ 性能分析完成")
    print("=" * 70)


if __name__ == "__main__":
    main()