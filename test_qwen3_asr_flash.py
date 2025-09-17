#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3 ASR Flash 测试脚本
测试通义千问3语音识别Flash版本的API调用
"""

import os
import time
import dashscope
from pathlib import Path


def test_qwen3_asr_flash():
    """测试Qwen3 ASR Flash语音识别功能"""
    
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
    
    print(f"开始测试 Qwen3 ASR Flash")
    print(f"音频文件: {audio_file}")
    print("-" * 50)
    
    # 构建请求消息
    messages = [
        {
            "role": "system",
            "content": [
                # 此处用于配置定制化识别的Context
                {"text": ""},
            ]
        },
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
        print("正在调用 Qwen3 ASR Flash API...")
        response = dashscope.MultiModalConversation.call(
            api_key=api_key,
            model="qwen3-asr-flash",
            messages=messages,
            result_format="message",
            asr_options={
                # "language": "zh",  # 可选，若已知音频的语种，可通过该参数指定待识别语种，以提升识别准确率
                "enable_lid": True,   # 启用语言识别
                "enable_itn": False   # 禁用逆文本标准化
            }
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
                    
                    # 提取语言信息
                    annotations = message.get("annotations", [])
                    if annotations:
                        language = annotations[0].get("language", "未知")
                        print(f"识别语言: {language}")
            
            # 显示使用统计
            usage = response.output.get("usage", {})
            if usage:
                print(f"输入tokens: {usage.get('input_tokens', 0)}")
                print(f"输出tokens: {usage.get('output_tokens', 0)}")
                print(f"处理时长: {usage.get('seconds', 0)} 秒")
            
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


def main():
    """主函数"""
    print("=" * 60)
    print("Qwen3 ASR Flash 语音识别测试")
    print("=" * 60)
    
    # 执行测试
    success = test_qwen3_asr_flash()
    
    print("=" * 60)
    if success:
        print("✅ 测试完成 - 成功")
    else:
        print("❌ 测试完成 - 失败")
    print("=" * 60)


if __name__ == "__main__":
    main()