#!/usr/bin/env python3
"""
测试上下文总结功能
"""

import sys
import os

# 添加项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from loguru import logger
from handlers.llm.openai_compatible.chat_history_manager import ChatHistory, HistoryMessage

# 配置日志级别
logger.remove()  # 移除默认handler
logger.add(sys.stderr, level="DEBUG", format="{time} - {name} - {level} - {message}")

def test_context_summary():
    """测试上下文总结功能"""
    print("=== 测试上下文总结功能 ===")
    
    # 创建模拟的OpenAI客户端（这里需要真实的API Key才能工作）
    # 为了测试，我们先创建一个None客户端
    mock_client = None
    
    # 创建ChatHistory实例，设置较小的阈值便于测试
    history = ChatHistory(
        history_length=10,
        summary_threshold=3,  # 3轮对话后开始总结
        llm_client=mock_client
    )
    
    print(f"初始状态: 历史长度={len(history.message_history)}, 总结轮次={history.summarized_count}")
    
    # 模拟多轮对话
    conversations = [
        ("你好，我是小明", "你好小明！很高兴认识你。"),
        ("我今年25岁，是一名程序员", "很棒！程序员是个很有前途的职业。"),
        ("我喜欢Python编程", "Python确实是一门很优秀的编程语言。"),
        ("我最近在学习机器学习", "机器学习很有趣，有什么具体的方向吗？"),
        ("我对自然语言处理比较感兴趣", "NLP是机器学习的热门领域，很有发展前景。"),
        ("你能推荐一些NLP的学习资源吗？", "当然可以！我推荐从基础的文本处理开始学习。"),
    ]
    
    for i, (human_msg, avatar_msg) in enumerate(conversations, 1):
        print(f"\n--- 第{i}轮对话 ---")
        print(f"用户: {human_msg}")
        
        # 添加用户消息
        history.add_message(HistoryMessage(role="human", content=human_msg))
        print(f"添加用户消息后: 历史长度={len(history.message_history)}")
        
        print(f"助手: {avatar_msg}")
        # 添加助手消息
        history.add_message(HistoryMessage(role="avatar", content=avatar_msg))
        print(f"添加助手消息后: 历史长度={len(history.message_history)}")
        
        # 显示当前状态
        human_count = len([msg for msg in history.message_history if msg.role == "human"])
        print(f"当前状态: 总消息数={len(history.message_history)}, 人类消息数={human_count}")
        print(f"总结状态: 已总结轮次={history.summarized_count}")
        
        if history.context_summary:
            print(f"当前总结: {history.context_summary}")
    
    print("\n=== 测试generate_next_messages方法 ===")
    
    # 测试生成下一条消息
    test_input = "请总结一下我们之前聊过的内容"
    messages = history.generate_next_messages(test_input, [])
    
    print(f"生成的消息数量: {len(messages)}")
    for i, msg in enumerate(messages):
        print(f"消息{i+1}: {msg['role']} - {msg['content'][:100]}...")
    
    print("\n=== 测试get_recent_history方法 ===")
    recent = history.get_recent_history()
    print(f"最近历史消息数量: {len(recent)}")
    for i, msg in enumerate(recent):
        print(f"最近消息{i+1}: {msg.role} - {msg.content[:50]}...")

def test_summary_logic():
    """测试总结逻辑"""
    print("\n=== 测试总结逻辑 ===")
    
    history = ChatHistory(
        history_length=10,
        summary_threshold=2,  # 2轮后开始总结
        llm_client=None
    )
    
    # 添加测试消息
    test_messages = [
        ("第一轮用户消息", "第一轮助手回复"),
        ("第二轮用户消息", "第二轮助手回复"),
        ("第三轮用户消息", "第三轮助手回复"),
    ]
    
    for i, (human_msg, avatar_msg) in enumerate(test_messages, 1):
        print(f"\n添加第{i}轮对话...")
        history.add_message(HistoryMessage(role="human", content=human_msg))
        history.add_message(HistoryMessage(role="avatar", content=avatar_msg))
        
        human_count = len([msg for msg in history.message_history if msg.role == "human"])
        print(f"当前人类消息数: {human_count}")
        print(f"是否应该触发总结: {history.should_trigger_summary()}")
        
        if history.should_trigger_summary():
            print("触发总结条件满足！")
            # 这里不实际调用LLM，只是测试逻辑
            print("（由于没有真实LLM客户端，跳过实际总结生成）")

if __name__ == "__main__":
    test_context_summary()
    test_summary_logic()
    print("\n=== 测试完成 ===")
    print("注意: 由于没有配置真实的LLM客户端，总结生成功能未实际执行")
    print("要完整测试，请配置有效的OpenAI API Key")