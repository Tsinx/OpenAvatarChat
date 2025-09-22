#!/usr/bin/env python3
"""
测试配置问题：history_length=5时的总结触发问题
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

def test_config_issue():
    """测试配置问题"""
    print("=== 测试配置问题：history_length=5 ===")
    
    # 使用与配置文件相同的参数
    history = ChatHistory(
        history_length=5,  # 与配置文件相同
        summary_threshold=5,  # 与history_length相同
        llm_client=None
    )
    
    print(f"配置: history_length={history.max_history_length}, summary_threshold={history.summary_threshold}")
    
    # 模拟对话
    conversations = [
        ("第1轮：你好", "第1轮：你好！"),
        ("第2轮：我是学生", "第2轮：很好！"),
        ("第3轮：学习港口物流", "第3轮：这是很重要的课程"),
        ("第4轮：有什么建议吗", "第4轮：建议多实践"),
        ("第5轮：谢谢你的建议", "第5轮：不客气！"),
        ("第6轮：还有其他问题", "第6轮：当然可以继续问"),
    ]
    
    for i, (human_msg, avatar_msg) in enumerate(conversations, 1):
        print(f"\n--- 第{i}轮对话 ---")
        print(f"用户: {human_msg}")
        
        # 添加用户消息
        history.add_message(HistoryMessage(role="human", content=human_msg))
        print(f"添加用户消息后 - 历史长度: {len(history.message_history)}")
        
        # 添加助手消息
        history.add_message(HistoryMessage(role="avatar", content=avatar_msg))
        print(f"添加助手消息后 - 历史长度: {len(history.message_history)}")
        
        # 检查状态
        human_count = len([msg for msg in history.message_history if msg.role == "human"])
        print(f"当前人类消息数: {human_count}")
        print(f"是否应该触发总结: {history.should_trigger_summary()}")
        print(f"已总结轮次: {history.summarized_count}")
        
        if history.context_summary:
            print(f"当前总结: {history.context_summary}")
        else:
            print("当前总结: 无")
            
        # 显示当前历史消息
        print("当前历史消息:")
        for j, msg in enumerate(history.message_history):
            print(f"  {j+1}. {msg.role}: {msg.content}")

def test_better_config():
    """测试更好的配置"""
    print("\n\n=== 测试更好的配置建议 ===")
    
    # 建议的配置：history_length应该大于summary_threshold*2
    history = ChatHistory(
        history_length=15,  # 增大历史长度
        summary_threshold=5,  # 保持总结阈值
        llm_client=None
    )
    
    print(f"建议配置: history_length={history.max_history_length}, summary_threshold={history.summary_threshold}")
    
    # 模拟更多对话
    conversations = [
        ("第1轮：你好", "第1轮：你好！"),
        ("第2轮：我是学生", "第2轮：很好！"),
        ("第3轮：学习港口物流", "第3轮：这是很重要的课程"),
        ("第4轮：有什么建议吗", "第4轮：建议多实践"),
        ("第5轮：谢谢你的建议", "第5轮：不客气！"),
        ("第6轮：还有其他问题", "第6轮：当然可以继续问"),
        ("第7轮：港口的作用", "第7轮：港口是重要枢纽"),
        ("第8轮：物流管理", "第8轮：需要系统化管理"),
    ]
    
    for i, (human_msg, avatar_msg) in enumerate(conversations, 1):
        print(f"\n--- 第{i}轮对话 ---")
        
        # 添加消息
        history.add_message(HistoryMessage(role="human", content=human_msg))
        history.add_message(HistoryMessage(role="avatar", content=avatar_msg))
        
        # 检查状态
        human_count = len([msg for msg in history.message_history if msg.role == "human"])
        print(f"人类消息数: {human_count}, 历史长度: {len(history.message_history)}")
        print(f"应该触发总结: {history.should_trigger_summary()}, 已总结: {history.summarized_count}")

if __name__ == "__main__":
    test_config_issue()
    test_better_config()
    
    print("\n=== 问题分析 ===")
    print("问题原因：")
    print("1. history_length=5 意味着最多保存5条消息")
    print("2. summary_threshold=5 意味着需要5轮对话才触发总结")
    print("3. 但每轮对话产生2条消息（用户+助手），5轮=10条消息")
    print("4. 当第3轮对话时，历史消息就达到6条，开始移除旧消息")
    print("5. 这导致无法保存足够的历史来触发总结")
    print()
    print("解决方案：")
    print("1. 增大 history_length 到至少 summary_threshold * 2 + 2")
    print("2. 或者降低 summary_threshold")
    print("3. 建议配置：history_length=15, summary_threshold=5")