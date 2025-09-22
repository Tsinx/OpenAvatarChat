#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试新的对话历史管理逻辑
验证：
1. 保存所有对话轮次
2. generate_next时只取最近n轮
3. 渐进式总结逻辑正确
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from loguru import logger
logger.configure(handlers=[{"sink": sys.stdout, "level": "DEBUG", "format": "{time} | {level} | {message}"}])

from handlers.llm.openai_compatible.chat_history_manager import ChatHistory, HistoryMessage

def test_new_logic():
    """测试新的对话历史管理逻辑"""
    
    # 创建历史管理器，配置参数
    manager = ChatHistory(
        history_length=3,      # 只保留最近3轮对话用于生成
        summary_threshold=2,   # 超过2轮就开始总结
        llm_client=None        # 暂不设置LLM客户端
    )
    
    logger.info("🧪 开始测试新的对话历史管理逻辑")
    logger.info(f"📋 配置: history_length={manager.max_history_length}, summary_threshold={manager.summary_threshold}")
    
    # 模拟多轮对话
    conversations = [
        ("你好，我是用户", "你好！我是AI助手，很高兴为您服务。"),
        ("今天天气怎么样？", "抱歉，我无法获取实时天气信息，建议您查看天气预报。"),
        ("请介绍一下Python", "Python是一种高级编程语言，具有简洁易读的语法。"),
        ("什么是机器学习？", "机器学习是人工智能的一个分支，让计算机从数据中学习。"),
        ("如何学习编程？", "学习编程建议从基础语法开始，多练习项目实战。"),
        ("谢谢你的帮助", "不客气！随时为您提供帮助。")
    ]
    
    for i, (user_msg, ai_msg) in enumerate(conversations, 1):
        logger.info(f"\n{'='*50}")
        logger.info(f"🔄 第{i}轮对话")
        logger.info(f"👤 用户: {user_msg}")
        logger.info(f"🤖 AI: {ai_msg}")
        
        # 添加用户消息
        manager.add_message(HistoryMessage(role="human", content=user_msg))
        
        # 添加AI回复
        manager.add_message(HistoryMessage(role="avatar", content=ai_msg))
        
        # 检查状态
        current_rounds = manager._count_conversation_rounds()
        logger.info(f"📊 当前总轮次: {current_rounds}")
        logger.info(f"📈 已总结轮次: {manager.summarized_count}")
        logger.info(f"📝 当前总结: {manager.context_summary[:100] if manager.context_summary else '无'}")
        
        # 测试get_recent_history
        recent_history = manager.get_recent_history()
        logger.info(f"📚 最近历史消息数: {len(recent_history)}")
        
        # 测试generate_next_messages (需要传入images参数)
        try:
            next_messages = manager.generate_next_messages("测试消息", images=[])
            logger.info(f"🔮 生成的消息数: {len(next_messages)}")
            
            # 分析消息构成
            for j, msg in enumerate(next_messages):
                if isinstance(msg['content'], str):
                    content_preview = msg['content'][:50]
                else:
                    content_preview = str(msg['content'])[:50]
                logger.info(f"  消息{j+1}: {msg['role']} - {content_preview}...")
                
        except Exception as e:
            logger.error(f"❌ 生成消息时出错: {e}")
        
        logger.info(f"💾 历史消息总数: {len(manager.message_history)}")
    
    # 最终验证
    logger.info(f"\n{'='*60}")
    logger.info("🎯 最终验证结果:")
    logger.info(f"📊 总对话轮次: {manager._count_conversation_rounds()}")
    logger.info(f"💾 保存的消息总数: {len(manager.message_history)}")
    logger.info(f"📈 已总结轮次: {manager.summarized_count}")
    logger.info(f"📝 最终总结: {manager.context_summary}")
    
    # 验证是否保存了所有消息
    expected_messages = len(conversations) * 2  # 每轮2条消息
    if len(manager.message_history) == expected_messages:
        logger.info("✅ 验证通过: 保存了所有对话消息")
    else:
        logger.error(f"❌ 验证失败: 期望{expected_messages}条消息，实际{len(manager.message_history)}条")
    
    # 验证渐进式总结
    if manager.summarized_count > 0:
        logger.info("✅ 验证通过: 渐进式总结正常工作")
    else:
        logger.warning("⚠️ 渐进式总结未触发")

if __name__ == "__main__":
    test_new_logic()