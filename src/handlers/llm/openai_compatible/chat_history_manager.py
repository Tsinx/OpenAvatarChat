from dataclasses import dataclass
import re
from typing import Literal, Optional
import os
import sys

from loguru import logger
from engine_utils.media_utils import ImageUtils

# 知识库相关导入
try:
    # 添加src目录到Python路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(current_dir, '..', '..', '..')
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    
    from knowledge_base.api import KnowledgeBaseAPI
    KNOWLEDGE_BASE_AVAILABLE = True
    logger.info("✅ 知识库模块导入成功")
except ImportError as e:
    logger.warning(f"⚠️ 知识库模块导入失败: {e}")
    KNOWLEDGE_BASE_AVAILABLE = False


@dataclass
class HistoryMessage:
    role: Optional[Literal['avatar', 'human']] = None
    content: str = ''
    timestamp: Optional[str] = None


name_dict = {
    "avatar": "assistant",
    "human": "user"
}


def filter_text(text):
    pattern = r"[^a-zA-Z0-9\u4e00-\u9fff,.\~!?，。！？ ]"  # 匹配不在范围内的字符
    filtered_text = re.sub(pattern, "", text)
    return filtered_text


class ChatHistory:
    def __init__(self, history_length, summary_threshold=None, llm_client=None, 
                 knowledge_base_enabled=False, knowledge_base_db_path=None, knowledge_base_id=None):
        self.max_history_length = history_length
        self.message_history = []
        
        # 上下文总结相关配置
        self.summary_threshold = summary_threshold or history_length  # 触发总结的轮次阈值
        self.llm_client = llm_client  # 用于生成总结的LLM客户端
        self.context_summary = ""  # 长期上下文总结变量 (代称a)
        self.summarized_count = 0  # 已总结的对话轮次数
        
        # 知识库相关配置
        self.knowledge_base_enabled = knowledge_base_enabled
        self.knowledge_base_api = None
        self.knowledge_base_id = knowledge_base_id
        
        # 初始化知识库API
        if self.knowledge_base_enabled and KNOWLEDGE_BASE_AVAILABLE:
            try:
                self.knowledge_base_api = KnowledgeBaseAPI(db_path=knowledge_base_db_path)
                logger.info(f"✅ 知识库API初始化成功，数据库路径: {knowledge_base_db_path}")
            except Exception as e:
                logger.error(f"❌ 知识库API初始化失败: {e}")
                self.knowledge_base_enabled = False

    def generate_summary(self, conversation_text: str) -> str:
        """
        使用LLM生成对话总结
        """
        if not self.llm_client:
            logger.debug("❌ LLM客户端未设置，无法生成总结")
            return ""
            
        try:
            # 构建总结提示词
            if self.context_summary:
                # 如果已有总结，则与新对话一起总结
                prompt = f"""请将以下历史总结和新对话内容整合成一个简洁的总结：

历史总结：
{self.context_summary}

新对话内容：
{conversation_text}

请生成一个简洁但包含关键信息的总结，重点保留：
1. 用户的偏好和需求
2. 重要的决策和结论
3. 关键的上下文信息
4. 任务进展状态

总结："""
            else:
                # 首次总结
                prompt = f"""请为以下对话内容生成一个简洁的总结：

对话内容：
{conversation_text}

请生成一个简洁但包含关键信息的总结，重点保留：
1. 用户的偏好和需求
2. 重要的决策和结论
3. 关键的上下文信息
4. 任务进展状态

总结："""
            
            logger.debug("🤖 开始调用LLM生成总结...")
            logger.debug(f"📝 总结提示词:\n{prompt}")
            logger.debug(f"📊 输入对话文本长度: {len(conversation_text)} 字符")
            
            # 调用LLM生成总结
            response = self.llm_client.chat.completions.create(
                model="qwen-plus",  # 可以配置为更便宜的模型
                messages=[
                    {"role": "system", "content": "你是一个专业的对话总结助手，能够提取对话中的关键信息并生成简洁准确的总结。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,  # 较低的温度确保总结的一致性
                max_tokens=2500    # 限制总结长度
            )
            
            summary = response.choices[0].message.content.strip()
            logger.debug(f"✅ 总结生成成功!")
            logger.debug(f"📄 生成的总结内容: {summary}")
            logger.debug(f"📏 总结长度: {len(summary)} 字符")
            
            return summary
            
        except Exception as e:
            logger.error(f"❌ 生成总结时出错: {e}")
            return ""

    def _count_conversation_rounds(self):
        """
        计算对话轮次数（1问1答为1轮）
        """
        human_messages = [msg for msg in self.message_history if msg.role == "human"]
        return len(human_messages)
    
    def _get_round_messages(self, round_index):
        """
        获取指定轮次的消息（从0开始索引）
        返回 (human_message, avatar_message) 或 (human_message, None)
        """
        human_messages = []
        for i, msg in enumerate(self.message_history):
            if msg.role == "human":
                human_messages.append((i, msg))
        
        if round_index >= len(human_messages):
            return None, None
            
        human_idx, human_msg = human_messages[round_index]
        
        # 查找对应的助手回复
        avatar_msg = None
        for i in range(human_idx + 1, len(self.message_history)):
            if self.message_history[i].role == "avatar":
                avatar_msg = self.message_history[i]
                break
                
        return human_msg, avatar_msg

    def should_trigger_summary(self):
        """
        检查是否应该触发总结
        """
        current_rounds = self._count_conversation_rounds()
        return current_rounds > self.summarized_count and current_rounds >= self.summary_threshold

    def add_message(self, message: HistoryMessage):
        """添加消息到历史记录，保存所有历史对话"""
        logger.debug(f"➕ 添加消息: {message.role} - {message.content[:50]}...")
        
        # 直接添加消息，不再移除旧消息
        self.message_history.append(message)
        
        # 计算当前轮次数（1问1答为1轮）
        current_rounds = self._count_conversation_rounds()
        
        # 检查是否需要触发总结（只在助手回复后检查）
        if message.role == "avatar" and self.should_trigger_summary():
            logger.debug("🎯 检测到需要触发总结")
            self.trigger_summary()
        
        logger.debug(f"📊 当前历史消息数: {len(self.message_history)}")
        logger.debug(f"🔄 当前对话轮次: {current_rounds}")
        logger.debug(f"📝 已总结轮次: {self.summarized_count}")
        if self.context_summary:
            logger.debug(f"📋 当前总结: {self.context_summary[:100]}...")

    def trigger_summary(self):
        """
        触发总结生成，实现渐进式总结算法
        按照用户要求：context_summary + 索引为N-1-n轮进行总结
        """
        try:
            current_rounds = self._count_conversation_rounds()
            
            logger.debug(f"🔄 触发总结: 当前轮次={current_rounds}, 已总结轮次={self.summarized_count}")
            
            if current_rounds <= self.summary_threshold:
                logger.debug("⏸️ 未达到总结阈值，跳过总结")
                return
                
            # 计算需要总结的轮次：下一个未总结的轮次
            target_round_index = self.summarized_count  # 从0开始的索引
            logger.debug(f"🎯 目标总结轮次索引: {target_round_index}")
            
            # 获取目标轮次的对话
            human_msg, avatar_msg = self._get_round_messages(target_round_index)
            
            if not human_msg:
                logger.debug(f"⚠️ 未找到索引{target_round_index}的人类消息")
                return
                
            # 构建要总结的文本
            conversation_text = ""
            if self.context_summary:
                conversation_text += f"之前的总结: {self.context_summary}\n\n"
                logger.debug(f"📋 包含之前的总结: {self.context_summary[:50]}...")
                
            conversation_text += f"用户: {human_msg.content}\n"
            if avatar_msg:
                conversation_text += f"助手: {avatar_msg.content}\n"
                
            logger.debug(f"📝 准备总结的对话文本:\n{conversation_text}")
            logger.debug(f"📊 对话文本长度: {len(conversation_text)} 字符")
            
            # 生成新的总结
            new_summary = self.generate_summary(conversation_text)
            
            if new_summary:
                self.context_summary = new_summary
                self.summarized_count = target_round_index + 1  # 更新已总结轮次数
                logger.debug(f"✅ 总结更新成功!")
                logger.debug(f"🆕 新总结: {new_summary}")
                logger.debug(f"📈 已总结轮次更新为: {self.summarized_count}")
            else:
                logger.debug("❌ 总结生成失败，保持原状态")
                
        except Exception as e:
            logger.error(f"❌ 触发总结时出错: {e}")
            import traceback
            logger.error(f"🔍 错误详情: {traceback.format_exc()}")


    def generate_next_messages(self, chat_text, images):
        def history_to_message(history: HistoryMessage):
            return {
                "role": name_dict[history.role],
                "content": filter_text(history.content),
            }
        
        messages = []
        human_count = len([msg for msg in self.message_history if msg.role == "human"])
        
        logger.debug(f"🔄 生成下一条消息: 当前人类消息数={human_count}, 阈值={self.summary_threshold}")
        
        # 1. 如果有长期总结且超过阈值，将总结作为第一条消息
        if self.context_summary and human_count > self.summary_threshold:
            summary_msg = {
                "role": "system",
                "content": f"[历史对话总结] {self.context_summary}"
            }
            messages.append(summary_msg)
            logger.debug(f"📋 添加历史总结到上下文: {self.context_summary[:100]}...")
        else:
            logger.debug("📋 无需添加历史总结（总结为空或未超过阈值）")
        
        # 2. 获取最近的对话历史（最多保留summary_threshold轮）
        recent_history = self.get_recent_history()
        recent_messages = list(map(history_to_message, recent_history))
        messages.extend(recent_messages)
        
        logger.debug(f"📚 添加最近历史消息数: {len(recent_messages)}")
        
        # 3. 知识库检索（如果启用）
        if self.knowledge_base_enabled and self.knowledge_base_api and self.knowledge_base_id:
            try:
                logger.debug("🔍 开始知识库检索...")
                
                # 检查API密钥
                api_key = os.getenv("DASHSCOPE_API_KEY")
                if not api_key:
                    logger.warning("⚠️ 未找到DASHSCOPE_API_KEY，跳过知识库检索")
                else:
                    from loguru import logger as loguru_logger
                    loguru_logger.debug(f"🔍 开始知识库检索 - 查询文本: '{chat_text}', 知识库ID: {self.knowledge_base_id}")
                    
                    # 直接使用文本进行语义检索
                    search_result = self.knowledge_base_api.semantic_search_by_text(
                        kb_id=self.knowledge_base_id,
                        query_text=chat_text,
                        similarity_threshold=0.1,  # 相似度阈值
                        top_k=3,  # 返回前3个最相似的结果
                        include_children=True
                    )
                    
                    loguru_logger.debug(f"📊 知识库检索结果: success={search_result['success']}")
                    
                    if search_result["success"] and search_result["data"]["results"]:
                        results = search_result["data"]["results"]
                        loguru_logger.debug(f"🎯 知识库检索成功，找到 {len(results)} 个相关结果")
                        
                        for i, result in enumerate(results, 1):
                            loguru_logger.debug(f"  结果 {i}: '{result['title']}' (相似度: {result['similarity']:.6f})")
                        
                        # 构建知识库上下文消息
                        kb_context = """[知识库检索结果]

以下是从知识库中检索到的相关信息，这些信息可能与用户的问题相关，也可能只是部分相关或间接相关。请你：

1. 仔细分析这些检索结果与用户问题的关联性
2. 结合你自己的知识和理解，而不是简单地复述检索内容
3. 如果检索结果有用，请整合这些信息给出准确、完整的回答
4. 如果检索结果不够相关或不完整，请主要依据你的知识回答，可适当参考相关部分
5. 始终以用户的实际问题为核心，提供最有价值的回答

检索到的信息如下：

"""
                        for i, result in enumerate(results, 1):
                            kb_context += f"{i}. 标题：{result['title']}\n"
                            kb_context += f"   内容：{result['content']}...\n"
                            kb_context += f"   相似度：{result['similarity']:.3f}\n\n"
                        
                        kb_context += "请基于以上信息和你的知识，为用户提供准确、有用的回答。"
                        
                        # 将知识库上下文作为系统消息添加到对话中
                        kb_msg = {
                            "role": "system",
                            "content": kb_context
                        }
                        messages.append(kb_msg)
                        loguru_logger.debug(f"📖 添加知识库上下文到对话: {len(kb_context)} 字符")
                    else:
                        loguru_logger.debug("🔍 知识库检索未找到相关结果")
                        if not search_result["success"]:
                            loguru_logger.warning(f"⚠️ 知识库检索失败: {search_result.get('message', '未知错误')}")
                        else:
                            loguru_logger.debug(f"📊 检索成功但无结果，返回数据: {search_result.get('data', {})}")
                        
            except Exception as e:
                from loguru import logger as loguru_logger
                loguru_logger.error(f"❌ 知识库检索过程中发生错误: {e}")
                import traceback
                loguru_logger.error(f"错误详情: {traceback.format_exc()}")
        else:
            logger.debug("📚 知识库检索未启用或配置不完整")
        
        # 4. 添加当前用户输入
        if images and len(images) > 0:
            current_msg = {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": filter_text(chat_text),
                    },
                ] + (list(map(lambda x: {"type": "image_url", "image_url": {"url": ImageUtils.format_image(x)}}, images)))
            }
            logger.debug(f"🖼️ 添加多模态用户消息: 文本长度={len(chat_text)}, 图片数={len(images)}")
        else: 
            current_msg = {
                "role": "user",
                "content": filter_text(chat_text),
            }
            logger.debug(f"💬 添加文本用户消息: 长度={len(chat_text)}")
            
        messages.append(current_msg)
        
        logger.debug(f"✅ 总共生成消息数: {len(messages)}")
        for i, msg in enumerate(messages):
            content_preview = str(msg['content'])[:50] if isinstance(msg['content'], str) else str(msg['content'])[:50]
            logger.debug(f"  消息{i+1}: {msg['role']} - {content_preview}...")
            
        return messages

    def get_recent_history(self):
        """
        获取最近的对话历史，按配置的history_length返回最近n轮对话
        """
        if not self.message_history:
            return []
            
        current_rounds = self._count_conversation_rounds()
        
        # 如果总轮次不超过配置长度，返回全部历史
        if current_rounds <= self.max_history_length:
            logger.debug(f"📚 总轮次({current_rounds}) <= 配置长度({self.max_history_length})，返回全部历史")
            return self.message_history
            
        # 否则只返回最近max_history_length轮的对话
        recent_messages = []
        
        # 计算需要获取的轮次范围：从最新轮次往前数max_history_length轮
        start_round_index = current_rounds - self.max_history_length  # 从0开始的索引
        
        logger.debug(f"📊 获取最近历史: 总轮次={current_rounds}, 配置长度={self.max_history_length}, 起始轮次索引={start_round_index}")
        
        # 从起始轮次开始收集消息
        for round_index in range(start_round_index, current_rounds):
            human_msg, avatar_msg = self._get_round_messages(round_index)
            if human_msg:
                recent_messages.append(human_msg)
            if avatar_msg:
                recent_messages.append(avatar_msg)
                
        logger.debug(f"✅ 获取到最近{len(recent_messages)}条消息，覆盖{self.max_history_length}轮对话")
        return recent_messages
    

  