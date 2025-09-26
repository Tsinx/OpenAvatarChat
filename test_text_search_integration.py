#!/usr/bin/env python3
"""
测试修改后的知识库文本搜索集成功能
"""

import os
import sys
import time
import tempfile
import logging
from pathlib import Path

# 添加项目根目录和src目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.knowledge_base.api import KnowledgeBaseAPI
from src.handlers.llm.openai_compatible.chat_history_manager import ChatHistory, HistoryMessage

# 配置日志
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_text_search_api():
    """测试新的文本搜索API"""
    print("🧪 测试新的文本搜索API...")
    
    # 检查API密钥
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("❌ 未找到DASHSCOPE_API_KEY环境变量")
        return False
    
    # 使用临时数据库路径
    temp_db_path = tempfile.mktemp(suffix='.db')
    api = KnowledgeBaseAPI(db_path=temp_db_path)
    
    # 创建测试知识库
    kb_name = f"test_text_search_{int(time.time())}"
    create_result = api.create_knowledge_base(kb_name, "测试文本搜索功能的知识库")
    
    if not create_result["success"]:
        print(f"❌ 创建知识库失败: {create_result['message']}")
        return False
    
    kb_id = create_result["data"]["id"]
    print(f"✅ 创建测试知识库成功: {kb_id}")
    
    try:
        # 添加测试文档
        test_content = """
        Python是一种高级编程语言，具有简洁的语法和强大的功能。
        Python广泛应用于Web开发、数据科学、人工智能等领域。
        Python的特点包括：易学易用、跨平台、丰富的库生态等。
        """
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            f.write(test_content)
            temp_file = f.name
        
        # 上传文档
        upload_result = api.upload_document(kb_id, temp_file, "测试文档.txt")
        if not upload_result["success"]:
            print(f"❌ 上传文档失败: {upload_result['message']}")
            return False
        
        print("✅ 上传测试文档成功")
        
        # 等待节点创建完成
        print("⏳ 等待节点创建完成...")
        time.sleep(2)
        
        # 测试新的文本搜索方法
        print("🔍 测试semantic_search_by_text方法...")
        search_result = api.semantic_search_by_text(
            kb_id=kb_id,
            query_text="Python有什么特点？",
            similarity_threshold=0.5,
            top_k=3,
            include_children=True
        )
        
        if search_result["success"]:
            results = search_result["data"]["results"]
            print(f"✅ 文本搜索成功，找到 {len(results)} 个结果")
            for i, result in enumerate(results, 1):
                print(f"  {i}. 标题: {result['title']}")
                print(f"     内容: {result['content'][:100]}...")
                print(f"     相似度: {result['similarity']:.3f}")
        else:
            print(f"❌ 文本搜索失败: {search_result['message']}")
            return False
        
        return True
        
    finally:
        # 清理测试数据
        print("🧹 清理测试数据...")
        
        # 删除临时文件
        try:
            os.remove(temp_file)
            print("✅ 清理临时文件成功")
        except Exception as e:
            print(f"⚠️ 清理临时文件失败: {e}")
        
        # 删除测试知识库
        api.close()
        time.sleep(0.1)
        try:
            delete_result = api.delete_knowledge_base(kb_id)
            if delete_result["success"]:
                print("✅ 清理测试知识库成功")
            else:
                print(f"⚠️ 清理测试知识库失败: {delete_result['message']}")
        except Exception as e:
            print(f"⚠️ 清理测试知识库时出现异常: {e}")
        
        # 清理临时数据库文件
        try:
            if os.path.exists(temp_db_path):
                os.remove(temp_db_path)
                print("✅ 清理临时数据库文件成功")
        except Exception as e:
            print(f"⚠️ 清理临时数据库文件失败: {e}")

def test_chat_history_integration():
    """测试ChatHistory集成"""
    print("\n🧪 测试ChatHistory集成...")
    
    # 检查API密钥
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("❌ 未找到DASHSCOPE_API_KEY环境变量")
        return False
    
    # 创建测试知识库
    temp_db_path = tempfile.mktemp(suffix='.db')
    api = KnowledgeBaseAPI(db_path=temp_db_path)
    kb_name = f"test_chat_integration_{int(time.time())}"
    create_result = api.create_knowledge_base(kb_name, "测试聊天集成功能的知识库")
    
    if not create_result["success"]:
        print(f"❌ 创建知识库失败: {create_result['message']}")
        return False
    
    kb_id = create_result["data"]["id"]
    print(f"✅ 创建测试知识库成功: {kb_id}")
    
    try:
        # 添加测试文档到知识库
    print("📄 添加测试文档...")
    
    # 创建测试节点而不是上传文档
    test_content = """
    机器学习是人工智能的一个重要分支，它使计算机能够在没有明确编程的情况下学习和改进。
    
    主要应用领域包括：
    1. 图像识别：用于医疗诊断、自动驾驶等
    2. 自然语言处理：用于机器翻译、聊天机器人等
    3. 推荐系统：用于电商、视频平台等
    4. 预测分析：用于金融风控、市场预测等
    
    常见算法包括：
    - 监督学习：线性回归、决策树、随机森林、支持向量机
    - 无监督学习：聚类、降维、关联规则
    - 深度学习：神经网络、卷积神经网络、循环神经网络
    """
    
    node_result = api.create_node(
        kb_id=kb_id,
        title="机器学习基础",
        content=test_content,
        node_type="knowledge",
        tags=["机器学习", "人工智能", "算法"]
    )
    
    if not node_result["success"]:
        print(f"❌ 创建测试节点失败: {node_result['message']}")
        return False
    
    print(f"✅ 创建测试节点成功: {node_result['data']['id']}")
        
        # 等待节点创建完成
        print("⏳ 等待节点创建完成...")
        time.sleep(3)
        
        # 创建ChatHistory实例
        chat_manager = ChatHistory(
            history_length=5,
            knowledge_base_enabled=True,
            knowledge_base_db_path=temp_db_path,
            knowledge_base_id=kb_id
        )
        
        # 测试生成消息（包含知识库检索）
        print("🤖 测试生成消息（包含知识库检索）...")
        messages = chat_manager.generate_next_messages("机器学习有哪些应用？", [])
        
        # 检查是否包含知识库检索结果
        kb_message_found = False
        for msg in messages:
            if msg.get("role") == "system" and "[知识库检索结果]" in msg.get("content", ""):
                kb_message_found = True
                print("✅ 找到知识库检索结果消息")
                print(f"   内容预览: {msg['content'][:200]}...")
                break
        
        if not kb_message_found:
            print("❌ 未找到知识库检索结果消息")
            return False
        
        return True
        
    finally:
        # 清理测试数据
        try:
            os.unlink(temp_file)
        except:
            pass
        
        # 删除测试知识库
        api.close()
        time.sleep(0.1)
        try:
            delete_result = api.delete_knowledge_base(kb_id)
            if delete_result["success"]:
                print("✅ 清理测试知识库成功")
            else:
                print(f"⚠️ 清理测试知识库失败: {delete_result['message']}")
        except Exception as e:
            print(f"⚠️ 清理测试知识库时出现异常: {e}")

def main():
    """主测试函数"""
    print("🚀 开始测试修改后的知识库文本搜索功能...")
    
    # 测试1: 新的文本搜索API
    success1 = test_text_search_api()
    
    # 测试2: ChatHistoryManager集成
    success2 = test_chat_history_integration()
    
    # 总结测试结果
    print("\n📊 测试结果总结:")
    print(f"  - 文本搜索API测试: {'✅ 通过' if success1 else '❌ 失败'}")
    print(f"  - ChatHistoryManager集成测试: {'✅ 通过' if success2 else '❌ 失败'}")
    
    if success1 and success2:
        print("\n🎉 所有测试通过！知识库文本搜索功能正常工作。")
        return True
    else:
        print("\n❌ 部分测试失败，请检查相关功能。")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)