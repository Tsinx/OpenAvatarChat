#!/usr/bin/env python3
"""
简单的语音检索测试脚本

使用刚才生成的数据库测试语音检索功能
"""

import os
import sys
import logging
from pathlib import Path

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.knowledge_base.api import KnowledgeBaseAPI

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def check_api_key():
    """检查API密钥"""
    api_key = os.getenv('DASHSCOPE_API_KEY')
    if not api_key:
        logger.error("❌ 未找到DASHSCOPE_API_KEY环境变量，请先设置API密钥")
        return None
    return api_key

def test_voice_search():
    """测试语音检索功能"""
    print("🚀 开始测试语音检索功能")
    print("=" * 50)
    
    # 检查API密钥
    api_key = check_api_key()
    if not api_key:
        return False
    
    # 初始化API
    api = KnowledgeBaseAPI(db_path="data/knowledge_base.db")
    
    try:
        # 获取现有知识库列表
        kb_list_result = api.list_knowledge_bases()
        if not kb_list_result["success"]:
            logger.error(f"❌ 获取知识库列表失败: {kb_list_result['message']}")
            return False
        
        knowledge_bases = kb_list_result["data"]["knowledge_bases"]
        if not knowledge_bases:
            logger.error("❌ 没有找到任何知识库，请先运行import_csv_to_kb.py导入数据")
            return False
        
        # 使用第一个知识库
        kb = knowledge_bases[0]
        kb_id = kb["id"]
        kb_name = kb["name"]
        
        print(f"✅ 使用知识库: {kb_name} (ID: {kb_id})")
        
        # 测试查询列表
        test_queries = [
            "港口集装箱运输",
            "物流设施设备",
            "码头平面设置",
            "货物流转程序"
        ]
        
        print(f"\n🔍 开始测试语义检索...")
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n📝 测试查询 {i}: {query}")
            
            # 使用文本语义检索
            search_result = api.semantic_search_by_text(
                kb_id=kb_id,
                query_text=query,
                similarity_threshold=0.3,  # 降低阈值以获得更多结果
                top_k=3,
                include_children=True
            )
            
            if search_result["success"]:
                results = search_result["data"]["results"]
                if results:
                    print(f"✅ 找到 {len(results)} 个相关结果:")
                    for j, result in enumerate(results, 1):
                        print(f"  {j}. {result['title']}")
                        print(f"     相似度: {result['similarity']:.4f}")
                        print(f"     内容预览: {result['content'][:80]}...")
                        print()
                else:
                    print("⚠️  未找到相关结果")
            else:
                print(f"❌ 检索失败: {search_result['message']}")
        
        print("🎉 语音检索测试完成！")
        return True
        
    except Exception as e:
        logger.error(f"❌ 测试过程中出现错误: {e}")
        return False
    finally:
        # 关闭数据库连接
        api.close()

if __name__ == "__main__":
    success = test_voice_search()
    if success:
        print("\n✅ 测试成功完成")
    else:
        print("\n❌ 测试失败")