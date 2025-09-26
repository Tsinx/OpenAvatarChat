#!/usr/bin/env python3
"""
知识库检索调试脚本
用于测试知识库检索功能并输出详细的debug信息
"""

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from loguru import logger
from knowledge_base.api import KnowledgeBaseAPI

def test_knowledge_base_search():
    """测试知识库检索功能"""
    
    # 配置loguru日志
    logger.remove()  # 移除默认处理器
    logger.add(
        sys.stdout,
        level="DEBUG",
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True
    )
    
    logger.info("🚀 开始知识库检索调试测试")
    
    # 初始化知识库API
    db_path = "data/knowledge_base.db"
    logger.info(f"📂 数据库路径: {db_path}")
    
    if not os.path.exists(db_path):
        logger.error(f"❌ 数据库文件不存在: {db_path}")
        return
    
    api = KnowledgeBaseAPI(db_path=db_path)
    
    try:
        # 获取所有知识库
        logger.info("📚 获取所有知识库...")
        kb_list_result = api.list_knowledge_bases()
        
        if not kb_list_result["success"]:
            logger.error(f"❌ 获取知识库列表失败: {kb_list_result['message']}")
            return
        
        kb_list = kb_list_result["data"]["knowledge_bases"]
        logger.info(f"📊 找到 {len(kb_list)} 个知识库")
        
        if not kb_list:
            logger.warning("⚠️ 没有找到任何知识库")
            return
        
        # 使用第一个知识库进行测试
        kb = kb_list[0]
        kb_id = kb["id"]
        logger.info(f"🎯 使用知识库: {kb['name']} (ID: {kb_id})")
        logger.info(f"📊 知识库统计: 节点数={kb.get('node_count', '未知')}")
        
        # 获取知识库详细信息
        kb_info_result = api.get_knowledge_base(kb_id)
        if kb_info_result["success"]:
            kb_info = kb_info_result["data"]
            stats = kb_info.get('statistics', {})
            logger.info(f"📊 详细统计: 总节点={stats.get('total_nodes', '未知')}, 根节点数={stats.get('root_nodes_count', '未知')}")
        else:
            logger.warning(f"⚠️ 无法获取知识库详细信息: {kb_info_result.get('message', '未知错误')}")
        
        # 测试查询列表
        test_queries = [
            "什么是机器学习？",
            "Python编程",
            "数据结构",
            "算法",
            "深度学习"
        ]
        
        for i, query in enumerate(test_queries, 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"🔍 测试查询 {i}/{len(test_queries)}: '{query}'")
            logger.info(f"{'='*60}")
            
            # 执行语义检索
            search_result = api.semantic_search_by_text(
                kb_id=kb_id,
                query_text=query,
                similarity_threshold=0.1,  # 使用较低的阈值
                top_k=5,
                include_children=True,
                use_rerank=False  # 先不使用重排，简化调试
            )
            
            logger.info(f"📊 检索结果: success={search_result['success']}")
            
            if search_result["success"]:
                results = search_result["data"]["results"]
                logger.info(f"🎯 找到 {len(results)} 个结果")
                
                if results:
                    for j, result in enumerate(results, 1):
                        logger.info(f"  结果 {j}: '{result['title']}' (相似度: {result['similarity']:.6f})")
                        logger.info(f"    内容预览: {result['content'][:100]}...")
                else:
                    logger.warning("⚠️ 检索成功但没有找到匹配的结果")
            else:
                logger.error(f"❌ 检索失败: {search_result.get('message', '未知错误')}")
        
        logger.info(f"\n{'='*60}")
        logger.info("✅ 知识库检索调试测试完成")
        
    except Exception as e:
        logger.error(f"❌ 测试过程中发生错误: {e}")
        import traceback
        logger.error(f"错误详情: {traceback.format_exc()}")
    
    finally:
        # 关闭数据库连接
        api.close()
        logger.info("🔒 数据库连接已关闭")

if __name__ == "__main__":
    test_knowledge_base_search()