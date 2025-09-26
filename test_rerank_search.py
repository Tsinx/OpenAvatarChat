#!/usr/bin/env python3
"""
测试语义检索重排功能
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from knowledge_base.api import KnowledgeBaseAPI
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_rerank_search():
    """测试重排功能"""
    
    # 初始化API
    api = KnowledgeBaseAPI()
    
    # 检查API密钥
    if not os.getenv('DASHSCOPE_API_KEY'):
        logger.error("请设置DASHSCOPE_API_KEY环境变量")
        return False
    
    # 获取知识库列表
    kb_list = api.list_knowledge_bases()
    if not kb_list["success"] or not kb_list["data"]["knowledge_bases"]:
        logger.error("没有找到知识库")
        return False
    
    kb_id = kb_list["data"]["knowledge_bases"][0]["id"]
    logger.info(f"使用知识库: {kb_id}")
    
    # 测试查询
    test_queries = [
        "码头平面设置",
        "货物流转程序", 
        "安全管理制度",
        "设备维护保养"
    ]
    
    for query in test_queries:
        logger.info(f"\n{'='*50}")
        logger.info(f"测试查询: {query}")
        logger.info(f"{'='*50}")
        
        # 测试不使用重排
        logger.info("\n--- 不使用重排 ---")
        result_no_rerank = api.semantic_search_by_text(
            kb_id=kb_id,
            query_text=query,
            similarity_threshold=0.3,  # 降低阈值
            top_k=5,
            use_rerank=False
        )
        
        if result_no_rerank["success"]:
            results = result_no_rerank["data"]["results"]
            logger.info(f"找到 {len(results)} 个结果:")
            for i, result in enumerate(results, 1):
                logger.info(f"  {i}. [{result['similarity']:.4f}] {result['title'][:50]}...")
        else:
            logger.error(f"检索失败: {result_no_rerank['message']}")
            continue
        
        # 测试使用重排
        logger.info("\n--- 使用重排 ---")
        result_with_rerank = api.semantic_search_by_text(
            kb_id=kb_id,
            query_text=query,
            similarity_threshold=0.3,  # 降低阈值
            top_k=5,
            use_rerank=True
        )
        
        if result_with_rerank["success"]:
            results = result_with_rerank["data"]["results"]
            logger.info(f"找到 {len(results)} 个结果:")
            for i, result in enumerate(results, 1):
                rerank_info = ""
                if result.get("reranked"):
                    rerank_info = f" [重排分数: {result.get('rerank_score', 0):.4f}]"
                logger.info(f"  {i}. [{result['similarity']:.4f}]{rerank_info} {result['title'][:50]}...")
        else:
            logger.error(f"重排检索失败: {result_with_rerank['message']}")
        
        # 比较结果
        if result_no_rerank["success"] and result_with_rerank["success"]:
            no_rerank_titles = [r['title'] for r in result_no_rerank["data"]["results"]]
            with_rerank_titles = [r['title'] for r in result_with_rerank["data"]["results"]]
            
            if no_rerank_titles != with_rerank_titles:
                logger.info("\n--- 重排改变了结果顺序 ---")
            else:
                logger.info("\n--- 重排未改变结果顺序 ---")
    
    logger.info(f"\n{'='*50}")
    logger.info("重排功能测试完成!")
    logger.info(f"{'='*50}")
    return True

if __name__ == "__main__":
    test_rerank_search()