#!/usr/bin/env python3
"""
测试优化后的语义检索重排功能
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from knowledge_base.api import KnowledgeBaseAPI
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_enhanced_rerank():
    """测试优化后的重排功能"""
    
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
    
    # 测试不同类型的查询
    test_queries = [
        # 操作类查询
        "如何进行码头平面设置",
        "怎么操作货物流转程序",
        
        # 定义类查询  
        "什么是港口设备",
        "码头的定义",
        
        # 流程类查询
        "货物装卸流程",
        "设备维护程序",
        
        # 安全类查询
        "港口安全管理",
        "设备安全要求",
        
        # 通用查询
        "码头管理",
        "港口运营"
    ]
    
    for query in test_queries:
        logger.info(f"\n{'='*60}")
        logger.info(f"测试查询: {query}")
        logger.info(f"{'='*60}")
        
        # 测试query重构
        enhanced_query = api._build_rerank_query(query)
        logger.info(f"原始查询: {query}")
        logger.info(f"增强查询: {enhanced_query}")
        
        # 测试优化后的重排检索
        logger.info(f"\n--- 优化后的重排检索 ---")
        result = api.semantic_search_by_text(
            kb_id=kb_id,
            query_text=query,
            similarity_threshold=0.6,  # 使用较高阈值测试优化效果
            top_k=5,
            use_rerank=True
        )
        
        if result["success"]:
            results = result["data"]["results"]
            logger.info(f"找到 {len(results)} 个结果:")
            for i, res in enumerate(results, 1):
                rerank_info = ""
                if res.get("reranked"):
                    rerank_info = f" [重排分数: {res.get('rerank_score', 0):.4f}]"
                logger.info(f"  {i}. [{res['similarity']:.4f}]{rerank_info} {res['title'][:60]}...")
                
            # 显示查询参数信息
            query_params = result["data"]["query_params"]
            logger.info(f"查询参数: 阈值={query_params['similarity_threshold']}, 重排={query_params['use_rerank']}")
        else:
            logger.error(f"检索失败: {result['message']}")
        
        # 对比不使用重排的结果
        logger.info(f"\n--- 不使用重排对比 ---")
        result_no_rerank = api.semantic_search_by_text(
            kb_id=kb_id,
            query_text=query,
            similarity_threshold=0.6,
            top_k=5,
            use_rerank=False
        )
        
        if result_no_rerank["success"]:
            results_no_rerank = result_no_rerank["data"]["results"]
            logger.info(f"找到 {len(results_no_rerank)} 个结果:")
            for i, res in enumerate(results_no_rerank, 1):
                logger.info(f"  {i}. [{res['similarity']:.4f}] {res['title'][:60]}...")
        else:
            logger.error(f"无重排检索失败: {result_no_rerank['message']}")
    
    logger.info(f"\n{'='*60}")
    logger.info("优化后的重排功能测试完成!")
    logger.info(f"{'='*60}")
    return True

if __name__ == "__main__":
    test_enhanced_rerank()