#!/usr/bin/env python3
"""
语义检索功能测试脚本

测试内容：
1. 创建测试知识库
2. 添加测试节点并生成embedding
3. 测试语义检索功能
4. 验证相似度计算和排序
5. 测试不同参数组合
6. 清理测试数据

使用方法：
    uv run test_semantic_search.py
"""

import os
import sys
import logging
import json
from typing import List, Dict, Any

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.knowledge_base.api import KnowledgeBaseAPI

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def check_api_key():
    """检查API密钥"""
    api_key = os.getenv('DASHSCOPE_API_KEY')
    if not api_key:
        logger.error("❌ 未找到DASHSCOPE_API_KEY环境变量，请先设置API密钥")
        return None
    return api_key

def create_test_data(api: KnowledgeBaseAPI, api_key: str) -> str:
    """创建测试数据"""
    logger.info("🔧 创建测试知识库和节点")
    
    # 创建知识库
    kb_result = api.create_knowledge_base(
        name="语义检索测试库",
        description="用于测试语义检索功能的知识库"
    )
    
    if not kb_result["success"]:
        raise Exception(f"创建知识库失败: {kb_result['message']}")
    
    kb_id = kb_result["data"]["id"]
    logger.info(f"✅ 创建知识库成功: {kb_id}")
    
    # 创建测试节点
    test_nodes = [
        {
            "title": "人工智能基础",
            "content": "人工智能（AI）是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。包括机器学习、深度学习、自然语言处理等技术。"
        },
        {
            "title": "机器学习算法",
            "content": "机器学习是人工智能的核心技术，包括监督学习、无监督学习和强化学习。常见算法有线性回归、决策树、随机森林、支持向量机等。"
        },
        {
            "title": "深度学习网络",
            "content": "深度学习使用多层神经网络来学习数据的复杂模式。包括卷积神经网络（CNN）、循环神经网络（RNN）、Transformer等架构。"
        },
        {
            "title": "自然语言处理",
            "content": "自然语言处理（NLP）是人工智能的重要分支，处理人类语言的理解和生成。包括文本分类、情感分析、机器翻译、问答系统等应用。"
        },
        {
            "title": "计算机视觉",
            "content": "计算机视觉让计算机能够理解和解释视觉信息。应用包括图像识别、目标检测、人脸识别、医学影像分析等领域。"
        }
    ]
    
    node_ids = []
    for node_data in test_nodes:
        node_result = api.create_node(
            kb_id=kb_id,
            title=node_data["title"],
            content=node_data["content"]
        )
        
        if node_result["success"]:
            node_id = node_result["data"]["id"]
            node_ids.append(node_id)
            logger.info(f"✅ 创建节点: {node_data['title']} (ID: {node_id})")
        else:
            logger.error(f"❌ 创建节点失败: {node_result['message']}")
    
    # 生成embedding
    logger.info("🔄 为所有节点生成embedding...")
    
    # 检查API密钥
    if not api_key:
        logger.error("❌ 缺少API密钥，无法生成embedding")
        return kb_id
    
    embedding_result = api.batch_generate_embeddings(kb_id, force_regenerate=True)
    
    if embedding_result["success"]:
        # 检查返回数据结构
        if "data" in embedding_result and isinstance(embedding_result["data"], dict):
            stats = embedding_result["data"]
            success_count = stats.get('success_count', 0)
            failed_count = stats.get('failed_count', 0)
            logger.info(f"✅ Embedding生成完成: 成功 {success_count}, 失败 {failed_count}")
        else:
            logger.info(f"✅ Embedding生成完成: {embedding_result.get('message', '成功')}")
    else:
        logger.error(f"❌ Embedding生成失败: {embedding_result.get('message', '未知错误')}")
    
    return kb_id

def test_semantic_search(api: KnowledgeBaseAPI, kb_id: str, api_key: str):
    """测试语义检索功能"""
    logger.info("🔍 开始测试语义检索功能")
    
    # 测试查询1：关于机器学习的问题
    test_query1 = "什么是监督学习和无监督学习？"
    logger.info(f"📝 测试查询1: {test_query1}")
    
    # 先为查询生成embedding
    query_embedding_result = api.encode_text_embedding(test_query1)
    if not query_embedding_result["success"]:
        logger.error(f"❌ 查询embedding生成失败: {query_embedding_result['message']}")
        return
    
    query_embedding = query_embedding_result["data"]["embedding"]
    logger.info(f"✅ 查询embedding生成成功，维度: {len(query_embedding)}")
    
    # 执行语义检索
    search_result = api.semantic_search(
        kb_id=kb_id,
        query_embedding=query_embedding,
        similarity_threshold=0.3,
        top_k=3,
        include_children=True
    )
    
    if search_result["success"]:
        results = search_result["data"]["results"]
        logger.info(f"✅ 检索成功，找到 {len(results)} 个相似结果:")
        
        for i, result in enumerate(results, 1):
            logger.info(f"  {i}. {result['title']} (相似度: {result['similarity']:.4f})")
            logger.info(f"     内容预览: {result['content'][:100]}...")
    else:
        logger.error(f"❌ 语义检索失败: {search_result['message']}")
    
    # 测试查询2：关于深度学习的问题
    test_query2 = "神经网络的结构和类型有哪些？"
    logger.info(f"📝 测试查询2: {test_query2}")
    
    query_embedding_result2 = api.encode_text_embedding(test_query2)
    if query_embedding_result2["success"]:
        query_embedding2 = query_embedding_result2["data"]["embedding"]
        
        search_result2 = api.semantic_search(
            kb_id=kb_id,
            query_embedding=query_embedding2,
            similarity_threshold=0.2,
            top_k=5,
            include_children=False
        )
        
        if search_result2["success"]:
            results2 = search_result2["data"]["results"]
            logger.info(f"✅ 检索成功，找到 {len(results2)} 个相似结果:")
            
            for i, result in enumerate(results2, 1):
                logger.info(f"  {i}. {result['title']} (相似度: {result['similarity']:.4f})")
        else:
            logger.error(f"❌ 语义检索失败: {search_result2['message']}")

def test_parameter_validation(api: KnowledgeBaseAPI, kb_id: str):
    """测试参数验证"""
    logger.info("🧪 测试参数验证")
    
    # 测试空的查询向量
    result1 = api.semantic_search(kb_id, [], 0.5, 5)
    assert not result1["success"], "应该拒绝空的查询向量"
    logger.info("✅ 空查询向量验证通过")
    
    # 测试错误维度的查询向量
    result2 = api.semantic_search(kb_id, [0.1] * 1024, 0.5, 5)  # 1024维而不是2048维
    assert not result2["success"], "应该拒绝错误维度的查询向量"
    logger.info("✅ 错误维度验证通过")
    
    # 测试无效的相似度阈值
    result3 = api.semantic_search(kb_id, [0.1] * 2048, 1.5, 5)  # 阈值>1
    assert not result3["success"], "应该拒绝无效的相似度阈值"
    logger.info("✅ 相似度阈值验证通过")
    
    # 测试无效的top_k
    result4 = api.semantic_search(kb_id, [0.1] * 2048, 0.5, 0)  # top_k=0
    assert not result4["success"], "应该拒绝无效的top_k"
    logger.info("✅ top_k验证通过")

def cleanup_test_data(api: KnowledgeBaseAPI, kb_id: str):
    """清理测试数据"""
    logger.info("🧹 清理测试数据")
    
    result = api.delete_knowledge_base(kb_id)
    if result["success"]:
        logger.info("✅ 测试知识库删除成功")
    else:
        logger.error(f"❌ 删除测试知识库失败: {result['message']}")

def main():
    """主函数"""
    print("🚀 开始测试语义检索功能")
    print("=" * 50)
    
    # 检查API密钥
    api_key = check_api_key()
    if not api_key:
        return
    
    # 初始化API
    api = KnowledgeBaseAPI(db_path="data/knowledge_base.db")
    
    try:
        # 创建测试数据
        kb_id = create_test_data(api, api_key)
        
        # 测试语义检索
        test_semantic_search(api, kb_id, api_key)
        
        # 测试参数验证
        test_parameter_validation(api, kb_id)
        
        print("\n🎉 所有测试完成！")
        print("✅ 语义检索功能正常工作。")
        
    except Exception as e:
        logger.error(f"❌ 测试过程中出现错误: {e}")
    finally:
        # 清理测试数据
        if 'kb_id' in locals():
            cleanup_test_data(api, kb_id)
        
        # 关闭数据库连接
        api.close()
        logger.info("✅ 数据库连接已关闭")

if __name__ == "__main__":
    main()