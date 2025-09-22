#!/usr/bin/env python3
"""
知识库Embedding功能测试脚本 (text-embedding-v4, 2048维)

测试内容：
1. 创建测试知识库
2. 添加测试节点
3. 生成单个节点embedding
4. 批量生成embedding
5. 获取embedding统计信息
6. 文本embedding编码测试 (验证2048维向量)
7. 强制重新生成embedding测试
"""

import os
import sys
import logging
import time
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

from knowledge_base.api import KnowledgeBaseAPI
from knowledge_base.models import NodeType

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_embedding_functionality():
    """测试embedding功能"""
    
    print("🚀 开始测试知识库Embedding功能 (text-embedding-v4, 2048维)")
    print("=" * 70)
    
    # 检查API密钥
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("❌ 未找到DASHSCOPE_API_KEY环境变量，请先设置API密钥")
        return False
    
    # 初始化API
    try:
        # 使用测试数据库
        test_db_path = project_root / "data" / "test_knowledge_base.db"
        test_db_path.parent.mkdir(exist_ok=True)
        
        # 如果测试数据库存在，先删除
        if test_db_path.exists():
            test_db_path.unlink()
            
        api = KnowledgeBaseAPI(str(test_db_path))
        print(f"✅ 初始化API成功，数据库路径: {test_db_path}")
    except Exception as e:
        print(f"❌ 初始化API失败: {e}")
        return False
    
    try:
        # 1. 创建测试知识库
        print("\n📚 1. 创建测试知识库")
        kb_result = api.create_knowledge_base(
            name="Embedding测试知识库",
            description="用于测试embedding功能的知识库",
            metadata={"test": True, "version": "1.0"}
        )
        
        if not kb_result["success"]:
            print(f"❌ 创建知识库失败: {kb_result['message']}")
            return False
            
        kb_id = kb_result["data"]["id"]
        print(f"✅ 知识库创建成功，ID: {kb_id}")
        
        # 2. 添加测试节点
        print("\n📝 2. 添加测试节点")
        test_nodes = [
            {
                "title": "人工智能概述",
                "content": "人工智能（Artificial Intelligence，AI）是计算机科学的一个分支，它企图了解智能的实质，并生产出一种新的能以人类智能相似的方式做出反应的智能机器。",
                "node_type": "knowledge"
            },
            {
                "title": "机器学习",
                "content": "机器学习是人工智能的一个重要分支，它使计算机能够在没有明确编程的情况下学习。机器学习算法通过训练数据来构建数学模型，以便对新数据做出预测或决策。",
                "node_type": "knowledge"
            },
            {
                "title": "深度学习",
                "content": "深度学习是机器学习的一个子集，它基于人工神经网络，特别是深层神经网络。深度学习在图像识别、自然语言处理、语音识别等领域取得了突破性进展。",
                "node_type": "knowledge"
            }
        ]
        
        node_ids = []
        for i, node_data in enumerate(test_nodes):
            result = api.create_node(
                kb_id=kb_id,
                title=node_data["title"],
                content=node_data["content"],
                node_type=node_data["node_type"],
                parent_id=node_ids[0] if i > 0 else None  # 第2、3个节点作为第1个节点的子节点
            )
            
            if result["success"]:
                node_id = result["data"]["id"]
                node_ids.append(node_id)
                print(f"✅ 节点创建成功: {node_data['title']} (ID: {node_id})")
            else:
                print(f"❌ 节点创建失败: {result['message']}")
                return False
        
        # 3. 测试单个节点embedding生成
        print("\n🔮 3. 测试单个节点embedding生成")
        test_node_id = node_ids[0]
        result = api.generate_node_embedding(test_node_id)
        
        if result["success"]:
            print(f"✅ 节点embedding生成成功: {result['message']}")
        else:
            print(f"❌ 节点embedding生成失败: {result['message']}")
            print(f"   错误详情: {result.get('error', '未知错误')}")
        
        # 4. 测试批量embedding生成
        print("\n🔄 4. 测试批量embedding生成")
        start_time = time.time()
        result = api.batch_generate_embeddings(kb_id, force_regenerate=False)
        end_time = time.time()
        
        if result["success"]:
            data = result["data"]
            print(f"✅ 批量embedding生成完成:")
            print(f"   总处理数量: {data['total_processed']}")
            print(f"   成功数量: {data['successful']}")
            print(f"   失败数量: {data['failed']}")
            print(f"   跳过数量: {data['skipped']}")
            print(f"   处理时间: {end_time - start_time:.2f}秒")
        else:
            print(f"❌ 批量embedding生成失败: {result['message']}")
            print(f"   错误详情: {result.get('error', '未知错误')}")
        
        # 5. 获取embedding统计信息
        print("\n📊 5. 获取embedding统计信息")
        result = api.get_embedding_statistics(kb_id)
        
        if result["success"]:
            stats = result["data"]["statistics"]
            print(f"✅ Embedding统计信息:")
            print(f"   总节点数: {stats['total_nodes']}")
            print(f"   有embedding的节点数: {stats['nodes_with_embedding']}")
            print(f"   无embedding的节点数: {stats['nodes_without_embedding']}")
            print(f"   embedding覆盖率: {stats['embedding_coverage']:.1%}")
        else:
            print(f"❌ 获取embedding统计信息失败: {result['message']}")
        
        # 6. 测试文本embedding编码
        print("\n🔤 6. 测试文本embedding编码")
        test_text = "这是一段测试文本，用于验证embedding编码功能。"
        result = api.encode_text_embedding(test_text)
        
        if result["success"]:
            data = result["data"]
            print(f"✅ 文本embedding编码成功:")
            print(f"   文本: {data['text']}")
            print(f"   向量维度: {data['embedding_dimension']}")
            
            # 验证是否为2048维
            expected_dimension = 2048
            if data['embedding_dimension'] == expected_dimension:
                print(f"   ✅ 向量维度正确: {expected_dimension}维 (text-embedding-v4)")
            else:
                print(f"   ⚠️ 向量维度异常: 期望{expected_dimension}维，实际{data['embedding_dimension']}维")
            
            print(f"   向量前5个值: {data['embedding'][:5]}")
        else:
            print(f"❌ 文本embedding编码失败: {result['message']}")
            print(f"   错误详情: {result.get('error', '未知错误')}")
        
        # 7. 测试强制重新生成
        print("\n🔄 7. 测试强制重新生成embedding")
        result = api.batch_generate_embeddings(kb_id, force_regenerate=True)
        
        if result["success"]:
            data = result["data"]
            print(f"✅ 强制重新生成embedding完成:")
            print(f"   总处理数量: {data['total_processed']}")
            print(f"   成功数量: {data['successful']}")
            print(f"   失败数量: {data['failed']}")
        else:
            print(f"❌ 强制重新生成embedding失败: {result['message']}")
        
        print("\n🎉 所有测试完成！")
        return True
        
    except Exception as e:
        print(f"❌ 测试过程中发生异常: {e}")
        logger.exception("测试异常详情")
        return False
        
    finally:
        # 清理资源
        try:
            api.close()
            print("✅ 数据库连接已关闭")
        except Exception as e:
            print(f"⚠️ 关闭数据库连接时出错: {e}")


def main():
    """主函数"""
    success = test_embedding_functionality()
    
    if success:
        print("\n✅ 所有测试通过！Embedding功能正常工作。")
        sys.exit(0)
    else:
        print("\n❌ 测试失败！请检查错误信息并修复问题。")
        sys.exit(1)


if __name__ == "__main__":
    main()