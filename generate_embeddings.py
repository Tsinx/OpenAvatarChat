#!/usr/bin/env python3
"""
为知识库生成embedding向量
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.knowledge_base.api import KnowledgeBaseAPI

def main():
    # 知识库ID
    kb_id = "20eac093-c788-41dd-a2ff-ef373afabceb"
    
    print("=== 为知识库生成embedding向量 ===")
    
    try:
        # 初始化知识库API
        print("初始化知识库API...")
        api = KnowledgeBaseAPI()
        
        # 检查API密钥
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            print("❌ 错误: 未设置DASHSCOPE_API_KEY环境变量")
            print("请先设置API密钥: set DASHSCOPE_API_KEY=your_api_key")
            return
        
        print(f"✅ API密钥已配置")
        
        # 验证知识库是否存在
        kb_result = api.get_knowledge_base(kb_id)
        if not kb_result["success"]:
            print(f"❌ 错误: 知识库不存在: {kb_id}")
            return
        
        kb_data = kb_result["data"]
        print(f"✅ 知识库: {kb_data['name']}")
        print(f"   描述: {kb_data['description']}")
        print(f"   总节点数: {kb_data['statistics']['total_nodes']}")
        
        # 获取embedding统计信息
        print("\n=== 当前embedding状态 ===")
        stats_result = api.get_embedding_statistics(kb_id)
        if stats_result["success"]:
            stats = stats_result["data"]["statistics"]
            print(f"总节点数: {stats['total_nodes']}")
            print(f"已有embedding: {stats['nodes_with_embedding']}")
            print(f"缺少embedding: {stats['nodes_without_embedding']}")
            print(f"embedding覆盖率: {stats['embedding_coverage']:.1f}%")
        else:
            print(f"⚠️  无法获取embedding统计信息: {stats_result['message']}")
        
        # 询问是否强制重新生成
        if stats_result["success"] and stats["nodes_with_embedding"] > 0:
            print(f"\n发现已有 {stats['nodes_with_embedding']} 个节点有embedding")
            force_regenerate = input("是否强制重新生成所有embedding？(y/N): ").strip().lower() == 'y'
        else:
            force_regenerate = False
        
        # 执行批量生成embedding
        print(f"\n=== 开始生成embedding (强制重新生成: {force_regenerate}) ===")
        result = api.batch_generate_embeddings(kb_id, force_regenerate=force_regenerate)
        
        if result["success"]:
            data = result["data"]
            print(f"✅ 批量生成embedding完成!")
            print(f"   处理节点数: {data['total_processed']}")
            print(f"   成功生成: {data['successful']}")
            print(f"   生成失败: {data['failed']}")
            print(f"   跳过节点: {data['skipped']}")
            
            if data['failed'] > 0:
                print(f"⚠️  有 {data['failed']} 个节点生成失败，请检查日志")
            
        else:
            print(f"❌ 批量生成embedding失败: {result['message']}")
            if 'error' in result:
                print(f"   错误详情: {result['error']}")
        
        # 再次获取统计信息验证结果
        print("\n=== 生成后embedding状态 ===")
        final_stats_result = api.get_embedding_statistics(kb_id)
        if final_stats_result["success"]:
            final_stats = final_stats_result["data"]["statistics"]
            print(f"总节点数: {final_stats['total_nodes']}")
            print(f"已有embedding: {final_stats['nodes_with_embedding']}")
            print(f"缺少embedding: {final_stats['nodes_without_embedding']}")
            print(f"embedding覆盖率: {final_stats['embedding_coverage']:.1f}%")
            
            if final_stats['embedding_coverage'] >= 100.0:
                print("🎉 所有节点都已生成embedding!")
            else:
                print(f"⚠️  还有 {final_stats['nodes_without_embedding']} 个节点缺少embedding")
        
    except Exception as e:
        print(f"❌ 操作过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()