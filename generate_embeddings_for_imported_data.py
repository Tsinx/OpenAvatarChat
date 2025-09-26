#!/usr/bin/env python3
"""
为导入的CSV数据生成embedding向量
使用已有的知识库API方法批量生成embedding
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.knowledge_base.api import KnowledgeBaseAPI

def generate_embeddings_for_kb():
    """为指定知识库生成embedding向量"""
    
    print("🚀 开始为导入的CSV数据生成embedding向量...")
    
    # 检查API密钥
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        print("❌ 错误: 未设置DASHSCOPE_API_KEY环境变量")
        print("请先设置API密钥:")
        print("Windows: set DASHSCOPE_API_KEY=your_api_key")
        print("Linux/Mac: export DASHSCOPE_API_KEY=your_api_key")
        return False
    
    print(f"✅ API密钥已配置")
    
    try:
        # 初始化知识库API，使用与导入脚本相同的数据库路径
        data_dir = project_root / "data"
        db_path = data_dir / "knowledge_base.db"
        
        if not db_path.exists():
            print(f"❌ 数据库文件不存在: {db_path}")
            print("请先运行import_csv_to_kb.py导入CSV数据")
            return False
        
        api = KnowledgeBaseAPI(str(db_path))
        print(f"✅ 初始化知识库API成功，数据库路径: {db_path}")
        
        # 获取所有知识库
        kb_list_result = api.list_knowledge_bases()
        if not kb_list_result["success"]:
            print(f"❌ 获取知识库列表失败: {kb_list_result.get('error', '未知错误')}")
            return False
        
        knowledge_bases = kb_list_result["data"]["knowledge_bases"]
        if not knowledge_bases:
            print("❌ 没有找到任何知识库")
            return False
        
        # 显示可用的知识库
        print(f"\n📚 找到 {len(knowledge_bases)} 个知识库:")
        for i, kb in enumerate(knowledge_bases, 1):
            print(f"   {i}. {kb['name']} (ID: {kb['id']})")
            print(f"      描述: {kb['description']}")
        
        # 选择最新的知识库（通常是刚导入的）
        target_kb = knowledge_bases[0]  # 取第一个知识库
        kb_id = target_kb["id"]
        kb_name = target_kb["name"]
        
        print(f"\n🎯 选择知识库: {kb_name} (ID: {kb_id})")
        
        # 获取当前embedding统计信息
        print(f"\n📊 获取当前embedding状态...")
        stats_result = api.get_embedding_statistics(kb_id)
        if stats_result["success"]:
            stats = stats_result["data"]["statistics"]
            print(f"   - 总节点数: {stats['total_nodes']}")
            print(f"   - 已有embedding: {stats['nodes_with_embedding']}")
            print(f"   - 缺少embedding: {stats['nodes_without_embedding']}")
            
            if stats['nodes_without_embedding'] == 0:
                print("✅ 所有节点都已有embedding，无需生成")
                return True
        else:
            print(f"❌ 获取embedding统计失败: {stats_result['message']}")
        
        # 开始批量生成embedding
        print(f"\n🔄 开始批量生成embedding...")
        print("注意: 这可能需要一些时间，请耐心等待...")
        
        # 使用增量模式，只为没有embedding的节点生成
        result = api.batch_generate_embeddings(
            kb_id=kb_id,
            force_regenerate=False  # 增量模式，只处理缺少embedding的节点
        )
        
        if result["success"]:
            data = result["data"]
            print(f"\n✅ 批量embedding生成完成!")
            print(f"   - 总处理数量: {data.get('total_processed', 0)}")
            print(f"   - 成功数量: {data.get('successful', 0)}")
            print(f"   - 失败数量: {data.get('failed', 0)}")
            print(f"   - 跳过数量: {data.get('skipped', 0)}")
            
            # 显示失败的节点信息
            if data.get('failed', 0) > 0 and 'failed_nodes' in data:
                print(f"\n❌ 失败的节点:")
                for failed_node in data['failed_nodes'][:5]:  # 显示前5个失败的节点
                    print(f"   - {failed_node.get('title', 'Unknown')} (ID: {failed_node.get('id', 'Unknown')})")
                    print(f"     错误: {failed_node.get('error', 'Unknown error')}")
        else:
            print(f"❌ 批量embedding生成失败: {result['message']}")
            if 'error' in result:
                print(f"   错误详情: {result['error']}")
            return False
        
        # 再次获取embedding统计信息，验证结果
        print(f"\n📊 验证embedding生成结果...")
        final_stats_result = api.get_embedding_statistics(kb_id)
        if final_stats_result["success"]:
            final_stats = final_stats_result["data"]["statistics"]
            print(f"   - 总节点数: {final_stats['total_nodes']}")
            print(f"   - 已有embedding: {final_stats['nodes_with_embedding']}")
            print(f"   - 缺少embedding: {final_stats['nodes_without_embedding']}")
            
            coverage = (final_stats['nodes_with_embedding'] / final_stats['total_nodes']) * 100 if final_stats['total_nodes'] > 0 else 0
            print(f"   - Embedding覆盖率: {coverage:.1f}%")
            
            if final_stats['nodes_without_embedding'] == 0:
                print("🎉 所有节点都已成功生成embedding!")
            else:
                print(f"⚠️  仍有 {final_stats['nodes_without_embedding']} 个节点缺少embedding")
        
        return True
        
    except Exception as e:
        print(f"❌ 生成embedding过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("=" * 70)
    print("🔮 CSV数据Embedding生成工具")
    print("=" * 70)
    
    success = generate_embeddings_for_kb()
    
    if success:
        print("\n✅ Embedding生成任务完成!")
        print("现在可以使用语义搜索功能查询知识库内容了。")
    else:
        print("\n❌ Embedding生成任务失败!")
    
    return success

if __name__ == "__main__":
    main()