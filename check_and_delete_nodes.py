#!/usr/bin/env python3
"""
查看数据库结构并删除第89行及以后的节点数据
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.knowledge_base.manager import KnowledgeBaseManager

def main():
    # 知识库ID
    kb_id = "20eac093-c788-41dd-a2ff-ef373afabceb"
    
    print("=== 查看数据库结构和当前数据量 ===")
    
    try:
        # 初始化知识库管理器
        print("初始化知识库管理器...")
        manager = KnowledgeBaseManager()
        
        # 验证知识库是否存在
        kb = manager.get_knowledge_base(kb_id)
        if not kb:
            print(f"错误: 知识库不存在: {kb_id}")
            return
        
        print(f"知识库: {kb.name}")
        print(f"描述: {kb.description}")
        
        # 获取所有节点
        print("\n获取所有节点...")
        all_nodes = manager.db.get_nodes_by_kb_id(kb_id)
        print(f"当前总节点数: {len(all_nodes)}")
        
        if len(all_nodes) == 0:
            print("数据库中没有节点数据")
            return
        
        # 显示前10个和后10个节点的信息
        print("\n=== 前10个节点 ===")
        for i, node in enumerate(all_nodes[:10]):
            print(f"{i+1:3d}. ID: {node.id[:8]}... | 标题: {node.title[:30]:<30} | 内容: {node.content[:50]}...")
        
        if len(all_nodes) > 20:
            print("\n... (中间节点省略) ...")
        
        print(f"\n=== 后10个节点 (从第{max(1, len(all_nodes)-9)}行开始) ===")
        start_idx = max(0, len(all_nodes) - 10)
        for i, node in enumerate(all_nodes[start_idx:]):
            actual_row = start_idx + i + 1
            print(f"{actual_row:3d}. ID: {node.id[:8]}... | 标题: {node.title[:30]:<30} | 内容: {node.content[:50]}...")
        
        # 确定要删除的节点
        if len(all_nodes) <= 88:
            print(f"\n当前只有 {len(all_nodes)} 个节点，没有第89行及以后的数据需要删除")
            return
        
        nodes_to_delete = all_nodes[88:]  # 第89行及以后（索引从88开始）
        print(f"\n=== 需要删除的节点 (第89行及以后，共{len(nodes_to_delete)}个) ===")
        
        for i, node in enumerate(nodes_to_delete[:5]):  # 只显示前5个
            actual_row = 89 + i
            print(f"{actual_row:3d}. ID: {node.id[:8]}... | 标题: {node.title[:30]:<30} | 内容: {node.content[:50]}...")
        
        if len(nodes_to_delete) > 5:
            print(f"... 还有 {len(nodes_to_delete) - 5} 个节点需要删除")
        
        # 确认删除
        print(f"\n准备删除第89行及以后的 {len(nodes_to_delete)} 个节点")
        confirm = input("确认删除吗？(y/N): ").strip().lower()
        
        if confirm != 'y':
            print("取消删除操作")
            return
        
        # 执行删除
        print("\n=== 执行删除操作 ===")
        deleted_count = 0
        failed_count = 0
        
        for i, node in enumerate(nodes_to_delete):
            try:
                success = manager.delete_node(node.id, kb_id)
                if success:
                    deleted_count += 1
                    if (i + 1) % 10 == 0:  # 每删除10个显示一次进度
                        print(f"已删除 {deleted_count} 个节点...")
                else:
                    failed_count += 1
                    print(f"删除失败: {node.title}")
            except Exception as e:
                failed_count += 1
                print(f"删除节点时出错: {node.title} - {str(e)}")
        
        print(f"\n=== 删除完成 ===")
        print(f"成功删除: {deleted_count} 个节点")
        print(f"删除失败: {failed_count} 个节点")
        
        # 验证删除结果
        print("\n=== 验证删除结果 ===")
        remaining_nodes = manager.db.get_nodes_by_kb_id(kb_id)
        print(f"删除后剩余节点数: {len(remaining_nodes)}")
        
        if len(remaining_nodes) <= 88:
            print("✅ 删除成功！现在数据库只保留前88行数据")
        else:
            print(f"⚠️  删除后仍有 {len(remaining_nodes)} 个节点，可能删除不完整")
        
        # 显示剩余的最后几个节点
        if len(remaining_nodes) > 0:
            print(f"\n剩余的最后5个节点:")
            for i, node in enumerate(remaining_nodes[-5:]):
                actual_row = len(remaining_nodes) - 4 + i
                print(f"{actual_row:3d}. ID: {node.id[:8]}... | 标题: {node.title[:30]:<30} | 内容: {node.content[:50]}...")
        
    except Exception as e:
        print(f"操作过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()