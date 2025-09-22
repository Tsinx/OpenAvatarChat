#!/usr/bin/env python3
"""
将新的CSV文件添加到现有的知识库中
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.knowledge_base.manager import KnowledgeBaseManager
from src.knowledge_base.importer import CSVImporter

def main():
    # 新的CSV文件路径
    new_csv_file_path = r"D:\Administrator\Downloads\Generated File September 22, 2025 - 1_38PM.csv"
    
    # 现有知识库ID（从之前的导入中获得）
    existing_kb_id = "20eac093-c788-41dd-a2ff-ef373afabceb"
    
    print(f"开始将CSV文件添加到现有知识库: {new_csv_file_path}")
    print(f"目标知识库ID: {existing_kb_id}")
    
    # 检查文件是否存在
    if not os.path.exists(new_csv_file_path):
        print(f"错误: CSV文件不存在: {new_csv_file_path}")
        return
    
    try:
        # 初始化知识库管理器
        print("初始化知识库管理器...")
        manager = KnowledgeBaseManager()
        
        # 验证知识库是否存在
        print("验证知识库是否存在...")
        kb = manager.get_knowledge_base(existing_kb_id)
        if not kb:
            print(f"错误: 知识库不存在: {existing_kb_id}")
            return
        
        print(f"找到知识库: {kb.name} - {kb.description}")
        
        # 初始化CSV导入器
        print("初始化CSV导入器...")
        importer = CSVImporter(manager)
        
        # 预览导入计划
        print("预览导入计划...")
        preview = importer.import_from_csv(
            kb_id=existing_kb_id,
            csv_file_path=new_csv_file_path,
            encoding='utf-8-sig',
            skip_duplicates=True,
            dry_run=True
        )
        
        print(f"预计导入 {preview['statistics']['total_rows']} 行数据")
        print(f"预计创建 {preview['statistics']['nodes_to_create']} 个新节点")
        
        if preview['statistics']['nodes_to_create'] == 0:
            print("没有新节点需要创建，可能所有数据都已存在")
            return
        
        # 执行实际导入
        print("执行实际导入...")
        import_result = importer.import_from_csv(
            kb_id=existing_kb_id,
            csv_file_path=new_csv_file_path,
            encoding='utf-8-sig',
            skip_duplicates=True,
            dry_run=False
        )
        
        # 显示导入结果
        print("\n=== 导入结果 ===")
        print(f"处理行数: {import_result['statistics']['total_rows']}")
        print(f"创建节点数: {len(import_result['created_nodes'])}")
        print(f"失败节点数: {len(import_result['errors'])}")
        
        if import_result['errors']:
            print("\n失败的节点:")
            for error in import_result['errors']:
                print(f"  - {error}")
        
        # 验证导入结果
        print("\n=== 验证导入结果 ===")
        all_nodes = manager.db.get_nodes_by_kb_id(existing_kb_id)
        print(f"知识库总节点数: {len(all_nodes)}")
        
        if len(all_nodes) > 0:
            print("\n部分节点示例:")
            for i, node in enumerate(all_nodes[-5:]):  # 显示最后5个节点
                print(f"  {i+1}. {node.title} - {node.content[:50]}...")
        
        print(f"\n成功将CSV数据添加到知识库 {existing_kb_id}")
        
    except Exception as e:
        print(f"导入过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()