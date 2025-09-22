#!/usr/bin/env python3
"""
重新导入指定的CSV文件到知识库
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
    # 指定的CSV文件路径
    csv_file_path = r"D:\Administrator\Downloads\Generated File September 22, 2025 - 12_53PM.csv"
    
    print(f"开始导入CSV文件: {csv_file_path}")
    
    # 检查文件是否存在
    if not os.path.exists(csv_file_path):
        print(f"错误: CSV文件不存在: {csv_file_path}")
        return
    
    try:
        # 初始化知识库管理器
        print("初始化知识库管理器...")
        manager = KnowledgeBaseManager()
        
        # 创建新的知识库
        print("创建新的知识库...")
        kb_name = "港口物流知识库"
        kb_description = "从CSV文件导入的港口物流相关知识点"
        
        kb_id = manager.create_knowledge_base(
            name=kb_name,
            description=kb_description
        )
        
        if not kb_id:
            print("错误: 创建知识库失败")
            return
        
        print(f"成功创建知识库: {kb_name} (ID: {kb_id})")
        
        # 初始化CSV导入器
        print("初始化CSV导入器...")
        importer = CSVImporter(manager)
        
        # 预览导入计划
        print("预览导入计划...")
        preview = importer.import_from_csv(
            kb_id=kb_id,
            csv_file_path=csv_file_path,
            encoding='utf-8-sig',
            skip_duplicates=True,
            dry_run=True
        )
        print(f"预计导入 {preview['statistics']['total_rows']} 行数据")
        print(f"预计创建 {preview['statistics']['nodes_to_create']} 个节点")
        
        # 执行导入
        print("开始执行导入...")
        import_result = importer.import_from_csv(
            kb_id=kb_id,
            csv_file_path=csv_file_path,
            encoding='utf-8-sig',
            skip_duplicates=True,
            dry_run=False
        )
        
        if import_result['success']:
            print(f"导入成功!")
            print(f"- 处理行数: {import_result['statistics']['total_rows']}")
            print(f"- 创建节点数: {len(import_result['created_nodes'])}")
            print(f"- 失败节点数: {len(import_result['failed_nodes'])}")
            
            # 验证导入结果
            print("\n验证导入结果...")
            all_nodes = manager.db.get_nodes_by_kb_id(kb_id)
            print(f"知识库中总节点数: {len(all_nodes)}")
            
            if all_nodes:
                print("\n部分节点示例:")
                for i, node in enumerate(all_nodes[:3]):
                    content_preview = node.content[:100] + "..." if len(node.content) > 100 else node.content
                    print(f"  {i+1}. {node.title}: {content_preview}")
            
        else:
            print(f"导入失败")
            if import_result.get('errors'):
                for error in import_result['errors'][:3]:
                    print(f"  错误: {error}")
            
    except Exception as e:
        print(f"导入过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()