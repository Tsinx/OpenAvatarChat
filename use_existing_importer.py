#!/usr/bin/env python3
"""
使用现有CSVImporter的示例脚本

演示如何使用项目中已有的CSVImporter类来批量导入CSV数据
"""

import sys
import os
from pathlib import Path

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from knowledge_base.manager import KnowledgeBaseManager
from knowledge_base.importer import CSVImporter

def main():
    """使用现有的CSVImporter导入数据"""
    
    # 数据库路径（放在data目录下）
    db_path = "data/teaching.db"
    
    # CSV文件路径
    csv_file = "港口物流知识库.csv"
    
    print("=== 使用现有CSVImporter导入数据 ===")
    
    try:
        # 1. 创建知识库管理器
        print(f"初始化知识库管理器，数据库路径: {db_path}")
        manager = KnowledgeBaseManager(db_path)
        
        # 2. 创建知识库
        print("创建知识库...")
        kb_result = manager.create_knowledge_base(
            name="港口物流知识库",
            description="港口物流相关知识点的系统化整理",
            metadata={"source": "CSV导入", "domain": "港口物流"}
        )
        
        if not kb_result["success"]:
            print(f"创建知识库失败: {kb_result['message']}")
            return
        
        kb_id = kb_result["data"]["id"]
        print(f"知识库创建成功，ID: {kb_id}")
        
        # 3. 创建CSV导入器
        print("初始化CSV导入器...")
        importer = CSVImporter(manager)
        
        # 4. 先预览导入计划（dry_run=True）
        print(f"\n预览导入计划...")
        preview_result = importer.import_from_csv(
            kb_id=kb_id,
            csv_file_path=csv_file,
            encoding='utf-8-sig',  # 处理BOM字符
            skip_duplicates=True,
            dry_run=True
        )
        
        print(f"预览结果:")
        print(f"  - 总行数: {preview_result['statistics']['total_rows']}")
        print(f"  - 唯一路径: {preview_result['statistics']['unique_paths']}")
        print(f"  - 计划创建节点: {preview_result['statistics']['nodes_to_create']}")
        print(f"  - 重复项: {preview_result['statistics']['duplicates']}")
        
        # 5. 执行实际导入
        print(f"\n开始实际导入...")
        import_result = importer.import_from_csv(
            kb_id=kb_id,
            csv_file_path=csv_file,
            encoding='utf-8-sig',  # 处理BOM字符
            skip_duplicates=True,
            dry_run=False
        )
        
        # 6. 显示导入结果
        print(f"\n=== 导入结果 ===")
        print(f"导入状态: {'成功' if import_result['success'] else '失败'}")
        print(f"统计信息:")
        print(f"  - 总行数: {import_result['statistics']['total_rows']}")
        print(f"  - 创建节点数: {import_result['statistics']['created_nodes']}")
        print(f"  - 失败节点数: {import_result['statistics']['failed_nodes']}")
        
        if import_result['failed_nodes']:
            print(f"\n失败的节点:")
            for failed in import_result['failed_nodes'][:5]:  # 只显示前5个
                print(f"  - {failed['path']}: {failed['error']}")
        
        if import_result['errors']:
            print(f"\n错误信息:")
            for error in import_result['errors'][:3]:  # 只显示前3个
                print(f"  - {error}")
        
        # 7. 验证导入结果
        print(f"\n=== 验证导入结果 ===")
        kb_info = manager.get_knowledge_base(kb_id)
        print(f"知识库: {kb_info.name}")
        print(f"描述: {kb_info.description}")
        
        # 获取所有节点
        all_nodes = manager.db.get_nodes_by_kb_id(kb_id)
        print(f"总节点数: {len(all_nodes)}")
        
        # 显示前几个节点作为示例
        print(f"\n节点示例:")
        for i, node in enumerate(all_nodes[:5]):
            print(f"  {i+1}. {node.title} (类型: {node.node_type.value})")
            if node.content:
                content_preview = node.content[:50] + "..." if len(node.content) > 50 else node.content
                print(f"     内容: {content_preview}")
        
        print(f"\n✅ 使用现有CSVImporter导入完成！")
        print(f"数据库文件: {os.path.abspath(db_path)}")
        print(f"知识库ID: {kb_id}")
        
    except Exception as e:
        print(f"❌ 导入过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()