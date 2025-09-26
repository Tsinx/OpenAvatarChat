#!/usr/bin/env python3
"""
重建知识库并导入CSV文件脚本
删除现有知识库，创建新的知识库，然后导入两个CSV文件
"""

import os
import sys
from pathlib import Path
import uuid

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.knowledge_base.api import KnowledgeBaseAPI

def main():
    """主函数：重建知识库并导入CSV文件"""
    
    print("🚀 开始重建知识库并导入CSV文件...")
    
    # CSV文件路径
    csv_files = [
        r"D:\Administrator\Downloads\Generated File September 22, 2025 - 12_53PM.csv",
        r"D:\Administrator\Downloads\Generated File September 22, 2025 - 1_38PM.csv",
    ]
    
    # 检查CSV文件是否存在
    for csv_file in csv_files:
        if not os.path.exists(csv_file):
            print(f"❌ CSV文件不存在: {csv_file}")
            return False
        else:
            print(f"✅ 找到CSV文件: {csv_file}")
    
    try:
        # 初始化知识库API
        data_dir = project_root / "data"
        data_dir.mkdir(exist_ok=True)
        db_path = data_dir / "knowledge_base.db"
        
        print(f"📄 数据库路径: {db_path}")
        
        # 初始化知识库API
        api = KnowledgeBaseAPI(db_path=str(db_path))
        print("✅ 知识库API初始化成功")
        
        # 创建新的知识库
        kb_name = "港口物流知识库"
        kb_description = "包含港口物流相关知识的综合知识库"
        
        print(f"📚 创建新知识库: {kb_name}")
        create_result = api.create_knowledge_base(
            name=kb_name,
            description=kb_description
        )
        
        if not create_result["success"]:
            print(f"❌ 创建知识库失败: {create_result['message']}")
            return False
        
        kb_id = create_result["data"]["id"]
        print(f"✅ 知识库创建成功，ID: {kb_id}")
        
        # 导入CSV文件
        for i, csv_file in enumerate(csv_files, 1):
            print(f"\n📥 导入第{i}个CSV文件: {os.path.basename(csv_file)}")
            
            import_result = api.import_csv(
                kb_id=kb_id,
                csv_file_path=csv_file,
                encoding='utf-8-sig',  # 处理BOM
                skip_duplicates=True
            )
            
            if import_result["success"]:
                stats = import_result.get("statistics", {})
                print(f"✅ 第{i}个CSV文件导入成功:")
                print(f"   - 总行数: {stats.get('total_rows', 0)}")
                print(f"   - 成功导入: {stats.get('imported_rows', 0)}")
                print(f"   - 跳过重复: {stats.get('skipped_rows', 0)}")
                print(f"   - 失败行数: {stats.get('failed_rows', 0)}")
            else:
                print(f"❌ 第{i}个CSV文件导入失败: {import_result['message']}")
                return False
        
        # 获取知识库统计信息
        print(f"\n📊 获取知识库统计信息...")
        kb_info = api.get_knowledge_base(kb_id)
        if kb_info["success"]:
            stats = kb_info["data"].get("statistics", {})
            print(f"✅ 知识库统计:")
            print(f"   - 总节点数: {stats.get('total_nodes', 0)}")
            print(f"   - 根节点数: {stats.get('root_nodes', 0)}")
            print(f"   - 有embedding的节点: {stats.get('nodes_with_embedding', 0)}")
        
        print(f"\n🎉 所有CSV文件导入完成！")
        print(f"📋 知识库信息:")
        print(f"   - 知识库ID: {kb_id}")
        print(f"   - 知识库名称: {kb_name}")
        print(f"   - 数据库路径: {db_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ 导入过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✅ 脚本执行成功！")
    else:
        print("\n❌ 脚本执行失败！")
        sys.exit(1)