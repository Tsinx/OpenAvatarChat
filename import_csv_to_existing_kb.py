#!/usr/bin/env python3
"""
CSV文件导入现存知识库脚本
用于将CSV文件导入到现存数据库的第一个知识库中
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.knowledge_base.api import KnowledgeBaseAPI

def import_csv_to_existing_kb():
    """导入CSV文件到现存知识库的第一个数据库"""
    
    print("🚀 开始导入CSV文件到现存知识库...")
    
    # CSV文件路径 - 请根据需要修改这些路径
    csv_files = [
        r"D:\Administrator\Downloads\Generated File September 23, 2025 - 10_44AM.csv",
        r"D:\Administrator\Downloads\Generated File September 24, 2025 - 10_05PM.csv",
        r"D:\Administrator\Downloads\Generated File September 24, 2025 - 10_03PM.csv",
        r"D:\Administrator\Downloads\Generated File September 24, 2025 - 10_01PM.csv"
    ]
    
    # 检查CSV文件是否存在
    for csv_file in csv_files:
        if not os.path.exists(csv_file):
            print(f"❌ CSV文件不存在: {csv_file}")
            return False
    
    try:
        # 初始化知识库API，使用data目录下的数据库
        data_dir = project_root / "data"
        db_path = data_dir / "knowledge_base.db"
        
        # 检查数据库文件是否存在
        if not db_path.exists():
            print(f"❌ 数据库文件不存在: {db_path}")
            print("   请先运行其他脚本创建知识库，或确保数据库文件路径正确")
            return False
        
        # 验证数据库完整性
        try:
            import sqlite3
            with sqlite3.connect(str(db_path)) as conn:
                conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            print(f"📄 使用现有数据库: {db_path}")
        except sqlite3.DatabaseError as e:
            print(f"❌ 数据库文件损坏: {e}")
            return False
        
        api = KnowledgeBaseAPI(str(db_path))
        print(f"✅ 初始化知识库API成功，数据库路径: {db_path}")
        
        # 获取现有知识库列表
        try:
            kb_list = api.list_knowledge_bases()
            if not kb_list["success"]:
                print(f"❌ 获取知识库列表失败: {kb_list.get('error', '未知错误')}")
                return False
            
            knowledge_bases = kb_list['data']['knowledge_bases']
            if not knowledge_bases:
                print("❌ 数据库中没有找到任何知识库")
                print("   请先创建知识库或使用其他导入脚本")
                return False
            
            print(f"✅ 找到 {len(knowledge_bases)} 个现有知识库")
            
            # 使用第一个知识库
            first_kb = knowledge_bases[0]
            kb_id = first_kb['id']
            kb_name = first_kb['name']
            
            print(f"📚 将导入到第一个知识库:")
            print(f"   - ID: {kb_id}")
            print(f"   - 名称: {kb_name}")
            print(f"   - 描述: {first_kb.get('description', 'N/A')}")
            
            # 显示其他可用的知识库
            if len(knowledge_bases) > 1:
                print(f"\n📋 其他可用的知识库:")
                for i, kb in enumerate(knowledge_bases[1:], 2):
                    print(f"   {i}. {kb['name']} (ID: {kb['id']})")
                print("   如需导入到其他知识库，请修改脚本中的选择逻辑")
            
        except Exception as e:
            print(f"❌ 获取知识库信息时发生异常: {str(e)}")
            return False
        
        # 验证目标知识库
        kb_info = api.get_knowledge_base(kb_id)
        if not kb_info["success"]:
            print(f"❌ 验证目标知识库失败: {kb_info.get('message', '未知错误')}")
            return False
        
        print(f"✅ 目标知识库验证成功")
        
        # 显示导入前的统计信息
        kb_data = kb_info["data"]
        if "statistics" in kb_data:
            stats = kb_data["statistics"]
            print(f"📊 导入前统计信息:")
            print(f"   - 当前节点数: {stats.get('total_nodes', 0)}")
            if 'root_nodes' in stats:
                print(f"   - 根节点数: {stats['root_nodes']}")
        
        # 导入每个CSV文件
        total_imported = 0
        for i, csv_file in enumerate(csv_files, 1):
            print(f"\n📄 导入第{i}个CSV文件: {os.path.basename(csv_file)}")
            
            try:
                # 使用知识库API的CSV导入功能
                import_result = api.import_csv(
                    kb_id=kb_id,
                    csv_file_path=csv_file,
                    encoding="utf-8"
                )
                
                if import_result["success"]:
                    stats = import_result["data"]["statistics"]
                    created_count = stats.get('created_nodes', 0)
                    total_imported += created_count
                    
                    print(f"✅ CSV文件导入成功:")
                    print(f"   - 处理行数: {stats.get('total_rows', 0)}")
                    print(f"   - 创建节点: {created_count}")
                    print(f"   - 失败节点: {stats.get('failed_nodes', 0)}")
                    
                    # 显示创建的节点信息
                    created_nodes = import_result["data"].get("created_nodes", [])
                    if created_nodes:
                        print(f"   - 成功创建的节点示例:")
                        for j, node in enumerate(created_nodes[:3]):  # 显示前3个
                            print(f"     {j+1}. {node['title']} (ID: {node['id']})")
                    
                    # 显示错误信息
                    errors = import_result["data"].get("errors", [])
                    if errors:
                        print(f"   - 错误信息:")
                        for error in errors[:3]:  # 显示前3个错误
                            print(f"     - {error}")
                else:
                    print(f"❌ CSV文件导入失败: {import_result['message']}")
                    if 'error' in import_result:
                        print(f"   错误详情: {import_result['error']}")
                    # 即使一个文件失败，也继续处理其他文件
                    continue
                        
            except Exception as e:
                print(f"❌ 导入CSV文件时发生异常: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
        
        # 获取导入后的知识库统计信息
        print(f"\n📊 导入完成后的知识库统计信息:")
        updated_kb_info = api.get_knowledge_base(kb_id)
        if updated_kb_info["success"]:
            kb_data = updated_kb_info["data"]
            print(f"   - 知识库名称: {kb_data.get('name', 'N/A')}")
            print(f"   - 知识库描述: {kb_data.get('description', 'N/A')}")
            
            if "statistics" in kb_data:
                stats = kb_data["statistics"]
                print(f"   - 总节点数: {stats.get('total_nodes', 0)}")
                if 'root_nodes' in stats:
                    print(f"   - 根节点数: {stats['root_nodes']}")
                if 'max_depth' in stats:
                    print(f"   - 最大深度: {stats['max_depth']}")
            else:
                print(f"   - 统计信息暂不可用")
        
        print(f"\n🎉 CSV文件导入到现存知识库完成！")
        print(f"   - 目标知识库: {kb_name} (ID: {kb_id})")
        print(f"   - 本次导入节点数: {total_imported}")
        print(f"   - 数据库路径: {db_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ 导入过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("=" * 60)
    print("CSV文件导入现存知识库脚本")
    print("=" * 60)
    
    success = import_csv_to_existing_kb()
    
    if success:
        print("\n✅ CSV导入任务完成！")
    else:
        print("\n❌ CSV导入任务失败！")
    
    print("=" * 60)
    return success

if __name__ == "__main__":
    main()