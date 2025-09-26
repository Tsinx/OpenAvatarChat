#!/usr/bin/env python3
"""
CSV文件导入知识库脚本
用于将CSV文件导入到知识库中
"""

import os
import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.knowledge_base.api import KnowledgeBaseAPI

def import_csv_files():
    """导入CSV文件到知识库"""
    
    print("🚀 开始导入CSV文件到知识库...")
    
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
    
    try:
        # 初始化知识库API，使用data目录下的数据库
        data_dir = project_root / "data"
        data_dir.mkdir(exist_ok=True)
        db_path = data_dir / "knowledge_base.db"
        
        # 如果数据库文件已存在且损坏，先删除
        if db_path.exists():
            try:
                # 尝试连接数据库验证其完整性
                import sqlite3
                with sqlite3.connect(str(db_path)) as conn:
                    conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
                print(f"📄 使用现有数据库: {db_path}")
            except sqlite3.DatabaseError as e:
                print(f"⚠️  检测到损坏的数据库文件，正在删除: {e}")
                db_path.unlink()
                print(f"🗑️  已删除损坏的数据库文件")
        
        api = KnowledgeBaseAPI(str(db_path))
        print(f"✅ 初始化知识库API成功，数据库路径: {db_path}")
        
        # 验证数据库连接
        try:
            kb_list = api.list_knowledge_bases()
            if kb_list["success"]:
                print(f"✅ 数据库连接验证成功，现有知识库数量: {len(kb_list['data']['knowledge_bases'])}")
            else:
                print(f"⚠️  数据库连接验证失败: {kb_list.get('error', '未知错误')}")
        except Exception as e:
            print(f"⚠️  数据库连接验证异常: {str(e)}")
            raise
        
        # 创建知识库
        kb_result = api.create_knowledge_base(
            name="CSV导入知识库",
            description="从CSV文件导入的知识库",
            metadata={"source": "csv_import", "created_by": "import_script"}
        )
        
        if not kb_result["success"]:
            print(f"❌ 创建知识库失败: {kb_result['message']}")
            if 'error' in kb_result:
                print(f"   错误详情: {kb_result['error']}")
            return False
        
        kb_id = kb_result["data"]["id"]
        print(f"✅ 创建知识库成功，ID: {kb_id}")
        
        # 验证知识库创建
        kb_info = api.get_knowledge_base(kb_id)
        if not kb_info["success"]:
            print(f"❌ 验证知识库创建失败: {kb_info.get('message', '未知错误')}")
            return False
        
        print(f"✅ 知识库验证成功: {kb_info['data']['name']}")
        
        # 导入每个CSV文件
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
                    print(f"✅ CSV文件导入成功:")
                    print(f"   - 处理行数: {stats.get('total_rows', 0)}")
                    print(f"   - 创建节点: {stats.get('created_nodes', 0)}")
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
                            
                    # 验证导入结果
                    print(f"   - 验证导入结果...")
                    try:
                        # 检查知识库统计信息是否更新
                        updated_kb_info = api.get_knowledge_base(kb_id)
                        if updated_kb_info["success"]:
                            updated_stats = updated_kb_info["data"].get("statistics", {})
                            total_nodes = updated_stats.get("total_nodes", 0)
                            print(f"   - 当前知识库总节点数: {total_nodes}")
                        else:
                            print(f"   - ⚠️  无法获取更新后的知识库统计信息")
                    except Exception as verify_e:
                        print(f"   - ⚠️  验证导入结果时出错: {str(verify_e)}")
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
        
        # 获取知识库统计信息
        print(f"\n📊 知识库统计信息:")
        kb_info = api.get_knowledge_base(kb_id)
        if kb_info["success"]:
            kb_data = kb_info["data"]
            print(f"   - 知识库名称: {kb_data.get('name', 'N/A')}")
            print(f"   - 知识库描述: {kb_data.get('description', 'N/A')}")
            
            # 统计信息可能在不同的位置
            if "statistics" in kb_data:
                stats = kb_data["statistics"]
                print(f"   - 总节点数: {stats.get('total_nodes', 0)}")
                if 'root_nodes' in stats:
                    print(f"   - 根节点数: {stats['root_nodes']}")
                if 'max_depth' in stats:
                    print(f"   - 最大深度: {stats['max_depth']}")
            else:
                print(f"   - 统计信息暂不可用")
        
        print(f"\n🎉 所有CSV文件导入完成！")
        print(f"知识库ID: {kb_id}")
        print(f"数据库路径: {db_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ 导入过程中发生错误: {str(e)}")
        return False

def main():
    """主函数"""
    success = import_csv_files()
    
    if success:
        print("\n✅ CSV导入任务完成！")
    else:
        print("\n❌ CSV导入任务失败！")
    
    return success

if __name__ == "__main__":
    main()