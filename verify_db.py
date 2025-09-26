#!/usr/bin/env python3
"""
验证数据库文件的完整性
"""
import sqlite3
import os

def verify_database():
    db_path = "data/knowledge_base.db"
    
    if not os.path.exists(db_path):
        print(f"❌ 数据库文件不存在: {db_path}")
        return False
    
    try:
        # 连接数据库
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # 检查表结构
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = cursor.fetchall()
        table_names = [t[0] for t in tables]
        print(f"✅ 数据库表: {table_names}")
        
        # 检查知识库数量
        if 'knowledge_bases' in table_names:
            cursor.execute("SELECT COUNT(*) FROM knowledge_bases")
            kb_count = cursor.fetchone()[0]
            print(f"✅ 知识库数量: {kb_count}")
        
        # 检查节点数量
        if 'knowledge_nodes' in table_names:
            cursor.execute("SELECT COUNT(*) FROM knowledge_nodes")
            node_count = cursor.fetchone()[0]
            print(f"✅ 节点数量: {node_count}")
        
        # 检查数据库完整性
        cursor.execute("PRAGMA integrity_check")
        integrity_result = cursor.fetchone()[0]
        if integrity_result == "ok":
            print("✅ 数据库完整性检查通过")
        else:
            print(f"❌ 数据库完整性检查失败: {integrity_result}")
            return False
        
        conn.close()
        print("✅ 数据库文件正常")
        return True
        
    except Exception as e:
        print(f"❌ 数据库验证失败: {str(e)}")
        return False

if __name__ == "__main__":
    verify_database()