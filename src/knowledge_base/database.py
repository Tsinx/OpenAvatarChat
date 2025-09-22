"""
知识库数据库访问层

使用SQLite实现树状知识库的持久化存储，支持：
- 知识节点的CRUD操作
- 树状结构的维护
- 高效的层次查询
- 事务支持
"""

import sqlite3
import json
import uuid
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime
from pathlib import Path

from .models import KnowledgeNode, KnowledgeBase, NodeType


class KnowledgeBaseDB:
    """知识库数据库管理类"""
    
    def __init__(self, db_path: str = None):
        """
        初始化数据库连接
        
        Args:
            db_path: 数据库文件路径，默认为项目目录下的data/knowledge_base.db
        """
        if db_path is None:
            # 获取项目根目录
            project_root = Path(__file__).parent.parent.parent
            data_dir = project_root / "data"
            data_dir.mkdir(exist_ok=True)  # 确保data目录存在
            db_path = str(data_dir / "knowledge_base.db")
        
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """初始化数据库表结构"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")  # 启用外键约束
            
            # 创建知识库表
            conn.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_bases (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT,
                    version TEXT DEFAULT '1.0.0',
                    max_level INTEGER DEFAULT 5,
                    auto_generate_id BOOLEAN DEFAULT 1,
                    total_nodes INTEGER DEFAULT 0,
                    root_nodes_count INTEGER DEFAULT 0,
                    metadata TEXT,
                    created_at TEXT,
                    updated_at TEXT
                )
            """)
            
            # 创建知识节点表
            conn.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_nodes (
                    id TEXT PRIMARY KEY,
                    kb_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT,
                    node_type TEXT DEFAULT 'knowledge',
                    parent_id TEXT,
                    level INTEGER DEFAULT 1,
                    order_index INTEGER DEFAULT 0,
                    tags TEXT,
                    metadata TEXT,
                    embedding TEXT,
                    created_at TEXT,
                    updated_at TEXT,
                    FOREIGN KEY (kb_id) REFERENCES knowledge_bases(id) ON DELETE CASCADE,
                    FOREIGN KEY (parent_id) REFERENCES knowledge_nodes(id) ON DELETE CASCADE
                )
            """)
            
            # 创建索引以提高查询性能
            conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_kb_id ON knowledge_nodes(kb_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_parent_id ON knowledge_nodes(parent_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_level ON knowledge_nodes(level)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_title ON knowledge_nodes(title)")
            
            conn.commit()
    
    def create_knowledge_base(self, kb: KnowledgeBase) -> str:
        """
        创建知识库
        
        Args:
            kb: 知识库对象
            
        Returns:
            知识库ID
        """
        if not kb.id:
            kb.id = str(uuid.uuid4())
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO knowledge_bases 
                (id, name, description, version, max_level, auto_generate_id, 
                 total_nodes, root_nodes_count, metadata, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                kb.id, kb.name, kb.description, kb.version, kb.max_level,
                kb.auto_generate_id, kb.total_nodes, kb.root_nodes_count,
                json.dumps(kb.metadata), 
                kb.created_at.isoformat() if kb.created_at else None,
                kb.updated_at.isoformat() if kb.updated_at else None
            ))
            conn.commit()
        
        return kb.id
    
    def get_knowledge_base(self, kb_id: str) -> Optional[KnowledgeBase]:
        """
        获取知识库信息
        
        Args:
            kb_id: 知识库ID
            
        Returns:
            知识库对象或None
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM knowledge_bases WHERE id = ?", (kb_id,)
            )
            row = cursor.fetchone()
            
            if not row:
                return None
            
            return KnowledgeBase.from_dict(dict(row))
    
    def list_knowledge_bases(self) -> List[KnowledgeBase]:
        """获取所有知识库列表"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("SELECT * FROM knowledge_bases ORDER BY created_at DESC")
            rows = cursor.fetchall()
            
            return [KnowledgeBase.from_dict(dict(row)) for row in rows]
    
    def update_knowledge_base(self, kb: KnowledgeBase) -> bool:
        """
        更新知识库信息
        
        Args:
            kb: 知识库对象
            
        Returns:
            是否更新成功
        """
        kb.updated_at = datetime.now()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                UPDATE knowledge_bases 
                SET name=?, description=?, version=?, max_level=?, auto_generate_id=?,
                    total_nodes=?, root_nodes_count=?, metadata=?, updated_at=?
                WHERE id=?
            """, (
                kb.name, kb.description, kb.version, kb.max_level, kb.auto_generate_id,
                kb.total_nodes, kb.root_nodes_count, json.dumps(kb.metadata),
                kb.updated_at.isoformat(), kb.id
            ))
            conn.commit()
            
            return cursor.rowcount > 0
    
    def delete_knowledge_base(self, kb_id: str) -> bool:
        """
        删除知识库（级联删除所有节点）
        
        Args:
            kb_id: 知识库ID
            
        Returns:
            是否删除成功
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM knowledge_bases WHERE id = ?", (kb_id,))
            conn.commit()
            
            return cursor.rowcount > 0
    
    def create_node(self, kb_id: str, node: KnowledgeNode) -> str:
        """
        创建知识节点
        
        Args:
            kb_id: 知识库ID
            node: 知识节点对象
            
        Returns:
            节点ID
        """
        if not node.id:
            node.id = str(uuid.uuid4())
        
        with sqlite3.connect(self.db_path) as conn:
            # 插入节点
            conn.execute("""
                INSERT INTO knowledge_nodes 
                (id, kb_id, title, content, node_type, parent_id, level, order_index,
                 tags, metadata, embedding, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                node.id, kb_id, node.title, node.content, node.node_type.value,
                node.parent_id, node.level, node.order_index,
                json.dumps(node.tags), json.dumps(node.metadata),
                json.dumps(node.embedding) if node.embedding else None,
                node.created_at.isoformat() if node.created_at else None,
                node.updated_at.isoformat() if node.updated_at else None
            ))
            
            # 更新知识库统计信息
            conn.execute("""
                UPDATE knowledge_bases 
                SET total_nodes = total_nodes + 1,
                    root_nodes_count = CASE 
                        WHEN ? IS NULL THEN root_nodes_count + 1 
                        ELSE root_nodes_count 
                    END,
                    updated_at = ?
                WHERE id = ?
            """, (node.parent_id, datetime.now().isoformat(), kb_id))
            
            conn.commit()
        
        return node.id
    
    def get_node(self, node_id: str) -> Optional[KnowledgeNode]:
        """
        获取知识节点
        
        Args:
            node_id: 节点ID
            
        Returns:
            知识节点对象或None
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM knowledge_nodes WHERE id = ?", (node_id,)
            )
            row = cursor.fetchone()
            
            if not row:
                return None
            
            # 转换数据
            data = dict(row)
            data['tags'] = json.loads(data['tags']) if data['tags'] else []
            data['metadata'] = json.loads(data['metadata']) if data['metadata'] else {}
            data['embedding'] = json.loads(data['embedding']) if data['embedding'] else None
            
            # 获取子节点ID列表
            cursor = conn.execute(
                "SELECT id FROM knowledge_nodes WHERE parent_id = ? ORDER BY order_index",
                (node_id,)
            )
            data['children_ids'] = [row[0] for row in cursor.fetchall()]
            
            return KnowledgeNode.from_dict(data)
    
    def get_children(self, parent_id: Optional[str], kb_id: str) -> List[KnowledgeNode]:
        """
        获取子节点列表
        
        Args:
            parent_id: 父节点ID，None表示获取根节点
            kb_id: 知识库ID
            
        Returns:
            子节点列表
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            if parent_id is None:
                cursor = conn.execute("""
                    SELECT * FROM knowledge_nodes 
                    WHERE kb_id = ? AND parent_id IS NULL 
                    ORDER BY order_index
                """, (kb_id,))
            else:
                cursor = conn.execute("""
                    SELECT * FROM knowledge_nodes 
                    WHERE kb_id = ? AND parent_id = ? 
                    ORDER BY order_index
                """, (kb_id, parent_id))
            
            rows = cursor.fetchall()
            nodes = []
            
            for row in rows:
                data = dict(row)
                data['tags'] = json.loads(data['tags']) if data['tags'] else []
                data['metadata'] = json.loads(data['metadata']) if data['metadata'] else {}
                data['embedding'] = json.loads(data['embedding']) if data['embedding'] else None
                
                # 获取子节点ID列表
                child_cursor = conn.execute(
                    "SELECT id FROM knowledge_nodes WHERE parent_id = ? ORDER BY order_index",
                    (data['id'],)
                )
                data['children_ids'] = [child_row[0] for child_row in child_cursor.fetchall()]
                
                nodes.append(KnowledgeNode.from_dict(data))
            
            return nodes
    
    def find_node_by_title(self, title: str, kb_id: str) -> Optional[KnowledgeNode]:
        """
        通过标题查找知识节点（返回第一个匹配的节点）
        
        Args:
            title: 节点标题
            kb_id: 知识库ID
            
        Returns:
            知识节点对象或None
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM knowledge_nodes WHERE kb_id = ? AND title = ? LIMIT 1",
                (kb_id, title)
            )
            row = cursor.fetchone()
            
            if not row:
                return None
            
            # 转换数据
            data = dict(row)
            data['tags'] = json.loads(data['tags']) if data['tags'] else []
            data['metadata'] = json.loads(data['metadata']) if data['metadata'] else {}
            
            # 获取子节点ID列表
            cursor = conn.execute(
                "SELECT id FROM knowledge_nodes WHERE parent_id = ? ORDER BY order_index",
                (data['id'],)
            )
            data['children_ids'] = [row[0] for row in cursor.fetchall()]
            
            return KnowledgeNode.from_dict(data)
    
    def find_nodes_by_title(self, title: str, kb_id: str) -> List[KnowledgeNode]:
        """
        通过标题查找所有匹配的知识节点
        
        Args:
            title: 节点标题
            kb_id: 知识库ID
            
        Returns:
            匹配的知识节点列表
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM knowledge_nodes WHERE kb_id = ? AND title = ? ORDER BY created_at",
                (kb_id, title)
            )
            rows = cursor.fetchall()
            
            nodes = []
            for row in rows:
                data = dict(row)
                data['tags'] = json.loads(data['tags']) if data['tags'] else []
                data['metadata'] = json.loads(data['metadata']) if data['metadata'] else {}
                
                # 获取子节点ID列表
                child_cursor = conn.execute(
                    "SELECT id FROM knowledge_nodes WHERE parent_id = ? ORDER BY order_index",
                    (data['id'],)
                )
                data['children_ids'] = [child_row[0] for child_row in child_cursor.fetchall()]
                
                nodes.append(KnowledgeNode.from_dict(data))
            
            return nodes
    
    def update_node(self, node: KnowledgeNode) -> bool:
        """
        更新知识节点
        
        Args:
            node: 知识节点对象
            
        Returns:
            是否更新成功
        """
        node.updated_at = datetime.now()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                UPDATE knowledge_nodes 
                SET title=?, content=?, node_type=?, parent_id=?, level=?, order_index=?,
                    tags=?, metadata=?, embedding=?, updated_at=?
                WHERE id=?
            """, (
                node.title, node.content, node.node_type.value, node.parent_id,
                node.level, node.order_index, json.dumps(node.tags),
                json.dumps(node.metadata), 
                json.dumps(node.embedding) if node.embedding else None,
                node.updated_at.isoformat(), node.id
            ))
            conn.commit()
            
            return cursor.rowcount > 0
    
    def delete_node(self, node_id: str, kb_id: str) -> bool:
        """
        删除知识节点（级联删除子节点）
        
        Args:
            node_id: 节点ID
            kb_id: 知识库ID
            
        Returns:
            是否删除成功
        """
        with sqlite3.connect(self.db_path) as conn:
            # 获取要删除的节点信息
            cursor = conn.execute(
                "SELECT parent_id FROM knowledge_nodes WHERE id = ?", (node_id,)
            )
            row = cursor.fetchone()
            if not row:
                return False
            
            is_root = row[0] is None
            
            # 计算要删除的节点总数（包括子节点）
            cursor = conn.execute("""
                WITH RECURSIVE node_tree AS (
                    SELECT id FROM knowledge_nodes WHERE id = ?
                    UNION ALL
                    SELECT n.id FROM knowledge_nodes n
                    JOIN node_tree nt ON n.parent_id = nt.id
                )
                SELECT COUNT(*) FROM node_tree
            """, (node_id,))
            delete_count = cursor.fetchone()[0]
            
            # 删除节点（级联删除）
            cursor = conn.execute("DELETE FROM knowledge_nodes WHERE id = ?", (node_id,))
            
            if cursor.rowcount > 0:
                # 更新知识库统计信息
                conn.execute("""
                    UPDATE knowledge_bases 
                    SET total_nodes = total_nodes - ?,
                        root_nodes_count = CASE 
                            WHEN ? THEN root_nodes_count - 1 
                            ELSE root_nodes_count 
                        END,
                        updated_at = ?
                    WHERE id = ?
                """, (delete_count, is_root, datetime.now().isoformat(), kb_id))
                
                conn.commit()
                return True
            
            return False
    
    def search_nodes(self, kb_id: str, query: str, node_type: Optional[NodeType] = None) -> List[KnowledgeNode]:
        """
        搜索知识节点
        
        Args:
            kb_id: 知识库ID
            query: 搜索关键词
            node_type: 节点类型过滤
            
        Returns:
            匹配的节点列表
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            sql = """
                SELECT * FROM knowledge_nodes 
                WHERE kb_id = ? AND (title LIKE ? OR content LIKE ?)
            """
            params = [kb_id, f"%{query}%", f"%{query}%"]
            
            if node_type:
                sql += " AND node_type = ?"
                params.append(node_type.value)
            
            sql += " ORDER BY level, order_index"
            
            cursor = conn.execute(sql, params)
            rows = cursor.fetchall()
            
            nodes = []
            for row in rows:
                data = dict(row)
                data['tags'] = json.loads(data['tags']) if data['tags'] else []
                data['metadata'] = json.loads(data['metadata']) if data['metadata'] else {}
                
                # 获取子节点ID列表
                child_cursor = conn.execute(
                    "SELECT id FROM knowledge_nodes WHERE parent_id = ? ORDER BY order_index",
                    (data['id'],)
                )
                data['children_ids'] = [child_row[0] for child_row in child_cursor.fetchall()]
                
                nodes.append(KnowledgeNode.from_dict(data))
            
            return nodes
    
    def get_nodes_by_kb_id(self, kb_id: str) -> List[KnowledgeNode]:
        """
        获取知识库中的所有节点
        
        Args:
            kb_id: 知识库ID
            
        Returns:
            节点列表
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM knowledge_nodes WHERE kb_id = ? ORDER BY level, order_index",
                (kb_id,)
            )
            rows = cursor.fetchall()
            
            nodes = []
            for row in rows:
                data = dict(row)
                data['tags'] = json.loads(data['tags']) if data['tags'] else []
                data['metadata'] = json.loads(data['metadata']) if data['metadata'] else {}
                data['embedding'] = json.loads(data['embedding']) if data['embedding'] else None
                
                # 获取子节点ID列表
                child_cursor = conn.execute(
                    "SELECT id FROM knowledge_nodes WHERE parent_id = ? ORDER BY order_index",
                    (data['id'],)
                )
                data['children_ids'] = [child_row[0] for child_row in child_cursor.fetchall()]
                
                nodes.append(KnowledgeNode.from_dict(data))
            
            return nodes

    def get_node_path(self, node_id: str) -> List[KnowledgeNode]:
        """
        获取节点的完整路径（从根到当前节点）
        
        Args:
            node_id: 节点ID
            
        Returns:
            路径上的所有节点列表
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            # 使用递归查询获取路径
            cursor = conn.execute("""
                WITH RECURSIVE node_path AS (
                    SELECT * FROM knowledge_nodes WHERE id = ?
                    UNION ALL
                    SELECT n.* FROM knowledge_nodes n
                    JOIN node_path np ON n.id = np.parent_id
                )
                SELECT * FROM node_path ORDER BY level
            """, (node_id,))
            
            rows = cursor.fetchall()
            nodes = []
            
            for row in rows:
                data = dict(row)
                data['tags'] = json.loads(data['tags']) if data['tags'] else []
                data['metadata'] = json.loads(data['metadata']) if data['metadata'] else {}
                
                # 获取子节点ID列表
                child_cursor = conn.execute(
                    "SELECT id FROM knowledge_nodes WHERE parent_id = ? ORDER BY order_index",
                    (data['id'],)
                )
                data['children_ids'] = [child_row[0] for child_row in child_cursor.fetchall()]
                
                nodes.append(KnowledgeNode.from_dict(data))
            
            return nodes
    
    def get_tree_structure(self, kb_id: str, max_depth: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        获取知识库的完整树状结构
        
        Args:
            kb_id: 知识库ID
            max_depth: 最大深度限制
            
        Returns:
            树状结构数据
        """
        def build_tree(parent_id: Optional[str], current_depth: int = 1) -> List[Dict[str, Any]]:
            if max_depth and current_depth > max_depth:
                return []
            
            children = self.get_children(parent_id, kb_id)
            tree = []
            
            for child in children:
                node_data = child.to_dict()
                node_data['children'] = build_tree(child.id, current_depth + 1)
                tree.append(node_data)
            
            return tree
        
        return build_tree(None)