"""
知识库数据模型定义

定义了树状知识库的核心数据结构，支持多级知识点的层次化组织。
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class NodeType(Enum):
    """知识节点类型"""
    CATEGORY = "category"      # 分类节点（只有标题，用于组织结构）
    KNOWLEDGE = "knowledge"    # 知识节点（包含具体内容）
    CONCEPT = "concept"        # 概念节点（重要概念定义）
    EXAMPLE = "example"        # 示例节点（具体例子）
    EXERCISE = "exercise"      # 练习节点（习题）


@dataclass
class KnowledgeNode:
    """
    知识节点数据模型
    
    支持树状结构的知识点组织，每个节点可以包含：
    - 基本信息：标题、内容、类型
    - 层次关系：父节点、子节点
    - 元数据：创建时间、更新时间、标签等
    """
    
    # 基本信息
    id: Optional[str] = None
    kb_id: Optional[str] = None  # 所属知识库ID
    title: str = ""
    content: str = ""
    node_type: NodeType = NodeType.KNOWLEDGE
    
    # 层次关系
    parent_id: Optional[str] = None
    level: int = 1  # 层级，从1开始
    order_index: int = 0  # 在同级中的排序
    
    # 元数据
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    
    # 向量嵌入
    embedding: Optional[List[float]] = None  # 文本向量嵌入
    
    # 关联信息
    children_ids: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        """初始化后处理"""
        if self.created_at is None:
            self.created_at = datetime.now()
        if self.updated_at is None:
            self.updated_at = datetime.now()
    
    def add_child(self, child_id: str):
        """添加子节点ID"""
        if child_id not in self.children_ids:
            self.children_ids.append(child_id)
            self.updated_at = datetime.now()
    
    def remove_child(self, child_id: str):
        """移除子节点ID"""
        if child_id in self.children_ids:
            self.children_ids.remove(child_id)
            self.updated_at = datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'id': self.id,
            'kb_id': self.kb_id,
            'title': self.title,
            'content': self.content,
            'node_type': self.node_type.value,
            'parent_id': self.parent_id,
            'level': self.level,
            'order_index': self.order_index,
            'tags': self.tags,
            'metadata': self.metadata,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
            'embedding': self.embedding,
            'children_ids': self.children_ids
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'KnowledgeNode':
        """从字典创建实例"""
        node = cls()
        node.id = data.get('id')
        node.kb_id = data.get('kb_id')
        node.title = data.get('title', '')
        node.content = data.get('content', '')
        node.node_type = NodeType(data.get('node_type', NodeType.KNOWLEDGE.value))
        node.parent_id = data.get('parent_id')
        node.level = data.get('level', 1)
        node.order_index = data.get('order_index', 0)
        node.tags = data.get('tags', [])
        node.metadata = data.get('metadata', {})
        node.embedding = data.get('embedding')
        
        # 处理时间字段
        if data.get('created_at'):
            node.created_at = datetime.fromisoformat(data['created_at'])
        if data.get('updated_at'):
            node.updated_at = datetime.fromisoformat(data['updated_at'])
            
        node.children_ids = data.get('children_ids', [])
        return node


@dataclass
class KnowledgeBase:
    """
    知识库数据模型
    
    管理整个知识库的元信息和配置
    """
    
    id: Optional[str] = None
    name: str = ""
    description: str = ""
    version: str = "1.0.0"
    
    # 配置信息
    max_level: int = 5  # 最大层级深度
    auto_generate_id: bool = True  # 是否自动生成节点ID
    
    # 统计信息
    total_nodes: int = 0
    root_nodes_count: int = 0
    
    # 元数据
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """初始化后处理"""
        if self.created_at is None:
            self.created_at = datetime.now()
        if self.updated_at is None:
            self.updated_at = datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'id': self.id,
            'name': self.name,
            'description': self.description,
            'version': self.version,
            'max_level': self.max_level,
            'auto_generate_id': self.auto_generate_id,
            'total_nodes': self.total_nodes,
            'root_nodes_count': self.root_nodes_count,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'KnowledgeBase':
        """从字典创建实例"""
        kb = cls()
        kb.id = data.get('id')
        kb.name = data.get('name', '')
        kb.description = data.get('description', '')
        kb.version = data.get('version', '1.0.0')
        kb.max_level = data.get('max_level', 5)
        kb.auto_generate_id = data.get('auto_generate_id', True)
        kb.total_nodes = data.get('total_nodes', 0)
        kb.root_nodes_count = data.get('root_nodes_count', 0)
        kb.metadata = data.get('metadata', {})
        
        # 处理时间字段
        if data.get('created_at'):
            kb.created_at = datetime.fromisoformat(data['created_at'])
        if data.get('updated_at'):
            kb.updated_at = datetime.fromisoformat(data['updated_at'])
            
        return kb


# 用于CSV导入的数据结构
@dataclass
class CSVKnowledgeRow:
    """CSV导入时的知识点行数据"""
    level_1: str = ""  # 一级知识点
    level_2: str = ""  # 二级知识点
    level_3: str = ""  # 三级知识点
    level_4: str = ""  # 四级知识点
    level_5: str = ""  # 五级知识点
    content: str = ""  # 知识点内容
    node_type: str = "knowledge"  # 节点类型
    tags: str = ""  # 标签（逗号分隔）
    metadata: str = ""  # 元数据（JSON格式）
    
    def get_hierarchy(self) -> List[str]:
        """获取层次结构列表，过滤空值"""
        levels = [self.level_1, self.level_2, self.level_3, self.level_4, self.level_5]
        return [level.strip() for level in levels if level.strip()]
    
    def get_tags_list(self) -> List[str]:
        """获取标签列表"""
        if not self.tags.strip():
            return []
        return [tag.strip() for tag in self.tags.split(',') if tag.strip()]
    
    def get_metadata_dict(self) -> Dict[str, Any]:
        """获取元数据字典"""
        if not self.metadata.strip():
            return {}
        try:
            import json
            return json.loads(self.metadata)
        except:
            return {'raw_metadata': self.metadata}