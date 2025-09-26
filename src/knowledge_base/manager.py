"""
知识库管理器

提供知识库的高级管理功能，包括：
- 知识库和节点的CRUD操作
- 树状结构的维护和验证
- 批量操作支持
- 业务逻辑封装
"""

import logging
import json
import requests
import numpy as np
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime

from .models import KnowledgeNode, KnowledgeBase, NodeType
from .database import KnowledgeBaseDB

logger = logging.getLogger(__name__)


class KnowledgeBaseManager:
    """知识库管理器"""
    
    def __init__(self, db_path: str = None):
        """
        初始化管理器
        
        Args:
            db_path: 数据库文件路径，默认为项目目录下的data/knowledge_base.db
        """
        self.db = KnowledgeBaseDB(db_path)
        logger.info(f"知识库管理器初始化完成，数据库路径: {self.db.db_path}")
    
    # ==================== 知识库管理 ====================
    
    def create_knowledge_base(self, name: str, description: str = "", **kwargs) -> str:
        """
        创建知识库
        
        Args:
            name: 知识库名称
            description: 知识库描述
            **kwargs: 其他配置参数
            
        Returns:
            知识库ID
        """
        kb = KnowledgeBase(
            name=name,
            description=description,
            **kwargs
        )
        
        kb_id = self.db.create_knowledge_base(kb)
        logger.info(f"创建知识库成功: {name} (ID: {kb_id})")
        return kb_id
    
    def get_knowledge_base(self, kb_id: str) -> Optional[KnowledgeBase]:
        """获取知识库信息"""
        return self.db.get_knowledge_base(kb_id)
    
    def list_knowledge_bases(self) -> List[KnowledgeBase]:
        """获取所有知识库列表"""
        return self.db.list_knowledge_bases()
    
    def update_knowledge_base(self, kb_id: str, **updates) -> bool:
        """
        更新知识库信息
        
        Args:
            kb_id: 知识库ID
            **updates: 要更新的字段
            
        Returns:
            是否更新成功
        """
        kb = self.db.get_knowledge_base(kb_id)
        if not kb:
            logger.error(f"知识库不存在: {kb_id}")
            return False
        
        # 更新字段
        for key, value in updates.items():
            if hasattr(kb, key):
                setattr(kb, key, value)
        
        success = self.db.update_knowledge_base(kb)
        if success:
            logger.info(f"更新知识库成功: {kb_id}")
        else:
            logger.error(f"更新知识库失败: {kb_id}")
        
        return success
    
    def delete_knowledge_base(self, kb_id: str) -> bool:
        """
        删除知识库
        
        Args:
            kb_id: 知识库ID
            
        Returns:
            是否删除成功
        """
        kb = self.db.get_knowledge_base(kb_id)
        if not kb:
            logger.error(f"知识库不存在: {kb_id}")
            return False
        
        success = self.db.delete_knowledge_base(kb_id)
        if success:
            logger.info(f"删除知识库成功: {kb.name} (ID: {kb_id})")
        else:
            logger.error(f"删除知识库失败: {kb_id}")
        
        return success
    
    # ==================== 知识节点管理 ====================
    
    def create_node(self, kb_id: str, title: str, content: str = "", 
                   parent_id: Optional[str] = None, parent_title: Optional[str] = None,
                   node_type: NodeType = NodeType.KNOWLEDGE,
                   tags: List[str] = None, metadata: Dict[str, Any] = None,
                   order_index: Optional[int] = None) -> Optional[str]:
        """
        创建知识节点
        
        Args:
            kb_id: 知识库ID
            title: 节点标题
            content: 节点内容
            parent_id: 父节点ID（优先使用）
            parent_title: 父节点标题（当parent_id为None时使用）
            node_type: 节点类型
            tags: 标签列表
            metadata: 元数据
            order_index: 排序索引
            
        Returns:
            节点ID或None（失败时）
        """
        # 验证知识库存在
        kb = self.db.get_knowledge_base(kb_id)
        if not kb:
            logger.error(f"知识库不存在: {kb_id}")
            return None
        
        # 如果没有提供parent_id但提供了parent_title，尝试通过title查找父节点
        if parent_id is None and parent_title:
            parent_node = self.db.find_node_by_title(parent_title, kb_id)
            if parent_node:
                parent_id = parent_node.id
                logger.info(f"通过标题找到父节点: {parent_title} -> {parent_id}")
            else:
                logger.warning(f"未找到标题为 '{parent_title}' 的父节点，将创建为根节点")
        
        # 计算层级
        level = 1
        if parent_id:
            parent = self.db.get_node(parent_id)
            if not parent:
                logger.error(f"父节点不存在: {parent_id}")
                return None
            level = parent.level + 1
            
            # 检查层级限制
            if level > kb.max_level:
                logger.error(f"超过最大层级限制 {kb.max_level}: {level}")
                return None
        
        # 计算排序索引
        if order_index is None:
            siblings = self.db.get_children(parent_id, kb_id)
            order_index = len(siblings)
        
        # 创建节点
        node = KnowledgeNode(
            kb_id=kb_id,  # 设置知识库ID
            title=title,
            content=content,
            node_type=node_type,
            parent_id=parent_id,
            level=level,
            order_index=order_index,
            tags=tags or [],
            metadata=metadata or {}
        )
        
        node_id = self.db.create_node(kb_id, node)
        logger.info(f"创建知识节点成功: {title} (ID: {node_id}, Level: {level})")
        return node_id
    
    def get_node(self, node_id: str) -> Optional[KnowledgeNode]:
        """获取知识节点"""
        return self.db.get_node(node_id)
    
    def get_children(self, parent_id: Optional[str], kb_id: str) -> List[KnowledgeNode]:
        """获取子节点列表"""
        return self.db.get_children(parent_id, kb_id)
    
    def get_root_nodes(self, kb_id: str) -> List[KnowledgeNode]:
        """获取根节点列表"""
        return self.db.get_children(None, kb_id)
    
    def update_node(self, node_id: str, **updates) -> bool:
        """
        更新知识节点
        
        Args:
            node_id: 节点ID
            **updates: 要更新的字段
            
        Returns:
            是否更新成功
        """
        node = self.db.get_node(node_id)
        if not node:
            logger.error(f"知识节点不存在: {node_id}")
            return False
        
        # 更新字段
        for key, value in updates.items():
            if hasattr(node, key):
                setattr(node, key, value)
        
        success = self.db.update_node(node)
        if success:
            logger.info(f"更新知识节点成功: {node.title} (ID: {node_id})")
        else:
            logger.error(f"更新知识节点失败: {node_id}")
        
        return success
    
    def delete_node(self, node_id: str, kb_id: str) -> bool:
        """
        删除知识节点
        
        Args:
            node_id: 节点ID
            kb_id: 知识库ID
            
        Returns:
            是否删除成功
        """
        node = self.db.get_node(node_id)
        if not node:
            logger.error(f"知识节点不存在: {node_id}")
            return False
        
        success = self.db.delete_node(node_id, kb_id)
        if success:
            logger.info(f"删除知识节点成功: {node.title} (ID: {node_id})")
        else:
            logger.error(f"删除知识节点失败: {node_id}")
        
        return success
    
    def move_node(self, node_id: str, new_parent_id: Optional[str], kb_id: str) -> bool:
        """
        移动节点到新的父节点下
        
        Args:
            node_id: 要移动的节点ID
            new_parent_id: 新父节点ID
            kb_id: 知识库ID
            
        Returns:
            是否移动成功
        """
        node = self.db.get_node(node_id)
        if not node:
            logger.error(f"知识节点不存在: {node_id}")
            return False
        
        # 验证新父节点
        new_level = 1
        if new_parent_id:
            new_parent = self.db.get_node(new_parent_id)
            if not new_parent:
                logger.error(f"新父节点不存在: {new_parent_id}")
                return False
            new_level = new_parent.level + 1
            
            # 检查是否会形成循环引用
            if self._would_create_cycle(node_id, new_parent_id):
                logger.error(f"移动会形成循环引用: {node_id} -> {new_parent_id}")
                return False
        
        # 验证层级限制
        kb = self.db.get_knowledge_base(kb_id)
        if kb and new_level > kb.max_level:
            logger.error(f"移动后会超过最大层级限制 {kb.max_level}: {new_level}")
            return False
        
        # 更新节点
        old_parent_id = node.parent_id
        node.parent_id = new_parent_id
        node.level = new_level
        
        # 重新计算排序索引
        siblings = self.db.get_children(new_parent_id, kb_id)
        node.order_index = len(siblings)
        
        success = self.db.update_node(node)
        if success:
            # 递归更新子节点的层级
            self._update_children_levels(node_id, new_level)
            logger.info(f"移动知识节点成功: {node.title} (ID: {node_id})")
        else:
            logger.error(f"移动知识节点失败: {node_id}")
        
        return success
    
    def reorder_nodes(self, parent_id: Optional[str], kb_id: str, node_ids: List[str]) -> bool:
        """
        重新排序同级节点
        
        Args:
            parent_id: 父节点ID
            kb_id: 知识库ID
            node_ids: 按新顺序排列的节点ID列表
            
        Returns:
            是否排序成功
        """
        try:
            for i, node_id in enumerate(node_ids):
                node = self.db.get_node(node_id)
                if node and node.parent_id == parent_id:
                    node.order_index = i
                    self.db.update_node(node)
            
            logger.info(f"重新排序节点成功: 父节点={parent_id}, 节点数={len(node_ids)}")
            return True
        except Exception as e:
            logger.error(f"重新排序节点失败: {str(e)}")
            return False
    
    # ==================== 查询和搜索 ====================
    
    def search_nodes(self, kb_id: str, query: str, node_type: Optional[NodeType] = None) -> List[KnowledgeNode]:
        """搜索知识节点"""
        return self.db.search_nodes(kb_id, query, node_type)
    
    def get_node_path(self, node_id: str) -> List[KnowledgeNode]:
        """获取节点的完整路径"""
        return self.db.get_node_path(node_id)
    
    def get_tree_structure(self, kb_id: str, max_depth: Optional[int] = None) -> List[Dict[str, Any]]:
        """获取知识库的完整树状结构"""
        return self.db.get_tree_structure(kb_id, max_depth)
    
    def get_statistics(self, kb_id: str) -> Dict[str, Any]:
        """
        获取知识库统计信息
        
        Args:
            kb_id: 知识库ID
            
        Returns:
            统计信息字典
        """
        kb = self.db.get_knowledge_base(kb_id)
        if not kb:
            return {}
        
        # 按类型统计节点数量
        type_counts = {}
        for node_type in NodeType:
            nodes = self.search_nodes(kb_id, "", node_type)
            type_counts[node_type.value] = len(nodes)
        
        # 按层级统计节点数量
        level_counts = {}
        for level in range(1, kb.max_level + 1):
            # 这里需要添加按层级查询的方法，暂时用搜索代替
            level_counts[f"level_{level}"] = 0
        
        return {
            "knowledge_base": kb.to_dict(),
            "node_type_counts": type_counts,
            "level_counts": level_counts,
            "total_nodes": kb.total_nodes,
            "root_nodes_count": kb.root_nodes_count
        }
    
    # ==================== 辅助方法 ====================
    
    def _would_create_cycle(self, node_id: str, new_parent_id: str) -> bool:
        """
        检查移动节点是否会创建循环引用
        
        Args:
            node_id: 要移动的节点ID
            new_parent_id: 新父节点ID
            
        Returns:
            是否会创建循环引用
        """
        current_id = new_parent_id
        while current_id:
            if current_id == node_id:
                return True
            
            parent = self.db.get_node(current_id)
            if not parent:
                break
            current_id = parent.parent_id
        
        return False
    
    def _update_children_levels(self, parent_id: str, parent_level: int):
        """
        递归更新子节点的层级
        
        Args:
            parent_id: 父节点ID
            parent_level: 父节点层级
        """
        children = self.db.get_children(parent_id, "")  # kb_id在这里不重要，因为我们已经有了parent_id
        
        for child in children:
            child.level = parent_level + 1
            self.db.update_node(child)
            
            # 递归更新子节点的子节点
            if child.children_ids:
                self._update_children_levels(child.id, child.level)
    
    def validate_tree_structure(self, kb_id: str) -> List[str]:
        """
        验证知识库树状结构的完整性
        
        Args:
            kb_id: 知识库ID
            
        Returns:
            发现的问题列表
        """
        issues = []
        kb = self.db.get_knowledge_base(kb_id)
        if not kb:
            issues.append(f"知识库不存在: {kb_id}")
            return issues
        
        # 获取所有节点
        all_nodes = self.search_nodes(kb_id, "")
        
        for node in all_nodes:
            # 检查父节点引用
            if node.parent_id:
                parent = self.db.get_node(node.parent_id)
                if not parent:
                    issues.append(f"节点 {node.id} 的父节点不存在: {node.parent_id}")
                elif node.level != parent.level + 1:
                    issues.append(f"节点 {node.id} 的层级不正确: 期望 {parent.level + 1}, 实际 {node.level}")
            
            # 检查层级限制
            if node.level > kb.max_level:
                issues.append(f"节点 {node.id} 超过最大层级限制: {node.level} > {kb.max_level}")
            
            # 检查子节点引用
            for child_id in node.children_ids:
                child = self.db.get_node(child_id)
                if not child:
                    issues.append(f"节点 {node.id} 的子节点不存在: {child_id}")
                elif child.parent_id != node.id:
                    issues.append(f"子节点 {child_id} 的父节点引用不正确")
        
        return issues

    def generate_markdown_text(self, node_id: str, max_depth: int = 3) -> str:
        """
        生成节点的markdown文本，支持深度优先遍历子节点
        
        Args:
            node_id: 节点ID
            max_depth: 最大遍历深度，默认3级
            
        Returns:
            生成的markdown文本
        """
        node = self.get_node(node_id)
        if not node:
            return ""
        
        def _build_markdown(current_node: KnowledgeNode, current_depth: int = 0) -> str:
            """递归构建markdown文本"""
            if current_depth > max_depth:
                return ""
            
            # 构建当前节点的markdown
            markdown_lines = []
            
            # 添加标题（根据深度确定标题级别）
            title_level = "#" * min(current_depth + 1, 6)  # 最多6级标题
            markdown_lines.append(f"{title_level} {current_node.title}")
            
            # 添加内容
            if current_node.content:
                markdown_lines.append("")  # 空行
                markdown_lines.append(current_node.content)
            
            # 递归处理子节点
            if current_depth < max_depth:
                children = self.get_children(current_node.id, current_node.kb_id)
                for child in children:
                    child_markdown = _build_markdown(child, current_depth + 1)
                    if child_markdown:
                        markdown_lines.append("")  # 空行分隔
                        markdown_lines.append(child_markdown)
            
            return "\n".join(markdown_lines)
        
        return _build_markdown(node)

    def encode_text_embedding(self, text: str, api_key: str, model: str = "text-embedding-v4", dimension: int = 2048) -> Optional[List[float]]:
        """
        使用阿里云百炼API生成文本的embedding向量
        
        Args:
            text: 要编码的文本
            api_key: 阿里云百炼API密钥
            model: 使用的模型名称，默认为text-embedding-v4
            dimension: 向量维度，默认为2048
            
        Returns:
            embedding向量列表或None（失败时）
        """
        if not text or not text.strip():
            logger.warning("文本为空，跳过embedding编码")
            return None
        
        url = "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": model,
            "input": {
                "texts": [text]
            },
            "parameters": {
                "text_type": "document",
                "dimension": dimension
            }
        }
        
        try:
            response = requests.post(url, headers=headers, json=data, timeout=30)
            response.raise_for_status()
            
            result = response.json()
            
            if result.get("output") and result["output"].get("embeddings"):
                embedding = result["output"]["embeddings"][0].get("embedding")
                if embedding:
                    logger.info(f"成功生成embedding，维度: {len(embedding)}")
                    return embedding
                else:
                    logger.error("API返回结果中没有embedding数据")
                    return None
            else:
                logger.error(f"API返回格式错误: {result}")
                return None
                
        except requests.exceptions.RequestException as e:
            logger.error(f"调用阿里云百炼API失败: {str(e)}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"解析API响应失败: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"生成embedding时发生未知错误: {str(e)}")
            return None

    def generate_node_embedding(self, node_id: str, api_key: str, model: str = "text-embedding-v4", dimension: int = 2048) -> bool:
        """
        为指定节点生成embedding向量
        
        Args:
            node_id: 节点ID
            api_key: 阿里云百炼API密钥
            model: 使用的模型，默认为text-embedding-v4
            dimension: 向量维度，默认为2048
            
        Returns:
            是否成功生成embedding
        """
        node = self.get_node(node_id)
        if not node:
            logger.error(f"节点不存在: {node_id}")
            return False
            
        # 生成markdown文本
        markdown_text = self.generate_markdown_text(node_id)
        if not markdown_text:
            logger.warning(f"节点 {node_id} 无法生成markdown文本")
            return False
            
        # 生成embedding
        embedding = self.encode_text_embedding(markdown_text, api_key, model, dimension)
        
        if embedding:
            # 更新节点的embedding
            success = self.update_node(node_id, embedding=embedding)
            if success:
                logger.info(f"成功为节点 {node.title} (ID: {node_id}) 生成embedding")
                return True
            else:
                logger.error(f"更新节点embedding失败: {node_id}")
                return False
        else:
            logger.error(f"为节点 {node_id} 生成embedding失败")
            return False

    def batch_generate_embeddings(self, kb_id: str, api_key: str, model: str = "text-embedding-v4", dimension: int = 2048,
                                 full_rebuild: bool = False, batch_size: int = 10) -> Dict[str, Any]:
        """
        批量为知识库中的节点生成embedding向量
        
        Args:
            kb_id: 知识库ID
            api_key: 阿里云百炼API密钥
            model: 使用的模型，默认为text-embedding-v4
            dimension: 向量维度，默认为2048
            full_rebuild: 是否全量重建（True）或增量更新（False）
            batch_size: 批处理大小，控制并发请求数量
            
        Returns:
            处理结果统计信息
        """
        kb = self.get_knowledge_base(kb_id)
        if not kb:
            logger.error(f"知识库不存在: {kb_id}")
            return {"success": False, "error": "知识库不存在"}
        
        # 获取所有节点
        all_nodes = self.search_nodes(kb_id, "")
        
        # 根据模式筛选需要处理的节点
        if full_rebuild:
            # 全量重建：处理所有节点
            nodes_to_process = all_nodes
            logger.info(f"开始全量重建embedding，共 {len(nodes_to_process)} 个节点")
        else:
            # 增量更新：只处理没有embedding的节点
            nodes_to_process = [node for node in all_nodes if not node.embedding]
            logger.info(f"开始增量更新embedding，共 {len(nodes_to_process)} 个节点需要处理")
        
        if not nodes_to_process:
            logger.info("没有需要处理的节点")
            return {
                "success": True,
                "total_nodes": len(all_nodes),
                "processed_nodes": 0,
                "success_count": 0,
                "failed_count": 0,
                "skipped_count": len(all_nodes)
            }
        
        # 批量处理统计
        success_count = 0
        failed_count = 0
        processed_count = 0
        
        # 分批处理节点
        for i in range(0, len(nodes_to_process), batch_size):
            batch_nodes = nodes_to_process[i:i + batch_size]
            logger.info(f"处理第 {i//batch_size + 1} 批，共 {len(batch_nodes)} 个节点")
            
            for node in batch_nodes:
                try:
                    success = self.generate_node_embedding(node.id, api_key, model, dimension)
                    if success:
                        success_count += 1
                        logger.debug(f"节点 {node.title} embedding生成成功")
                    else:
                        failed_count += 1
                        logger.warning(f"节点 {node.title} embedding生成失败")
                    
                    processed_count += 1
                    
                    # 简单的进度显示
                    if processed_count % 10 == 0:
                        logger.info(f"已处理 {processed_count}/{len(nodes_to_process)} 个节点")
                        
                except Exception as e:
                    failed_count += 1
                    processed_count += 1
                    logger.error(f"处理节点 {node.title} 时发生错误: {str(e)}")
        
        # 返回处理结果
        result = {
            "success": True,
            "knowledge_base_id": kb_id,
            "knowledge_base_name": kb.name,
            "mode": "full_rebuild" if full_rebuild else "incremental",
            "total_nodes": len(all_nodes),
            "processed_nodes": processed_count,
            "success_count": success_count,
            "failed_count": failed_count,
            "skipped_count": len(all_nodes) - len(nodes_to_process)
        }
        
        logger.info(f"批量embedding处理完成: 成功 {success_count}, 失败 {failed_count}, 跳过 {result['skipped_count']}")
        return result

    def get_embedding_statistics(self, kb_id: str) -> Dict[str, Any]:
        """
        获取知识库embedding统计信息
        
        Args:
            kb_id: 知识库ID
            
        Returns:
            embedding统计信息
        """
        kb = self.get_knowledge_base(kb_id)
        if not kb:
            return {"success": False, "error": "知识库不存在"}
        
        all_nodes = self.search_nodes(kb_id, "")
        
        # 统计embedding状态
        has_embedding_count = 0
        no_embedding_count = 0
        embedding_dimensions = set()
        
        for node in all_nodes:
            if node.embedding:
                has_embedding_count += 1
                embedding_dimensions.add(len(node.embedding))
            else:
                no_embedding_count += 1
        
        return {
            "success": True,
            "knowledge_base_id": kb_id,
            "knowledge_base_name": kb.name,
            "total_nodes": len(all_nodes),
            "has_embedding": has_embedding_count,
            "no_embedding": no_embedding_count,
            "embedding_coverage": has_embedding_count / len(all_nodes) if all_nodes else 0,
            "embedding_dimensions": list(embedding_dimensions)
        }
    
    def semantic_search(self, kb_id: str, query_embedding: List[float], 
                       similarity_threshold: float = 0.7, top_k: int = 10,
                       include_children: bool = True) -> List[Dict[str, Any]]:
        """
        语义检索功能，根据查询向量找到相似的知识节点
        
        Args:
            kb_id: 知识库ID
            query_embedding: 查询向量（2048维）
            similarity_threshold: 相似度阈值，默认0.7
            top_k: 返回前k个结果，默认10
            include_children: 是否包含子节点内容，默认True
            
        Returns:
            相似度排序的结果列表，每个结果包含title、content、similarity等信息
        """
        from loguru import logger
        
        logger.debug(f"🔍 Manager层语义检索 - 知识库ID: {kb_id}, 阈值: {similarity_threshold}, top_k: {top_k}")
        
        # 验证知识库是否存在
        kb = self.get_knowledge_base(kb_id)
        if not kb:
            logger.error(f"❌ 知识库不存在: {kb_id}")
            return []
        
        logger.debug(f"✅ 知识库存在: {kb.name}")
        
        # 验证查询向量维度
        if not query_embedding or len(query_embedding) != 2048:
            logger.error(f"❌ 查询向量维度错误，期望2048维，实际{len(query_embedding) if query_embedding else 0}维")
            return []
        
        logger.debug(f"✅ 查询向量维度正确: {len(query_embedding)}维")
        
        # 获取所有有embedding的节点
        all_nodes = self.db.get_nodes_by_kb_id(kb_id)
        logger.debug(f"📊 知识库中总节点数: {len(all_nodes)}")
        
        nodes_with_embedding = []
        
        for node in all_nodes:
            if node.embedding:
                try:
                    # 解析embedding数据
                    if isinstance(node.embedding, str):
                        embedding = json.loads(node.embedding)
                    else:
                        embedding = node.embedding
                    
                    if embedding and len(embedding) == 2048:
                        nodes_with_embedding.append((node, embedding))
                    else:
                        logger.warning(f"⚠️ 节点 {node.id} ({node.title}) 的embedding维度不正确: {len(embedding) if embedding else 0}")
                except (json.JSONDecodeError, TypeError) as e:
                    logger.warning(f"⚠️ 节点 {node.id} ({node.title}) 的embedding数据解析失败: {e}")
            else:
                logger.debug(f"📝 节点 {node.id} ({node.title}) 没有embedding数据")
        
        logger.debug(f"📊 有效embedding节点数: {len(nodes_with_embedding)}")
        
        if not nodes_with_embedding:
            logger.warning(f"⚠️ 知识库 {kb_id} 中没有找到有效的embedding数据")
            return []
        
        # 计算余弦相似度
        logger.debug(f"🧮 开始计算相似度...")
        query_vector = np.array(query_embedding)
        query_norm = np.linalg.norm(query_vector)
        
        if query_norm == 0:
            logger.error("❌ 查询向量的模长为0，无法计算相似度")
            return []
        
        logger.debug(f"✅ 查询向量模长: {query_norm:.6f}")
        
        similarities = []
        for i, (node, embedding) in enumerate(nodes_with_embedding):
            try:
                node_vector = np.array(embedding)
                node_norm = np.linalg.norm(node_vector)
                
                if node_norm == 0:
                    logger.warning(f"⚠️ 节点 {node.id} ({node.title}) 的向量模长为0，跳过")
                    continue
                
                # 计算余弦相似度
                cosine_similarity = np.dot(query_vector, node_vector) / (query_norm * node_norm)
                
                logger.debug(f"📊 节点 {i+1}/{len(nodes_with_embedding)}: '{node.title}' - 相似度: {cosine_similarity:.6f}")
                
                # 过滤低于阈值的结果
                if cosine_similarity >= similarity_threshold:
                    similarities.append((node, float(cosine_similarity)))
                    logger.debug(f"✅ 节点 '{node.title}' 通过阈值筛选 ({cosine_similarity:.6f} >= {similarity_threshold})")
                else:
                    logger.debug(f"❌ 节点 '{node.title}' 未通过阈值筛选 ({cosine_similarity:.6f} < {similarity_threshold})")
                    
            except Exception as e:
                logger.warning(f"⚠️ 计算节点 {node.id} ({node.title}) 相似度时出错: {e}")
                continue
        
        logger.debug(f"📊 通过阈值筛选的节点数: {len(similarities)}")
        
        # 按相似度降序排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # 取前k个结果
        top_results = similarities[:top_k]
        logger.debug(f"🎯 最终返回结果数: {len(top_results)}")
        
        # 构建返回结果
        results = []
        for node, similarity in top_results:
            try:
                logger.debug(f"📝 构建结果: '{node.title}' (相似度: {similarity:.6f})")
                
                # 获取内容
                if include_children:
                    # 检查是否有子节点
                    children = self.get_children(node.id, kb_id)
                    if children:
                        # 有子节点，使用generate_markdown_text获取完整内容
                        content = self.generate_markdown_text(node.id)
                        logger.debug(f"📖 节点 '{node.title}' 包含子节点，使用完整内容 ({len(content)} 字符)")
                    else:
                        # 没有子节点，直接使用节点内容
                        content = node.content or ""
                        logger.debug(f"📄 节点 '{node.title}' 无子节点，使用直接内容 ({len(content)} 字符)")
                else:
                    # 不包含子节点，直接使用节点内容
                    content = node.content or ""
                    logger.debug(f"📄 节点 '{node.title}' 不包含子节点内容 ({len(content)} 字符)")
                
                result = {
                    "node_id": node.id,
                    "title": node.title,
                    "content": content,
                    "similarity": similarity,
                    "node_type": node.node_type.value if node.node_type else "knowledge",
                    "tags": node.tags or [],
                    "has_children": len(self.get_children(node.id, kb_id)) > 0,
                    "created_at": node.created_at.isoformat() if node.created_at else None,
                    "updated_at": node.updated_at.isoformat() if node.updated_at else None
                }
                
                results.append(result)
                
            except Exception as e:
                logger.error(f"构建节点 {node.id} 结果时出错: {e}")
                continue
        
        logger.info(f"语义检索完成，共找到 {len(results)} 个相似结果")
        return results