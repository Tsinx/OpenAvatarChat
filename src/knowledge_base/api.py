"""
知识库管理API接口

提供RESTful API接口用于知识库的管理操作，包括：
- 知识库的CRUD操作
- 知识节点的CRUD操作
- CSV批量导入/导出
- 树状结构查询
"""

from typing import Dict, Any, List, Optional
import json
import logging
from datetime import datetime
from pathlib import Path
import os
import dashscope
from http import HTTPStatus

from .manager import KnowledgeBaseManager
from .importer import CSVImporter
from .models import NodeType

logger = logging.getLogger(__name__)


class KnowledgeBaseAPI:
    """知识库API接口类"""
    
    def __init__(self, db_path: str = None):
        """
        初始化API
        
        Args:
            db_path: 数据库文件路径，默认为项目目录下的data/knowledge_base.db
        """
        self.manager = KnowledgeBaseManager(db_path)
        self.importer = CSVImporter(self.manager)
    
    def create_knowledge_base(self, name: str, description: str = "", 
                            metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        创建知识库
        
        Args:
            name: 知识库名称
            description: 知识库描述
            metadata: 元数据
            
        Returns:
            API响应
        """
        try:
            # 将metadata作为kwargs传递
            kwargs = {}
            if metadata:
                kwargs['metadata'] = metadata
            
            kb_id = self.manager.create_knowledge_base(name, description, **kwargs)
            
            if kb_id:
                kb = self.manager.get_knowledge_base(kb_id)
                return {
                    "success": True,
                    "message": "知识库创建成功",
                    "data": {
                        "id": kb_id,
                        "name": kb.name,
                        "description": kb.description,
                        "created_at": kb.created_at.isoformat(),
                        "metadata": kb.metadata
                    }
                }
            else:
                return {
                    "success": False,
                    "message": "知识库创建失败",
                    "error": "未知错误"
                }
                
        except Exception as e:
            logger.error(f"创建知识库失败: {str(e)}")
            return {
                "success": False,
                "message": "知识库创建失败",
                "error": str(e)
            }
    
    def get_knowledge_base(self, kb_id: str) -> Dict[str, Any]:
        """
        获取知识库信息
        
        Args:
            kb_id: 知识库ID
            
        Returns:
            API响应
        """
        try:
            kb = self.manager.get_knowledge_base(kb_id)
            
            if kb:
                # 获取统计信息
                stats = self.manager.get_statistics(kb_id)
                
                return {
                    "success": True,
                    "data": {
                        "id": kb.id,
                        "name": kb.name,
                        "description": kb.description,
                        "created_at": kb.created_at.isoformat(),
                        "updated_at": kb.updated_at.isoformat(),
                        "metadata": kb.metadata,
                        "statistics": stats
                    }
                }
            else:
                return {
                    "success": False,
                    "message": "知识库不存在",
                    "error": f"未找到ID为 {kb_id} 的知识库"
                }
                
        except Exception as e:
            logger.error(f"获取知识库失败: {str(e)}")
            return {
                "success": False,
                "message": "获取知识库失败",
                "error": str(e)
            }
    
    def list_knowledge_bases(self) -> Dict[str, Any]:
        """
        获取知识库列表
        
        Returns:
            API响应
        """
        try:
            knowledge_bases = self.manager.list_knowledge_bases()
            
            kb_list = []
            for kb in knowledge_bases:
                stats = self.manager.get_statistics(kb.id)
                kb_list.append({
                    "id": kb.id,
                    "name": kb.name,
                    "description": kb.description,
                    "created_at": kb.created_at.isoformat(),
                    "updated_at": kb.updated_at.isoformat(),
                    "node_count": stats.get("total_nodes", 0),
                    "max_depth": stats.get("max_depth", 0)
                })
            
            return {
                "success": True,
                "data": {
                    "knowledge_bases": kb_list,
                    "total": len(kb_list)
                }
            }
            
        except Exception as e:
            logger.error(f"获取知识库列表失败: {str(e)}")
            return {
                "success": False,
                "message": "获取知识库列表失败",
                "error": str(e)
            }
    
    def update_knowledge_base(self, kb_id: str, name: Optional[str] = None,
                            description: Optional[str] = None,
                            metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        更新知识库
        
        Args:
            kb_id: 知识库ID
            name: 新名称
            description: 新描述
            metadata: 新元数据
            
        Returns:
            API响应
        """
        try:
            # 构建更新参数
            updates = {}
            if name is not None:
                updates['name'] = name
            if description is not None:
                updates['description'] = description
            if metadata is not None:
                updates['metadata'] = metadata
            
            success = self.manager.update_knowledge_base(kb_id, **updates)
            
            if success:
                kb = self.manager.get_knowledge_base(kb_id)
                return {
                    "success": True,
                    "message": "知识库更新成功",
                    "data": {
                        "id": kb.id,
                        "name": kb.name,
                        "description": kb.description,
                        "updated_at": kb.updated_at.isoformat(),
                        "metadata": kb.metadata
                    }
                }
            else:
                return {
                    "success": False,
                    "message": "知识库更新失败",
                    "error": "未知错误"
                }
                
        except Exception as e:
            logger.error(f"更新知识库失败: {str(e)}")
            return {
                "success": False,
                "message": "知识库更新失败",
                "error": str(e)
            }
    
    def delete_knowledge_base(self, kb_id: str) -> Dict[str, Any]:
        """
        删除知识库
        
        Args:
            kb_id: 知识库ID
            
        Returns:
            API响应
        """
        try:
            success = self.manager.delete_knowledge_base(kb_id)
            
            if success:
                return {
                    "success": True,
                    "message": "知识库删除成功"
                }
            else:
                return {
                    "success": False,
                    "message": "知识库删除失败",
                    "error": "知识库不存在或删除失败"
                }
                
        except Exception as e:
            logger.error(f"删除知识库失败: {str(e)}")
            return {
                "success": False,
                "message": "知识库删除失败",
                "error": str(e)
            }
    
    def create_node(self, kb_id: str, title: str, content: str = "",
                   parent_id: Optional[str] = None, parent_title: Optional[str] = None,
                   node_type: str = "knowledge",
                   tags: Optional[List[str]] = None,
                   metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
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
            
        Returns:
            API响应
        """
        try:
            # 验证节点类型
            try:
                node_type_enum = NodeType(node_type)
            except ValueError:
                return {
                    "success": False,
                    "message": "无效的节点类型",
                    "error": f"节点类型必须是: {[t.value for t in NodeType]}"
                }
            
            node_id = self.manager.create_node(
                kb_id=kb_id,
                title=title,
                content=content,
                parent_id=parent_id,
                parent_title=parent_title,
                node_type=node_type_enum,
                tags=tags or [],
                metadata=metadata or {}
            )
            
            if node_id:
                node = self.manager.get_node(node_id)
                return {
                    "success": True,
                    "message": "知识节点创建成功",
                    "data": {
                        "id": node_id,
                        "title": node.title,
                        "content": node.content,
                        "parent_id": node.parent_id,
                        "node_type": node.node_type.value,
                        "level": node.level,
                        "created_at": node.created_at.isoformat(),
                        "tags": node.tags,
                        "metadata": node.metadata
                    }
                }
            else:
                return {
                    "success": False,
                    "message": "知识节点创建失败",
                    "error": "未知错误"
                }
                
        except Exception as e:
            logger.error(f"创建知识节点失败: {str(e)}")
            return {
                "success": False,
                "message": "知识节点创建失败",
                "error": str(e)
            }
    
    def get_node(self, node_id: str) -> Dict[str, Any]:
        """
        获取知识节点
        
        Args:
            node_id: 节点ID
            
        Returns:
            API响应
        """
        try:
            node = self.manager.get_node(node_id)
            
            if node:
                return {
                    "success": True,
                    "data": {
                        "id": node.id,
                        "kb_id": node.kb_id,
                        "title": node.title,
                        "content": node.content,
                        "parent_id": node.parent_id,
                        "node_type": node.node_type.value,
                        "level": node.level,
                        "order_index": node.order_index,
                        "created_at": node.created_at.isoformat(),
                        "updated_at": node.updated_at.isoformat(),
                        "tags": node.tags,
                        "metadata": node.metadata
                    }
                }
            else:
                return {
                    "success": False,
                    "message": "知识节点不存在",
                    "error": f"未找到ID为 {node_id} 的节点"
                }
                
        except Exception as e:
            logger.error(f"获取知识节点失败: {str(e)}")
            return {
                "success": False,
                "message": "获取知识节点失败",
                "error": str(e)
            }
    
    def get_tree_structure(self, kb_id: str, parent_id: Optional[str] = None,
                          max_depth: Optional[int] = None) -> Dict[str, Any]:
        """
        获取树状结构
        
        Args:
            kb_id: 知识库ID
            parent_id: 父节点ID（None表示从根开始）
            max_depth: 最大深度
            
        Returns:
            API响应
        """
        try:
            tree = self.manager.get_tree_structure(kb_id, max_depth)
            
            return {
                "success": True,
                "data": {
                    "tree": tree,
                    "kb_id": kb_id,
                    "parent_id": parent_id,
                    "max_depth": max_depth
                }
            }
            
        except Exception as e:
            logger.error(f"获取树状结构失败: {str(e)}")
            return {
                "success": False,
                "message": "获取树状结构失败",
                "error": str(e)
            }
    
    def search_nodes(self, kb_id: str, query: str, node_type: Optional[str] = None,
                    tags: Optional[List[str]] = None, limit: int = 50) -> Dict[str, Any]:
        """
        搜索知识节点
        
        Args:
            kb_id: 知识库ID
            query: 搜索关键词
            node_type: 节点类型过滤
            tags: 标签过滤
            limit: 结果限制
            
        Returns:
            API响应
        """
        try:
            # 验证节点类型
            node_type_enum = None
            if node_type:
                try:
                    node_type_enum = NodeType(node_type)
                except ValueError:
                    return {
                        "success": False,
                        "message": "无效的节点类型",
                        "error": f"节点类型必须是: {[t.value for t in NodeType]}"
                    }
            
            nodes = self.manager.search_nodes(kb_id, query, node_type_enum)
            
            result_nodes = []
            for node in nodes:
                result_nodes.append({
                    "id": node.id,
                    "title": node.title,
                    "content": node.content[:200] + "..." if len(node.content) > 200 else node.content,
                    "node_type": node.node_type.value,
                    "level": node.level,
                    "tags": node.tags,
                    "created_at": node.created_at.isoformat()
                })
            
            return {
                "success": True,
                "data": {
                    "nodes": result_nodes,
                    "total": len(result_nodes),
                    "query": query,
                    "filters": {
                        "node_type": node_type,
                        "tags": tags
                    }
                }
            }
            
        except Exception as e:
            logger.error(f"搜索知识节点失败: {str(e)}")
            return {
                "success": False,
                "message": "搜索知识节点失败",
                "error": str(e)
            }
    
    def import_csv(self, kb_id: str, csv_file_path: str, encoding: str = "utf-8",
                  skip_duplicates: bool = True, dry_run: bool = False) -> Dict[str, Any]:
        """
        从CSV导入知识点
        
        Args:
            kb_id: 知识库ID
            csv_file_path: CSV文件路径
            encoding: 文件编码
            skip_duplicates: 是否跳过重复项
            dry_run: 是否只预览不实际导入
            
        Returns:
            API响应
        """
        try:
            # 验证文件存在
            if not Path(csv_file_path).exists():
                return {
                    "success": False,
                    "message": "CSV文件不存在",
                    "error": f"文件路径: {csv_file_path}"
                }
            
            result = self.importer.import_from_csv(
                kb_id=kb_id,
                csv_file_path=csv_file_path,
                encoding=encoding,
                skip_duplicates=skip_duplicates,
                dry_run=dry_run
            )
            
            if dry_run:
                return {
                    "success": True,
                    "message": "CSV导入预览完成",
                    "data": result
                }
            else:
                return {
                    "success": result.get("success", False),
                    "message": "CSV导入完成" if result.get("success") else "CSV导入失败",
                    "data": result
                }
                
        except Exception as e:
            logger.error(f"CSV导入失败: {str(e)}")
            return {
                "success": False,
                "message": "CSV导入失败",
                "error": str(e)
            }
    
    def export_csv(self, kb_id: str, output_path: str, max_levels: int = 5,
                  encoding: str = "utf-8") -> Dict[str, Any]:
        """
        导出知识库到CSV
        
        Args:
            kb_id: 知识库ID
            output_path: 输出文件路径
            max_levels: 最大层级数
            encoding: 文件编码
            
        Returns:
            API响应
        """
        try:
            success = self.importer.export_to_csv(
                kb_id=kb_id,
                output_path=output_path,
                max_levels=max_levels,
                encoding=encoding
            )
            
            if success:
                return {
                    "success": True,
                    "message": "CSV导出成功",
                    "data": {
                        "output_path": output_path,
                        "max_levels": max_levels,
                        "encoding": encoding
                    }
                }
            else:
                return {
                    "success": False,
                    "message": "CSV导出失败",
                    "error": "导出过程中发生错误"
                }
                
        except Exception as e:
            logger.error(f"CSV导出失败: {str(e)}")
            return {
                "success": False,
                "message": "CSV导出失败",
                "error": str(e)
            }
    
    def get_node_path(self, node_id: str) -> Dict[str, Any]:
        """
        获取节点路径
        
        Args:
            node_id: 节点ID
            
        Returns:
            API响应
        """
        try:
            path_nodes = self.manager.get_node_path(node_id)
            
            if path_nodes:
                # 将节点对象转换为标题列表
                path = [node.title for node in path_nodes]
                
                return {
                    "success": True,
                    "data": {
                        "node_id": node_id,
                        "path": path,
                        "depth": len(path)
                    }
                }
            else:
                return {
                    "success": False,
                    "message": "节点不存在",
                    "error": f"未找到ID为 {node_id} 的节点"
                }
                
        except Exception as e:
            logger.error(f"获取节点路径失败: {str(e)}")
            return {
                "success": False,
                "message": "获取节点路径失败",
                "error": str(e)
            }
    
    def move_node(self, node_id: str, new_parent_id: Optional[str],
                 new_order_index: Optional[int] = None) -> Dict[str, Any]:
        """
        移动节点
        
        Args:
            node_id: 节点ID
            new_parent_id: 新父节点ID
            new_order_index: 新排序索引
            
        Returns:
            API响应
        """
        try:
            # 获取节点信息以确定kb_id
            node = self.manager.get_node(node_id)
            if not node:
                return {
                    "success": False,
                    "message": "节点不存在",
                    "error": f"未找到ID为 {node_id} 的节点"
                }
            
            success = self.manager.move_node(node_id, new_parent_id, node.kb_id)
            
            if success:
                node = self.manager.get_node(node_id)
                return {
                    "success": True,
                    "message": "节点移动成功",
                    "data": {
                        "id": node.id,
                        "title": node.title,
                        "parent_id": node.parent_id,
                        "level": node.level,
                        "order_index": node.order_index,
                        "updated_at": node.updated_at.isoformat()
                    }
                }
            else:
                return {
                    "success": False,
                    "message": "节点移动失败",
                    "error": "移动操作失败"
                }
                
        except Exception as e:
            logger.error(f"移动节点失败: {str(e)}")
            return {
                "success": False,
                "message": "移动节点失败",
                "error": str(e)
            }
    
    def close(self):
        """关闭数据库连接"""
        if hasattr(self, 'manager') and hasattr(self.manager, 'db') and hasattr(self.manager.db, 'close'):
            self.manager.db.close()
    
    # ==================== Embedding 管理功能 ====================
    
    def generate_node_embedding(self, node_id: str) -> Dict[str, Any]:
        """
        为指定节点生成embedding向量
        
        Args:
            node_id: 节点ID
            
        Returns:
            API响应
        """
        try:
            # 检查节点是否存在
            node = self.manager.get_node(node_id)
            if not node:
                return {
                    "success": False,
                    "message": "节点不存在",
                    "error": f"节点 {node_id} 不存在"
                }
            
            # 获取API密钥
            import os
            api_key = os.getenv("DASHSCOPE_API_KEY")
            if not api_key:
                return {
                    "success": False,
                    "message": "未配置API密钥",
                    "error": "请设置DASHSCOPE_API_KEY环境变量"
                }
            
            # 生成embedding
            success = self.manager.generate_node_embedding(node_id, api_key)
            
            if success:
                return {
                    "success": True,
                    "message": f"节点 '{node.title}' embedding生成成功",
                    "data": {
                        "node_id": node_id,
                        "node_title": node.title
                    }
                }
            else:
                return {
                    "success": False,
                    "message": f"节点 '{node.title}' embedding生成失败",
                    "error": "生成过程中发生错误"
                }
                
        except Exception as e:
            logger.error(f"生成节点embedding失败: {str(e)}")
            return {
                "success": False,
                "message": "生成节点embedding失败",
                "error": str(e)
            }
    
    def batch_generate_embeddings(self, kb_id: str, force_regenerate: bool = False) -> Dict[str, Any]:
        """
        批量生成知识库中所有节点的embedding向量
        
        Args:
            kb_id: 知识库ID
            force_regenerate: 是否强制重新生成（默认只处理没有embedding的节点）
            
        Returns:
            API响应
        """
        try:
            # 检查知识库是否存在
            kb = self.manager.get_knowledge_base(kb_id)
            if not kb:
                return {
                    "success": False,
                    "message": "知识库不存在",
                    "error": f"知识库 {kb_id} 不存在"
                }
            
            # 获取API密钥
            import os
            api_key = os.getenv("DASHSCOPE_API_KEY")
            if not api_key:
                return {
                    "success": False,
                    "message": "未配置API密钥",
                    "error": "请设置DASHSCOPE_API_KEY环境变量"
                }
            
            # 执行批量生成
            result = self.manager.batch_generate_embeddings(
                kb_id=kb_id, 
                api_key=api_key, 
                full_rebuild=force_regenerate
            )
            
            if not result.get("success", True):
                return {
                    "success": False,
                    "message": "批量生成embedding失败",
                    "error": result.get("error", "未知错误")
                }
            
            return {
                "success": True,
                "message": "批量生成embedding完成",
                "data": {
                    "knowledge_base_id": kb_id,
                    "total_processed": result["processed_nodes"],
                    "successful": result["success_count"],
                    "failed": result["failed_count"],
                    "skipped": result["skipped_count"],
                    "force_regenerate": force_regenerate
                }
            }
            
        except Exception as e:
            logger.error(f"批量生成embedding失败: {str(e)}")
            return {
                "success": False,
                "message": "批量生成embedding失败",
                "error": str(e)
            }
    
    def get_embedding_statistics(self, kb_id: str) -> Dict[str, Any]:
        """
        获取知识库的embedding统计信息
        
        Args:
            kb_id: 知识库ID
            
        Returns:
            API响应
        """
        try:
            # 检查知识库是否存在
            kb = self.manager.get_knowledge_base(kb_id)
            if not kb:
                return {
                    "success": False,
                    "message": "知识库不存在",
                    "error": f"知识库 {kb_id} 不存在"
                }
            
            # 获取统计信息
            result = self.manager.get_embedding_statistics(kb_id)
            
            if not result.get("success", True):
                return {
                    "success": False,
                    "message": "获取embedding统计信息失败",
                    "error": result.get("error", "未知错误")
                }
            
            return {
                "success": True,
                "message": "获取embedding统计信息成功",
                "data": {
                    "knowledge_base_id": kb_id,
                    "knowledge_base_name": kb.name,
                    "statistics": {
                        "total_nodes": result["total_nodes"],
                        "nodes_with_embedding": result["has_embedding"],
                        "nodes_without_embedding": result["no_embedding"],
                        "embedding_coverage": result["embedding_coverage"],
                        "embedding_dimensions": result["embedding_dimensions"]
                    }
                }
            }
            
        except Exception as e:
            logger.error(f"获取embedding统计信息失败: {str(e)}")
            return {
                "success": False,
                "message": "获取embedding统计信息失败",
                "error": str(e)
            }
    
    def encode_text_embedding(self, text: str) -> Dict[str, Any]:
        """
        对文本进行embedding编码
        
        Args:
            text: 要编码的文本
            
        Returns:
            API响应
        """
        try:
            # 获取API密钥
            import os
            api_key = os.getenv("DASHSCOPE_API_KEY")
            if not api_key:
                return {
                    "success": False,
                    "message": "未配置API密钥",
                    "error": "请设置DASHSCOPE_API_KEY环境变量"
                }
            
            embedding = self.manager.encode_text_embedding(text, api_key)
            
            if embedding is not None:
                return {
                    "success": True,
                    "message": "文本embedding编码成功",
                    "data": {
                        "text": text[:100] + "..." if len(text) > 100 else text,  # 只显示前100个字符
                        "embedding_dimension": len(embedding),
                        "embedding": embedding.tolist() if hasattr(embedding, 'tolist') else list(embedding)  # 转换为列表格式
                    }
                }
            else:
                return {
                    "success": False,
                    "message": "文本embedding编码失败",
                    "error": "编码返回空值"
                }
                
        except Exception as e:
            logger.error(f"文本embedding编码失败: {str(e)}")
            return {
                    "success": False,
                    "message": "文本embedding编码失败",
                    "error": str(e)
                }
    
    def semantic_search_by_text(self, kb_id: str, query_text: str,
                               similarity_threshold: float = 0.7, top_k: int = 10,
                               include_children: bool = True, use_rerank: bool = True) -> Dict[str, Any]:
        """
        基于文本的语义检索API接口（推荐使用）
        
        Args:
            kb_id: 知识库ID
            query_text: 查询文本
            similarity_threshold: 相似度阈值，默认0.7
            top_k: 返回前k个结果，默认10
            include_children: 是否包含子节点内容，默认True
            use_rerank: 是否使用重排功能，默认True
            
        Returns:
            包含检索结果的字典
        """
        try:
            from loguru import logger
            
            logger.debug(f"🔍 开始语义检索 - 知识库ID: {kb_id}, 查询文本: '{query_text}', 阈值: {similarity_threshold}, top_k: {top_k}")
            
            # 参数验证
            if not kb_id:
                logger.error("❌ 知识库ID不能为空")
                return {
                    "success": False,
                    "message": "知识库ID不能为空",
                    "error": "kb_id is required"
                }
            
            if not query_text or not query_text.strip():
                logger.error("❌ 查询文本不能为空")
                return {
                    "success": False,
                    "message": "查询文本不能为空",
                    "error": "query_text is required"
                }
            
            if not (0 <= similarity_threshold <= 1):
                logger.error(f"❌ 相似度阈值错误: {similarity_threshold}")
                return {
                    "success": False,
                    "message": "相似度阈值必须在0-1之间",
                    "error": "similarity_threshold must be between 0 and 1"
                }
            
            if top_k <= 0:
                logger.error(f"❌ top_k参数错误: {top_k}")
                return {
                    "success": False,
                    "message": "top_k必须大于0",
                    "error": "top_k must be greater than 0"
                }
            
            # 首先为查询文本生成embedding
            logger.debug(f"📝 开始生成查询文本的embedding: '{query_text.strip()}'")
            embedding_result = self.encode_text_embedding(query_text.strip())
            
            if not embedding_result["success"]:
                logger.error(f"❌ 查询文本embedding生成失败: {embedding_result['message']}")
                return {
                    "success": False,
                    "message": f"查询文本embedding生成失败: {embedding_result['message']}",
                    "error": embedding_result.get("error", "embedding generation failed")
                }
            
            query_embedding = embedding_result["data"]["embedding"]
            logger.debug(f"✅ 查询embedding生成成功，维度: {len(query_embedding)}")
            
            # 如果启用重排，先获取更多候选结果并降低阈值
            if use_rerank:
                search_top_k = top_k * 3  # 重排时获取3倍候选结果
                # 重排时降低相似度阈值以获得更多候选结果
                search_threshold = max(0.2, similarity_threshold - 0.2)  # 降低0.2，但不低于0.2
                logger.debug(f"🔄 启用重排模式 - 候选数量: {search_top_k}, 搜索阈值: {search_threshold}")
            else:
                search_top_k = top_k
                search_threshold = similarity_threshold
                logger.debug(f"🎯 直接检索模式 - 数量: {search_top_k}, 阈值: {search_threshold}")
            
            # 调用原有的语义检索方法
            logger.debug(f"🔍 调用语义检索方法...")
            search_result = self.semantic_search(
                kb_id=kb_id,
                query_embedding=query_embedding,
                similarity_threshold=search_threshold,
                top_k=search_top_k,
                include_children=include_children
            )
            
            if not search_result["success"]:
                logger.error(f"❌ 语义检索失败: {search_result.get('message', '未知错误')}")
                return search_result
            
            results = search_result["data"]["results"]
            logger.debug(f"📊 语义检索完成，找到 {len(results)} 个候选结果")
            
            # 如果启用重排且有结果
            if use_rerank and results and len(results) > 1:
                logger.debug(f"🔄 开始对 {len(results)} 个检索结果进行重排")
                
                # 准备重排的文档列表
                documents = []
                result_mapping = {}  # 用于映射重排结果回原始结果
                
                for i, result in enumerate(results):
                    # 组合标题和内容作为文档
                    doc_text = f"{result['title']}\n{result['content']}"
                    documents.append(doc_text)
                    result_mapping[i] = result
                
                # 构建更好的重排查询
                enhanced_query = self._build_rerank_query(query_text.strip())
                logger.debug(f"📝 重排查询: '{enhanced_query}'")
                
                # 调用重排API
                rerank_result = self.text_rerank(
                    query=enhanced_query,
                    documents=documents,
                    top_n=min(top_k, len(documents))
                )
                
                if rerank_result["success"]:
                    rerank_results = rerank_result["data"]["results"]
                    logger.debug(f"✅ 重排成功，返回 {len(rerank_results)} 个结果")
                    
                    # 根据重排结果重新组织返回数据
                    reranked_final_results = []
                    for rerank_item in rerank_results:
                        original_index = rerank_item["index"]
                        original_result = result_mapping[original_index]
                        
                        # 添加重排分数
                        original_result["rerank_score"] = rerank_item["relevance_score"]
                        original_result["reranked"] = True
                        
                        reranked_final_results.append(original_result)
                    
                    # 更新结果
                    results = reranked_final_results
                    logger.info(f"重排完成，最终返回 {len(results)} 个结果")
                else:
                    logger.warning(f"重排失败，使用原始检索结果: {rerank_result['message']}")
                    # 重排失败时，截取原始结果到top_k
                    results = results[:top_k]
                    for result in results:
                        result["reranked"] = False
            else:
                # 不使用重排或结果太少，直接截取到top_k
                results = results[:top_k]
                for result in results:
                    result["reranked"] = False
            
            return {
                "success": True,
                "message": f"语义检索完成，找到{len(results)}个相似结果",
                "data": {
                    "kb_id": kb_id,
                    "query_params": {
                        "similarity_threshold": similarity_threshold,
                        "top_k": top_k,
                        "include_children": include_children,
                        "use_rerank": use_rerank
                    },
                    "total_results": len(results),
                    "results": results
                }
            }
            
        except Exception as e:
            logger.error(f"基于文本的语义检索失败: {str(e)}")
            return {
                "success": False,
                "message": "基于文本的语义检索失败",
                "error": str(e)
            }

    def semantic_search(self, kb_id: str, query_embedding: List[float], 
                       similarity_threshold: float = 0.7, top_k: int = 10,
                       include_children: bool = True) -> Dict[str, Any]:
        """
        语义检索API接口（基于embedding向量）
        
        Args:
            kb_id: 知识库ID
            query_embedding: 查询向量（2048维）
            similarity_threshold: 相似度阈值，默认0.7
            top_k: 返回前k个结果，默认10
            include_children: 是否包含子节点内容，默认True
            
        Returns:
            包含检索结果的字典
        """
        try:
            # 参数验证
            if not kb_id:
                return {
                    "success": False,
                    "message": "知识库ID不能为空",
                    "error": "kb_id is required"
                }
            
            if not query_embedding:
                return {
                    "success": False,
                    "message": "查询向量不能为空",
                    "error": "query_embedding is required"
                }
            
            if not isinstance(query_embedding, list):
                return {
                    "success": False,
                    "message": "查询向量必须是列表格式",
                    "error": "query_embedding must be a list"
                }
            
            if len(query_embedding) != 2048:
                return {
                    "success": False,
                    "message": f"查询向量维度错误，期望2048维，实际{len(query_embedding)}维",
                    "error": f"Expected 2048 dimensions, got {len(query_embedding)}"
                }
            
            if not (0 <= similarity_threshold <= 1):
                return {
                    "success": False,
                    "message": "相似度阈值必须在0-1之间",
                    "error": "similarity_threshold must be between 0 and 1"
                }
            
            if top_k <= 0:
                return {
                    "success": False,
                    "message": "top_k必须大于0",
                    "error": "top_k must be greater than 0"
                }
            
            # 调用manager的语义检索方法
            results = self.manager.semantic_search(
                kb_id=kb_id,
                query_embedding=query_embedding,
                similarity_threshold=similarity_threshold,
                top_k=top_k,
                include_children=include_children
            )
            
            return {
                "success": True,
                "message": f"语义检索完成，找到{len(results)}个相似结果",
                "data": {
                    "kb_id": kb_id,
                    "query_params": {
                        "similarity_threshold": similarity_threshold,
                        "top_k": top_k,
                        "include_children": include_children
                    },
                    "total_results": len(results),
                    "results": results
                }
            }
            
        except Exception as e:
            logger.error(f"语义检索失败: {str(e)}")
            return {
                "success": False,
                "message": "语义检索失败",
                "error": str(e)
            }

    def text_rerank(self, query: str, documents: List[str], top_n: int = 10) -> Dict[str, Any]:
        """
        使用DashScope的文本重排模型对文档进行重排
        
        Args:
            query: 查询文本
            documents: 待重排的文档列表
            top_n: 返回前N个结果，默认10
            
        Returns:
            包含重排结果的字典
        """
        try:
            # 检查API密钥
            api_key = os.getenv("DASHSCOPE_API_KEY")
            if not api_key:
                return {
                    "success": False,
                    "message": "未找到DASHSCOPE_API_KEY环境变量",
                    "error": "API key not found"
                }
            
            # 参数验证
            if not query or not query.strip():
                return {
                    "success": False,
                    "message": "查询文本不能为空",
                    "error": "query is required"
                }
            
            if not documents or len(documents) == 0:
                return {
                    "success": False,
                    "message": "文档列表不能为空",
                    "error": "documents list is required"
                }
            
            if top_n <= 0:
                return {
                    "success": False,
                    "message": "top_n必须大于0",
                    "error": "top_n must be greater than 0"
                }
            
            # 调用DashScope文本重排API
            logger.info(f"开始文本重排，查询: {query[:50]}..., 文档数量: {len(documents)}")
            
            resp = dashscope.TextReRank.call(
                api_key=api_key,
                model="gte-rerank-v2",
                query=query.strip(),
                documents=documents,
                top_n=min(top_n, len(documents)),  # 确保不超过文档数量
                return_documents=True
            )
            
            if resp.status_code == HTTPStatus.OK:
                results = resp.output.get("results", [])
                logger.info(f"文本重排成功，返回 {len(results)} 个结果")
                
                return {
                    "success": True,
                    "message": f"文本重排成功，返回 {len(results)} 个结果",
                    "data": {
                        "results": results,
                        "usage": resp.usage
                    }
                }
            else:
                error_msg = f"文本重排API调用失败: {resp.message}"
                logger.error(error_msg)
                return {
                    "success": False,
                    "message": error_msg,
                    "error": resp.code
                }
                
        except Exception as e:
            logger.error(f"文本重排失败: {str(e)}")
            return {
                "success": False,
                "message": "文本重排失败",
                "error": str(e)
            }
    
    def _build_rerank_query(self, original_query: str) -> str:
        """
        构建用于重排的增强查询
        
        Args:
            original_query: 原始查询文本
            
        Returns:
            增强后的查询文本
        """
        # 去除多余空格并转换为小写进行分析
        query_lower = original_query.strip().lower()
        
        # 根据查询类型构建不同的增强查询
        if any(keyword in query_lower for keyword in ['如何', '怎么', '怎样', '方法', '步骤']):
            # 操作类查询
            enhanced_query = f"请提供关于'{original_query}'的详细操作方法、步骤或解决方案"
        elif any(keyword in query_lower for keyword in ['什么是', '定义', '概念', '含义']):
            # 定义类查询
            enhanced_query = f"请解释'{original_query}'的定义、概念和相关说明"
        elif any(keyword in query_lower for keyword in ['为什么', '原因', '原理', '机制']):
            # 原理类查询
            enhanced_query = f"请说明'{original_query}'的原因、原理或工作机制"
        else:
            # 通用查询增强
            enhanced_query = f"用户查询：'{original_query}'。请提供最相关和准确的信息回答。"
        
        return enhanced_query