"""
知识库CSV导入器

支持从CSV文件批量导入知识点，自动构建树状结构。
支持的CSV格式：
- level_1, level_2, level_3, level_4, level_5: 各级知识点标题
- content: 知识点内容
- node_type: 节点类型
- tags: 标签（逗号分隔）
- metadata: 元数据（JSON格式）
"""

import csv
import json
import logging
from typing import List, Dict, Any, Optional, Set, Tuple
from pathlib import Path

from .models import KnowledgeNode, NodeType, CSVKnowledgeRow
from .manager import KnowledgeBaseManager

logger = logging.getLogger(__name__)


class CSVImporter:
    """CSV导入器"""
    
    def __init__(self, manager: KnowledgeBaseManager):
        """
        初始化导入器
        
        Args:
            manager: 知识库管理器实例
        """
        self.manager = manager
        self.node_cache: Dict[str, str] = {}  # 路径 -> 节点ID的缓存
        
    def import_from_csv(self, kb_id: str, csv_file_path: str, 
                       encoding: str = 'utf-8', 
                       skip_duplicates: bool = True,
                       dry_run: bool = False) -> Dict[str, Any]:
        """
        从CSV文件导入知识点
        
        Args:
            kb_id: 知识库ID
            csv_file_path: CSV文件路径
            encoding: 文件编码
            skip_duplicates: 是否跳过重复的知识点
            dry_run: 是否只进行预览而不实际导入
            
        Returns:
            导入结果统计
        """
        logger.info(f"开始导入CSV文件: {csv_file_path}")
        
        # 验证知识库存在
        kb = self.manager.get_knowledge_base(kb_id)
        if not kb:
            raise ValueError(f"知识库不存在: {kb_id}")
        
        # 读取CSV文件
        rows = self._read_csv_file(csv_file_path, encoding)
        logger.info(f"读取到 {len(rows)} 行数据")
        
        # 预处理数据
        processed_rows = self._preprocess_rows(rows)
        logger.info(f"预处理后有效数据: {len(processed_rows)} 行")
        
        # 构建导入计划
        import_plan = self._build_import_plan(processed_rows, skip_duplicates)
        
        if dry_run:
            return self._generate_preview_report(import_plan)
        
        # 执行导入
        return self._execute_import(kb_id, import_plan)
    
    def _read_csv_file(self, csv_file_path: str, encoding: str) -> List[Dict[str, str]]:
        """
        读取CSV文件
        
        Args:
            csv_file_path: CSV文件路径
            encoding: 文件编码
            
        Returns:
            CSV行数据列表
        """
        if not Path(csv_file_path).exists():
            raise FileNotFoundError(f"CSV文件不存在: {csv_file_path}")
        
        rows = []
        try:
            with open(csv_file_path, 'r', encoding=encoding, newline='') as file:
                # 自动检测分隔符
                sample = file.read(1024)
                file.seek(0)
                
                sniffer = csv.Sniffer()
                delimiter = sniffer.sniff(sample).delimiter
                
                reader = csv.DictReader(file, delimiter=delimiter)
                
                for row_num, row in enumerate(reader, start=2):  # 从第2行开始（第1行是标题）
                    # 清理数据
                    cleaned_row = {k.strip(): v.strip() if v else "" for k, v in row.items()}
                    cleaned_row['_row_number'] = row_num
                    rows.append(cleaned_row)
                    
        except Exception as e:
            raise ValueError(f"读取CSV文件失败: {str(e)}")
        
        return rows
    
    def _preprocess_rows(self, rows: List[Dict[str, str]]) -> List[CSVKnowledgeRow]:
        """
        预处理CSV行数据
        
        Args:
            rows: 原始CSV行数据
            
        Returns:
            预处理后的知识点行数据
        """
        processed_rows = []
        
        for row in rows:
            try:
                # 创建CSVKnowledgeRow对象
                csv_row = CSVKnowledgeRow(
                    level_1=row.get('level_1', ''),
                    level_2=row.get('level_2', ''),
                    level_3=row.get('level_3', ''),
                    level_4=row.get('level_4', ''),
                    level_5=row.get('level_5', ''),
                    content=row.get('content', ''),
                    node_type=row.get('node_type', 'knowledge'),
                    tags=row.get('tags', ''),
                    metadata=row.get('metadata', '')
                )
                
                # 验证数据
                hierarchy = csv_row.get_hierarchy()
                if not hierarchy:
                    logger.warning(f"第 {row.get('_row_number', '?')} 行：没有有效的层次结构，跳过")
                    continue
                
                # 验证节点类型
                try:
                    NodeType(csv_row.node_type)
                except ValueError:
                    logger.warning(f"第 {row.get('_row_number', '?')} 行：无效的节点类型 '{csv_row.node_type}'，使用默认值 'knowledge'")
                    csv_row.node_type = 'knowledge'
                
                processed_rows.append(csv_row)
                
            except Exception as e:
                logger.error(f"第 {row.get('_row_number', '?')} 行预处理失败: {str(e)}")
                continue
        
        return processed_rows
    
    def _build_import_plan(self, rows: List[CSVKnowledgeRow], skip_duplicates: bool) -> Dict[str, Any]:
        """
        构建导入计划
        
        Args:
            rows: 预处理后的行数据
            skip_duplicates: 是否跳过重复项
            
        Returns:
            导入计划
        """
        plan = {
            'nodes_to_create': [],  # 要创建的节点
            'duplicates_found': [],  # 发现的重复项
            'hierarchy_map': {},    # 层次结构映射
            'statistics': {
                'total_rows': len(rows),
                'unique_paths': 0,
                'nodes_to_create': 0,
                'duplicates': 0
            }
        }
        
        seen_paths: Set[str] = set()
        
        for row in rows:
            hierarchy = row.get_hierarchy()
            
            # 为每个层级创建节点计划
            for level, title in enumerate(hierarchy, 1):
                # 构建当前路径
                current_path = " > ".join(hierarchy[:level])
                
                if current_path in seen_paths:
                    if not skip_duplicates:
                        plan['duplicates_found'].append({
                            'path': current_path,
                            'level': level,
                            'title': title
                        })
                    continue
                
                seen_paths.add(current_path)
                
                # 确定父路径
                parent_path = None
                if level > 1:
                    parent_path = " > ".join(hierarchy[:level-1])
                
                # 确定节点类型和内容
                node_type = NodeType.CATEGORY
                content = ""
                tags = []
                metadata = {}
                
                # 如果是最后一级，使用CSV中的详细信息
                if level == len(hierarchy):
                    try:
                        node_type = NodeType(row.node_type)
                    except ValueError:
                        node_type = NodeType.KNOWLEDGE
                    content = row.content
                    tags = row.get_tags_list()
                    metadata = row.get_metadata_dict()
                
                plan['nodes_to_create'].append({
                    'path': current_path,
                    'parent_path': parent_path,
                    'title': title,
                    'content': content,
                    'node_type': node_type,
                    'level': level,
                    'tags': tags,
                    'metadata': metadata
                })
        
        # 更新统计信息
        plan['statistics']['unique_paths'] = len(seen_paths)
        plan['statistics']['nodes_to_create'] = len(plan['nodes_to_create'])
        plan['statistics']['duplicates'] = len(plan['duplicates_found'])
        
        # 按层级排序，确保父节点先创建
        plan['nodes_to_create'].sort(key=lambda x: (x['level'], x['path']))
        
        return plan
    
    def _generate_preview_report(self, import_plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成预览报告
        
        Args:
            import_plan: 导入计划
            
        Returns:
            预览报告
        """
        report = {
            'preview': True,
            'statistics': import_plan['statistics'],
            'nodes_to_create': [],
            'duplicates_found': import_plan['duplicates_found'],
            'hierarchy_preview': {}
        }
        
        # 生成节点创建预览
        for node_plan in import_plan['nodes_to_create'][:20]:  # 只显示前20个
            report['nodes_to_create'].append({
                'path': node_plan['path'],
                'title': node_plan['title'],
                'level': node_plan['level'],
                'node_type': node_plan['node_type'].value,
                'has_content': bool(node_plan['content']),
                'tags_count': len(node_plan['tags'])
            })
        
        # 生成层次结构预览
        hierarchy_tree = {}
        for node_plan in import_plan['nodes_to_create']:
            path_parts = node_plan['path'].split(' > ')
            current = hierarchy_tree
            
            for part in path_parts:
                if part not in current:
                    current[part] = {}
                current = current[part]
        
        report['hierarchy_preview'] = hierarchy_tree
        
        return report
    
    def _execute_import(self, kb_id: str, import_plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行导入操作
        
        Args:
            kb_id: 知识库ID
            import_plan: 导入计划
            
        Returns:
            导入结果
        """
        result = {
            'success': True,
            'statistics': import_plan['statistics'].copy(),
            'created_nodes': [],
            'failed_nodes': [],
            'errors': []
        }
        
        self.node_cache.clear()  # 清空缓存
        
        try:
            for node_plan in import_plan['nodes_to_create']:
                try:
                    # 确定父节点ID
                    parent_id = None
                    if node_plan['parent_path']:
                        parent_id = self.node_cache.get(node_plan['parent_path'])
                        if not parent_id:
                            # 尝试通过title查找父节点
                            parent_title = node_plan['parent_path'].split(' > ')[-1]  # 获取父节点的title
                            parent_node = self.manager.db.find_node_by_title(kb_id, parent_title)
                            if parent_node:
                                parent_id = parent_node['id']
                                # 更新缓存
                                self.node_cache[node_plan['parent_path']] = parent_id
                                logger.info(f"通过title找到父节点: {parent_title} (ID: {parent_id})")
                            else:
                                logger.error(f"找不到父节点: {node_plan['parent_path']}")
                                result['failed_nodes'].append({
                                    'path': node_plan['path'],
                                    'error': f"父节点不存在: {node_plan['parent_path']}"
                                })
                                continue
                    
                    # 创建节点
                    node_id = self.manager.create_node(
                        kb_id=kb_id,
                        title=node_plan['title'],
                        content=node_plan['content'],
                        parent_id=parent_id,
                        node_type=node_plan['node_type'],
                        tags=node_plan['tags'],
                        metadata=node_plan['metadata']
                    )
                    
                    if node_id:
                        # 缓存节点ID
                        self.node_cache[node_plan['path']] = node_id
                        
                        result['created_nodes'].append({
                            'id': node_id,
                            'path': node_plan['path'],
                            'title': node_plan['title'],
                            'level': node_plan['level']
                        })
                        
                        logger.info(f"创建节点成功: {node_plan['path']} (ID: {node_id})")
                    else:
                        result['failed_nodes'].append({
                            'path': node_plan['path'],
                            'error': "创建节点失败"
                        })
                        
                except Exception as e:
                    error_msg = f"创建节点失败: {str(e)}"
                    logger.error(f"{node_plan['path']}: {error_msg}")
                    
                    result['failed_nodes'].append({
                        'path': node_plan['path'],
                        'error': error_msg
                    })
                    result['errors'].append(error_msg)
            
            # 更新统计信息
            result['statistics']['created_nodes'] = len(result['created_nodes'])
            result['statistics']['failed_nodes'] = len(result['failed_nodes'])
            
            if result['failed_nodes']:
                result['success'] = False
            
            logger.info(f"导入完成: 成功 {len(result['created_nodes'])}, 失败 {len(result['failed_nodes'])}")
            
        except Exception as e:
            result['success'] = False
            result['errors'].append(f"导入过程中发生异常: {str(e)}")
            logger.error(f"导入异常: {str(e)}")
        
        return result
    
    def export_to_csv(self, kb_id: str, output_path: str, 
                     max_levels: int = 5, encoding: str = 'utf-8') -> bool:
        """
        导出知识库到CSV文件
        
        Args:
            kb_id: 知识库ID
            output_path: 输出文件路径
            max_levels: 最大层级数
            encoding: 文件编码
            
        Returns:
            是否导出成功
        """
        try:
            # 获取树状结构
            tree_structure = self.manager.get_tree_structure(kb_id)
            
            # 转换为CSV行
            csv_rows = []
            self._tree_to_csv_rows(tree_structure, [], csv_rows, max_levels)
            
            # 写入CSV文件
            fieldnames = [f'level_{i}' for i in range(1, max_levels + 1)]
            fieldnames.extend(['content', 'node_type', 'tags', 'metadata'])
            
            with open(output_path, 'w', encoding=encoding, newline='') as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(csv_rows)
            
            logger.info(f"导出CSV成功: {output_path}, 共 {len(csv_rows)} 行")
            return True
            
        except Exception as e:
            logger.error(f"导出CSV失败: {str(e)}")
            return False
    
    def _tree_to_csv_rows(self, nodes: List[Dict[str, Any]], path: List[str], 
                         csv_rows: List[Dict[str, str]], max_levels: int):
        """
        递归将树状结构转换为CSV行
        
        Args:
            nodes: 节点列表
            path: 当前路径
            csv_rows: CSV行列表
            max_levels: 最大层级数
        """
        for node in nodes:
            current_path = path + [node['title']]
            
            # 如果是叶子节点或有内容，则创建CSV行
            if not node.get('children') or node.get('content'):
                row = {}
                
                # 填充层级字段
                for i in range(max_levels):
                    level_key = f'level_{i + 1}'
                    if i < len(current_path):
                        row[level_key] = current_path[i]
                    else:
                        row[level_key] = ''
                
                # 填充其他字段
                row['content'] = node.get('content', '')
                row['node_type'] = node.get('node_type', 'knowledge')
                row['tags'] = ','.join(node.get('tags', []))
                row['metadata'] = json.dumps(node.get('metadata', {})) if node.get('metadata') else ''
                
                csv_rows.append(row)
            
            # 递归处理子节点
            if node.get('children'):
                self._tree_to_csv_rows(node['children'], current_path, csv_rows, max_levels)