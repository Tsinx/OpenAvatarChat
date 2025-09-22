"""
知识库系统测试脚本

测试知识库的各项功能，包括：
1. 知识库的创建、查询、更新、删除
2. 知识节点的创建、查询、更新、删除
3. 树状结构的构建和查询
4. CSV批量导入/导出功能
5. 搜索功能测试
"""

import os
import sys
import json
import logging
import tempfile
import csv
import time
from pathlib import Path
from datetime import datetime

# 添加项目路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from knowledge_base.api import KnowledgeBaseAPI
from knowledge_base.models import NodeType

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

logger = logging.getLogger(__name__)


class KnowledgeBaseTest:
    """知识库测试类"""
    
    def __init__(self):
        """初始化测试"""
        # 使用项目目录下的测试数据库
        project_root = Path(__file__).parent
        test_data_dir = project_root / "data" / "test"
        test_data_dir.mkdir(parents=True, exist_ok=True)
        
        self.test_db_path = test_data_dir / "test_knowledge_base.db"
        
        # 如果测试数据库已存在，先删除
        if self.test_db_path.exists():
            self.test_db_path.unlink()
        
        self.api = KnowledgeBaseAPI(str(self.test_db_path))
        self.test_kb_id = None
        self.test_nodes = {}
        
        logger.info(f"使用测试数据库: {self.test_db_path}")
    
    def cleanup(self):
        """清理测试资源"""
        try:
            # 关闭API连接
            if hasattr(self.api, 'close'):
                self.api.close()
            
            # 等待一下确保文件句柄释放
            import time
            time.sleep(0.5)
            
            # 删除测试数据库文件
            if self.test_db_path.exists():
                self.test_db_path.unlink()
            
            logger.info("测试资源清理完成")
        except Exception as e:
            logger.error(f"清理资源失败: {str(e)}")
    
    def test_knowledge_base_crud(self):
        """测试知识库的CRUD操作"""
        logger.info("=== 测试知识库CRUD操作 ===")
        
        # 1. 创建知识库
        logger.info("1. 创建知识库")
        result = self.api.create_knowledge_base(
            name="计算机科学基础",
            description="计算机科学相关的基础知识库",
            metadata={"subject": "computer_science", "level": "undergraduate"}
        )
        
        assert result["success"], f"创建知识库失败: {result}"
        self.test_kb_id = result["data"]["id"]
        logger.info(f"知识库创建成功，ID: {self.test_kb_id}")
        
        # 2. 获取知识库
        logger.info("2. 获取知识库")
        result = self.api.get_knowledge_base(self.test_kb_id)
        assert result["success"], f"获取知识库失败: {result}"
        assert result["data"]["name"] == "计算机科学基础"
        logger.info("知识库获取成功")
        
        # 3. 更新知识库
        logger.info("3. 更新知识库")
        result = self.api.update_knowledge_base(
            self.test_kb_id,
            description="更新后的计算机科学基础知识库",
            metadata={"subject": "computer_science", "level": "undergraduate", "updated": True}
        )
        assert result["success"], f"更新知识库失败: {result}"
        logger.info("知识库更新成功")
        
        # 4. 列出知识库
        logger.info("4. 列出知识库")
        result = self.api.list_knowledge_bases()
        assert result["success"], f"列出知识库失败: {result}"
        assert result["data"]["total"] >= 1
        logger.info(f"知识库列表获取成功，共 {result['data']['total']} 个知识库")
    
    def test_node_crud(self):
        """测试知识节点的CRUD操作"""
        logger.info("=== 测试知识节点CRUD操作 ===")
        
        # 1. 创建根节点
        logger.info("1. 创建根节点")
        result = self.api.create_node(
            kb_id=self.test_kb_id,
            title="数据结构与算法",
            content="数据结构与算法是计算机科学的核心内容",
            node_type="category",
            tags=["数据结构", "算法"],
            metadata={"importance": "high"}
        )
        assert result["success"], f"创建根节点失败: {result}"
        root_node_id = result["data"]["id"]
        self.test_nodes["root"] = root_node_id
        logger.info(f"根节点创建成功，ID: {root_node_id}")
        
        # 2. 创建子节点
        logger.info("2. 创建子节点")
        child_nodes = [
            {
                "title": "线性数据结构",
                "content": "包括数组、链表、栈、队列等",
                "node_type": "category",
                "tags": ["线性结构"]
            },
            {
                "title": "树形数据结构",
                "content": "包括二叉树、平衡树、堆等",
                "node_type": "category",
                "tags": ["树结构"]
            },
            {
                "title": "图数据结构",
                "content": "包括有向图、无向图、加权图等",
                "node_type": "category",
                "tags": ["图结构"]
            }
        ]
        
        for i, node_data in enumerate(child_nodes):
            result = self.api.create_node(
                kb_id=self.test_kb_id,
                parent_id=root_node_id,
                **node_data
            )
            assert result["success"], f"创建子节点失败: {result}"
            self.test_nodes[f"child_{i}"] = result["data"]["id"]
            logger.info(f"子节点创建成功: {node_data['title']}")
        
        # 3. 创建孙节点
        logger.info("3. 创建孙节点")
        grandchild_nodes = [
            {
                "parent_key": "child_0",
                "title": "数组",
                "content": "连续存储的数据结构，支持随机访问",
                "node_type": "knowledge",
                "tags": ["数组", "随机访问"]
            },
            {
                "parent_key": "child_0",
                "title": "链表",
                "content": "通过指针连接的数据结构，支持动态插入删除",
                "node_type": "knowledge",
                "tags": ["链表", "动态结构"]
            },
            {
                "parent_key": "child_1",
                "title": "二叉树",
                "content": "每个节点最多有两个子节点的树结构",
                "node_type": "knowledge",
                "tags": ["二叉树", "递归"]
            }
        ]
        
        for node_data in grandchild_nodes:
            parent_key = node_data.pop("parent_key")
            result = self.api.create_node(
                kb_id=self.test_kb_id,
                parent_id=self.test_nodes[parent_key],
                **node_data
            )
            assert result["success"], f"创建孙节点失败: {result}"
            logger.info(f"孙节点创建成功: {node_data['title']}")
        
        # 4. 获取节点
        logger.info("4. 获取节点")
        result = self.api.get_node(root_node_id)
        assert result["success"], f"获取节点失败: {result}"
        assert result["data"]["title"] == "数据结构与算法"
        logger.info("节点获取成功")
    
    def test_tree_structure(self):
        """测试树状结构查询"""
        logger.info("=== 测试树状结构查询 ===")
        
        # 1. 获取完整树状结构
        logger.info("1. 获取完整树状结构")
        result = self.api.get_tree_structure(self.test_kb_id)
        assert result["success"], f"获取树状结构失败: {result}"
        
        tree = result["data"]["tree"]
        assert len(tree) > 0, "树状结构为空"
        
        # 验证树状结构
        root_node = tree[0]
        assert root_node["title"] == "数据结构与算法"
        assert len(root_node["children"]) == 3  # 应该有3个子节点
        
        logger.info(f"树状结构获取成功，根节点有 {len(root_node['children'])} 个子节点")
        
        # 2. 获取指定深度的树状结构
        logger.info("2. 获取指定深度的树状结构")
        result = self.api.get_tree_structure(self.test_kb_id, max_depth=2)
        assert result["success"], f"获取限制深度的树状结构失败: {result}"
        logger.info("限制深度的树状结构获取成功")
        
        # 3. 获取节点路径
        logger.info("3. 获取节点路径")
        result = self.api.get_node_path(self.test_nodes["root"])
        assert result["success"], f"获取节点路径失败: {result}"
        
        path = result["data"]["path"]
        assert len(path) == 1  # 根节点路径长度为1
        assert path[0] == "数据结构与算法"
        logger.info(f"节点路径获取成功: {' > '.join(path)}")
    
    def test_search_functionality(self):
        """测试搜索功能"""
        logger.info("=== 测试搜索功能 ===")
        
        # 1. 按关键词搜索
        logger.info("1. 按关键词搜索")
        result = self.api.search_nodes(self.test_kb_id, "数据结构")
        assert result["success"], f"关键词搜索失败: {result}"
        assert result["data"]["total"] > 0, "搜索结果为空"
        logger.info(f"关键词搜索成功，找到 {result['data']['total']} 个结果")
        
        # 2. 按节点类型搜索
        logger.info("2. 按节点类型搜索")
        result = self.api.search_nodes(self.test_kb_id, "", node_type="knowledge")
        assert result["success"], f"节点类型搜索失败: {result}"
        logger.info(f"节点类型搜索成功，找到 {result['data']['total']} 个知识节点")
        
        # 3. 按标签搜索
        logger.info("3. 按标签搜索")
        result = self.api.search_nodes(self.test_kb_id, "", tags=["数组"])
        assert result["success"], f"标签搜索失败: {result}"
        logger.info(f"标签搜索成功，找到 {result['data']['total']} 个结果")
    
    def test_csv_import_export(self):
        """测试CSV导入导出功能"""
        logger.info("=== 测试CSV导入导出功能 ===")
        
        # 1. 创建测试CSV文件
        logger.info("1. 创建测试CSV文件")
        csv_data = [
            {
                "level_1": "编程语言",
                "level_2": "Python",
                "level_3": "基础语法",
                "level_4": "",
                "level_5": "",
                "content": "Python的基础语法包括变量、数据类型、控制结构等",
                "node_type": "knowledge",
                "tags": "Python,语法",
                "metadata": '{"difficulty": "beginner"}'
            },
            {
                "level_1": "编程语言",
                "level_2": "Python",
                "level_3": "高级特性",
                "level_4": "装饰器",
                "level_5": "",
                "content": "装饰器是Python的高级特性，用于修改函数或类的行为",
                "node_type": "knowledge",
                "tags": "Python,装饰器,高级",
                "metadata": '{"difficulty": "advanced"}'
            },
            {
                "level_1": "编程语言",
                "level_2": "Java",
                "level_3": "面向对象",
                "level_4": "",
                "level_5": "",
                "content": "Java是纯面向对象的编程语言",
                "node_type": "knowledge",
                "tags": "Java,面向对象",
                "metadata": '{"difficulty": "intermediate"}'
            }
        ]
        
        # 创建临时CSV文件
        temp_csv = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8')
        fieldnames = ["level_1", "level_2", "level_3", "level_4", "level_5", 
                     "content", "node_type", "tags", "metadata"]
        
        writer = csv.DictWriter(temp_csv, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_data)
        temp_csv.close()
        
        logger.info(f"测试CSV文件创建成功: {temp_csv.name}")
        
        # 2. 预览导入
        logger.info("2. 预览CSV导入")
        result = self.api.import_csv(
            kb_id=self.test_kb_id,
            csv_file_path=temp_csv.name,
            dry_run=True
        )
        assert result["success"], f"CSV导入预览失败: {result}"
        
        preview_data = result["data"]
        logger.info(f"预览成功，计划创建 {preview_data['statistics']['nodes_to_create']} 个节点")
        
        # 3. 执行导入
        logger.info("3. 执行CSV导入")
        result = self.api.import_csv(
            kb_id=self.test_kb_id,
            csv_file_path=temp_csv.name,
            dry_run=False
        )
        assert result["success"], f"CSV导入失败: {result}"
        
        import_data = result["data"]
        logger.info(f"导入成功，创建了 {import_data['statistics']['created_nodes']} 个节点")
        
        # 4. 验证导入结果
        logger.info("4. 验证导入结果")
        result = self.api.get_tree_structure(self.test_kb_id)
        assert result["success"], f"获取树状结构失败: {result}"
        
        tree = result["data"]["tree"]
        # 应该有两个根节点：原来的"数据结构与算法"和新导入的"编程语言"
        assert len(tree) >= 2, f"期望至少2个根节点，实际 {len(tree)} 个"
        logger.info("导入结果验证成功")
        
        # 5. 导出到CSV
        logger.info("5. 导出到CSV")
        export_csv = tempfile.NamedTemporaryFile(suffix='.csv', delete=False)
        export_csv.close()
        
        result = self.api.export_csv(
            kb_id=self.test_kb_id,
            output_path=export_csv.name
        )
        assert result["success"], f"CSV导出失败: {result}"
        
        # 验证导出文件
        assert os.path.exists(export_csv.name), "导出文件不存在"
        with open(export_csv.name, 'r', encoding='utf-8') as f:
            export_content = f.read()
            assert len(export_content) > 0, "导出文件为空"
        
        logger.info(f"CSV导出成功: {export_csv.name}")
        
        # 清理临时文件
        os.unlink(temp_csv.name)
        os.unlink(export_csv.name)
    
    def test_advanced_operations(self):
        """测试高级操作"""
        logger.info("=== 测试高级操作 ===")
        
        # 1. 移动节点
        logger.info("1. 测试节点移动")
        if len(self.test_nodes) >= 2:
            # 获取两个节点进行移动测试
            node_ids = list(self.test_nodes.values())
            source_node = node_ids[1]  # 第二个节点
            target_parent = node_ids[0]  # 第一个节点作为新父节点
            
            result = self.api.move_node(source_node, target_parent)
            if result["success"]:
                logger.info("节点移动成功")
            else:
                logger.warning(f"节点移动失败: {result}")
        
        # 2. 获取知识库统计信息
        logger.info("2. 获取知识库统计信息")
        result = self.api.get_knowledge_base(self.test_kb_id)
        assert result["success"], f"获取知识库统计失败: {result}"
        
        stats = result["data"]["statistics"]
        logger.info(f"知识库统计: 总节点数={stats.get('total_nodes', 0)}, "
                   f"最大深度={stats.get('max_depth', 0)}")
    
    def test_title_matching_functionality(self):
        """测试通过title匹配父节点的功能"""
        logger.info("=== 测试title匹配功能 ===")
        
        # 使用独立的知识库进行测试
        kb_result = self.api.create_knowledge_base(
            name=f"title匹配测试_{int(time.time())}",
            description="专门用于测试title匹配功能"
        )
        assert kb_result["success"], f"创建测试知识库失败: {kb_result}"
        test_kb_id = kb_result["data"]["id"]
        
        try:
            # 1. 创建根节点（使用唯一的标题）
            logger.info("1. 创建根节点")
            unique_title = f"编程语言_{int(time.time())}"  # 使用时间戳确保唯一性
            result = self.api.create_node(
                kb_id=test_kb_id,
                title=unique_title,
                content="各种编程语言的知识",
                node_type="category"
            )
            assert result["success"], f"创建根节点失败: {result}"
            root_id = result["data"]["id"]
            logger.info(f"根节点创建成功，ID: {root_id}")
            
            # 2. 通过parent_title创建子节点
            logger.info("2. 通过parent_title创建子节点")
            python_title = f"Python_{int(time.time())}"
            result = self.api.create_node(
                kb_id=test_kb_id,
                title=python_title,
                content="Python编程语言",
                parent_title=unique_title,  # 使用唯一的title
                node_type="category"
            )
            assert result["success"], f"通过title创建子节点失败: {result}"
            python_id = result["data"]["id"]
            logger.info(f"Python节点创建成功，ID: {python_id}")
            
            # 3. 验证层级关系
            logger.info("3. 验证层级关系")
            result = self.api.get_node(python_id)
            assert result["success"], f"获取Python节点失败: {result}"
            assert result["data"]["parent_id"] == root_id, f"父子关系不正确，期望: {root_id}, 实际: {result['data']['parent_id']}"
            assert result["data"]["level"] == 2, "层级不正确"
            logger.info("层级关系验证成功")
            
            # 4. 创建更深层的节点
            logger.info("4. 创建更深层的节点")
            result = self.api.create_node(
                kb_id=test_kb_id,
                title="Django框架",
                content="Python Web开发框架",
                parent_title=python_title,  # 使用唯一的Python标题
                node_type="knowledge"
            )
            assert result["success"], f"创建Django节点失败: {result}"
            django_id = result["data"]["id"]
            logger.info(f"Django节点创建成功，ID: {django_id}")
            
            # 5. 验证三级结构
            logger.info("5. 验证三级结构")
            result = self.api.get_node(django_id)
            assert result["success"], f"获取Django节点失败: {result}"
            logger.info(f"Django节点信息: parent_id={result['data']['parent_id']}, 期望parent_id={python_id}")
            assert result["data"]["parent_id"] == python_id, f"Django父子关系不正确，期望: {python_id}, 实际: {result['data']['parent_id']}"
            assert result["data"]["level"] == 3, "Django层级不正确"
            logger.info("三级结构验证成功")
            
            # 6. 测试不存在的父节点title
            logger.info("6. 测试不存在的父节点title")
            result = self.api.create_node(
                kb_id=test_kb_id,
                title="测试节点",
                content="测试内容",
                parent_title="不存在的父节点",
                node_type="knowledge"
            )
            assert result["success"], f"使用不存在的父节点title应该创建为根节点: {result}"
            test_id = result["data"]["id"]
            
            # 验证创建为根节点
            result = self.api.get_node(test_id)
            assert result["success"], f"获取测试节点失败: {result}"
            assert result["data"]["parent_id"] is None, "应该创建为根节点"
            assert result["data"]["level"] == 1, "应该是第一层"
            logger.info("不存在父节点title的处理验证成功")
            
            logger.info("title匹配功能测试完成")
            
        finally:
            # 清理测试知识库
            self.api.delete_knowledge_base(test_kb_id)

    def test_csv_with_title_matching(self):
        """测试CSV导入时的title匹配功能"""
        logger.info("=== 测试CSV导入title匹配功能 ===")
        
        # 1. 先手动创建一些父节点
        logger.info("1. 创建基础节点结构")
        result = self.api.create_node(
            kb_id=self.test_kb_id,
            title="数据科学",
            content="数据科学相关知识",
            node_type="category"
        )
        assert result["success"], f"创建数据科学节点失败: {result}"
        
        result = self.api.create_node(
            kb_id=self.test_kb_id,
            title="机器学习",
            content="机器学习算法和技术",
            parent_title="数据科学",
            node_type="category"
        )
        assert result["success"], f"创建机器学习节点失败: {result}"
        
        # 2. 创建测试CSV文件
        logger.info("2. 创建测试CSV文件")
        csv_data = [
            {
                "level_1": "数据科学",
                "level_2": "机器学习", 
                "level_3": "监督学习",
                "level_4": "分类算法",
                "level_5": "决策树",
                "content": "决策树是一种常用的分类算法",
                "node_type": "knowledge",
                "tags": "算法,分类",
                "metadata": '{"complexity": "medium"}'
            },
            {
                "level_1": "数据科学",
                "level_2": "机器学习",
                "level_3": "无监督学习", 
                "level_4": "聚类算法",
                "level_5": "K-means",
                "content": "K-means是经典的聚类算法",
                "node_type": "knowledge",
                "tags": "算法,聚类",
                "metadata": '{"complexity": "easy"}'
            }
        ]
        
        # 创建临时CSV文件
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8', newline='') as f:
            fieldnames = ["level_1", "level_2", "level_3", "level_4", "level_5", "content", "node_type", "tags", "metadata"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_data)
            csv_file_path = f.name
        
        # 3. 执行CSV导入
        logger.info("3. 执行CSV导入")
        result = self.api.import_csv(
            kb_id=self.test_kb_id,
            csv_file_path=csv_file_path,
            encoding="utf-8"
        )
        
        # 清理临时文件
        os.unlink(csv_file_path)
        
        assert result["success"], f"CSV导入失败: {result}"
        logger.info(f"CSV导入成功，创建了 {result['data']['statistics']['created_nodes']} 个节点")
        
        # 4. 验证导入结果
        logger.info("4. 验证导入结果")
        result = self.api.get_tree_structure(self.test_kb_id)
        assert result["success"], f"获取树结构失败: {result}"
        
        # 验证节点存在且层级正确
        tree = result["data"]["tree"]
        found_decision_tree = False
        found_kmeans = False
        
        def check_tree(nodes, target_titles):
            nonlocal found_decision_tree, found_kmeans
            for node in nodes:
                if node["title"] == "决策树":
                    found_decision_tree = True
                    assert node["level"] == 5, f"决策树层级错误: {node['level']}"
                elif node["title"] == "K-means":
                    found_kmeans = True
                    assert node["level"] == 5, f"K-means层级错误: {node['level']}"
                
                if "children" in node:
                    check_tree(node["children"], target_titles)
        
        check_tree(tree, ["决策树", "K-means"])
        
        assert found_decision_tree, "未找到决策树节点"
        assert found_kmeans, "未找到K-means节点"
        
        logger.info("CSV导入title匹配功能测试完成")

    def run_all_tests(self):
        """运行所有测试"""
        logger.info("开始知识库系统测试")
        start_time = datetime.now()
        
        try:
            # 运行各项测试
            self.test_knowledge_base_crud()
            self.test_node_crud()
            self.test_tree_structure()
            self.test_search_functionality()
            self.test_csv_import_export()
            self.test_advanced_operations()
            
            # 新功能测试
            self.test_title_matching_functionality()
            self.test_csv_with_title_matching()
            
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.info("=" * 50)
            logger.info("🎉 所有测试通过！")
            logger.info(f"测试耗时: {duration:.2f} 秒")
            logger.info("知识库系统功能正常")
            logger.info("=" * 50)
            
        except Exception as e:
            logger.error(f"❌ 测试失败: {str(e)}")
            raise
        finally:
            self.cleanup()


def main():
    """主函数"""
    print("知识库系统测试")
    print("=" * 50)
    
    # 创建测试实例并运行
    test = KnowledgeBaseTest()
    test.run_all_tests()


if __name__ == "__main__":
    main()