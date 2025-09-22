#!/usr/bin/env python3
"""
调试title匹配功能的脚本
"""

import sys
import os
import time
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from knowledge_base.api import KnowledgeBaseAPI
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def debug_title_matching():
    api = KnowledgeBaseAPI()

    # 创建测试知识库
    kb_result = api.create_knowledge_base('测试知识库', '用于测试title匹配功能')
    kb_id = kb_result['data']['id']
    print(f'知识库ID: {kb_id}')

    # 创建根节点
    unique_title = f'编程语言_{int(time.time())}'
    root_result = api.create_node(kb_id=kb_id, title=unique_title, content='各种编程语言的知识', node_type='category')
    root_id = root_result['data']['id']
    print(f'根节点ID: {root_id}')

    # 通过parent_title创建子节点
    child_result = api.create_node(kb_id=kb_id, title='Python', content='Python编程语言', parent_title=unique_title, node_type='category')
    child_id = child_result['data']['id']
    print(f'子节点ID: {child_id}')

    # 检查子节点信息
    node_info = api.get_node(child_id)
    print(f'子节点父ID: {node_info["data"]["parent_id"]}')

    # 创建孙子节点
    grandchild_result = api.create_node(kb_id=kb_id, title='Django框架', content='Python Web开发框架', parent_title='Python', node_type='knowledge')
    grandchild_id = grandchild_result['data']['id']
    print(f'孙子节点ID: {grandchild_id}')

    # 检查孙子节点信息
    grandchild_info = api.get_node(grandchild_id)
    print(f'孙子节点父ID: {grandchild_info["data"]["parent_id"]}')
    print(f'期望父ID: {child_id}')
    
    # 检查是否匹配
    if grandchild_info["data"]["parent_id"] == child_id:
        print("✓ 孙子节点父子关系正确")
    else:
        print("✗ 孙子节点父子关系错误")
        
        # 查看所有Python节点
        search_result = api.search_nodes(kb_id, 'Python')
        print(f"搜索Python节点结果: {search_result}")

    # 清理
    api.delete_knowledge_base(kb_id)

if __name__ == "__main__":
    debug_title_matching()