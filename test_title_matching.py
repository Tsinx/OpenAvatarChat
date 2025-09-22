#!/usr/bin/env python3
"""
简单的title匹配功能测试脚本
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from knowledge_base.api import KnowledgeBaseAPI
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_title_matching():
    """测试title匹配功能"""
    api = KnowledgeBaseAPI()
    
    try:
        # 创建测试知识库
        logger.info("创建测试知识库")
        kb_result = api.create_knowledge_base('测试知识库', '用于测试title匹配功能')
        if not kb_result['success']:
            logger.error(f"创建知识库失败: {kb_result}")
            return False
        
        kb_id = kb_result['data']['id']
        logger.info(f'知识库ID: {kb_id}')

        # 创建根节点
        logger.info("创建根节点")
        root_result = api.create_node(
            kb_id=kb_id, 
            title='编程语言', 
            content='各种编程语言的知识', 
            node_type='category'
        )
        if not root_result['success']:
            logger.error(f"创建根节点失败: {root_result}")
            return False
            
        root_id = root_result['data']['id']
        logger.info(f'根节点ID: {root_id}')

        # 通过parent_title创建子节点
        logger.info("通过parent_title创建子节点")
        child_result = api.create_node(
            kb_id=kb_id, 
            title='Python', 
            content='Python编程语言', 
            parent_title='编程语言', 
            node_type='category'
        )
        if not child_result['success']:
            logger.error(f"创建子节点失败: {child_result}")
            return False
            
        child_id = child_result['data']['id']
        logger.info(f'子节点ID: {child_id}')

        # 检查子节点信息
        logger.info("检查子节点信息")
        node_info = api.get_node(child_id)
        if not node_info['success']:
            logger.error(f"获取节点信息失败: {node_info}")
            return False
            
        node_data = node_info['data']
        logger.info(f'子节点父ID: {node_data["parent_id"]}')
        logger.info(f'子节点层级: {node_data["level"]}')
        
        # 验证父子关系
        if node_data['parent_id'] == root_id and node_data['level'] == 2:
            logger.info("✓ title匹配功能测试成功！")
            success = True
        else:
            logger.error(f"✗ title匹配功能测试失败！期望parent_id={root_id}, level=2，实际parent_id={node_data['parent_id']}, level={node_data['level']}")
            success = False

        # 清理
        logger.info("清理测试数据")
        api.delete_knowledge_base(kb_id)
        
        return success
        
    except Exception as e:
        logger.error(f"测试过程中发生异常: {e}")
        return False

if __name__ == "__main__":
    success = test_title_matching()
    if success:
        print("测试通过！")
        sys.exit(0)
    else:
        print("测试失败！")
        sys.exit(1)