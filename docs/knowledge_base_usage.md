# 知识库系统使用说明

## 概述

知识库系统是 OpenAvatarChat 项目的核心组件之一，提供了树状结构的知识点管理功能。支持知识库的创建、管理，以及知识节点的增删改查、搜索、批量导入导出等功能。

## 数据存储

知识库系统的数据默认保存在项目目录下的 `data` 文件夹中：

```
OpenAvatarChat/
├── data/
│   └── knowledge_base.db  # 默认数据库文件
├── src/
├── docs/
└── ...
```

- **默认路径**：`项目根目录/data/knowledge_base.db`
- **自动创建**：首次使用时会自动创建 `data` 目录
- **版本控制**：`data` 目录已添加到 `.gitignore`，不会被提交到版本库
- **自定义路径**：可以在初始化时指定自定义数据库路径

## 主要功能

- 🌳 **树状结构管理**：支持多级知识点层次化组织（最多5级）
- 📊 **统计功能**：提供节点数量、层级深度等统计信息
- 🔍 **搜索功能**：支持关键词和类型过滤搜索
- 📁 **批量操作**：CSV 格式的批量导入导出
- 🔄 **节点管理**：支持节点移动、重排序等操作

## 快速开始

### 1. 创建知识库

```python
from knowledge_base.api import KnowledgeBaseAPI

# 初始化API（数据库将自动保存在项目目录下的data文件夹中）
api = KnowledgeBaseAPI()

# 或者指定自定义数据库路径
# api = KnowledgeBaseAPI("custom_path/my_knowledge.db")

# 创建知识库
result = api.create_knowledge_base(
    name="我的知识库",
    description="这是一个示例知识库",
    metadata={"version": "1.0", "author": "用户名"}
)

kb_id = result["data"]["id"]
```

### 2. 创建知识节点

```python
# 创建根节点
result = api.create_node(
    kb_id=kb_id,
    title="数据结构与算法",
    content="计算机科学的基础知识",
    node_type="category"
)

parent_id = result["data"]["id"]

# 创建子节点
result = api.create_node(
    kb_id=kb_id,
    title="线性数据结构",
    content="包括数组、链表、栈、队列等",
    parent_id=parent_id,
    node_type="knowledge",
    tags=["数据结构", "基础"]
)
```

## CSV 批量导入详解

### CSV 文件格式

CSV 文件必须包含以下列（按顺序）：

| 列名 | 说明 | 必填 | 示例 |
|------|------|------|------|
| level_1 | 一级知识点 | 是 | 数据结构与算法 |
| level_2 | 二级知识点 | 否 | 线性数据结构 |
| level_3 | 三级知识点 | 否 | 数组 |
| level_4 | 四级知识点 | 否 | 动态数组 |
| level_5 | 五级知识点 | 否 | ArrayList |
| content | 知识点内容 | 否 | 动态数组的实现原理和应用场景 |
| node_type | 节点类型 | 否 | knowledge |
| tags | 标签（逗号分隔） | 否 | 数据结构,基础,重要 |
| metadata | 元数据（JSON格式） | 否 | {"difficulty": "medium", "time": "30min"} |

### 节点类型说明

- `category`: 分类节点（只有标题，用于组织结构）
- `knowledge`: 知识节点（包含具体内容）
- `concept`: 概念节点（重要概念定义）
- `example`: 示例节点（具体例子）
- `exercise`: 练习节点（习题）

### CSV 示例文件

```csv
level_1,level_2,level_3,level_4,level_5,content,node_type,tags,metadata
数据结构与算法,,,,,计算机科学的基础知识,category,基础,"{""importance"": ""high""}"
数据结构与算法,线性数据结构,,,,包括数组、链表、栈、队列等,category,数据结构,"{""difficulty"": ""medium""}"
数据结构与算法,线性数据结构,数组,,,一种基本的数据结构,knowledge,"数据结构,基础","{""time"": ""15min""}"
数据结构与算法,线性数据结构,链表,,,动态数据结构,knowledge,"数据结构,动态","{""time"": ""20min""}"
数据结构与算法,线性数据结构,栈,,,后进先出的数据结构,knowledge,"数据结构,LIFO","{""time"": ""10min""}"
数据结构与算法,非线性数据结构,,,,包括树、图等,category,数据结构,"{""difficulty"": ""hard""}"
数据结构与算法,非线性数据结构,二叉树,,,每个节点最多有两个子节点,knowledge,"数据结构,树","{""time"": ""25min""}"
编程语言,,,,,各种编程语言的特性和应用,category,编程,"{""scope"": ""broad""}"
编程语言,Python,,,,简洁易学的编程语言,knowledge,"编程,Python","{""popularity"": ""high""}"
编程语言,Python,基础语法,,,Python的基本语法规则,knowledge,"Python,语法","{""difficulty"": ""easy""}"
```

### 批量导入操作

```python
# 导入CSV文件
result = api.import_csv(
    kb_id=kb_id,
    csv_file_path="knowledge_data.csv",
    encoding="utf-8",
    skip_duplicates=True,  # 跳过重复项
    dry_run=False  # 设为True可以预览导入结果
)

if result["success"]:
    print(f"导入成功：{result['data']['success_count']} 个节点")
    print(f"失败：{result['data']['failed_count']} 个节点")
else:
    print(f"导入失败：{result['error']}")
```

### 导入注意事项

1. **编码格式**：建议使用 UTF-8 编码保存 CSV 文件
2. **层级关系**：系统会自动根据 level_1 到 level_5 的内容构建树状结构
3. **重复处理**：`skip_duplicates=True` 时会跳过已存在的同名节点
4. **预览模式**：`dry_run=True` 时只验证格式，不实际导入
5. **空值处理**：空的层级列会被忽略，content 为空时节点仍会创建
6. **标签格式**：多个标签用英文逗号分隔
7. **元数据格式**：必须是有效的 JSON 字符串

### 常见错误及解决方案

| 错误信息 | 原因 | 解决方案 |
|----------|------|----------|
| "CSV文件不存在" | 文件路径错误 | 检查文件路径是否正确 |
| "编码错误" | 文件编码不是UTF-8 | 将文件另存为UTF-8编码 |
| "JSON格式错误" | metadata列格式错误 | 检查JSON格式是否正确 |
| "超过最大层级" | 层级超过5级 | 调整知识点层级结构 |
| "节点类型无效" | node_type值不在允许范围内 | 使用正确的节点类型 |

## 导出功能

### 导出到CSV

```python
# 导出知识库到CSV
result = api.export_csv(
    kb_id=kb_id,
    output_path="exported_knowledge.csv",
    max_levels=5,  # 最大导出层级
    encoding="utf-8"
)

if result["success"]:
    print(f"导出成功：{result['data']['file_path']}")
    print(f"共导出 {result['data']['total_rows']} 行数据")
```

## API 接口说明

### 知识库管理

- `create_knowledge_base()`: 创建知识库
- `get_knowledge_base()`: 获取知识库信息
- `list_knowledge_bases()`: 列出所有知识库
- `update_knowledge_base()`: 更新知识库
- `delete_knowledge_base()`: 删除知识库

### 知识节点管理

- `create_node()`: 创建知识节点
- `get_node()`: 获取节点信息
- `update_node()`: 更新节点
- `delete_node()`: 删除节点
- `move_node()`: 移动节点

### 查询功能

- `get_tree_structure()`: 获取树状结构
- `search_nodes()`: 搜索节点
- `get_node_path()`: 获取节点路径

### 批量操作

- `import_csv()`: 导入CSV文件
- `export_csv()`: 导出到CSV文件

## 最佳实践

### 1. 知识点组织建议

- **第1级**：学科或领域（如：数据结构与算法、机器学习）
- **第2级**：大类别（如：线性数据结构、监督学习）
- **第3级**：具体概念（如：数组、决策树）
- **第4级**：细分内容（如：动态数组、剪枝策略）
- **第5级**：具体实现（如：ArrayList、C4.5算法）

### 2. CSV 文件准备

1. 使用 Excel 或其他表格软件创建数据
2. 按照层级关系整理知识点
3. 保存为 UTF-8 编码的 CSV 文件
4. 使用 `dry_run=True` 预览导入结果
5. 确认无误后正式导入

### 3. 标签使用建议

- 使用简短、有意义的标签
- 保持标签的一致性
- 可以用标签表示难度、重要性、学习时间等属性

### 4. 元数据应用

```json
{
  "difficulty": "easy|medium|hard",
  "time": "学习时间（如：30min）",
  "importance": "low|medium|high",
  "prerequisites": ["前置知识1", "前置知识2"],
  "resources": ["参考资料链接"]
}
```

## 故障排除

### 常见问题

1. **数据库锁定**：如果遇到数据库被锁定的错误，请确保没有其他程序在使用数据库文件
2. **内存不足**：导入大量数据时，建议分批导入
3. **编码问题**：Windows 系统建议使用 UTF-8 with BOM 编码

### 日志查看

系统会自动记录操作日志，可以通过以下方式查看：

```python
import logging
logging.basicConfig(level=logging.INFO)
```

## 示例代码

完整的使用示例请参考项目根目录下的 `test_knowledge_base.py` 文件。

---

如有问题，请查看项目文档或提交 Issue。