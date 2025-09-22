"""
测试阿里云百炼 Text Rerank API 的速度和性能
用于评估在RAG系统中使用reranker的可行性
"""

import dashscope
import time
import statistics
import logging
from http import HTTPStatus
from typing import List, Dict, Any

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# 配置API密钥 - 请确保已设置环境变量 DASHSCOPE_API_KEY
# dashscope.api_key = "your-api-key"

def test_basic_rerank():
    """基础rerank功能测试"""
    logger.info("🔄 开始基础rerank功能测试")
    
    start_time = time.time()
    resp = dashscope.TextReRank.call(
        model="gte-rerank-v2",
        query="什么是文本排序模型",
        documents=[
            "文本排序模型广泛用于搜索引擎和推荐系统中，它们根据文本相关性对候选文本进行排序",
            "量子计算是计算科学的一个前沿领域",
            "预训练语言模型的发展给文本排序模型带来了新的进展"
        ],
        top_n=10,
        return_documents=True
    )
    end_time = time.time()
    
    if resp.status_code == HTTPStatus.OK:
        logger.info(f"✅ 基础测试成功，耗时: {end_time - start_time:.3f}秒")
        logger.info(f"📊 返回结果数: {len(resp.output.results)}")
        for i, result in enumerate(resp.output.results):
            logger.info(f"   排名{i+1}: 相关度={result.relevance_score:.4f}")
        return end_time - start_time
    else:
        logger.error(f"❌ 基础测试失败: {resp}")
        return None

def test_rerank_performance():
    """测试不同场景下的rerank性能"""
    logger.info("\n" + "="*60)
    logger.info("🚀 开始rerank性能测试")
    
    # 测试场景配置
    test_scenarios = [
        {
            "name": "小规模文档 (5个)",
            "query": "人工智能的发展历程",
            "documents": [
                "人工智能起源于20世纪50年代，经历了多次发展浪潮",
                "机器学习是人工智能的重要分支，包括监督学习和无监督学习",
                "深度学习推动了人工智能在图像识别领域的突破",
                "自然语言处理是人工智能应用的重要方向",
                "量子计算可能会改变未来的计算模式"
            ]
        },
        {
            "name": "中等规模文档 (10个)",
            "query": "如何提高工作效率",
            "documents": [
                "时间管理是提高工作效率的关键因素",
                "合理安排工作优先级可以显著提升效率",
                "使用工具和技术来自动化重复性任务",
                "保持良好的工作环境有助于专注",
                "定期休息和锻炼能够保持高效状态",
                "团队协作工具可以提升整体效率",
                "学习新技能是长期效率提升的基础",
                "减少不必要的会议和干扰",
                "设定明确的目标和截止日期",
                "美食制作需要精心准备各种食材"  # 不相关文档
            ]
        },
        {
            "name": "大规模文档 (20个)",
            "query": "机器学习算法比较",
            "documents": [
                "线性回归是最基础的机器学习算法之一",
                "决策树算法具有良好的可解释性",
                "随机森林通过集成学习提高预测准确性",
                "支持向量机在小样本数据上表现优异",
                "神经网络能够学习复杂的非线性关系",
                "K-means聚类算法用于无监督学习",
                "朴素贝叶斯算法基于概率统计理论",
                "梯度提升算法在竞赛中表现出色",
                "逻辑回归适用于二分类问题",
                "主成分分析用于降维处理",
                "卷积神经网络专门处理图像数据",
                "循环神经网络适合序列数据处理",
                "强化学习通过试错来优化策略",
                "集成学习结合多个模型的预测结果",
                "特征工程对模型性能影响巨大",
                "交叉验证用于评估模型泛化能力",
                "正则化技术防止模型过拟合",
                "今天天气很好，适合外出游玩",  # 不相关文档
                "股票市场波动受多种因素影响",    # 不相关文档
                "烹饪技巧需要长期练习才能掌握"    # 不相关文档
            ]
        }
    ]
    
    all_times = []
    
    for scenario in test_scenarios:
        logger.info(f"\n📋 测试场景: {scenario['name']}")
        scenario_times = []
        
        # 每个场景测试5次
        for i in range(5):
            try:
                start_time = time.time()
                resp = dashscope.TextReRank.call(
                    model="gte-rerank-v2",
                    query=scenario['query'],
                    documents=scenario['documents'],
                    top_n=min(10, len(scenario['documents'])),
                    return_documents=True
                )
                end_time = time.time()
                
                if resp.status_code == HTTPStatus.OK:
                    duration = end_time - start_time
                    scenario_times.append(duration)
                    all_times.append(duration)
                    logger.info(f"   ⏱️  第{i+1}次: {duration:.3f}秒")
                else:
                    logger.error(f"   ❌ 第{i+1}次失败: {resp.message}")
                    
            except Exception as e:
                logger.error(f"   ❌ 第{i+1}次异常: {str(e)}")
        
        # 统计当前场景性能
        if scenario_times:
            avg_time = statistics.mean(scenario_times)
            min_time = min(scenario_times)
            max_time = max(scenario_times)
            doc_count = len(scenario['documents'])
            
            logger.info(f"📊 {scenario['name']}统计 (成功{len(scenario_times)}/5次):")
            logger.info(f"   平均耗时: {avg_time:.3f}秒")
            logger.info(f"   最快耗时: {min_time:.3f}秒")
            logger.info(f"   最慢耗时: {max_time:.3f}秒")
            logger.info(f"   文档/秒: {doc_count/avg_time:.1f}")
    
    # 总体统计
    if all_times:
        logger.info("\n" + "="*60)
        logger.info("🎯 总体性能统计:")
        logger.info(f"📊 总请求次数: {len(all_times)}")
        logger.info(f"⏱️  平均响应时间: {statistics.mean(all_times):.3f}秒")
        logger.info(f"📈 最快响应时间: {min(all_times):.3f}秒")
        logger.info(f"📉 最慢响应时间: {max(all_times):.3f}秒")
        logger.info(f"📊 标准差: {statistics.stdev(all_times):.3f}秒")
        
        # 性能评估
        avg_time = statistics.mean(all_times)
        if avg_time < 0.5:
            performance = "优秀 - 适合实时RAG应用"
        elif avg_time < 1.0:
            performance = "良好 - 适合大多数RAG场景"
        elif avg_time < 2.0:
            performance = "一般 - 适合离线或批量处理"
        else:
            performance = "较慢 - 建议优化或考虑本地方案"
            
        logger.info(f"✅ 性能评估: {performance}")
        
        logger.info("\n💡 RAG应用建议:")
        if avg_time < 1.0:
            logger.info("   ✅ 可直接用于在线RAG系统")
            logger.info("   ✅ 适合实时查询场景")
        else:
            logger.info("   ⚠️  建议用于离线预处理")
            logger.info("   💡 考虑缓存机制优化性能")
        logger.info("   📚 建议同时测试本地rerank方案进行对比")

def test_batch_rerank():
    """测试批量rerank性能"""
    logger.info("\n" + "="*60)
    logger.info("🔄 测试批量rerank场景")
    
    # 模拟RAG场景：多个查询对同一批文档进行rerank
    queries = [
        "什么是机器学习",
        "深度学习的应用",
        "人工智能的未来",
        "自然语言处理技术",
        "计算机视觉发展"
    ]
    
    documents = [
        "机器学习是人工智能的核心技术，通过算法让计算机从数据中学习",
        "深度学习使用多层神经网络来模拟人脑的学习过程",
        "人工智能将在医疗、教育、交通等领域带来革命性变化",
        "自然语言处理让计算机能够理解和生成人类语言",
        "计算机视觉技术让机器能够识别和理解图像内容",
        "强化学习通过奖励机制训练智能体做出最优决策",
        "大数据为机器学习提供了丰富的训练素材",
        "云计算为AI应用提供了强大的计算资源支持"
    ]
    
    start_time = time.time()
    successful_requests = 0
    
    for i, query in enumerate(queries):
        try:
            resp = dashscope.TextReRank.call(
                model="gte-rerank-v2",
                query=query,
                documents=documents,
                top_n=5,
                return_documents=True
            )
            
            if resp.status_code == HTTPStatus.OK:
                successful_requests += 1
                logger.info(f"   查询{i+1} '{query[:15]}...' 完成")
            else:
                logger.error(f"   查询{i+1} 失败: {resp.message}")
                
        except Exception as e:
            logger.error(f"   查询{i+1} 异常: {str(e)}")
    
    end_time = time.time()
    total_time = end_time - start_time
    
    logger.info("📊 批量处理结果:")
    logger.info(f"   查询数量: {len(queries)}")
    logger.info(f"   成功请求: {successful_requests}")
    logger.info(f"   总耗时: {total_time:.3f}秒")
    logger.info(f"   平均每个查询: {total_time/len(queries):.3f}秒")
    logger.info(f"   QPS (查询/秒): {successful_requests/total_time:.1f}")

def main():
    """主测试函数"""
    logger.info("🚀 开始阿里云百炼 Text Rerank API 性能测试")
    logger.info("=" * 60)
    
    try:
        # 基础功能测试
        basic_time = test_basic_rerank()
        
        if basic_time is not None:
            # 性能测试
            test_rerank_performance()
            
            # 批量测试
            test_batch_rerank()
            
            logger.info("\n🎉 所有测试完成！")
        else:
            logger.error("❌ 基础测试失败，跳过后续测试")
            
    except Exception as e:
        logger.error(f"❌ 测试过程中发生异常: {str(e)}")

if __name__ == '__main__':
    main()