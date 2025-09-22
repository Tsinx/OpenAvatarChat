#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试阿里云百炼 text embedding API 的速度
用于评估是否适合在RAG系统中使用
"""

import os
import time
import statistics
from openai import OpenAI
from loguru import logger
import sys

logger.configure(handlers=[{"sink": sys.stdout, "level": "INFO", "format": "{time} | {level} | {message}"}])

def test_embedding_speed():
    """测试embedding API的速度和稳定性"""
    
    # 检查API密钥
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        logger.error("❌ 未找到DASHSCOPE_API_KEY环境变量，请先设置API密钥")
        return
    
    # 创建客户端
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    # 测试文本样本（不同长度）
    test_texts = [
        # 短文本
        "衣服的质量杠杠的，很漂亮",
        
        # 中等长度文本
        "衣服的质量杠杠的，很漂亮，不枉我等了这么久啊，喜欢，以后还来这里买。这件衣服的面料很舒服，穿着很合身，颜色也很正。",
        
        # 长文本
        """这是一段关于人工智能技术发展的文本。近年来，人工智能技术取得了突破性进展，特别是在自然语言处理、计算机视觉和机器学习等领域。
        大语言模型如GPT、Claude等的出现，极大地推动了AI应用的普及。这些模型不仅能够理解和生成人类语言，还能够进行复杂的推理和创作。
        在实际应用中，AI技术已经广泛应用于智能客服、内容生成、代码编写、数据分析等多个场景。随着技术的不断成熟，我们可以预见AI将在更多领域发挥重要作用。""",
        
        # 技术文档类文本
        """RAG（Retrieval-Augmented Generation）是一种结合了检索和生成的AI架构。它通过先检索相关文档，然后基于检索到的信息生成回答。
        RAG系统通常包含以下组件：1) 文档向量化存储，2) 查询向量化，3) 相似度检索，4) 重排序，5) 生成回答。
        在实现RAG时，text embedding的质量和速度都很重要，因为它直接影响检索的准确性和系统的响应速度。"""
    ]
    
    logger.info("🚀 开始测试阿里云百炼 text-embedding-v4 API")
    logger.info(f"📊 测试样本数: {len(test_texts)}")
    
    all_times = []
    
    for i, text in enumerate(test_texts, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"📝 测试样本 {i}: 长度={len(text)}字符")
        logger.info(f"📄 文本预览: {text[:50]}...")
        
        # 对每个文本进行多次测试
        times = []
        success_count = 0
        
        for attempt in range(5):  # 每个文本测试5次
            try:
                start_time = time.time()
                
                completion = client.embeddings.create(
                    model="text-embedding-v4",
                    input=text,
                    dimensions=1024,
                    encoding_format="float"
                )
                
                end_time = time.time()
                elapsed = end_time - start_time
                times.append(elapsed)
                success_count += 1
                
                # 获取embedding信息
                if attempt == 0:  # 只在第一次打印详细信息
                    embedding_data = completion.data[0]
                    logger.info(f"📐 向量维度: {len(embedding_data.embedding)}")
                    logger.info(f"🔢 向量前5个值: {embedding_data.embedding[:5]}")
                
                logger.info(f"⏱️  第{attempt+1}次: {elapsed:.3f}秒")
                
            except Exception as e:
                logger.error(f"❌ 第{attempt+1}次请求失败: {e}")
                time.sleep(1)  # 失败后等待1秒再重试
        
        if times:
            avg_time = statistics.mean(times)
            min_time = min(times)
            max_time = max(times)
            
            logger.info(f"📊 样本{i}统计 (成功{success_count}/5次):")
            logger.info(f"   平均耗时: {avg_time:.3f}秒")
            logger.info(f"   最快耗时: {min_time:.3f}秒")
            logger.info(f"   最慢耗时: {max_time:.3f}秒")
            logger.info(f"   字符/秒: {len(text)/avg_time:.1f}")
            
            all_times.extend(times)
        else:
            logger.error(f"❌ 样本{i}全部请求失败")
    
    # 总体统计
    if all_times:
        logger.info(f"\n{'='*60}")
        logger.info("🎯 总体性能统计:")
        logger.info(f"📊 总请求次数: {len(all_times)}")
        logger.info(f"⏱️  平均响应时间: {statistics.mean(all_times):.3f}秒")
        logger.info(f"📈 最快响应时间: {min(all_times):.3f}秒")
        logger.info(f"📉 最慢响应时间: {max(all_times):.3f}秒")
        logger.info(f"📊 标准差: {statistics.stdev(all_times):.3f}秒")
        
        # 性能评估
        avg_time = statistics.mean(all_times)
        if avg_time < 0.5:
            logger.info("✅ 性能评估: 优秀 - 适合实时RAG应用")
        elif avg_time < 1.0:
            logger.info("🟡 性能评估: 良好 - 可用于RAG，但可能需要缓存优化")
        elif avg_time < 2.0:
            logger.info("🟠 性能评估: 一般 - 建议考虑本地embedding或缓存策略")
        else:
            logger.info("🔴 性能评估: 较慢 - 建议使用本地embedding方案")
            
        # RAG应用建议
        logger.info(f"\n💡 RAG应用建议:")
        if avg_time < 1.0:
            logger.info("   ✅ 可直接用于在线RAG系统")
            logger.info("   ✅ 适合实时查询场景")
        else:
            logger.info("   🔄 建议预先计算文档embedding并缓存")
            logger.info("   🔄 考虑批量处理以提高效率")
            
        logger.info("   📚 建议同时测试本地embedding方案进行对比")
        
    else:
        logger.error("❌ 所有请求都失败了，请检查网络连接和API密钥")

def test_batch_embedding():
    """测试批量embedding的性能"""
    
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        logger.error("❌ 未找到DASHSCOPE_API_KEY环境变量")
        return
    
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    # 批量测试文本
    batch_texts = [
        "这是第一个测试文本",
        "这是第二个测试文本，稍微长一些",
        "这是第三个测试文本，包含更多的内容和信息",
        "第四个文本用于测试批量处理的效率",
        "最后一个文本，用来完成批量测试"
    ]
    
    logger.info(f"\n{'='*60}")
    logger.info("🔄 测试批量embedding性能")
    
    try:
        start_time = time.time()
        
        completion = client.embeddings.create(
            model="text-embedding-v4",
            input=batch_texts,  # 传入文本列表
            dimensions=1024,
            encoding_format="float"
        )
        
        end_time = time.time()
        elapsed = end_time - start_time
        
        logger.info(f"📊 批量处理结果:")
        logger.info(f"   文本数量: {len(batch_texts)}")
        logger.info(f"   总耗时: {elapsed:.3f}秒")
        logger.info(f"   平均每个文本: {elapsed/len(batch_texts):.3f}秒")
        logger.info(f"   返回向量数: {len(completion.data)}")
        
        # 对比单个请求的效率
        single_avg = 0.5  # 假设单个请求平均0.5秒（需要根据实际测试结果调整）
        efficiency_gain = (single_avg * len(batch_texts)) / elapsed
        logger.info(f"   效率提升: {efficiency_gain:.1f}倍")
        
    except Exception as e:
        logger.error(f"❌ 批量embedding测试失败: {e}")

if __name__ == "__main__":
    test_embedding_speed()
    test_batch_embedding()