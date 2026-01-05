# consistency_checker.py
# -*- coding: utf-8 -*-
import json
import logging
from llm_adapters import create_llm_adapter

# 基础一致性检查提示词
CONSISTENCY_PROMPT = """\
请严格检查下面的小说设定与最新章节是否存在明显冲突或不一致之处，如有请详细列出：
- 小说设定：
{novel_setting}

- 角色状态（可能包含重要信息）：
{character_state}

- 前文摘要：
{global_summary}

- 已记录的未解决冲突或剧情要点：
{plot_arcs}

- 最新章节内容：
{chapter_text}

请按照以下格式输出检查结果：
1. 冲突或不一致：
   - 类型：[设定冲突/角色冲突/情节冲突/时间线冲突/其他]
   - 详情：[具体冲突内容]
   - 建议：[修改建议]

2. 未解决冲突的推进情况：
   - [冲突推进情况描述]

3. 整体连贯性评估：
   - [连贯性评分1-10分]：[评分理由]

如果没有明显冲突，请返回："无明显冲突"
"""

# 卷级一致性检查提示词
VOLUME_CONSISTENCY_PROMPT = """\
请对第{volume_number}卷的内容进行全局一致性检查：

- 卷级摘要：
{volume_summary}

- 卷内所有章节摘要：
{chapter_summaries}

- 全局设定：
{novel_setting}

- 角色状态变化：
{character_evolution}

请检查以下方面：
1. 卷内情节发展的逻辑性和连贯性
2. 角色成长和变化的合理性
3. 与全局设定的一致性
4. 与未解决冲突的衔接情况
5. 卷内各章节之间的情节承接

请按照以下格式输出检查结果：
1. 卷内一致性评估：
   - 评分：[1-10分]
   - 理由：[详细说明]

2. 发现的问题：
   - [问题1：详细描述]
   - [问题2：详细描述]
   - ...

3. 改进建议：
   - [建议1：具体建议]
   - [建议2：具体建议]
   - ...
"""

# 全局一致性检查提示词
GLOBAL_CONSISTENCY_PROMPT = """\
请对整部小说进行全局一致性检查：

- 全局摘要：
{global_summary}

- 各卷摘要：
{volume_summaries}

- 全局设定：
{novel_setting}

- 角色完整弧线：
{character_arcs}

请检查以下方面：
1. 整个故事的情节连贯性和逻辑性
2. 角色发展的完整性和合理性
3. 世界观设定的一致性
4. 主题表达的统一性
5. 时间线的准确性
6. 未解决冲突的处理情况

请按照以下格式输出检查结果：
1. 全局一致性评分：[1-10分]
2. 主要优点：
   - [优点1]
   - [优点2]
   - ...
3. 主要问题：
   - [问题1：详细描述]
   - [问题2：详细描述]
   - ...
4. 改进建议：
   - [建议1：具体建议]
   - [建议2：具体建议]
   - ...
5. 整体评价：[简短总结]
"""

class ConsistencyChecker:
    """
    一致性检查器，支持章节级、卷级和全局级别的一致性检查，
    专为百万字级小说设计，提供结构化的检查结果。
    """
    
    def __init__(self, api_key: str, base_url: str, model_name: str, interface_format: str = "OpenAI"):
        """
        初始化一致性检查器
        
        Args:
            api_key: API密钥
            base_url: 模型服务地址
            model_name: 模型名称
            interface_format: 接口格式
        """
        self.api_key = api_key
        self.base_url = base_url
        self.model_name = model_name
        self.interface_format = interface_format
        self.llm_adapter = None
        
    def _get_llm_adapter(self, temperature: float = 0.3, max_tokens: int = 4096, timeout: int = 600):
        """获取LLM适配器"""
        if not self.llm_adapter:
            self.llm_adapter = create_llm_adapter(
                interface_format=self.interface_format,
                base_url=self.base_url,
                model_name=self.model_name,
                api_key=self.api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout
            )
        return self.llm_adapter
    
    def check_chapter_consistency(
        self,
        novel_setting: str,
        character_state: str,
        global_summary: str,
        chapter_text: str,
        plot_arcs: str = "",
        temperature: float = 0.3,
        max_tokens: int = 4096,
        timeout: int = 600
    ) -> dict:
        """
        检查单个章节的一致性
        
        Args:
            novel_setting: 小说设定
            character_state: 角色状态
            global_summary: 全局摘要
            chapter_text: 章节文本
            plot_arcs: 未解决冲突或剧情要点
            temperature: 模型温度
            max_tokens: 最大生成 tokens
            timeout: 超时时间
            
        Returns:
            结构化的检查结果
        """
        prompt = CONSISTENCY_PROMPT.format(
            novel_setting=novel_setting,
            character_state=character_state,
            global_summary=global_summary,
            plot_arcs=plot_arcs,
            chapter_text=chapter_text
        )

        llm_adapter = self._get_llm_adapter(temperature, max_tokens, timeout)
        
        logging.info("开始章节一致性检查...")
        response = llm_adapter.invoke(prompt)
        
        if not response:
            return {
                "status": "error",
                "message": "审校Agent无回复",
                "result": {}
            }
        
        logging.info("章节一致性检查完成")
        
        # 解析检查结果
        return {
            "status": "success",
            "message": "一致性检查完成",
            "result": {
                "raw_response": response,
                "check_type": "chapter"
            }
        }
    
    def check_volume_consistency(
        self,
        volume_number: int,
        volume_summary: str,
        chapter_summaries: dict,
        novel_setting: str,
        character_evolution: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        timeout: int = 600
    ) -> dict:
        """
        检查单卷的一致性
        
        Args:
            volume_number: 卷号
            volume_summary: 卷级摘要
            chapter_summaries: 卷内所有章节摘要
            novel_setting: 全局设定
            character_evolution: 角色状态变化
            temperature: 模型温度
            max_tokens: 最大生成 tokens
            timeout: 超时时间
            
        Returns:
            结构化的检查结果
        """
        # 格式化章节摘要
        formatted_chapter_summaries = "\n".join([
            f"第{chapter_num}章：{summary['summary']}"
            for chapter_num, summary in sorted(chapter_summaries.items(), key=lambda x: int(x[0]))
        ])
        
        prompt = VOLUME_CONSISTENCY_PROMPT.format(
            volume_number=volume_number,
            volume_summary=volume_summary,
            chapter_summaries=formatted_chapter_summaries,
            novel_setting=novel_setting,
            character_evolution=character_evolution
        )
        
        llm_adapter = self._get_llm_adapter(temperature, max_tokens, timeout)
        
        logging.info(f"开始第{volume_number}卷一致性检查...")
        response = llm_adapter.invoke(prompt)
        
        if not response:
            return {
                "status": "error",
                "message": "审校Agent无回复",
                "result": {}
            }
        
        logging.info(f"第{volume_number}卷一致性检查完成")
        
        return {
            "status": "success",
            "message": "卷级一致性检查完成",
            "result": {
                "raw_response": response,
                "check_type": "volume",
                "volume_number": volume_number
            }
        }
    
    def check_global_consistency(
        self,
        global_summary: str,
        volume_summaries: dict,
        novel_setting: str,
        character_arcs: str,
        temperature: float = 0.3,
        max_tokens: int = 8192,
        timeout: int = 1200
    ) -> dict:
        """
        检查整部小说的全局一致性
        
        Args:
            global_summary: 全局摘要
            volume_summaries: 各卷摘要
            novel_setting: 全局设定
            character_arcs: 角色完整弧线
            temperature: 模型温度
            max_tokens: 最大生成 tokens
            timeout: 超时时间
            
        Returns:
            结构化的检查结果
        """
        # 格式化卷摘要
        formatted_volume_summaries = "\n".join([
            f"第{volume_num}卷：{summary['summary']}"
            for volume_num, summary in sorted(volume_summaries.items(), key=lambda x: int(x[0]))
        ])
        
        prompt = GLOBAL_CONSISTENCY_PROMPT.format(
            global_summary=global_summary,
            volume_summaries=formatted_volume_summaries,
            novel_setting=novel_setting,
            character_arcs=character_arcs
        )
        
        llm_adapter = self._get_llm_adapter(temperature, max_tokens, timeout)
        
        logging.info("开始全局一致性检查...")
        response = llm_adapter.invoke(prompt)
        
        if not response:
            return {
                "status": "error",
                "message": "审校Agent无回复",
                "result": {}
            }
        
        logging.info("全局一致性检查完成")
        
        return {
            "status": "success",
            "message": "全局一致性检查完成",
            "result": {
                "raw_response": response,
                "check_type": "global"
            }
        }


def check_consistency(
    novel_setting: str,
    character_state: str,
    global_summary: str,
    chapter_text: str,
    api_key: str,
    base_url: str,
    model_name: str,
    temperature: float = 0.3,
    plot_arcs: str = "",
    interface_format: str = "OpenAI",
    max_tokens: int = 4096,
    timeout: int = 600
) -> str:
    """
    调用模型做简单的一致性检查。可扩展更多提示或校验规则。
    新增: 会额外检查对“未解决冲突或剧情要点”（plot_arcs）的衔接情况。
    兼容旧版接口
    """
    checker = ConsistencyChecker(api_key, base_url, model_name, interface_format)
    result = checker.check_chapter_consistency(
        novel_setting, character_state, global_summary, chapter_text, 
        plot_arcs, temperature, max_tokens, timeout
    )
    
    return result
