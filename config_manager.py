# config_manager.py
# -*- coding: utf-8 -*-
import json
import os
import threading
from llm_adapters import create_llm_adapter
from embedding_adapters import create_embedding_adapter


def load_config(config_file: str) -> dict:
    """从指定的 config_file 加载配置，若不存在则返回空字典。"""
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return {}

def save_config(config_data: dict, config_file: str) -> bool:
    """将 config_data 保存到 config_file 中，返回 True/False 表示是否成功。"""
    try:
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, ensure_ascii=False, indent=4)
        return True
    except:
        return False

def check_llm_config(interface_format, api_key, base_url, model_name, temperature, max_tokens, timeout, log_func, handle_exception_func):
    """测试当前的LLM配置是否可用"""
    def task():
        try:
            log_func("开始测试LLM配置...")
            llm_adapter = create_llm_adapter(
                interface_format=interface_format,
                base_url=base_url,
                model_name=model_name,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout
            )

            test_prompt = "Please reply 'OK'"
            response = llm_adapter.invoke(test_prompt)
            if response:
                log_func("✅ LLM配置测试成功！")
                log_func(f"测试回复: {response}")
            else:
                log_func("❌ LLM配置测试失败：未获取到响应")
        except Exception as e:
            log_func(f"❌ LLM配置测试出错: {str(e)}")
            handle_exception_func("测试LLM配置时出错")

    threading.Thread(target=task, daemon=True).start()

def check_embedding_config(api_key, base_url, interface_format, model_name, log_func, handle_exception_func):
    """测试当前的Embedding配置是否可用"""
    def task():
        try:
            log_func("开始测试Embedding配置...")
            embedding_adapter = create_embedding_adapter(
                interface_format=interface_format,
                api_key=api_key,
                base_url=base_url,
                model_name=model_name
            )

            test_text = "测试文本"
            embeddings = embedding_adapter.embed_query(test_text)
            if embeddings and len(embeddings) > 0:
                log_func("✅ Embedding配置测试成功！")
                log_func(f"生成的向量维度: {len(embeddings)}")
            else:
                log_func("❌ Embedding配置测试失败：未获取到向量")
        except Exception as e:
            log_func(f"❌ Embedding配置测试出错: {str(e)}")
            handle_exception_func("测试Embedding配置时出错")

    threading.Thread(target=task, daemon=True).start()

def get_agent_config(config_data: dict, agent_id: str) -> dict:
    """获取指定Agent的配置，若不存在则返回默认配置"""
    # 默认配置
    default_config = {
        "llm": {
            "interface_format": "openai",
            "base_url": "https://api.openai.com/v1",
            "model_name": "gpt-4o-mini",
            "api_key": "",
            "temperature": 0.7,
            "max_tokens": 4096,
            "timeout": 600
        }
    }
    
    # 从配置文件中获取Agent配置
    if "agents" in config_data and agent_id in config_data["agents"]:
        return {
            **default_config,
            **config_data["agents"][agent_id]
        }
    
    # 若Agent配置不存在，尝试使用默认配置
    if "default_agent_config" in config_data:
        return {
            **default_config,
            **config_data["default_agent_config"]
        }
    
    return default_config

def save_agent_config(config_data: dict, agent_id: str, agent_config: dict) -> dict:
    """保存指定Agent的配置"""
    if "agents" not in config_data:
        config_data["agents"] = {}
    
    config_data["agents"][agent_id] = agent_config
    return config_data

def get_all_agents_config(config_data: dict) -> dict:
    """获取所有Agent的配置"""
    return config_data.get("agents", {})

def create_default_config() -> dict:
    """创建默认配置"""
    return {
        "default_agent_config": {
            "llm": {
                "interface_format": "openai",
                "base_url": "https://api.openai.com/v1",
                "model_name": "gpt-4o-mini",
                "api_key": "",
                "temperature": 0.7,
                "max_tokens": 4096,
                "timeout": 600
            }
        },
        "agents": {
            "chief_editor_agent": {
                "llm": {
                    "interface_format": "openai",
                    "base_url": "https://api.openai.com/v1",
                    "model_name": "gpt-4o-mini",
                    "api_key": "",
                    "temperature": 0.5,  # 降低温度，提高决策的确定性
                    "max_tokens": 4096,
                    "timeout": 600
                }
            },
            "setting_agent": {
                "llm": {
                    "interface_format": "openai",
                    "base_url": "https://api.openai.com/v1",
                    "model_name": "gpt-4o-mini",
                    "api_key": "",
                    "temperature": 0.9,  # 提高温度，增强创造力
                    "max_tokens": 8192,
                    "timeout": 600
                }
            },
            "chapter_agent": {
                "llm": {
                    "interface_format": "openai",
                    "base_url": "https://api.openai.com/v1",
                    "model_name": "gpt-4o-mini",
                    "api_key": "",
                    "temperature": 0.7,  # 平衡创造力和一致性
                    "max_tokens": 8192,
                    "timeout": 600
                }
            },
            "quality_agent": {
                "llm": {
                    "interface_format": "openai",
                    "base_url": "https://api.openai.com/v1",
                    "model_name": "gpt-4o-mini",
                    "api_key": "",
                    "temperature": 0.4,  # 降低温度，提高评估的客观性
                    "max_tokens": 4096,
                    "timeout": 600
                }
            },
            "polish_agent": {
                "llm": {
                    "interface_format": "openai",
                    "base_url": "https://api.openai.com/v1",
                    "model_name": "gpt-4o-mini",
                    "api_key": "",
                    "temperature": 0.6,  # 适中温度，平衡文采和准确性
                    "max_tokens": 4096,
                    "timeout": 600
                }
            }
        },
        "embedding": {
            "interface_format": "openai",
            "base_url": "https://api.openai.com/v1",
            "model_name": "text-embedding-ada-002",
            "api_key": "",
            "retrieval_k": 4
        },
        "model_recommendations": {
            "openai": {
                "recommended_models": [
                    "gpt-4o",
                    "gpt-4o-mini",
                    "gpt-4-turbo",
                    "gpt-3.5-turbo"
                ],
                "min_model": "gpt-3.5-turbo",
                "temperature_ranges": {
                    "creative": 0.7-0.9,
                    "balanced": 0.5-0.7,
                    "consistent": 0.3-0.5
                },
                "agent_temperatures": {
                    "chief_editor_agent": 0.5,
                    "setting_agent": 0.9,
                    "chapter_agent": 0.7,
                    "quality_agent": 0.4,
                    "polish_agent": 0.6
                }
            },
            "deepseek": {
                "recommended_models": [
                    "deepseek-chat",
                    "deepseek-coder-v2"
                ],
                "min_model": "deepseek-chat",
                "temperature_ranges": {
                    "creative": 0.7-0.9,
                    "balanced": 0.5-0.7,
                    "consistent": 0.3-0.5
                },
                "agent_temperatures": {
                    "chief_editor_agent": 0.5,
                    "setting_agent": 0.9,
                    "chapter_agent": 0.7,
                    "quality_agent": 0.4,
                    "polish_agent": 0.6
                }
            },
            "gemini": {
                "recommended_models": [
                    "gemini-1.5-pro",
                    "gemini-1.5-flash"
                ],
                "min_model": "gemini-1.5-flash",
                "temperature_ranges": {
                    "creative": 0.7-0.9,
                    "balanced": 0.5-0.7,
                    "consistent": 0.3-0.5
                },
                "agent_temperatures": {
                    "chief_editor_agent": 0.5,
                    "setting_agent": 0.9,
                    "chapter_agent": 0.7,
                    "quality_agent": 0.4,
                    "polish_agent": 0.6
                }
            },
            "ollama": {
                "recommended_models": [
                    "llama3:8b",
                    "mistral:7b",
                    "phi3:4b"
                ],
                "min_model": "phi3:4b",
                "temperature_ranges": {
                    "creative": 0.8-1.0,
                    "balanced": 0.6-0.8,
                    "consistent": 0.4-0.6
                },
                "agent_temperatures": {
                    "chief_editor_agent": 0.6,
                    "setting_agent": 1.0,
                    "chapter_agent": 0.8,
                    "quality_agent": 0.5,
                    "polish_agent": 0.7
                }
            }
        },
        "other_params": {
            "topic": "",
            "genre": "玄幻",
            "num_chapters": 10,
            "word_number": 3000,
            "filepath": "",
            "chapter_num": 1
        }
    }