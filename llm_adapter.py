"""
LLM Adapter - 轻量级统一 LLM 调用模块
基于 litellm 封装，支持 OpenAI、Anthropic 等 100+ 模型
自动识别模型前缀，统一异步接口

使用方式:
    from llm_adapter import LLMAdapter

    adapter = LLMAdapter(api_key="your-key", base_url="optional-proxy")

    # 非流式
    response = await adapter.chat_completion(model="gpt-4o", messages=[...])

    # 流式
    async for chunk in adapter.chat_completion(model="claude-3-5-sonnet", messages=[...], stream=True):
        print(chunk.choices[0].delta.content, end="")

依赖:
    pip install litellm>=1.40.0

环境变量:
    OPENAI_API_KEY      - OpenAI API 密钥
    ANTHROPIC_API_KEY   - Anthropic API 密钥
"""

import logging
from typing import AsyncGenerator, Dict, List, Optional, Any, Union

import litellm
from litellm import acompletion

logger = logging.getLogger(__name__)


class LLMAdapter:
    """
    统一 LLM 调用适配器

    支持 OpenAI、Anthropic、Azure、Bedrock 等所有 LiteLLM 支持的提供商。
    通过模型前缀自动识别提供商，无需手动切换。

    模型命名规范:
        OpenAI:      "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"
        Anthropic:   "anthropic/claude-3-5-sonnet-20241022", "claude-3-opus-20240229"
        Azure:       "azure/<deployment_name>"
        Bedrock:     "bedrock/<model_id>"
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        default_model: str = "gpt-4o",
        default_temperature: float = 0.7,
        default_max_tokens: int = 4096,
        timeout: int = 300,
        drop_params: bool = True,
        num_retries: int = 2,
        **kwargs: Any,
    ):
        """
        初始化 LLM 适配器

        Args:
            api_key: API 密钥 (可选，也可通过环境变量设置)
            base_url: 自定义 API 端点 (代理地址)
            default_model: 默认模型
            default_temperature: 默认温度
            default_max_tokens: 默认最大 token 数
            timeout: 请求超时时间(秒)
            drop_params: 是否自动丢弃不支持的参数
            num_retries: 失败重试次数
        """
        self.api_key = api_key
        self.base_url = base_url
        self.default_model = default_model
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.timeout = timeout
        self.drop_params = drop_params
        self.num_retries = num_retries
        self.extra_kwargs = kwargs

    def _build_params(
        self,
        model: str,
        messages: List[Dict[str, str]],
        stream: bool = False,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        tools: Optional[List] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
        response_format: Optional[Dict] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """构建 acompletion 调用参数"""
        if not model or not isinstance(model, str):
            raise ValueError("model 不能为空且必须是字符串")
        if not messages or not isinstance(messages, list):
            raise ValueError("messages 不能为空且必须是列表")

        params: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "temperature": temperature if temperature is not None else self.default_temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.default_max_tokens,
            "timeout": self.timeout,
            "num_retries": self.num_retries,
        }

        if self.drop_params:
            params["drop_params"] = True
        if top_p is not None:
            params["top_p"] = top_p
        if tools is not None:
            params["tools"] = tools
        if tool_choice is not None:
            params["tool_choice"] = tool_choice
        if response_format is not None:
            params["response_format"] = response_format
        if self.base_url:
            params["api_base"] = self.base_url
        if self.api_key:
            params["api_key"] = self.api_key

        # 透传额外参数 (stop, seed, logprobs, etc.)
        params.update(kwargs)

        return params

    async def chat_completion(
        self,
        model: str,
        messages: List[Dict[str, str]],
        stream: bool = False,
        **kwargs: Any,
    ) -> Union[Dict[str, Any], AsyncGenerator[Dict[str, Any], None]]:
        """
        统一异步聊天补全接口

        Args:
            model: 模型名称 (支持完整格式如 "openai/gpt-4o" 或简写 "gpt-4o")
            messages: 消息列表 [{"role": "user", "content": "..."}]
            stream: 是否流式返回
            **kwargs: 其他参数 (temperature, max_tokens, tools, tool_choice, response_format 等)

        Returns:
            非流式: 完整响应字典 (OpenAI 格式)
            流式: 异步生成器，每次 yield 一个 chunk (OpenAI 流式格式)

        Examples:
            # OpenAI
            response = await adapter.chat_completion("gpt-4o", messages)

            # Anthropic (自动添加 anthropic/ 前缀)
            response = await adapter.chat_completion("anthropic/claude-3-5-sonnet-20241022", messages)

            # 带工具调用
            response = await adapter.chat_completion("gpt-4o", messages, tools=[...])

            # 流式
            async for chunk in adapter.chat_completion("gpt-4o", messages, stream=True):
                print(chunk["choices"][0]["delta"]["content"], end="")
        """
        params = self._build_params(model, messages, stream, **kwargs)

        if stream:
            return self._stream_generator(**params)
        else:
            return await self._complete(**params)

    async def _complete(self, **params: Any) -> Dict[str, Any]:
        """非流式补全 - 返回标准 OpenAI 格式字典"""
        try:
            response = await acompletion(**params)
            return self._to_dict(response)
        except Exception as e:
            logger.error("LLM 非流式请求失败: %s", e)
            raise

    async def _stream_generator(self, **params: Any) -> AsyncGenerator[Dict[str, Any], None]:
        """流式补全 - 异步生成器，每次 yield 一个 OpenAI 格式的 chunk"""
        try:
            response = await acompletion(**params)
        except Exception as e:
            logger.error("LLM 流式请求建立失败: %s", e)
            raise

        try:
            async for chunk in response:
                yield self._chunk_to_dict(chunk)
        except Exception as e:
            logger.error("LLM 流式传输中断: %s", e)
            raise

    @staticmethod
    def _strip_nulls(obj: Any) -> Any:
        """递归移除字典中值为 None 的键，对齐 OpenAI 标准输出格式"""
        if isinstance(obj, dict):
            return {k: LLMAdapter._strip_nulls(v) for k, v in obj.items() if v is not None}
        if isinstance(obj, list):
            return [LLMAdapter._strip_nulls(item) for item in obj]
        return obj

    @staticmethod
    def _to_dict(response: Any) -> Dict[str, Any]:
        """将 ModelResponse 转为标准 OpenAI 格式字典，移除多余 null 字段"""
        if hasattr(response, "model_dump"):
            d = response.model_dump()
        elif hasattr(response, "to_dict"):
            d = response.to_dict()
        else:
            d = response  # type: ignore[assignment]

        if isinstance(d, dict):
            return LLMAdapter._strip_nulls(d)
        return d  # type: ignore[return-value]

    @staticmethod
    def _chunk_to_dict(chunk: Any) -> Dict[str, Any]:
        """将流式 chunk 转为标准 OpenAI 格式字典，移除多余 null 字段"""
        if hasattr(chunk, "model_dump"):
            d = chunk.model_dump()
        elif hasattr(chunk, "to_dict"):
            d = chunk.to_dict()
        else:
            d = chunk  # type: ignore[assignment]

        if isinstance(d, dict):
            return LLMAdapter._strip_nulls(d)
        return d  # type: ignore[return-value]

    def get_supported_params(self, model: str) -> List[str]:
        """获取指定模型支持的 OpenAI 参数列表"""
        try:
            return litellm.get_supported_openai_params(model)  # type: ignore[return-value]
        except Exception:
            return []


# ---------------------------------------------------------------------------
# 快捷函数
# ---------------------------------------------------------------------------

async def quick_chat(
    model: str,
    message: str,
    system_prompt: Optional[str] = None,
    api_key: Optional[str] = None,
    **kwargs: Any,
) -> str:
    """
    快捷聊天函数 - 一行代码完成对话

    Args:
        model: 模型名称
        message: 用户消息
        system_prompt: 系统提示词 (可选)
        api_key: API 密钥 (可选)

    Returns:
        助手回复的纯文本内容

    Example:
        reply = await quick_chat("gpt-4o", "你好")
        reply = await quick_chat("anthropic/claude-3-5-sonnet-20241022", "你好", system_prompt="你是一个诗人")
    """
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": message})

    adapter = LLMAdapter(api_key=api_key)
    response = await adapter.chat_completion(model, messages, **kwargs)

    return response["choices"][0]["message"]["content"]  # type: ignore[index]
