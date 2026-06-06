"""
使用示例：如何在其他项目中调用 llm_adapter

环境变量配置:
    export OPENAI_API_KEY="sk-..."
    export ANTHROPIC_API_KEY="sk-ant-..."

或在代码中初始化时传入:
    adapter = LLMAdapter(api_key="your-key")
"""

import asyncio

from llm_adapter import LLMAdapter, quick_chat


async def example_openai():
    """示例 1: 调用 OpenAI GPT-4o (非流式)"""
    adapter = LLMAdapter()

    response = await adapter.chat_completion(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "你是一个有用的助手"},
            {"role": "user", "content": "用 Python 写一个快速排序，加中文注释"},
        ],
        temperature=0.7,
        max_tokens=1000,
    )

    print("=== OpenAI GPT-4o (非流式) ===")
    print(response["choices"][0]["message"]["content"])
    print(f"Token 用量: {response['usage']}")
    print()


async def example_claude():
    """示例 2: 调用 Anthropic Claude (非流式)"""
    adapter = LLMAdapter()

    response = await adapter.chat_completion(
        model="anthropic/claude-3-5-sonnet-20241022",
        messages=[
            {"role": "user", "content": "用一句话解释什么是递归"},
        ],
    )

    print("=== Anthropic Claude (非流式) ===")
    print(response["choices"][0]["message"]["content"])
    print()


async def example_stream_openai():
    """示例 3: OpenAI 流式输出"""
    adapter = LLMAdapter()

    print("=== 流式输出 (GPT-4o) ===")
    async for chunk in adapter.chat_completion(
        model="gpt-4o",
        messages=[{"role": "user", "content": "写一首关于 AI 的短诗"}],
        stream=True,
    ):
        content = chunk["choices"][0]["delta"].get("content")
        if content:
            print(content, end="", flush=True)
    print("\n")


async def example_stream_claude():
    """示例 4: Claude 流式输出"""
    adapter = LLMAdapter()

    print("=== 流式输出 (Claude) ===")
    async for chunk in adapter.chat_completion(
        model="anthropic/claude-3-5-sonnet-20241022",
        messages=[{"role": "user", "content": "写一个 Python 装饰器的例子"}],
        stream=True,
    ):
        content = chunk["choices"][0]["delta"].get("content")
        if content:
            print(content, end="", flush=True)
    print("\n")


async def example_with_tools():
    """示例 5: 带工具调用 (Function Calling)"""
    adapter = LLMAdapter()

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "获取指定城市的天气信息",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "城市名称，如 北京"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "温度单位"},
                    },
                    "required": ["location"],
                },
            },
        }
    ]

    response = await adapter.chat_completion(
        model="gpt-4o",
        messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
        tools=tools,
        tool_choice="auto",
    )

    print("=== 工具调用 (Function Calling) ===")
    msg = response["choices"][0]["message"]
    if msg.get("tool_calls"):
        print(f"模型请求调用工具: {msg['tool_calls'][0]['function']['name']}")
        print(f"参数: {msg['tool_calls'][0]['function']['arguments']}")
    else:
        print(f"模型回复: {msg['content']}")
    print()


async def example_json_mode():
    """示例 6: JSON 模式输出"""
    adapter = LLMAdapter()

    response = await adapter.chat_completion(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "你是一个 JSON 助手，只输出合法 JSON"},
            {"role": "user", "content": "列出 3 种编程语言及其创始人，用 JSON 数组格式返回"},
        ],
        response_format={"type": "json_object"},
    )

    print("=== JSON 模式输出 ===")
    print(response["choices"][0]["message"]["content"])
    print()


async def example_quick_function():
    """示例 7: 使用快捷函数 quick_chat"""
    print("=== 快捷函数 quick_chat ===")
    reply = await quick_chat("gpt-4o", "用一句话介绍 Python")
    print(reply)
    print()


async def main():
    """运行所有示例"""
    print("=" * 60)
    print("  LLM Adapter 使用示例")
    print("=" * 60)
    print()

    await example_openai()
    await example_claude()
    await example_stream_openai()
    await example_stream_claude()
    await example_with_tools()
    await example_json_mode()
    await example_quick_function()


if __name__ == "__main__":
    asyncio.run(main())
