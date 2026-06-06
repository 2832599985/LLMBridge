# LLMBridge

轻量级统一 LLM 调用模块，基于 [litellm](https://github.com/BerriAI/litellm) 封装。

一个 `import` 解决 OpenAI / Anthropic / Azure / Bedrock 等 100+ 模型的调用问题，无需部署网关服务。

## 特性

- **统一接口** — 无论 GPT 还是 Claude，都用同一个 `chat_completion()` 方法
- **自动识别** — 通过模型前缀自动路由到对应提供商（`gpt-4o` → OpenAI，`anthropic/claude-3-5-sonnet` → Anthropic）
- **双模式输出** — 非流式返回标准字典，流式返回异步生成器，格式完全对齐 OpenAI API
- **零部署** — 纯 Python 模块，`import` 即用，不需要 Docker / Proxy / Gateway
- **免维护** — 通过 `pip install --upgrade litellm` 自动更新底层协议支持
- **类型安全** — 完整的 Python 类型注解

## 快速开始

### 1. 安装依赖

```bash
pip install litellm>=1.40.0
```

或在项目的 `requirements.txt` 中添加：

```
litellm>=1.40.0
```

> **自动更新协议**：只需执行 `pip install --upgrade litellm`，即可获取最新的模型支持和 API 协议变更，无需修改任何代码。

### 2. 配置环境变量

```bash
# OpenAI
export OPENAI_API_KEY="sk-..."

# Anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# 如需走代理，可在代码中通过 base_url 参数指定
```

### 3. 将 `llm_adapter.py` 复制到你的项目中

```bash
cp llm_adapter.py /path/to/your/project/
```

## 使用方式

### 非流式调用

```python
import asyncio
from llm_adapter import LLMAdapter

async def main():
    adapter = LLMAdapter()

    # OpenAI
    response = await adapter.chat_completion(
        model="gpt-4o",
        messages=[{"role": "user", "content": "你好"}],
    )
    print(response["choices"][0]["message"]["content"])

    # Anthropic
    response = await adapter.chat_completion(
        model="anthropic/claude-3-5-sonnet-20241022",
        messages=[{"role": "user", "content": "你好"}],
    )
    print(response["choices"][0]["message"]["content"])

asyncio.run(main())
```

### 流式调用

```python
async for chunk in adapter.chat_completion(
    model="gpt-4o",
    messages=[{"role": "user", "content": "写一首诗"}],
    stream=True,
):
    content = chunk["choices"][0]["delta"].get("content")
    if content:
        print(content, end="", flush=True)
```

### 工具调用 (Function Calling)

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "城市名"},
                },
                "required": ["location"],
            },
        },
    }
]

response = await adapter.chat_completion(
    model="gpt-4o",
    messages=[{"role": "user", "content": "北京天气怎么样？"}],
    tools=tools,
    tool_choice="auto",
)
```

### JSON 模式

```python
response = await adapter.chat_completion(
    model="gpt-4o",
    messages=[{"role": "user", "content": "列出3种编程语言，用JSON返回"}],
    response_format={"type": "json_object"},
)
```

### 快捷函数

```python
from llm_adapter import quick_chat

# 一行代码完成对话
reply = await quick_chat("gpt-4o", "用一句话介绍 Python")
print(reply)

# 带系统提示词
reply = await quick_chat(
    "anthropic/claude-3-5-sonnet-20241022",
    "写一首诗",
    system_prompt="你是一个诗人",
)
```

## API 参考

### LLMAdapter

```python
LLMAdapter(
    api_key: str | None = None,        # API 密钥（也可通过环境变量设置）
    base_url: str | None = None,       # 自定义 API 端点（代理地址）
    default_model: str = "gpt-4o",     # 默认模型
    default_temperature: float = 0.7,  # 默认温度
    default_max_tokens: int = 4096,    # 默认最大 token 数
    timeout: int = 300,                # 请求超时（秒）
    drop_params: bool = True,          # 自动丢弃不支持的参数
    num_retries: int = 2,              # 失败重试次数
)
```

### chat_completion()

```python
await adapter.chat_completion(
    model: str,              # 模型名称
    messages: list[dict],    # 消息列表
    stream: bool = False,    # 是否流式
    temperature: float,      # 温度
    max_tokens: int,         # 最大 token 数
    top_p: float,            # 采样概率
    tools: list,             # 工具定义
    tool_choice: str,        # 工具选择策略
    response_format: dict,   # 输出格式（如 JSON 模式）
    **kwargs,                # 其他 OpenAI 兼容参数
)
```

**返回值：**
- `stream=False` → `dict`（OpenAI Chat Completions 标准格式）
- `stream=True` → `AsyncGenerator[dict, None]`（每个 chunk 为 OpenAI 流式格式）

### 支持的模型前缀

| 前缀 | 提供商 | 示例 |
|---|---|---|
| `gpt-4o`, `gpt-4-turbo` | OpenAI | `gpt-4o` |
| `anthropic/` | Anthropic | `anthropic/claude-3-5-sonnet-20241022` |
| `azure/` | Azure OpenAI | `azure/my-deployment` |
| `bedrock/` | AWS Bedrock | `bedrock/anthropic.claude-3` |
| `vertex_ai/` | Google Vertex AI | `vertex_ai/gemini-pro` |

完整列表参考 [litellm 文档](https://docs.litellm.ai/docs/)。

## 项目结构

```
LLMBridge/
├── llm_adapter.py      # 核心模块（直接复制到其他项目使用）
├── main.py             # 完整使用示例
├── requirements.txt    # 依赖声明
└── README.md           # 本文档
```

## 许可

MIT
