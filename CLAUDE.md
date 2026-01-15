# srt-tool-agents-lite - Claude Agent Context

## Quick Summary

**What**: Minimal fork of [ToolAgents](https://github.com/Maximilian-Winter/ToolAgents) for OpenAI-compatible function calling.

**Why**: Original ToolAgents pulls in 1.1GB+ of dependencies (torch, sentence-transformers, Google/Anthropic/Mistral SDKs). This fork is 24MB.

**For**: srt-data-layer Phase 5 (tool-calling agents with vLLM backend).

---

## Package Structure

```
src/srt_tool_agents/
├── __init__.py              # Main exports
├── function_tool.py         # FunctionTool, ToolRegistry, processors
├── agents/
│   └── chat_tool_agent.py   # ChatToolAgent, AsyncChatToolAgent
├── messages/
│   └── chat_message.py      # ChatMessage, ToolCallContent, etc.
├── provider/
│   ├── llm_provider.py      # Base provider classes, ProviderSettings
│   └── openai_provider.py   # OpenAI-compatible provider (works with vLLM)
└── utilities/
    └── pydantic_utilities.py # Pydantic model helpers for tool schemas
```

---

## Core Concepts

### 1. FunctionTool - Wrap functions as LLM tools

Three ways to create tools:

```python
from srt_tool_agents import FunctionTool

# Method 1: From a function with docstring (most common)
def search_documents(query: str, limit: int = 5) -> str:
    """
    Search documents using semantic similarity.

    Args:
        query: The search query
        limit: Maximum results to return
    """
    return f"Found {limit} results for: {query}"

tool = FunctionTool(search_documents)

# Method 2: From a Pydantic model with run() method
from pydantic import BaseModel, Field

class Calculator(BaseModel):
    """Perform math operations."""
    a: float = Field(..., description="First number")
    b: float = Field(..., description="Second number")

    def run(self):
        return self.a + self.b

tool = FunctionTool(Calculator)

# Method 3: From OpenAI tool schema + callable
openai_spec = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name"}
            },
            "required": ["location"]
        }
    }
}
tool = FunctionTool.from_openai_tool(openai_spec, my_weather_function)
```

### 2. ToolRegistry - Manage multiple tools

```python
from srt_tool_agents import ToolRegistry

registry = ToolRegistry()
registry.add_tool(tool1)
registry.add_tools([tool2, tool3])

# Get tools in OpenAI format for API calls
openai_tools = registry.get_openai_tools()
```

### 3. ChatToolAgent - Agent loop with tool execution

```python
from srt_tool_agents import ChatToolAgent, ChatMessage, OpenAIChatAPI

# Create provider (works with vLLM, OpenAI, any OpenAI-compatible endpoint)
api = OpenAIChatAPI(
    api_key="not-needed-for-vllm",
    model="Qwen/Qwen3-4B-Instruct",
    base_url="http://vllm.inference.svc.cluster.local:8000/v1"
)

# Create agent
agent = ChatToolAgent(chat_api=api)

# Configure settings
settings = api.get_default_settings()
settings.temperature = 0.3
settings.top_p = 0.9

# Create messages
messages = [
    ChatMessage.create_system_message("You are a helpful assistant."),
    ChatMessage.create_user_message("Search for Python tutorials")
]

# Get response (automatically handles tool calls)
response = agent.get_response(messages, tool_registry=registry, settings=settings)
print(response.response)
```

### 4. Async Support

```python
from srt_tool_agents import AsyncChatToolAgent, AsyncOpenAIChatAPI

api = AsyncOpenAIChatAPI(
    api_key="...",
    model="...",
    base_url="..."
)

agent = AsyncChatToolAgent(chat_api=api)

async def main():
    response = await agent.get_response(messages, tool_registry=registry)
    print(response.response)
```

### 5. Human Confirmation (Optional)

```python
from srt_tool_agents import FunctionTool, cli_confirmation_handler

tool = FunctionTool(dangerous_function)
tool.enable_confirmation("This will modify files")
tool.set_confirmation_handler(cli_confirmation_handler)
```

---

## Key Differences from Original ToolAgents

| Feature | Original ToolAgents | srt-tool-agents-lite |
|---------|---------------------|----------------------|
| **Size** | 1.1GB+ | 24MB |
| **Providers** | OpenAI, Anthropic, Google, Mistral, Groq | OpenAI-compatible only |
| **Dependencies** | torch, transformers, sentence-transformers | pydantic, openai, httpx |
| **Import path** | `from ToolAgents import ...` | `from srt_tool_agents import ...` |
| **Message import** | `ToolAgents.data_models.messages` | `srt_tool_agents.messages` |
| **Knowledge/RAG** | Included | Removed (use srt-data-layer) |
| **Semantic memory** | Included | Removed |
| **GBNF grammar** | Included | Removed |

---

## Dependencies

```toml
dependencies = [
    "pydantic>=2.5.0",      # Schema generation
    "openai>=1.0.0",        # OpenAI-compatible API client
    "docstring-parser>=0.15", # Parse function docstrings
    "httpx>=0.26.0",        # HTTP client
]
```

---

## Integration with srt-data-layer

This package is designed for Phase 5 of srt-data-layer:

```python
# In srt-data-layer, create tools for the agent
from srt_tool_agents import FunctionTool, ToolRegistry

def semantic_search(query: str, collection: str = "default", limit: int = 5) -> str:
    """
    Search the knowledge base using semantic similarity.

    Args:
        query: The search query
        collection: Which collection to search
        limit: Maximum results
    """
    # Call your existing semantic search endpoint
    results = data_layer_client.search(query, collection, limit)
    return json.dumps(results)

def ingest_document(content: str, metadata: dict = None) -> str:
    """
    Ingest a document into the knowledge base.

    Args:
        content: Document content to ingest
        metadata: Optional metadata for the document
    """
    result = data_layer_client.ingest(content, metadata)
    return f"Ingested document: {result['id']}"

# Register tools
registry = ToolRegistry()
registry.add_tools([
    FunctionTool(semantic_search),
    FunctionTool(ingest_document),
])
```

---

## Testing

```bash
# Install with dev dependencies
uv pip install -e ".[dev]"

# Run tests
pytest

# Type checking
ruff check .
```

---

## Common Patterns

### Streaming Responses

```python
for chunk in agent.get_streaming_response(messages, tool_registry=registry):
    if chunk.chunk:
        print(chunk.chunk, end="", flush=True)
    if chunk.has_tool_call:
        print(f"\n[Tool call: {chunk.get_tool_name()}]")
    if chunk.finished:
        print("\n[Done]")
```

### Pre/Post Processors

```python
def log_params(params):
    print(f"Calling with: {params}")
    return params

def format_result(result):
    return f"Result: {result}"

tool = FunctionTool(
    my_function,
    pre_processors=[log_params],
    post_processors=[format_result]
)
```

### Custom Provider Settings

```python
settings = api.get_default_settings()
settings.temperature = 0.7
settings.top_p = 0.95
settings.max_tokens = 2048
settings.set_extra_body({"stop": ["\n\n"]})
```

---

## Troubleshooting

### "Module not found" errors
Make sure you're importing from `srt_tool_agents`, not `ToolAgents`:
```python
# Wrong
from ToolAgents import FunctionTool

# Correct
from srt_tool_agents import FunctionTool
```

### Tool not being called
1. Check the function has a proper docstring with Args section
2. Verify the tool is in the registry: `print(registry.get_openai_tools())`
3. Ensure the model supports function calling (Qwen3-4B does)

### vLLM connection issues
```python
# Test the connection directly
import openai
client = openai.OpenAI(
    api_key="not-needed",
    base_url="http://vllm.inference.svc.cluster.local:8000/v1"
)
print(client.models.list())
```

---

## Claude Code Configuration

**Commands** (`.claude/commands/`):
- No custom commands configured yet

**MCP Tools** (`.mcp.json`):
- `time` - Date calculations
- `calculator` - Math operations
- `github` - PR/issue management
- `gitea` - Gitea PR/issue management

---

## Credits

Based on [ToolAgents](https://github.com/Maximilian-Winter/ToolAgents) by Maximilian Winter.

Forked and minimized by SolidRusT Networks for use with vLLM inference platform.
