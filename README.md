# langchain-qubrid

LangChain chat model for [Qubrid AI](https://www.qubrid.com). It gives LangChain and LangGraph apps access to GPT-OSS, Nemotron, Qwen, DeepSeek, GLM, Kimi, and MiniMax models with one API key.

## Install

```bash
pip install -U langchain-qubrid
```

Create an API key in the [Qubrid console](https://app.qubrid.com) and export it:

```bash
export QUBRID_API_KEY="your-qubrid-api-key"
```

## Chat

```python
from langchain_qubrid import ChatQubrid

model = ChatQubrid(model="openai/gpt-oss-120b", max_tokens=2000)

print(model.invoke("Say hello in five words").text)
```

Use any chat model ID from the [model list](https://www.qubrid.com/models).

## Stream

```python
for chunk in model.stream("Name three uses for a paper clip"):
    print(chunk.text, end="", flush=True)
```

## Call tools

```python
from langchain_core.tools import tool


@tool
def get_weather(city: str) -> str:
    """Get the weather in a city."""
    return f"It is sunny in {city}."


reply = model.bind_tools([get_weather]).invoke("What is the weather in Austin?")
print(reply.tool_calls)
```

## Structured output

```python
from pydantic import BaseModel


class City(BaseModel):
    name: str
    country: str


print(model.with_structured_output(City).invoke("Which city has the Eiffel Tower?"))
```

MiniMax models can call tools, but they don't always follow a forced `tool_choice`. Structured output relies on one, so pick another model when every reply must match the schema.

With Nemotron models and several tools, name the tool when you know which one you need (`tool_choice="get_weather"`). With `tool_choice="any"`, a call can use more tokens.

## Agents with LangGraph

```bash
pip install -U langgraph
```

```python
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

agent = model.bind_tools([get_weather])


def call_model(state: MessagesState) -> dict:
    return {"messages": [agent.invoke(state["messages"])]}


graph = StateGraph(MessagesState)
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode([get_weather]))
graph.add_edge(START, "model")
graph.add_conditional_edges("model", tools_condition)
graph.add_edge("tools", "model")
app = graph.compile()

result = app.invoke({"messages": [("user", "What is the weather in Austin?")]})
print(result["messages"][-1].text)
```

## Thinking

Many of these models think before they answer. The thinking text is in `reply.additional_kwargs["reasoning_content"]`, and it appears as `reasoning` blocks in `reply.content_blocks`. It counts toward `max_tokens`, so leave room for both.

## Settings

| Setting | Environment variable | Default |
|---|---|---|
| `api_key` | `QUBRID_API_KEY` | none, required |
| `base_url` | `QUBRID_API_BASE` | `https://api.qubrid.com/v1` |

`ChatQubrid` also takes the usual LangChain settings, such as `temperature`, `timeout`, and `max_retries`.

## Help

Read the [Qubrid docs](https://www.qubrid.com/docs) or open an issue in this repository.
