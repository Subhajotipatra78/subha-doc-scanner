import asyncio
import os
import sys
from dotenv import load_dotenv

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

MCP_SERVER_PATH = os.path.join(os.path.dirname(__file__), "mcp_server.py")

SYSTEM_PROMPT = (
    "You are an intelligent AI Document Scanner assistant. "
    "Use your MCP tools to scan new files, list indexed documents, and search document contents. "
    "Always ground your answers in the retrieved document chunks and cite the source file."
)


def build_langgraph_agent(tools):
    """Builds a LangGraph ReAct workflow (Agent Node <-> Tool Node)."""
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph_builder = StateGraph(MessagesState)
    graph_builder.add_node("agent", agent_node)
    graph_builder.add_node("tools", ToolNode(tools))

    graph_builder.add_edge(START, "agent")
    graph_builder.add_conditional_edges("agent", tools_condition)
    graph_builder.add_edge("tools", "agent")

    return graph_builder.compile()


async def run_agent_query(user_query: str) -> str:
    """Connects to the MCP server over stdio, runs the LangGraph agent, and returns the final answer."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[MCP_SERVER_PATH],
        env=os.environ.copy(),
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await load_mcp_tools(session)
            graph = build_langgraph_agent(tools)
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content=user_query)]}
            )
            tools_used = []
            for msg in result["messages"]:
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        tools_used.append(f"{tc['name']}({tc['args']})")

            raw_content = result["messages"][-1].content
            if isinstance(raw_content, list):
                answer_text = "".join(
                    block.get("text", "") for block in raw_content if isinstance(block, dict)
                )
            else:
                answer_text = str(raw_content)

            return answer_text, tools_used


if __name__ == "__main__":
    question = "Which invoice is overdue and how much is it?"
    print(f"User: {question}\n")
    answer, tools_used = asyncio.run(run_agent_query(question))
    print(f"\nAgent Answer:\n{answer}")