# ReAct Agent
# The goal is to create a robust reasoning and acting agent

from typing import TypedDict, List, Annotated, Sequence
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, ToolMessage, SystemMessage  # ToolMessage- It is a type of message passed by to the LLM after the tool has been called, such as the content and the tool_call_id,   # SystemMessage- Message for providing instruction to the LLM,  # BaseMessage- The foundation class for all message types in LangGraph (like a parent class for all other message class)
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages     # add-message reducer - To automatically handle the state updates for sequences such as by adding new messages to a chat history
from langgraph.prebuilt import ToolNode

load_dotenv()


# Annotated - provides additional context without affecting the type itself

# email = Annotated[str, "This should be a valid email format!"]
# print(email.__metadata__)


# Sequence - Ordered Sequence
# name = Sequence[str]
# the name variable should be an ordered sequence of str's, it can dict, list, tuple etc. etc.


# Reducer Function
# Rule that controls how updates from nodes are combined with the existing state.
# Tells us how to merge new data into the current state
# Without a reducer, updates would have replaced the existing value entirely!

# Without a add_message reducer
# state = {"messages": ["Hi!"]}
# update = {"messages": ["Nice to meet you!"]}
# new_state = {"messages": ["Nice to meet you!"]}

# With a add_message reducer
# state = {"messages": ["Hi!"]}
# update = {"messages": ["Nice to meet you!"]}
# new_state = {"messages": ["Hi!", "Nice to meet you!"]}


# Defining State Schema

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


# Creating Tools

@tool             # Creating Tools using decorator function
def add(a: int, b: int):
    """This is an addition function that adds 2 numbers"""         #For creating tools its mandatory to add docstring
    return a + b

@tool
def subtract(a: int, b: int):
    """This is a Subtraction function that subtracts 2 numbers"""
    return a - b

@tool
def multiply(a: int, b: int):
    """This is a multiplication function that multiplies 2 numbers"""
    return a * b

tools = [add, subtract, multiply] # Creating list of tools


# Initializing the model and giving it access to tools

llm = ChatOpenAI(model="gpt-5-nano").bind_tools(tools)  # To tell our llm that these are the tools you can use


# Defining Node functions

def model_call(state:AgentState) -> AgentState:
    system_prompt = SystemMessage(content="You are  my AI assistant, please answer my query to the best of your knowledge")
    response = llm.invoke([system_prompt] + state["messages"])
    return {"messages": [response]}

def should_continue(state: AgentState) -> str:
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"


# Intializing the Graph

graph = StateGraph(AgentState)

graph.add_node("agent", model_call)

# Creating Tool node
tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)

graph.set_entry_point("agent")

graph.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "tools",
        "end": END
    }
)

graph.add_edge("tools", "agent")

app = graph.compile()


def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {"messages": [("user", "Add 40 + 12,  and then multiply the result by 21, also tell me a joke")]}
print_stream(app.stream(inputs, stream_mode="values"))