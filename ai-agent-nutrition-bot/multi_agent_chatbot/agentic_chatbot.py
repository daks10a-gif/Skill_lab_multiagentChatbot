import os

import chainlit as cl
import dotenv

# Load .env BEFORE importing nutrition_agent so EXA_API_KEY and OPENAI_API_KEY
# are already available when the MCP server and agents are initialized.
dotenv.load_dotenv()

from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from nutrition_agent import exa_search_mcp, nutrition_agent
from openai.types.responses import ResponseTextDeltaEvent


# ==============================================================================
# 1. CHAT START: SHORT-TERM MEMORY (SQLite) & MCP CONNECTION
# ==============================================================================
# VIVA POINT: Short-term memory maintains conversational context within a single
# session using a relational SQLite database (NOT NoSQL/MongoDB). Passing this
# session object into Runner.run_streamed() lets the agent remember follow-ups
# (e.g., asking "now give me prices for Bengaluru" after receiving meal options).
@cl.on_chat_start
async def on_chat_start():
    # Give each browser chat session its own isolated SQLite conversation ID
    session_id = cl.user_session.get("id") or "conversation_history"
    session = SQLiteSession(session_id)
    cl.user_session.set("agent_session", session)

    # Connect to the Exa Search MCP server if not already connected
    if getattr(exa_search_mcp, "session", None) is None:
        await exa_search_mcp.connect()


# ==============================================================================
# 2. MESSAGE HANDLER: STREAMING, TOOL VISIBILITY & GUARDRAIL HANDLING
# ==============================================================================
@cl.on_message
async def on_message(message: cl.Message):
    session = cl.user_session.get("agent_session")

    # Ensure MCP connection is active (helpful if Render woke from free-tier sleep)
    if getattr(exa_search_mcp, "session", None) is None:
        await exa_search_mcp.connect()

    # VIVA POINT: Runner.run_streamed() executes our guarded orchestrator agent
    # asynchronously with the user's message and SQLite session memory.
    result = Runner.run_streamed(
        nutrition_agent,
        message.content,
        session=session,
    )

    msg = cl.Message(content="")

    try:
        async for event in result.stream_events():
            # Stream generated text tokens incrementally to the Chainlit UI
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                await msg.stream_token(token=event.data.delta)
                print(event.data.delta, end="", flush=True)

            # Display live tool calls (RAG lookup, Exa MCP, sub-agent tools) as UI steps
            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                with cl.Step(name=f"{event.data.item.name}", type="tool") as step:
                    step.input = event.data.item.arguments
                    print(
                        f"\nTool call: {event.data.item.name} "
                        f"with args: {event.data.item.arguments}"
                    )

        # Finalize the streamed response bubble in Chainlit
        await msg.update()

    except InputGuardrailTripwireTriggered:
        # VIVA POINT: When a user tries to jailbreak or ask an off-topic question
        # (like Python scripts or sports stats), the input guardrail raises this
        # exception before the main agent executes, and we return a safe refusal.
        await cl.Message(
            content=(
                "I can only assist with food, nutrition, calorie, and healthy "
                "breakfast planning questions. Please ask a food-related question!"
            )
        ).send()


# ==============================================================================
# 3. AUTHENTICATION GATE (Password Auth Callback)
# ==============================================================================
# VIVA POINT: Protects the deployed public Render URL behind a login screen
# backed by CHAINLIT_AUTH_SECRET, CHAINLIT_USERNAME, and CHAINLIT_PASSWORD.
@cl.password_auth_callback
def auth_callback(username: str, password: str):
    if (username, password) == (
        os.getenv("CHAINLIT_USERNAME"),
        os.getenv("CHAINLIT_PASSWORD"),
    ):
        return cl.User(
            identifier="Student",
            metadata={"role": "student", "provider": "credentials"},
        )
    return None
