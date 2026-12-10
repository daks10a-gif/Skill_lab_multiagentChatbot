# AI Multi-Agent Nutrition Helper

Multi-agent Chainlit chatbot built with the OpenAI Agents SDK, ChromaDB RAG (`nutrition_db`), Exa AI Web Search MCP, SQLite short-term session memory, input guardrails, and credential authentication.

## Quick Local Run

1. Open `.env` in the root folder and fill in `OPENAI_API_KEY`, `EXA_API_KEY`, and `CHAINLIT_AUTH_SECRET` (generate the secret via `cd multi_agent_chatbot && chainlit create-secret`).
2. Start the chatbot:
   ```bash
   cd multi_agent_chatbot
   chainlit run agentic_chatbot.py --port 10000 --host 0.0.0.0
   ```
3. Open `http://localhost:10000` and log in with your `CHAINLIT_USERNAME` and `CHAINLIT_PASSWORD` (default: `admin` / `admin`).

## Render Deployment Settings

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `cd multi_agent_chatbot && chainlit run agentic_chatbot.py --port 10000 --host 0.0.0.0`
- **Environment Variables:** `OPENAI_API_KEY`, `OPENAI_DEFAULT_MODEL=gpt-5-nano`, `EXA_API_KEY`, `CHAINLIT_AUTH_SECRET`, `CHAINLIT_USERNAME`, `CHAINLIT_PASSWORD`, `PYTHON_VERSION=3.13.5`
