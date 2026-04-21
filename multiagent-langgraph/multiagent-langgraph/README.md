# Multi-Agent LangGraph Workflow

A **production-grade multi-agent system** built with LangGraph for automated decision-making. Four specialized agents collaborate in a stateful, graph-orchestrated pipeline with quality-gated retry logic.

## Agent Architecture

```
                    ┌─────────────┐
                    │   Router    │  Classifies query type
                    │   Agent     │  (factual / analytical / comparative)
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  Research   │  Retrieves relevant context
                    │   Agent     │  for the query
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  Reasoning  │◄──────────────────┐
                    │   Agent     │  Generates answer  │ retry
                    └──────┬──────┘                    │
                           │                           │
                    ┌──────▼──────┐          quality < 0.75
                    │   Critic    │  Scores answer      │
                    │   Agent     │  quality 0.0–1.0 ───┘
                    └──────┬──────┘
                           │ quality >= 0.75
                           ▼
                          END
```

## Features

- **4 Specialized Agents**: Router → Research → Reasoning → Critic
- **Stateful Graph Orchestration**: LangGraph `StateGraph` with typed `AgentState`
- **Conditional Retry Loop**: Critic agent triggers re-reasoning if quality score < 0.75
- **Graceful Degradation**: Force-finalize node handles max-retry exhaustion
- **Full Agent Trace**: Every agent logs its action, tokens, and decisions
- **Token Cost Tracking**: Cumulative token usage across all LLM calls
- **FastAPI Backend**: REST API with Swagger docs
- **Docker Ready**: Single-command containerized deployment

## Tech Stack

| Layer | Technology |
|---|---|
| Agent Orchestration | LangGraph |
| LLM Calls | LangChain + OpenAI (GPT-3.5-turbo) |
| API Framework | FastAPI |
| State Management | TypedDict (AgentState) |
| Testing | pytest |
| Containerization | Docker |

## Getting Started

### 1. Clone and Setup

```bash
git clone https://github.com/sravya1605/multiagent-langgraph.git
cd multiagent-langgraph

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Run the API

```bash
uvicorn app.main:app --port 8001 --reload
```

API live at `http://localhost:8001`  
Swagger docs at `http://localhost:8001/docs`

### 4. Docker Deployment

```bash
docker build -t multiagent-api .
docker run -p 8001:8001 --env-file .env multiagent-api
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API info + agent list |
| GET | `/health` | Health check |
| POST | `/run` | Execute full multi-agent pipeline |
| GET | `/graph/schema` | Returns graph node/edge structure |

### Example Usage

**Run the multi-agent pipeline:**
```bash
curl -X POST http://localhost:8001/run \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the advantages of RAG over fine-tuning LLMs?", "max_retries": 2}'
```

**Response:**
```json
{
  "query": "What are the advantages of RAG over fine-tuning LLMs?",
  "final_answer": "RAG offers several key advantages over fine-tuning...",
  "agent_trace": [
    {"agent": "RouterAgent", "action": "Classified query as: 'comparative'", "tokens": 45},
    {"agent": "ResearchAgent", "action": "Retrieved 4 context items", "tokens": 210},
    {"agent": "ReasoningAgent", "action": "Generated draft answer (attempt 1)", "tokens": 380},
    {"agent": "CriticAgent", "action": "Quality score: 0.88 | ACCEPTED", "tokens": 195}
  ],
  "tokens_used": 830,
  "quality_score": 0.88
}
```

## Running Tests

```bash
pytest tests/ -v
```

## Project Structure

```
multiagent-langgraph/
├── agents/
│   ├── __init__.py
│   ├── state.py       # Shared AgentState TypedDict
│   ├── agents.py      # All 4 agent implementations
│   └── graph.py       # LangGraph graph builder + conditional edges
├── app/
│   ├── __init__.py
│   ├── main.py        # FastAPI routes
│   └── config.py      # Pydantic settings
├── tests/
│   └── test_agents.py # Unit + API tests
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## How the Retry Loop Works

1. **ReasoningAgent** generates a draft answer
2. **CriticAgent** scores it across accuracy, completeness, and clarity (0.0–1.0)
3. If `overall_score >= 0.75` → answer is accepted → `END`
4. If `overall_score < 0.75` AND retries remaining → back to **ReasoningAgent** with feedback
5. If max retries exhausted → **ForceFinalize** promotes best draft → `END`

This mirrors production AI systems where output quality gates determine workflow routing.
