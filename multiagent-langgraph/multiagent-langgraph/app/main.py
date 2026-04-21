"""
Multi-Agent Research & Answer System
Built with LangGraph for stateful, graph-based agent orchestration.

Agents:
  1. Router Agent    — classifies the query and decides workflow path
  2. Research Agent  — retrieves relevant context (web search / RAG)
  3. Reasoning Agent — synthesizes retrieved context into a structured answer
  4. Critic Agent    — validates the answer for quality and completeness
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
import logging
import uvicorn

from agents.graph import build_agent_graph
from agents.state import AgentState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

agent_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent_graph
    logger.info("Compiling LangGraph agent graph...")
    agent_graph = build_agent_graph()
    logger.info("Agent graph compiled and ready.")
    yield


app = FastAPI(
    title="Multi-Agent LangGraph API",
    description="Production-grade multi-agent system with LangGraph for automated decision-making",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    query: str
    max_retries: int = 2


class AgentRunResponse(BaseModel):
    query: str
    final_answer: str
    agent_trace: list[dict]
    tokens_used: int
    quality_score: float


@app.get("/")
def root():
    return {
        "message": "Multi-Agent LangGraph API is running",
        "agents": ["Router", "Research", "Reasoning", "Critic"],
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "healthy", "graph_ready": agent_graph is not None}


@app.post("/run", response_model=AgentRunResponse)
async def run_agent_pipeline(request: RunRequest):
    """
    Execute the full multi-agent pipeline on a user query.

    Flow:
      Router → Research → Reasoning → Critic
                                         │
                             (if quality < threshold)
                                         │
                                    Reasoning (retry)
    """
    if agent_graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not initialized.")

    try:
        initial_state: AgentState = {
            "query": request.query,
            "route": None,
            "research_results": [],
            "draft_answer": None,
            "final_answer": None,
            "agent_trace": [],
            "tokens_used": 0,
            "quality_score": 0.0,
            "retry_count": 0,
            "max_retries": request.max_retries,
            "error": None,
        }

        final_state = agent_graph.invoke(initial_state)

        if final_state.get("error"):
            raise HTTPException(status_code=500, detail=final_state["error"])

        return AgentRunResponse(
            query=final_state["query"],
            final_answer=final_state["final_answer"] or "No answer generated.",
            agent_trace=final_state["agent_trace"],
            tokens_used=final_state["tokens_used"],
            quality_score=final_state["quality_score"],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Agent pipeline failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/schema")
def get_graph_schema():
    """Return the agent graph structure for visualization."""
    return {
        "nodes": ["router", "research", "reasoning", "critic", "END"],
        "edges": [
            {"from": "router", "to": "research"},
            {"from": "research", "to": "reasoning"},
            {"from": "reasoning", "to": "critic"},
            {"from": "critic", "to": "END", "condition": "quality >= threshold"},
            {"from": "critic", "to": "reasoning", "condition": "quality < threshold AND retries remaining"},
            {"from": "critic", "to": "END", "condition": "max retries exceeded"},
        ],
    }


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8001, reload=True)
