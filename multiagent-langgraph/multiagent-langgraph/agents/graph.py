"""
LangGraph Agent Graph Builder

Defines the stateful graph:

  router ──► research ──► reasoning ──► critic
                                           │
                              ┌────────────┤
                              │ quality >= threshold
                              ▼
                             END
                              │
                              │ quality < threshold AND retries left
                              ▼
                          reasoning  (retry loop)
                              │
                              │ max retries exceeded
                              ▼
                             END
"""

import logging
from langgraph.graph import StateGraph, END

from agents.state import AgentState
from agents.agents import router_agent, research_agent, reasoning_agent, critic_agent
from app.config import settings

logger = logging.getLogger(__name__)


def should_retry_or_end(state: AgentState) -> str:
    """
    Conditional edge from critic node.
    Decides whether to retry reasoning or finalize.
    """
    # Answer accepted — go to END
    if state["final_answer"] is not None:
        logger.info("[Graph] Critic ACCEPTED answer → END")
        return "end"

    # Retries exhausted — force end with best available answer
    if state["retry_count"] >= state["max_retries"]:
        logger.warning(
            f"[Graph] Max retries ({state['max_retries']}) reached. "
            "Finalizing with best available draft."
        )
        return "force_end"

    # Quality below threshold, retries remaining — retry reasoning
    logger.info(
        f"[Graph] Quality below threshold ({settings.QUALITY_THRESHOLD}). "
        f"Retry {state['retry_count']}/{state['max_retries']}"
    )
    return "retry"


def force_finalize(state: AgentState) -> AgentState:
    """
    Fallback node when max retries are exceeded.
    Promotes draft_answer to final_answer with a quality warning.
    """
    logger.warning("[ForceFinalize] Using best available answer despite low quality score.")
    return {
        **state,
        "final_answer": state["draft_answer"] or "Unable to generate a satisfactory answer.",
        "agent_trace": state["agent_trace"] + [{
            "agent": "ForceFinalize",
            "action": f"Max retries exceeded. Accepted answer with score {state['quality_score']:.2f}",
            "tokens": 0,
        }],
    }


def build_agent_graph() -> StateGraph:
    """
    Compile the full multi-agent LangGraph workflow.
    Returns a compiled runnable graph.
    """
    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node("router", router_agent)
    workflow.add_node("research", research_agent)
    workflow.add_node("reasoning", reasoning_agent)
    workflow.add_node("critic", critic_agent)
    workflow.add_node("force_finalize", force_finalize)

    # Define edges (workflow transitions)
    workflow.set_entry_point("router")
    workflow.add_edge("router", "research")
    workflow.add_edge("research", "reasoning")
    workflow.add_edge("reasoning", "critic")

    # Conditional edge from critic
    workflow.add_conditional_edges(
        "critic",
        should_retry_or_end,
        {
            "end": END,
            "retry": "reasoning",
            "force_end": "force_finalize",
        },
    )

    workflow.add_edge("force_finalize", END)

    compiled = workflow.compile()
    logger.info("LangGraph agent graph compiled successfully.")
    return compiled
