"""
Shared state schema for all agents in the LangGraph workflow.
Every agent reads from and writes to this typed state dict.
"""

from typing import Optional, TypedDict


class AgentState(TypedDict):
    # Input
    query: str

    # Routing
    route: Optional[str]            # "factual" | "analytical" | "comparative"

    # Research
    research_results: list[str]     # Retrieved context chunks

    # Reasoning
    draft_answer: Optional[str]     # Answer before critic review

    # Final output
    final_answer: Optional[str]
    quality_score: float            # 0.0 - 1.0 from critic evaluation

    # Execution tracking
    agent_trace: list[dict]         # Step-by-step log of each agent's action
    tokens_used: int                # Cumulative token count across all LLM calls
    retry_count: int                # How many times reasoning has been retried
    max_retries: int                # Max retries allowed

    # Error handling
    error: Optional[str]
