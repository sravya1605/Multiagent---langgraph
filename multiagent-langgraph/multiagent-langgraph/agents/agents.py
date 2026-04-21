"""
Individual Agent Implementations:
  1. RouterAgent    — Classifies query type
  2. ResearchAgent  — Retrieves relevant context
  3. ReasoningAgent — Generates answer from context
  4. CriticAgent    — Scores answer quality, triggers retry if needed
"""

import logging
import json
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.callbacks import get_openai_callback

from agents.state import AgentState
from app.config import settings

logger = logging.getLogger(__name__)

llm = ChatOpenAI(
    model=settings.LLM_MODEL,
    temperature=0,
    openai_api_key=settings.OPENAI_API_KEY,
    max_tokens=settings.MAX_TOKENS,
)


# ─────────────────────────────────────────────
# AGENT 1: Router
# ─────────────────────────────────────────────

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a query routing agent. Classify the user query into exactly one of:
- factual: requires looking up a specific fact or definition
- analytical: requires reasoning, analysis, or multi-step thinking
- comparative: requires comparing two or more things

Respond with ONLY the category word. No explanation."""),
    ("human", "{query}"),
])


def router_agent(state: AgentState) -> AgentState:
    """Classify the query to route the workflow appropriately."""
    logger.info("[RouterAgent] Classifying query...")

    with get_openai_callback() as cb:
        chain = ROUTER_PROMPT | llm
        response = chain.invoke({"query": state["query"]})
        route = response.content.strip().lower()
        tokens = cb.total_tokens

    # Validate route
    valid_routes = {"factual", "analytical", "comparative"}
    if route not in valid_routes:
        route = "analytical"  # safe default

    trace_entry = {
        "agent": "RouterAgent",
        "action": f"Classified query as: '{route}'",
        "tokens": tokens,
    }

    logger.info(f"[RouterAgent] Route: {route} | tokens: {tokens}")

    return {
        **state,
        "route": route,
        "tokens_used": state["tokens_used"] + tokens,
        "agent_trace": state["agent_trace"] + [trace_entry],
    }


# ─────────────────────────────────────────────
# AGENT 2: Research
# ─────────────────────────────────────────────

RESEARCH_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a research agent. Given a query and its type, generate 3-5 concise, 
relevant facts or pieces of context that would help answer this query accurately.

Format your response as a JSON array of strings. Example:
["fact 1", "fact 2", "fact 3"]

Be specific, factual, and relevant. No markdown, just the JSON array."""),
    ("human", "Query: {query}\nQuery type: {route}"),
])


def research_agent(state: AgentState) -> AgentState:
    """Retrieve and generate relevant research context for the query."""
    logger.info(f"[ResearchAgent] Researching '{state['query']}'...")

    with get_openai_callback() as cb:
        chain = RESEARCH_PROMPT | llm
        response = chain.invoke({
            "query": state["query"],
            "route": state["route"],
        })
        tokens = cb.total_tokens

    # Parse JSON research results
    try:
        raw = response.content.strip()
        # Strip markdown code blocks if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        results = json.loads(raw.strip())
        if not isinstance(results, list):
            results = [str(results)]
    except (json.JSONDecodeError, Exception) as e:
        logger.warning(f"[ResearchAgent] JSON parse failed: {e}. Using raw response.")
        results = [response.content.strip()]

    trace_entry = {
        "agent": "ResearchAgent",
        "action": f"Retrieved {len(results)} context items",
        "tokens": tokens,
        "context_preview": results[0][:100] if results else "",
    }

    logger.info(f"[ResearchAgent] Retrieved {len(results)} items | tokens: {tokens}")

    return {
        **state,
        "research_results": results,
        "tokens_used": state["tokens_used"] + tokens,
        "agent_trace": state["agent_trace"] + [trace_entry],
    }


# ─────────────────────────────────────────────
# AGENT 3: Reasoning
# ─────────────────────────────────────────────

REASONING_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert reasoning agent. Using the provided research context, 
generate a clear, accurate, and well-structured answer to the user's question.

Guidelines:
- Be concise but comprehensive
- Use the research context; do not fabricate information
- Structure your answer logically
- If context is insufficient, say so clearly"""),
    ("human", """Question: {query}

Research Context:
{context}

Query Type: {route}
{retry_instruction}

Generate a high-quality answer:"""),
])


def reasoning_agent(state: AgentState) -> AgentState:
    """Generate a draft answer using the research context."""
    retry_count = state["retry_count"]
    logger.info(f"[ReasoningAgent] Generating answer (attempt {retry_count + 1})...")

    retry_instruction = ""
    if retry_count > 0:
        retry_instruction = f"""
IMPORTANT: This is retry #{retry_count}. The previous answer had quality issues.
Focus on: completeness, accuracy, and clarity. Be more thorough this time."""

    context = "\n".join([f"- {r}" for r in state["research_results"]])

    with get_openai_callback() as cb:
        chain = REASONING_PROMPT | llm
        response = chain.invoke({
            "query": state["query"],
            "context": context,
            "route": state["route"],
            "retry_instruction": retry_instruction,
        })
        tokens = cb.total_tokens

    draft = response.content.strip()

    trace_entry = {
        "agent": "ReasoningAgent",
        "action": f"Generated draft answer (attempt {retry_count + 1})",
        "tokens": tokens,
        "answer_preview": draft[:150] + "..." if len(draft) > 150 else draft,
    }

    logger.info(f"[ReasoningAgent] Draft generated | tokens: {tokens}")

    return {
        **state,
        "draft_answer": draft,
        "tokens_used": state["tokens_used"] + tokens,
        "agent_trace": state["agent_trace"] + [trace_entry],
    }


# ─────────────────────────────────────────────
# AGENT 4: Critic
# ─────────────────────────────────────────────

CRITIC_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a quality critic agent. Evaluate the given answer against the original question.

Score the answer on these criteria (each 0.0–1.0):
1. Accuracy: Is the answer factually correct based on the context?
2. Completeness: Does it fully address the question?
3. Clarity: Is it well-structured and easy to understand?

Return a JSON object ONLY:
{{
  "accuracy": 0.9,
  "completeness": 0.8,
  "clarity": 0.9,
  "overall_score": 0.87,
  "feedback": "Brief explanation of issues if any"
}}"""),
    ("human", """Original Question: {query}

Draft Answer: {draft_answer}

Research Context Used:
{context}

Evaluate the answer:"""),
])


def critic_agent(state: AgentState) -> AgentState:
    """Evaluate answer quality. Triggers retry if below threshold."""
    logger.info("[CriticAgent] Evaluating answer quality...")

    context = "\n".join([f"- {r}" for r in state["research_results"]])

    with get_openai_callback() as cb:
        chain = CRITIC_PROMPT | llm
        response = chain.invoke({
            "query": state["query"],
            "draft_answer": state["draft_answer"],
            "context": context,
        })
        tokens = cb.total_tokens

    # Parse quality scores
    try:
        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        scores = json.loads(raw.strip())
        quality_score = float(scores.get("overall_score", 0.7))
        feedback = scores.get("feedback", "")
    except Exception as e:
        logger.warning(f"[CriticAgent] Score parse failed: {e}. Defaulting to 0.7")
        quality_score = 0.7
        feedback = "Could not parse critic evaluation."

    # Decide if we accept or retry
    accepted = quality_score >= settings.QUALITY_THRESHOLD
    final_answer = state["draft_answer"] if accepted else None

    trace_entry = {
        "agent": "CriticAgent",
        "action": f"Quality score: {quality_score:.2f} | {'ACCEPTED' if accepted else 'RETRY'}",
        "tokens": tokens,
        "feedback": feedback,
    }

    logger.info(
        f"[CriticAgent] Score: {quality_score:.2f} | threshold: {settings.QUALITY_THRESHOLD} | "
        f"{'ACCEPTED' if accepted else 'NEEDS RETRY'}"
    )

    return {
        **state,
        "final_answer": final_answer,
        "quality_score": quality_score,
        "retry_count": state["retry_count"] + (0 if accepted else 1),
        "tokens_used": state["tokens_used"] + tokens,
        "agent_trace": state["agent_trace"] + [trace_entry],
    }
