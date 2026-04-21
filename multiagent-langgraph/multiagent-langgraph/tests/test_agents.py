"""
Tests for multi-agent LangGraph pipeline.
Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch


class TestAgentState:

    def test_state_has_required_keys(self):
        """AgentState TypedDict should accept all required fields."""
        from agents.state import AgentState
        state: AgentState = {
            "query": "What is LangGraph?",
            "route": None,
            "research_results": [],
            "draft_answer": None,
            "final_answer": None,
            "agent_trace": [],
            "tokens_used": 0,
            "quality_score": 0.0,
            "retry_count": 0,
            "max_retries": 2,
            "error": None,
        }
        assert state["query"] == "What is LangGraph?"
        assert state["tokens_used"] == 0


class TestConditionalEdge:

    def _base_state(self):
        return {
            "query": "test",
            "route": "factual",
            "research_results": ["fact1"],
            "draft_answer": "Some answer",
            "final_answer": None,
            "agent_trace": [],
            "tokens_used": 100,
            "quality_score": 0.6,
            "retry_count": 0,
            "max_retries": 2,
            "error": None,
        }

    def test_should_end_when_answer_accepted(self):
        from agents.graph import should_retry_or_end
        state = {**self._base_state(), "final_answer": "Accepted answer"}
        assert should_retry_or_end(state) == "end"

    def test_should_retry_when_quality_low(self):
        from agents.graph import should_retry_or_end
        state = {**self._base_state(), "final_answer": None, "retry_count": 0}
        assert should_retry_or_end(state) == "retry"

    def test_should_force_end_when_max_retries_exceeded(self):
        from agents.graph import should_retry_or_end
        state = {**self._base_state(), "final_answer": None, "retry_count": 2, "max_retries": 2}
        assert should_retry_or_end(state) == "force_end"

    def test_force_finalize_sets_final_answer(self):
        from agents.graph import force_finalize
        state = {**self._base_state(), "draft_answer": "Best available answer"}
        result = force_finalize(state)
        assert result["final_answer"] == "Best available answer"
        assert len(result["agent_trace"]) == 1


class TestAPIEndpoints:

    def test_root_endpoint(self):
        from fastapi.testclient import TestClient
        with patch("agents.graph.build_agent_graph") as mock_graph:
            mock_graph.return_value = MagicMock()
            from app.main import app
            client = TestClient(app)
            response = client.get("/")
            assert response.status_code == 200

    def test_health_endpoint(self):
        from fastapi.testclient import TestClient
        with patch("agents.graph.build_agent_graph") as mock_graph:
            mock_graph.return_value = MagicMock()
            from app.main import app
            client = TestClient(app)
            response = client.get("/health")
            assert response.status_code == 200

    def test_graph_schema_endpoint(self):
        from fastapi.testclient import TestClient
        with patch("agents.graph.build_agent_graph") as mock_graph:
            mock_graph.return_value = MagicMock()
            from app.main import app
            client = TestClient(app)
            response = client.get("/graph/schema")
            assert response.status_code == 200
            data = response.json()
            assert "nodes" in data
            assert "edges" in data
            assert "router" in data["nodes"]
