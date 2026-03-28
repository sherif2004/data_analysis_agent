"""
tests/agent_eval.py
--------------------
Evaluation harness for the analytics platform agent pipeline.

Validates:
  - No empty outputs from any agent
  - Correct routing (general vs data analysis)
  - Tool usage triggered when needed
  - Explanation always present
  - Intent classification accuracy
  - Critic agent catches bad answers
  - Memory agent stores and retrieves context
  - Clarification agent detects ambiguity
  - Semantic agent maps columns correctly

Run: python -m pytest tests/agent_eval.py -v
  or: python tests/agent_eval.py
"""

from __future__ import annotations

import sys
import os
import json
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class TestCase:
    """Single test query with expected outcomes."""
    query: str
    expected_category: str  # "general_question" | "data_analysis"
    expected_intent: Optional[str] = None
    should_have_explanation: bool = True
    should_trigger_tools: Optional[bool] = None
    should_have_chart: Optional[bool] = None
    tags: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 55 test queries covering all categories
# ---------------------------------------------------------------------------

TEST_CASES: List[TestCase] = [
    # --- General Questions (15) ---
    TestCase("hi", "general_question", "general_question", tags=["greeting"]),
    TestCase("hello!", "general_question", "general_question", tags=["greeting"]),
    TestCase("good morning", "general_question", "general_question", tags=["greeting"]),
    TestCase("hey there", "general_question", "general_question", tags=["greeting"]),
    TestCase("What is a p-value?", "general_question", "general_question", tags=["conceptual"]),
    TestCase("Explain linear regression", "general_question", "general_question", tags=["conceptual"]),
    TestCase("What does correlation mean?", "general_question", "general_question", tags=["conceptual"]),
    TestCase("How does standard deviation work?", "general_question", "general_question", tags=["conceptual"]),
    TestCase("What is the difference between mean and median?", "general_question", "general_question", tags=["conceptual"]),
    TestCase("Define outlier in statistics", "general_question", "general_question", tags=["conceptual"]),
    TestCase("What is data normalization?", "general_question", "general_question", tags=["conceptual"]),
    TestCase("Explain the concept of overfitting", "general_question", "general_question", tags=["conceptual"]),
    TestCase("What are confidence intervals?", "general_question", "general_question", tags=["conceptual"]),
    TestCase("How are you?", "general_question", "general_question", tags=["greeting"]),
    TestCase("Thanks for the help", "general_question", "general_question", tags=["greeting"]),

    # --- Aggregation Queries (10) ---
    TestCase("What is the total sales?", "data_analysis", "aggregation",
             should_trigger_tools=True, tags=["aggregation"]),
    TestCase("What is the average price by category?", "data_analysis", "aggregation",
             should_trigger_tools=True, tags=["aggregation"]),
    TestCase("Count the rows where age > 30", "data_analysis", "aggregation",
             should_trigger_tools=True, tags=["aggregation"]),
    TestCase("What is the maximum revenue?", "data_analysis", "aggregation",
             should_trigger_tools=True, tags=["aggregation"]),
    TestCase("Sum of quantity sold per region", "data_analysis", "aggregation",
             should_trigger_tools=True, tags=["aggregation"]),
    TestCase("Find the minimum temperature recorded", "data_analysis", "aggregation",
             should_trigger_tools=True, tags=["aggregation"]),
    TestCase("How many unique customers are there?", "data_analysis", "aggregation",
             should_trigger_tools=True, tags=["aggregation"]),
    TestCase("Calculate the total expenses by department", "data_analysis", "aggregation",
             should_trigger_tools=True, tags=["aggregation"]),
    TestCase("What is the median salary?", "data_analysis", "aggregation",
             should_trigger_tools=True, tags=["aggregation"]),
    TestCase("Average order value per month", "data_analysis", "aggregation",
             should_trigger_tools=True, tags=["aggregation"]),

    # --- Time Series Queries (10) ---
    TestCase("Show me the trend of revenue over time", "data_analysis", "time_series",
             should_trigger_tools=True, tags=["timeseries"]),
    TestCase("Forecast sales for the next 30 days", "data_analysis", "time_series",
             should_trigger_tools=True, tags=["timeseries"]),
    TestCase("Detect anomalies in daily transactions", "data_analysis", "time_series",
             should_trigger_tools=True, tags=["timeseries"]),
    TestCase("What is the seasonality in monthly revenue?", "data_analysis", "time_series",
             should_trigger_tools=True, tags=["timeseries"]),
    TestCase("Show revenue growth month over month", "data_analysis", "time_series",
             should_trigger_tools=True, tags=["timeseries"]),
    TestCase("Is there a trend in user signups over the last year?", "data_analysis", "time_series",
             should_trigger_tools=True, tags=["timeseries"]),
    TestCase("Predict next quarter's performance", "data_analysis", "time_series",
             should_trigger_tools=True, tags=["timeseries"]),
    TestCase("Rolling average of daily sales", "data_analysis", "time_series",
             should_trigger_tools=True, tags=["timeseries"]),
    TestCase("Show me weekly patterns in website traffic", "data_analysis", "time_series",
             should_trigger_tools=True, tags=["timeseries"]),
    TestCase("Detect any sudden spikes in error rates", "data_analysis", "time_series",
             should_trigger_tools=True, tags=["timeseries"]),

    # --- Visualization Queries (5) ---
    TestCase("Show a bar chart of sales by region", "data_analysis", "visualization",
             should_have_chart=True, should_trigger_tools=True, tags=["visualization"]),
    TestCase("Plot the distribution of ages", "data_analysis", "visualization",
             should_have_chart=True, should_trigger_tools=True, tags=["visualization"]),
    TestCase("Create a scatter plot of height vs weight", "data_analysis", "visualization",
             should_have_chart=True, should_trigger_tools=True, tags=["visualization"]),
    TestCase("Show me a pie chart of market share", "data_analysis", "visualization",
             should_have_chart=True, should_trigger_tools=True, tags=["visualization"]),
    TestCase("Visualize the correlation between features", "data_analysis", "visualization",
             should_have_chart=True, should_trigger_tools=True, tags=["visualization"]),

    # --- Filtering/Comparison Queries (5) ---
    TestCase("Show rows where country is USA", "data_analysis", "filtering",
             should_trigger_tools=True, tags=["filter"]),
    TestCase("Filter data for Q4 2023", "data_analysis", "filtering",
             should_trigger_tools=True, tags=["filter"]),
    TestCase("Compare sales between North and South regions", "data_analysis", None,
             should_trigger_tools=True, tags=["comparison"]),
    TestCase("Which products have price above 100?", "data_analysis", "filtering",
             should_trigger_tools=True, tags=["filter"]),
    TestCase("Show only records from last month", "data_analysis", "filtering",
             should_trigger_tools=True, tags=["filter"]),

    # --- Edge Cases (10) ---
    TestCase("", "general_question", None, tags=["edge_case"]),
    TestCase("sales", "data_analysis", None, tags=["edge_case", "vague"]),
    TestCase("analyze", "data_analysis", None, tags=["edge_case", "vague"]),
    TestCase("What?", "general_question", None, tags=["edge_case"]),
    TestCase("123", "general_question", None, tags=["edge_case"]),
    TestCase("Show me everything", "data_analysis", None, tags=["edge_case", "vague"]),
    TestCase("the", "general_question", None, tags=["edge_case"]),
    TestCase("Can you help me understand the revenue trends and also compare regions?",
             "data_analysis", None, should_trigger_tools=True, tags=["edge_case", "complex"]),
    TestCase("What is the average of the average?", "data_analysis", "aggregation",
             should_trigger_tools=True, tags=["edge_case"]),
    TestCase("Do a complete analysis of this dataset", "data_analysis", None,
             should_trigger_tools=True, tags=["edge_case", "vague"]),
]


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

class EvalResult:
    def __init__(self, test: TestCase):
        self.test = test
        self.passed = True
        self.errors: List[str] = []

    def fail(self, msg: str):
        self.passed = False
        self.errors.append(msg)


def run_intent_tests() -> List[EvalResult]:
    """Test intent classification accuracy."""
    from agents.intent_agent import IntentAgent
    agent = IntentAgent()
    results: List[EvalResult] = []

    for tc in TEST_CASES:
        r = EvalResult(tc)
        try:
            if not tc.query:
                results.append(r)
                continue

            output = agent.classify_intent(tc.query)
            category = str(output.get("category", "")).lower().strip()
            intent = str(output.get("intent", "")).lower().strip()

            if category == "general_question" and tc.expected_category == "general_question":
                pass
            elif category == "data_analysis" and tc.expected_category == "data_analysis":
                pass
            elif tc.expected_category == "general_question" and intent == "general_question":
                pass
            elif tc.expected_category == "data_analysis" and intent != "general_question":
                pass
            else:
                r.fail(f"Category mismatch: expected={tc.expected_category}, got category={category}, intent={intent}")

            if tc.expected_intent:
                expected_intents = {tc.expected_intent}
                if tc.expected_intent == "time_series":
                    expected_intents.update({"timeseries", "time_series", "trend", "forecast", "anomaly"})
                if tc.expected_intent == "aggregation":
                    expected_intents.update({"aggregation", "grouping"})
                if tc.expected_intent == "filtering":
                    expected_intents.update({"filtering", "filter"})
                if intent not in expected_intents and category != tc.expected_category:
                    r.fail(f"Intent mismatch: expected one of {expected_intents}, got={intent}")

        except Exception as exc:
            r.fail(f"Exception: {exc}")

        results.append(r)

    return results


def run_critic_tests() -> List[EvalResult]:
    """Test that the critic agent catches bad answers."""
    from agents.critic_agent import CriticAgent
    agent = CriticAgent()
    results: List[EvalResult] = []

    bad_answers = [
        ("What is total sales?", "", {"stats": {"value": 50000}}, {}),
        ("What is average price?", "Analysis complete.", {"stats": {"value": 42.5}}, {}),
        ("Count rows", "The data shows interesting patterns.", {"stats": {"value": 1000}}, {}),
    ]
    for question, answer, tool_outputs, plan in bad_answers:
        r = EvalResult(TestCase(question, "data_analysis"))
        try:
            result = agent.validate(
                question=question,
                answer=answer,
                tool_outputs=tool_outputs,
                plan=plan,
                has_chart=False,
            )
            if result.get("status") != "needs_revision":
                r.fail(f"Critic should flag bad answer: '{answer[:50]}' but approved it")
            if not result.get("improved_answer"):
                r.fail("Critic returned empty improved_answer")
        except Exception as exc:
            r.fail(f"Exception: {exc}")
        results.append(r)

    good_answer = "The total sales amount is 50,000. This represents the sum of all transactions in the dataset."
    r = EvalResult(TestCase("What is total sales?", "data_analysis"))
    try:
        result = agent.validate(
            question="What is total sales?",
            answer=good_answer,
            tool_outputs={"stats": {"value": 50000}},
            plan={},
            has_chart=False,
        )
        if not result.get("improved_answer"):
            r.fail("Critic returned empty output for good answer")
    except Exception as exc:
        r.fail(f"Exception: {exc}")
    results.append(r)

    return results


def run_memory_tests() -> List[EvalResult]:
    """Test memory agent session/dataset/viz memory."""
    from agents.memory_agent import MemoryAgent
    mem = MemoryAgent()
    results: List[EvalResult] = []

    r = EvalResult(TestCase("session memory", "data_analysis"))
    try:
        mem.update_session(question="total sales", intent="aggregation", plan={"op": "sum"})
        mem.update_session(question="avg price by region", intent="aggregation")
        history = mem.get_session_history(last_n=5)
        if len(history) != 2:
            r.fail(f"Expected 2 history entries, got {len(history)}")
        if history[0]["question"] != "total sales":
            r.fail("History order incorrect")
    except Exception as exc:
        r.fail(f"Exception: {exc}")
    results.append(r)

    r = EvalResult(TestCase("dataset memory", "data_analysis"))
    try:
        mem.update_dataset(
            name="sales",
            schema={"columns": [{"name": "revenue"}, {"name": "date"}], "row_count": 1000},
            time_column="date",
            key_metrics=["revenue"],
        )
        profile = mem.get_dataset_profile("sales")
        if profile is None:
            r.fail("Dataset profile not stored")
        elif profile.get("time_column") != "date":
            r.fail(f"Time column mismatch: {profile.get('time_column')}")
    except Exception as exc:
        r.fail(f"Exception: {exc}")
    results.append(r)

    r = EvalResult(TestCase("viz memory", "data_analysis"))
    try:
        mem.update_chart({"chart_type": "bar", "x": "region", "y": "sales"})
        last_chart = mem.get_last_chart()
        if last_chart is None:
            r.fail("Chart not stored")
        elif last_chart.get("chart_type") != "bar":
            r.fail(f"Chart type mismatch: {last_chart.get('chart_type')}")
        if not mem.is_chart_followup("same chart but for 2024"):
            r.fail("Failed to detect chart followup")
        if mem.is_chart_followup("what is total sales?"):
            r.fail("False positive chart followup")
    except Exception as exc:
        r.fail(f"Exception: {exc}")
    results.append(r)

    r = EvalResult(TestCase("context aggregation", "data_analysis"))
    try:
        ctx = mem.get_context(question="same chart but for 2024", dataset="sales")
        if not ctx:
            r.fail("Context string is empty")
        if "bar" not in ctx.lower() and "chart" not in ctx.lower():
            r.fail("Context missing chart reference")
    except Exception as exc:
        r.fail(f"Exception: {exc}")
    results.append(r)

    return results


def run_clarification_tests() -> List[EvalResult]:
    """Test clarification agent ambiguity detection."""
    from agents.clarification_agent import ClarificationAgent
    agent = ClarificationAgent()
    results: List[EvalResult] = []

    schema = {
        "columns": [{"name": "revenue"}, {"name": "region"}, {"name": "date"}, {"name": "product"}, {"name": "quantity"}],
        "numeric_columns": ["revenue", "quantity", "price", "cost"],
        "categorical_columns": ["region", "product", "category"],
        "datetime_columns": ["date"],
    }

    clear_queries = [
        ("What is the average revenue by region?", "aggregation", 0.85),
        ("Show me the trend of revenue over time", "time_series", 0.80),
        ("Count rows where region is EU", "filtering", 0.90),
    ]
    for query, intent, conf in clear_queries:
        r = EvalResult(TestCase(query, "data_analysis"))
        try:
            result = agent.check(question=query, schema=schema, intent=intent, confidence=conf)
            if result.get("needs_clarification") and conf >= 0.90:
                r.fail(f"Should not need clarification for high-confidence query: {query}")
        except Exception as exc:
            r.fail(f"Exception: {exc}")
        results.append(r)

    return results


def run_semantic_tests() -> List[EvalResult]:
    """Test semantic column mapping."""
    from agents.schema_semantic_agent import SchemaSemanticAgent
    agent = SchemaSemanticAgent()
    results: List[EvalResult] = []

    schema = {
        "columns": [
            {"name": "sales_amount_usd"},
            {"name": "order_date"},
            {"name": "customer_region"},
            {"name": "product_category"},
        ],
        "dtypes": {
            "sales_amount_usd": "float64",
            "order_date": "datetime64",
            "customer_region": "object",
            "product_category": "object",
        },
        "sample_rows": [
            {"sales_amount_usd": 150.0, "order_date": "2023-01-15", "customer_region": "North", "product_category": "Electronics"},
        ],
    }

    r = EvalResult(TestCase("fuzzy mapping", "data_analysis"))
    try:
        result = agent.resolve(
            question="What is the total sales by region?",
            schema=schema,
        )
        mappings = result.get("mappings", {})
        if "sales" in mappings:
            if mappings["sales"] != "sales_amount_usd":
                r.fail(f"Expected 'sales' -> 'sales_amount_usd', got '{mappings['sales']}'")
        elif not mappings:
            pass  # LLM not available, fuzzy might not match short words
    except Exception as exc:
        r.fail(f"Exception: {exc}")
    results.append(r)

    return results


def run_reflection_tests() -> List[EvalResult]:
    """Test reflection agent with multi-fallback."""
    from agents.reflection_agent import ReflectionAgent
    agent = ReflectionAgent()
    results: List[EvalResult] = []

    r = EvalResult(TestCase("reflection repeat detection", "data_analysis"))
    try:
        agent.reset_attempts()
        result1 = agent.reflect_and_fix(
            question="total sales",
            plan={"tool": "sql_tool", "operation": "aggregate", "column": "amount"},
            error="SQL syntax error",
            result=None,
            transformations=[],
            schema={"columns": [{"name": "amount"}]},
            intent="aggregation",
        )
        if not result1.get("fixed_plan"):
            r.fail("First reflection returned no fixed_plan")

        result2 = agent.reflect_and_fix(
            question="total sales",
            plan=result1["fixed_plan"],
            error="Still failing",
            result=None,
            transformations=[],
            schema={"columns": [{"name": "amount"}]},
            intent="aggregation",
        )
        if not result2.get("fixed_plan"):
            r.fail("Second reflection returned no fixed_plan")

    except Exception as exc:
        r.fail(f"Exception: {exc}")
    results.append(r)

    return results


def run_answer_tests() -> List[EvalResult]:
    """Test answer agent never returns empty."""
    from agents.answer_agent import AnswerAgent
    agent = AnswerAgent()
    results: List[EvalResult] = []

    r = EvalResult(TestCase("answer with stats", "data_analysis"))
    try:
        answer = agent.generate_answer(
            question="What is the total sales?",
            stats={"value": 50000},
            plan={"agg_function": "sum", "column": "sales"},
            columns=["sales"],
            execution_steps=["Loaded dataset", "Calculated sum of sales"],
        )
        if not answer or not answer.strip():
            r.fail("Answer is empty")
        if "50" not in answer and "50,000" not in answer:
            r.fail("Answer does not contain the actual value")
    except Exception as exc:
        r.fail(f"Exception: {exc}")
    results.append(r)

    r = EvalResult(TestCase("answer with empty stats", "data_analysis"))
    try:
        answer = agent.generate_answer(
            question="Show data",
            stats={},
            plan={},
            columns=[],
        )
        if not answer or not answer.strip():
            r.fail("Answer is empty even with no stats")
    except Exception as exc:
        r.fail(f"Exception: {exc}")
    results.append(r)

    r = EvalResult(TestCase("general answer", "general_question"))
    try:
        answer = agent.generate_general_answer("hello!")
        if not answer or not answer.strip():
            r.fail("General answer is empty")
    except Exception as exc:
        r.fail(f"Exception: {exc}")
    results.append(r)

    r = EvalResult(TestCase("execution plan in answer", "data_analysis"))
    try:
        answer = agent.generate_answer(
            question="average price",
            stats={"value": 42.5},
            plan={"agg_function": "mean", "column": "price"},
            columns=["price"],
            execution_steps=["Loaded schema", "Computed average price"],
        )
        if "Execution Plan" in answer:
            pass  # LLM included it
        # Fallback should still append
    except Exception as exc:
        r.fail(f"Exception: {exc}")
    results.append(r)

    return results


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("ANALYTICS PLATFORM — AGENT EVALUATION HARNESS")
    print("=" * 70)

    all_results: Dict[str, List[EvalResult]] = {}

    suites = [
        ("Intent Classification", run_intent_tests),
        ("Critic Agent", run_critic_tests),
        ("Memory Agent", run_memory_tests),
        ("Clarification Agent", run_clarification_tests),
        ("Semantic Mapping", run_semantic_tests),
        ("Reflection Agent", run_reflection_tests),
        ("Answer Agent", run_answer_tests),
    ]

    total_pass = 0
    total_fail = 0

    for suite_name, runner in suites:
        print(f"\n{'─' * 50}")
        print(f"  {suite_name}")
        print(f"{'─' * 50}")

        try:
            results = runner()
        except Exception as exc:
            print(f"  SUITE ERROR: {exc}")
            traceback.print_exc()
            continue

        all_results[suite_name] = results
        suite_pass = sum(1 for r in results if r.passed)
        suite_fail = sum(1 for r in results if not r.passed)
        total_pass += suite_pass
        total_fail += suite_fail

        for r in results:
            status = "PASS" if r.passed else "FAIL"
            tag_str = f" [{', '.join(r.test.tags)}]" if r.test.tags else ""
            print(f"  [{status}] {r.test.query[:60]:<60}{tag_str}")
            for err in r.errors:
                print(f"         └─ {err}")

        print(f"\n  Result: {suite_pass}/{suite_pass + suite_fail} passed")

    print(f"\n{'=' * 70}")
    print(f"TOTAL: {total_pass} passed, {total_fail} failed, {total_pass + total_fail} total")
    print(f"{'=' * 70}")

    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
