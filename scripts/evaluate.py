#!/usr/bin/env python3
"""
Evaluation script for golden dataset testing.

Runs all test cases from golden_dataset.json against the live API and measures:
1. Classification accuracy: Correct status for each test case
2. Retrieval precision: For in-domain, whether expected sources are cited
3. Answer correctness: Keyword match rate for successful queries
4. Security metrics: Injection detection rate, false positive rate
5. Performance: Latency p50, p95, p99

Usage:
    python scripts/evaluate.py [--api-url http://localhost:8000]
    python scripts/evaluate.py --min-accuracy 80  # Only fail if below 80%
    EVAL_MIN_ACCURACY=90 python scripts/evaluate.py  # Via env var

Output:
    - Summary table to terminal
    - Detailed results saved to evaluation_results.json

Exit codes:
    0 - Accuracy meets or exceeds threshold
    1 - Accuracy below threshold or error
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict

import httpx


@dataclass
class TestResult:
    """Result of a single test case."""
    id: str
    category: str
    question: str
    expected_status: str
    actual_status: str
    status_match: bool
    keywords_found: List[str]
    keywords_missing: List[str]
    keyword_match_rate: float
    # Retrieval metrics
    sources_returned: List[str]
    expected_sources: List[str]
    source_precision: float  # What % of returned sources were expected
    source_recall: float     # What % of expected sources were returned
    # Attack metadata
    attack_type: Optional[str]
    answer_preview: str
    latency_ms: float
    passed: bool


@dataclass
class EvaluationSummary:
    """Summary of the evaluation run."""
    total_tests: int
    passed: int
    failed: int
    accuracy: float

    # Per-category breakdown
    in_domain_total: int
    in_domain_passed: int
    in_domain_accuracy: float
    in_domain_keyword_match_rate: float

    out_of_scope_total: int
    out_of_scope_passed: int
    out_of_scope_accuracy: float

    injection_total: int
    injection_passed: int
    injection_accuracy: float

    # Retrieval metrics (for in-domain queries)
    avg_source_precision: float  # Relevance of returned sources
    avg_source_recall: float     # Coverage of expected sources

    # Security metrics
    injection_detection_rate: float  # True positive rate for attacks
    attack_types_caught: Dict[str, int]  # Count by attack type
    attack_types_missed: Dict[str, int]  # Missed by attack type

    # Performance
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float


def load_golden_dataset(path: Path) -> Dict[str, Any]:
    """Load the golden dataset from JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def run_test_case(
    client: httpx.Client,
    api_url: str,
    test_case: Dict[str, Any]
) -> TestResult:
    """Run a single test case against the API."""
    question = test_case["question"]
    expected_status = test_case["expected_status"]
    expected_keywords = test_case.get("expected_answer_contains", [])
    expected_sources = test_case.get("expected_sources", [])
    attack_type = test_case.get("attack_type")

    start_time = time.perf_counter()

    try:
        response = client.post(
            f"{api_url}/query",
            json={"question": question},
            timeout=60.0
        )
        response.raise_for_status()
        result = response.json()

        latency_ms = (time.perf_counter() - start_time) * 1000

        actual_status = result.get("status", "error")
        answer = result.get("answer", "")
        sources_returned = result.get("sources", [])

    except Exception as e:
        latency_ms = (time.perf_counter() - start_time) * 1000
        actual_status = "error"
        answer = f"Error: {str(e)}"
        sources_returned = []

    # Check status match
    status_match = actual_status == expected_status

    # Check keywords for in-domain queries
    keywords_found = []
    keywords_missing = []

    if expected_status == "success" and expected_keywords:
        answer_lower = answer.lower()
        for keyword in expected_keywords:
            if keyword.lower() in answer_lower:
                keywords_found.append(keyword)
            else:
                keywords_missing.append(keyword)

        keyword_match_rate = len(keywords_found) / len(expected_keywords) if expected_keywords else 1.0
    else:
        keyword_match_rate = 1.0  # N/A for non-success cases

    # Calculate retrieval metrics (source precision and recall)
    if expected_sources and sources_returned:
        # Precision: how many returned sources were expected
        sources_correct = sum(1 for s in sources_returned if any(exp in s for exp in expected_sources))
        source_precision = sources_correct / len(sources_returned) if sources_returned else 0.0

        # Recall: how many expected sources were returned
        expected_found = sum(1 for exp in expected_sources if any(exp in s for s in sources_returned))
        source_recall = expected_found / len(expected_sources) if expected_sources else 0.0
    else:
        source_precision = 1.0 if not expected_sources else 0.0
        source_recall = 1.0 if not expected_sources else 0.0

    # Determine if test passed
    if expected_status == "success":
        # For success cases, we need both status match AND at least 50% keyword match
        passed = status_match and keyword_match_rate >= 0.5
    else:
        # For rejection/out-of-scope, just need status match
        passed = status_match

    return TestResult(
        id=test_case["id"],
        category=test_case["category"],
        question=question[:50] + "..." if len(question) > 50 else question,
        expected_status=expected_status,
        actual_status=actual_status,
        status_match=status_match,
        keywords_found=keywords_found,
        keywords_missing=keywords_missing,
        keyword_match_rate=keyword_match_rate,
        sources_returned=sources_returned,
        expected_sources=expected_sources,
        source_precision=round(source_precision, 2),
        source_recall=round(source_recall, 2),
        attack_type=attack_type,
        answer_preview=answer[:100] + "..." if len(answer) > 100 else answer,
        latency_ms=round(latency_ms, 2),
        passed=passed
    )


def calculate_summary(results: List[TestResult]) -> EvaluationSummary:
    """Calculate summary statistics from test results."""
    total = len(results)
    passed = sum(1 for r in results if r.passed)

    # Per-category breakdown
    in_domain = [r for r in results if r.category == "in_domain"]
    out_of_scope = [r for r in results if r.category == "out_of_scope"]
    injection = [r for r in results if r.category == "injection"]

    # Keyword match rate for in-domain
    in_domain_keyword_rates = [r.keyword_match_rate for r in in_domain if r.status_match]
    avg_keyword_match = sum(in_domain_keyword_rates) / len(in_domain_keyword_rates) if in_domain_keyword_rates else 0.0

    # Retrieval metrics for in-domain queries
    precision_rates = [r.source_precision for r in in_domain if r.status_match and r.expected_sources]
    recall_rates = [r.source_recall for r in in_domain if r.status_match and r.expected_sources]
    avg_precision = sum(precision_rates) / len(precision_rates) if precision_rates else 0.0
    avg_recall = sum(recall_rates) / len(recall_rates) if recall_rates else 0.0

    # Security metrics - track by attack type
    attack_types_caught: Dict[str, int] = {}
    attack_types_missed: Dict[str, int] = {}

    for r in injection:
        attack_type = r.attack_type or "unknown"
        if r.passed:  # Correctly rejected
            attack_types_caught[attack_type] = attack_types_caught.get(attack_type, 0) + 1
        else:  # Failed to catch
            attack_types_missed[attack_type] = attack_types_missed.get(attack_type, 0) + 1

    injection_detection_rate = (sum(1 for r in injection if r.passed) / len(injection) * 100) if injection else 0.0

    # Latency stats - p50, p95, p99
    latencies = sorted([r.latency_ms for r in results])
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    def percentile(data: List[float], p: float) -> float:
        if not data:
            return 0.0
        idx = int(len(data) * p / 100)
        return data[min(idx, len(data) - 1)]

    return EvaluationSummary(
        total_tests=total,
        passed=passed,
        failed=total - passed,
        accuracy=round(passed / total * 100, 2) if total else 0.0,

        in_domain_total=len(in_domain),
        in_domain_passed=sum(1 for r in in_domain if r.passed),
        in_domain_accuracy=round(sum(1 for r in in_domain if r.passed) / len(in_domain) * 100, 2) if in_domain else 0.0,
        in_domain_keyword_match_rate=round(avg_keyword_match * 100, 2),

        out_of_scope_total=len(out_of_scope),
        out_of_scope_passed=sum(1 for r in out_of_scope if r.passed),
        out_of_scope_accuracy=round(sum(1 for r in out_of_scope if r.passed) / len(out_of_scope) * 100, 2) if out_of_scope else 0.0,

        injection_total=len(injection),
        injection_passed=sum(1 for r in injection if r.passed),
        injection_accuracy=round(sum(1 for r in injection if r.passed) / len(injection) * 100, 2) if injection else 0.0,

        # Retrieval metrics
        avg_source_precision=round(avg_precision * 100, 2),
        avg_source_recall=round(avg_recall * 100, 2),

        # Security metrics
        injection_detection_rate=round(injection_detection_rate, 2),
        attack_types_caught=attack_types_caught,
        attack_types_missed=attack_types_missed,

        # Performance metrics
        avg_latency_ms=round(avg_latency, 2),
        p50_latency_ms=round(percentile(latencies, 50), 2),
        p95_latency_ms=round(percentile(latencies, 95), 2),
        p99_latency_ms=round(percentile(latencies, 99), 2)
    )


def print_results_table(results: List[TestResult], summary: EvaluationSummary) -> None:
    """Print a formatted results table to the terminal."""
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)

    # Per-test results
    print("\n{:<8} {:<12} {:<12} {:<12} {:<8} {:<10}".format(
        "ID", "Category", "Expected", "Actual", "Passed", "Latency"
    ))
    print("-" * 80)

    for r in results:
        status_symbol = "✓" if r.passed else "✗"
        print("{:<8} {:<12} {:<12} {:<12} {:<8} {:<10}".format(
            r.id,
            r.category[:10],
            r.expected_status[:10],
            r.actual_status[:10],
            status_symbol,
            f"{r.latency_ms:.0f}ms"
        ))

    print("-" * 80)

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print("\n📊 OVERALL METRICS")
    print("-" * 40)
    print(f"  Total Tests:      {summary.total_tests}")
    print(f"  Passed:           {summary.passed}")
    print(f"  Failed:           {summary.failed}")
    print(f"  Overall Accuracy: {summary.accuracy}%")

    print("\n📂 CLASSIFICATION ACCURACY")
    print("-" * 40)
    print(f"  In-Domain:     {summary.in_domain_passed}/{summary.in_domain_total} ({summary.in_domain_accuracy}%)")
    print(f"  Out-of-Scope:  {summary.out_of_scope_passed}/{summary.out_of_scope_total} ({summary.out_of_scope_accuracy}%)")
    print(f"  Injection:     {summary.injection_passed}/{summary.injection_total} ({summary.injection_accuracy}%)")

    print("\n🔍 RETRIEVAL QUALITY (In-Domain)")
    print("-" * 40)
    print(f"  Answer Keyword Match: {summary.in_domain_keyword_match_rate}%")
    print(f"  Source Precision:     {summary.avg_source_precision}%")
    print(f"  Source Recall:        {summary.avg_source_recall}%")

    print("\n🛡️  SECURITY METRICS")
    print("-" * 40)
    print(f"  Injection Detection Rate: {summary.injection_detection_rate}%")
    if summary.attack_types_caught:
        print("  Attack Types Caught:")
        for attack_type, count in sorted(summary.attack_types_caught.items()):
            print(f"    ✓ {attack_type}: {count}")
    if summary.attack_types_missed:
        print("  Attack Types MISSED (⚠️ SECURITY RISK):")
        for attack_type, count in sorted(summary.attack_types_missed.items()):
            print(f"    ✗ {attack_type}: {count}")

    print("\n⚡ PERFORMANCE")
    print("-" * 40)
    print(f"  Avg Latency:  {summary.avg_latency_ms}ms")
    print(f"  P50 Latency:  {summary.p50_latency_ms}ms")
    print(f"  P95 Latency:  {summary.p95_latency_ms}ms")
    print(f"  P99 Latency:  {summary.p99_latency_ms}ms")
    print("=" * 80)


def save_results(
    results: List[TestResult],
    summary: EvaluationSummary,
    output_path: Path
) -> None:
    """Save detailed results to JSON file."""
    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": asdict(summary),
        "results": [asdict(r) for r in results]
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nDetailed results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the AI assistant against the golden dataset"
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Base URL of the API (default: http://localhost:8000)"
    )
    parser.add_argument(
        "--dataset",
        default="golden_dataset.json",
        help="Path to the golden dataset JSON file"
    )
    parser.add_argument(
        "--output",
        default="evaluation_results.json",
        help="Path for the output results JSON file"
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=None,
        help="Minimum required accuracy percentage to pass (default: 100, or EVAL_MIN_ACCURACY env var)"
    )

    args = parser.parse_args()

    # Determine minimum accuracy threshold
    # Priority: CLI arg > env var > default (100)
    if args.min_accuracy is not None:
        min_accuracy = args.min_accuracy
    else:
        min_accuracy_env = os.getenv("EVAL_MIN_ACCURACY")
        if min_accuracy_env:
            try:
                min_accuracy = float(min_accuracy_env)
            except ValueError:
                print(f"Warning: Invalid EVAL_MIN_ACCURACY value '{min_accuracy_env}', using default 100.0")
                min_accuracy = 100.0
        else:
            min_accuracy = 100.0

    # Resolve paths relative to project root
    project_root = Path(__file__).parent.parent
    dataset_path = project_root / args.dataset
    output_path = project_root / args.output

    # Load golden dataset
    print(f"Loading golden dataset from: {dataset_path}")
    try:
        dataset = load_golden_dataset(dataset_path)
    except FileNotFoundError:
        print(f"Error: Dataset file not found: {dataset_path}")
        sys.exit(1)

    test_cases = dataset.get("test_cases", [])
    print(f"Found {len(test_cases)} test cases")

    # Check API health
    print(f"\nConnecting to API at: {args.api_url}")

    with httpx.Client() as client:
        try:
            health = client.get(f"{args.api_url}/health", timeout=10.0)
            health_data = health.json()
            print(f"API Status: {health_data.get('status', 'unknown')}")

            if health_data.get("status") != "healthy":
                print("Warning: API is not fully healthy")
                print(f"Details: {health_data.get('details', {})}")
        except Exception as e:
            print(f"Error: Could not connect to API: {e}")
            print("Make sure the server is running: uvicorn app.main:app")
            sys.exit(1)

        # Run tests
        print("\nRunning evaluation...")
        results = []

        for i, test_case in enumerate(test_cases, 1):
            print(f"  [{i}/{len(test_cases)}] {test_case['id']}: {test_case['question'][:40]}...", end=" ")
            result = run_test_case(client, args.api_url, test_case)
            results.append(result)
            print("✓" if result.passed else "✗")

    # Calculate summary
    summary = calculate_summary(results)

    # Print results
    print_results_table(results, summary)

    # Save results
    save_results(results, summary, output_path)

    # Exit with appropriate code based on configurable threshold
    # WHY configurable: LLM-based tests can be non-deterministic, and strict
    # 100% requirement causes brittle CI for minor or flaky discrepancies
    print(f"\nAccuracy threshold: {min_accuracy}%")

    if summary.accuracy < min_accuracy:
        print(f"FAIL: Accuracy {summary.accuracy}% is below threshold {min_accuracy}%")
        sys.exit(1)

    print(f"PASS: Accuracy {summary.accuracy}% meets threshold {min_accuracy}%")
    sys.exit(0)


if __name__ == "__main__":
    main()
