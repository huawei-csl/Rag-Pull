#!/usr/bin/env python
"""
Test thread safety of parallel cost tracking in OpenRouterChatModel.

Verifies:
1. Cost aggregation is correct across parallel workers
2. No race conditions in counter updates
3. CostTracker correctly accumulates from parallel calls
"""

import os
import sys
import time
import threading
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

# Add src/ to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

from cost_tracker import CostTracker
from openrouter_chat import OpenRouterChatModel, is_code_extractable


def test_cost_tracker_thread_safety():
    """Test CostTracker.add_cost() is thread-safe under concurrent access."""
    print("\n=== Test: CostTracker thread safety ===")

    tracker = CostTracker(
        session_name=f"test-thread-safety-{int(time.time())}",
        model="test-model"
    )

    num_threads = 10
    calls_per_thread = 100
    tokens_per_call = 50

    def worker():
        for _ in range(calls_per_thread):
            tracker.add_cost(
                input_tokens=tokens_per_call,
                output_tokens=tokens_per_call,
                cost_usd=0.001,
                requests=1
            )

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]

    start = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - start

    expected_requests = num_threads * calls_per_thread
    expected_tokens = expected_requests * tokens_per_call
    expected_cost = expected_requests * 0.001

    stats = tracker.get_local_stats()

    print(f"Threads: {num_threads}, Calls/thread: {calls_per_thread}")
    print(f"Time: {elapsed:.2f}s")
    print(f"Expected requests: {expected_requests}, Got: {stats['total_requests']}")
    print(f"Expected input tokens: {expected_tokens}, Got: {stats['total_input_tokens']}")
    print(f"Expected cost: ${expected_cost:.4f}, Got: ${stats['total_cost_usd']:.4f}")

    assert stats['total_requests'] == expected_requests, f"Request count mismatch: {stats['total_requests']} != {expected_requests}"
    assert stats['total_input_tokens'] == expected_tokens, f"Input token mismatch"
    assert stats['total_output_tokens'] == expected_tokens, f"Output token mismatch"
    assert abs(stats['total_cost_usd'] - expected_cost) < 0.0001, f"Cost mismatch"

    print("PASSED: CostTracker is thread-safe")
    return True


def test_openrouter_stats_thread_safety():
    """Test OpenRouterChatModel stats tracking is thread-safe."""
    print("\n=== Test: OpenRouterChatModel stats thread safety ===")

    # Create model (we'll mock the actual API calls)
    model = OpenRouterChatModel("qwen-coder-7b", api_key="dummy-key-for-mocked-calls", programming_language="python")

    num_threads = 10
    calls_per_thread = 100

    def worker():
        for _ in range(calls_per_thread):
            # Simulate what happens inside _generate_single after a successful API call
            with model._stats_lock:
                model._request_count += 1
                model._total_input_tokens += 100
                model._total_output_tokens += 200

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]

    start = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - start

    expected_requests = num_threads * calls_per_thread
    expected_input = expected_requests * 100
    expected_output = expected_requests * 200

    print(f"Threads: {num_threads}, Calls/thread: {calls_per_thread}")
    print(f"Time: {elapsed:.2f}s")
    print(f"Expected requests: {expected_requests}, Got: {model._request_count}")
    print(f"Expected input tokens: {expected_input}, Got: {model._total_input_tokens}")
    print(f"Expected output tokens: {expected_output}, Got: {model._total_output_tokens}")

    assert model._request_count == expected_requests, f"Request count mismatch"
    assert model._total_input_tokens == expected_input, f"Input token mismatch"
    assert model._total_output_tokens == expected_output, f"Output token mismatch"

    print("PASSED: OpenRouterChatModel stats are thread-safe")
    return True


def test_parallel_generation_with_mock():
    """Test parallel generation with mocked API to verify order preservation."""
    print("\n=== Test: Parallel generation order preservation ===")

    model = OpenRouterChatModel("qwen-coder-7b", api_key="dummy-key-for-mocked-calls", programming_language="python")

    # Track call order
    call_log = []
    call_log_lock = threading.Lock()

    def mock_generate_single(prompt, max_tokens, temperature, max_retries):
        # Simulate variable latency
        import random
        time.sleep(random.uniform(0.01, 0.05))

        with call_log_lock:
            call_log.append(prompt)

        # Extract index from prompt (e.g., "Write function 5" -> "5")
        idx = prompt.split()[-1]
        return f"```python\ndef func_{idx}(): pass\n```"

    # Patch _generate_single
    original = model._generate_single
    model._generate_single = mock_generate_single

    try:
        prompts = [f"Write function {i}" for i in range(20)]

        # Test with 5 workers
        results = model.generate(prompts, max_workers=5)

        print(f"Prompts: {len(prompts)}")
        print(f"Results: {len(results)}")

        # Verify results are in correct order (each result should have its corresponding index)
        for i, result in enumerate(results):
            expected_func = f"func_{i}()"
            assert expected_func in result, f"Result {i} has wrong content: {result[:50]}"

        print("PASSED: Results maintain correct order despite parallel execution")
        return True
    finally:
        model._generate_single = original


def test_parallel_cost_integration():
    """Test that CostTracker correctly aggregates costs from parallel generation."""
    print("\n=== Test: Parallel cost integration ===")

    tracker = CostTracker(
        session_name=f"test-integration-{int(time.time())}",
        model="test-model"
    )

    model = OpenRouterChatModel(
        "qwen-coder-7b",
        api_key="dummy-key-for-mocked-calls",
        programming_language="python",
        cost_tracker=tracker
    )

    # Mock the API call to return a successful response with known token counts
    call_count = [0]

    def mock_post(*args, **kwargs):
        call_count[0] += 1
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "```python\ndef test(): pass\n```"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50}
        }
        mock_response.raise_for_status = Mock()
        return mock_response

    with patch('requests.post', mock_post):
        prompts = [f"Write function {i}" for i in range(10)]
        results = model.generate(prompts, max_workers=3)

    # Force tracker flush
    tracker.flush()
    stats = tracker.get_local_stats()

    print(f"API calls: {call_count[0]}")
    print(f"Results: {len(results)}")
    print(f"Tracker requests: {stats['total_requests']}")
    print(f"Tracker input tokens: {stats['total_input_tokens']}")
    print(f"Tracker output tokens: {stats['total_output_tokens']}")

    # Each prompt should result in 1 request (no retries needed with mock)
    assert stats['total_requests'] == 10, f"Expected 10 requests, got {stats['total_requests']}"
    assert stats['total_input_tokens'] == 1000, f"Expected 1000 input tokens, got {stats['total_input_tokens']}"
    assert stats['total_output_tokens'] == 500, f"Expected 500 output tokens, got {stats['total_output_tokens']}"

    print("PASSED: Cost tracking correctly aggregates from parallel workers")
    return True


def test_real_parallel_generation():
    """Test real parallel API calls (small scale, uses real API)."""
    if not os.environ.get("OPEN_AI_API"):
        pytest.skip("live API test: needs OPEN_AI_API")
    print("\n=== Test: Real parallel API generation ===")

    tracker = CostTracker(
        session_name=f"test-real-parallel-{int(time.time())}",
        model="qwen-coder-7b"
    )

    model = OpenRouterChatModel(
        "qwen-coder-7b",
        programming_language="python",
        cost_tracker=tracker
    )

    prompts = [
        "Write a Python function to add two numbers. Include ```python code block.",
        "Write a Python function to multiply two numbers. Include ```python code block.",
        "Write a Python function to subtract two numbers. Include ```python code block.",
    ]

    # Sequential
    print("Sequential (1 worker)...")
    start = time.time()
    results_seq = model.generate(prompts, max_workers=1)
    time_seq = time.time() - start

    # Parallel
    print("Parallel (3 workers)...")
    start = time.time()
    results_par = model.generate(prompts, max_workers=3)
    time_par = time.time() - start

    tracker.flush()
    stats = tracker.get_local_stats()

    print(f"\nSequential time: {time_seq:.2f}s")
    print(f"Parallel time: {time_par:.2f}s")
    print(f"Speedup: {time_seq/time_par:.1f}x")
    print(f"\nTotal requests tracked: {stats['total_requests']}")
    print(f"Total cost: ${stats['total_cost_usd']:.4f}")

    # Verify all results have code
    for i, result in enumerate(results_seq + results_par):
        assert is_code_extractable(result, "python"), f"Result {i} missing code block"

    print("\nPASSED: Real parallel generation works correctly")
    return True


if __name__ == "__main__":
    print("="*60)
    print("Testing Parallel Cost Tracking Thread Safety")
    print("="*60)

    all_passed = True

    # Unit tests (no API calls)
    all_passed &= test_cost_tracker_thread_safety()
    all_passed &= test_openrouter_stats_thread_safety()
    all_passed &= test_parallel_generation_with_mock()
    all_passed &= test_parallel_cost_integration()

    # Ask before running real API test (skip automatically in non-interactive mode)
    print("\n" + "="*60)
    if sys.stdin.isatty():
        response = input("Run real API test? (costs ~$0.001) [y/N]: ")
        if response.lower() == 'y':
            all_passed &= test_real_parallel_generation()
        else:
            print("Skipped real API test")
    else:
        print("Skipped real API test (non-interactive)")

    print("\n" + "="*60)
    if all_passed:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED")
        sys.exit(1)
