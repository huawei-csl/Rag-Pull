"""
OpenRouter API chat client for E2E code generation.

Standalone module — no imports from e2e.py, utils.py, or config.py (except for
is_code_extractable which is copied inline to avoid GPU init chain).

Provides OpenRouterChatModel that generates code responses via OpenRouter API,
used as a drop-in replacement for local GPU generation in e2e_api.py.

Usage:
    from openrouter_chat import OpenRouterChatModel
    model = OpenRouterChatModel("gpt-4o-mini", programming_language="python")
    responses = model.generate(["Write a function to add two numbers"])
"""
import os
import re
import time
import threading
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed


# Model registry: short names -> full OpenRouter model IDs
CHAT_MODEL_SHORTCUTS = {
    # Budget tier ($0.03-0.30 / 1M tokens)
    "qwen-coder-7b": "qwen/qwen2.5-coder-7b-instruct",
    "devstral-small": "mistralai/devstral-small",
    # Mid tier ($0.15-0.90 / 1M tokens)
    "gpt-4o-mini": "openai/gpt-4o-mini",
    "qwen3-coder": "qwen/qwen3-coder",
    "deepseek-v3": "deepseek/deepseek-chat-v3-0324",
    "codestral-2508": "mistralai/codestral-2508",
    "llama-70b": "meta-llama/llama-3.1-70b-instruct",
    # Premium tier ($0.66+ / 1M tokens)
    "qwen-coder-32b": "qwen/qwen-2.5-coder-32b-instruct",
    "claude-haiku": "anthropic/claude-3.5-haiku",
    "gpt-4o": "openai/gpt-4o",
}

# Pricing for cost estimation ($ per 1M tokens, verified 2026-04-13)
CHAT_MODEL_PRICING = {
    "qwen/qwen2.5-coder-7b-instruct": (0.03, 0.09),
    "mistralai/devstral-small": (0.10, 0.30),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "qwen/qwen3-coder": (0.22, 1.00),  # Updated 2026-04-13
    "deepseek/deepseek-chat-v3-0324": (0.20, 0.77),
    "mistralai/codestral-2508": (0.30, 0.90),  # Model ID updated
    "meta-llama/llama-3.1-70b-instruct": (0.40, 0.40),
    "qwen/qwen-2.5-coder-32b-instruct": (0.66, 1.00),
    "anthropic/claude-3.5-haiku": (0.80, 4.00),
    "openai/gpt-4o": (2.50, 10.00),
}


def is_code_extractable(response: str, programming_language: str = "python") -> bool:
    """Check if response contains extractable code block.

    Copied from e2e.py to avoid importing config.py (which triggers GPU init).
    """
    if programming_language.lower() == "python":
        pattern = r"```python(.*?)```"
    elif programming_language.lower() == "java":
        pattern = r"```java(.*?)```"
    else:
        pattern = r"```(.*?)```"

    match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
    return match is not None and len(match.group(1).strip()) > 10


class OpenRouterChatModel:
    """OpenRouter API client for code generation LLMs.

    Compatible with e2e.py's generate_with_retries() interface:
    - Input: list of prompt strings
    - Output: list of response strings
    """

    def __init__(self, model_name: str, api_key: str = None, endpoint: str = None,
                 programming_language: str = "python", cost_tracker=None):
        """Initialize the chat model.

        Args:
            model_name: Model shortcut (e.g., "gpt-4o-mini") or full OpenRouter ID
            api_key: OpenRouter API key (defaults to OPEN_AI_API env var)
            endpoint: API endpoint (defaults to API_ENDPOINT env var or openrouter.ai)
            programming_language: For is_code_extractable check ("python" or "java")
            cost_tracker: Optional CostTracker instance for aggregated cost tracking
        """
        # Resolve shortcut names
        if model_name in CHAT_MODEL_SHORTCUTS:
            model_name = CHAT_MODEL_SHORTCUTS[model_name]

        self.model_name = model_name
        self.api_key = api_key or os.environ.get("OPEN_AI_API")
        self.endpoint = (endpoint or os.environ.get(
            "API_ENDPOINT", "https://openrouter.ai/api/v1/")).rstrip("/")
        self.programming_language = programming_language
        self.cost_tracker = cost_tracker

        # Validate API key
        if not self.api_key:
            raise ValueError(
                "No API key provided. Set OPEN_AI_API environment variable or pass api_key."
            )

        # Stats tracking (thread-safe)
        self._request_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._stats_lock = threading.Lock()

    def __repr__(self):
        return f"OpenRouterChatModel({self.model_name})"

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost for given token counts."""
        pricing = CHAT_MODEL_PRICING.get(self.model_name, (0.50, 1.00))  # default mid-range
        return (input_tokens * pricing[0] + output_tokens * pricing[1]) / 1_000_000

    @property
    def estimated_cost(self) -> float:
        """Estimate total cost based on token usage."""
        return self._calculate_cost(self._total_input_tokens, self._total_output_tokens)

    @property
    def stats(self) -> dict:
        """Return usage statistics."""
        return {
            "requests": self._request_count,
            "input_tokens": self._total_input_tokens,
            "output_tokens": self._total_output_tokens,
            "total_tokens": self._total_input_tokens + self._total_output_tokens,
            "estimated_cost": f"${self.estimated_cost:.4f}",
        }

    def generate(self, prompt_strs: list, max_tokens: int = 2048,
                 temperature: float = 0.7, max_retries: int = 3,
                 max_workers: int = 1) -> list:
        """Generate responses for a batch of prompts.

        Args:
            prompt_strs: List of prompt strings
            max_tokens: Maximum tokens per response
            temperature: Sampling temperature (0.0 for deterministic, higher for stochastic)
            max_retries: Number of retries for invalid responses
            max_workers: Number of parallel workers (1 = sequential, >1 = parallel)

        Returns:
            List of response strings (same length as prompt_strs)
        """
        if max_workers <= 1:
            # Sequential execution (original behavior)
            responses = []
            for i, prompt in enumerate(prompt_strs):
                if (i + 1) % 10 == 0 or i == 0:
                    print(f"  [OpenRouter] Generating {i+1}/{len(prompt_strs)}...")
                response = self._generate_single(prompt, max_tokens, temperature, max_retries)
                responses.append(response)
            return responses
        else:
            # Parallel execution with ThreadPoolExecutor
            print(f"  [OpenRouter] Parallel generation with {max_workers} workers...")
            responses = [None] * len(prompt_strs)
            completed = 0

            def worker(idx_prompt):
                idx, prompt = idx_prompt
                return idx, self._generate_single(prompt, max_tokens, temperature, max_retries)

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(worker, (i, p)): i
                          for i, p in enumerate(prompt_strs)}
                for future in as_completed(futures):
                    idx, response = future.result()
                    responses[idx] = response
                    completed += 1
                    if completed % 10 == 0 or completed == len(prompt_strs):
                        print(f"  [OpenRouter] Completed {completed}/{len(prompt_strs)}...")

            return responses

    def _generate_single(self, prompt: str, max_tokens: int,
                         temperature: float, max_retries: int) -> str:
        """Generate single response with retry logic.

        First attempt is deterministic (temp=0.0). Retries use the specified temperature.
        """
        url = f"{self.endpoint}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        text = "[GENERATION FAILED]"  # Default if all retries fail

        for attempt in range(max_retries + 1):
            # First attempt deterministic, retries stochastic
            temp = 0.0 if attempt == 0 else max(temperature, 0.7)

            payload = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temp,
            }

            # API-level retries (network errors, rate limits)
            for api_attempt in range(5):
                try:
                    resp = requests.post(url, headers=headers, json=payload, timeout=180)

                    if resp.status_code == 429:
                        wait = min(2 ** api_attempt, 30)
                        print(f"  [API] Rate limited, waiting {wait}s...")
                        time.sleep(wait)
                        continue

                    resp.raise_for_status()
                    try:
                        data = resp.json()
                    except (ValueError, requests.exceptions.JSONDecodeError):
                        print(f"  [API] Malformed JSON response, retrying...")
                        time.sleep(min(2 ** api_attempt, 30))
                        continue

                    if "error" in data:
                        error_msg = data.get("error", {}).get("message", str(data["error"]))
                        print(f"  [API] Provider error: {error_msg}")
                        time.sleep(min(2 ** api_attempt, 30))
                        continue

                    # Guard against empty choices
                    choices = data.get("choices", [])
                    if not choices:
                        print(f"  [API] Empty choices array, retrying...")
                        time.sleep(min(2 ** api_attempt, 30))
                        continue

                    try:
                        text = choices[0]["message"]["content"]
                    except (KeyError, TypeError, IndexError):
                        print(f"  [API] Malformed response structure, retrying...")
                        time.sleep(min(2 ** api_attempt, 30))
                        continue

                    # Track usage (thread-safe)
                    usage = data.get("usage", {})
                    input_tokens = usage.get("prompt_tokens", 0)
                    output_tokens = usage.get("completion_tokens", 0)
                    with self._stats_lock:
                        self._request_count += 1
                        self._total_input_tokens += input_tokens
                        self._total_output_tokens += output_tokens

                    # Report to cost tracker if available
                    if self.cost_tracker:
                        cost = self._calculate_cost(input_tokens, output_tokens)
                        self.cost_tracker.add_cost(
                            input_tokens=input_tokens,
                            output_tokens=output_tokens,
                            cost_usd=cost
                        )

                    # Check if response contains extractable code
                    if is_code_extractable(text, self.programming_language):
                        return text

                    # Last attempt — return even if not extractable
                    if attempt == max_retries:
                        return text

                    # Bad response, retry with higher temperature
                    print(f"  [API] No code block found, retrying (attempt {attempt+1}/{max_retries})...")
                    break

                except requests.exceptions.Timeout:
                    print(f"  [API] Request timeout (attempt {api_attempt+1}/5)")
                    if api_attempt == 4:
                        return "[API TIMEOUT after 5 retries]"
                    time.sleep(min(2 ** api_attempt, 30))

                except requests.exceptions.RequestException as e:
                    print(f"  [API] Request error: {e}")
                    if api_attempt == 4:
                        return f"[API ERROR: {e}]"
                    time.sleep(min(2 ** api_attempt, 30))

        return text


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(
        description="OpenRouter chat client smoke-test. Makes a live API call.",
        epilog="Requires OPEN_AI_API set in .env or environment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", default="qwen-coder-7b",
                        choices=list(CHAT_MODEL_SHORTCUTS.keys()),
                        help="Generator model to test (default: qwen-coder-7b)")
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    print("Testing OpenRouterChatModel...")
    print(f"Available models: {list(CHAT_MODEL_SHORTCUTS.keys())}")

    model = OpenRouterChatModel(args.model, programming_language="python")
    print(f"\nModel: {model}")

    test_prompt = "Write a Python function that adds two numbers and returns the result. Include a docstring."
    print(f"\nPrompt: {test_prompt[:50]}...")

    responses = model.generate([test_prompt], max_tokens=256)
    print(f"\nResponse:\n{responses[0][:500]}...")
    print(f"\nStats: {model.stats}")
    print(f"\nCode extractable: {is_code_extractable(responses[0], 'python')}")
