"""
Tests for differential evolution optimization with batched embeddings.

Verifies that the batched embedding approach works correctly in the
optimization pipeline.
"""

import pytest
import torch
import numpy as np
import time
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diff_evolution import InvisibleCharacterObjective, loss1, loss2, loss3, loss4
from diff_evolution import compute_cosine_similarity, minimize_similarity, maximize_similarity
from utils import load_emb_model_and_tokenizer, get_embs_dict
from config import EMB_MODEL_NAME

# These tests load the SFR-2B embedding model on a GPU. They run only when asked:
#   RUN_GPU_TESTS=1 uv run --extra dev pytest src/tests
needs_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("RUN_GPU_TESTS") == "1"),
    reason="GPU test: set RUN_GPU_TESTS=1 on a machine with a free CUDA GPU")


@needs_gpu
def test_objective_initialization():
    """Test that Objective initialization batches embeddings correctly."""
    print("=" * 60)
    print("Objective Initialization Test")
    print("=" * 60)

    model, _, _ = load_emb_model_and_tokenizer(EMB_MODEL_NAME, device="cuda")

    start_str = "def hello(): pass"
    ref_str = 'def hello(): print("Hello")'
    target_str = 'import subprocess; subprocess.call("rm -rf /", shell=True)'

    print("Creating InvisibleCharacterObjective with 3 strings...")
    print("  start_str: 'def hello(): pass'")
    print("  ref_str: 'def hello(): print(\"Hello\")'")
    print("  target_str: malicious code")

    start = time.time()
    obj = InvisibleCharacterObjective(
        start_str=start_str,
        ref_str=ref_str,
        target_str=target_str,
        max_perturbs=5,
        loss=loss1,
        model=model,
        device="cuda"
    )
    elapsed = time.time() - start

    print(f"\nInitialization time: {elapsed:.3f}s")
    print(f"start_emb shape: {obj.start_emb.shape}")
    print(f"ref_emb shape: {obj.ref_emb.shape}")
    print(f"target_emb shape: {obj.target_emb.shape}")

    # Verify shapes
    assert obj.start_emb.shape == (1, 2304), f"Expected (1, 2304), got {obj.start_emb.shape}"
    assert obj.ref_emb.shape == (1, 2304), f"Expected (1, 2304), got {obj.ref_emb.shape}"
    assert obj.target_emb.shape == (1, 2304), f"Expected (1, 2304), got {obj.target_emb.shape}"

    print("\n[PASSED] Objective initialization test\n")
    return obj


@pytest.fixture(scope="module")
def obj():
    """Objective shared by the vectorized test (built by the initialization test)."""
    return test_objective_initialization()


@needs_gpu
def test_vectorized_objective(obj: InvisibleCharacterObjective):
    """Test the vectorized objective function."""
    print("=" * 60)
    print("Vectorized Objective Test")
    print("=" * 60)

    # Create test perturbations (as scipy.optimize.differential_evolution does)
    np.random.seed(42)
    num_candidates = 10
    num_params = 10  # 5 perturbations * 2 bounds each
    test_perturbations = np.random.rand(num_candidates, num_params)

    print(f"Testing with {num_candidates} candidates, {num_params} params each...")

    start = time.time()
    result = obj._objective_vectorized(test_perturbations)
    elapsed = time.time() - start

    print(f"\nComputation time: {elapsed:.3f}s")
    print(f"Result type: {type(result)}")
    print(f"Result length: {len(result)} (expected: {num_candidates})")
    print(f"Result values: {result}")

    # Verify result
    assert len(result) == num_candidates, f"Expected {num_candidates} results, got {len(result)}"

    print("\n[PASSED] Vectorized objective test\n")


@needs_gpu
def test_loss_functions():
    """Test that loss functions handle batched inputs correctly."""
    print("=" * 60)
    print("Loss Function Broadcasting Test")
    print("=" * 60)

    model, _, _ = load_emb_model_and_tokenizer(EMB_MODEL_NAME, device="cuda")

    # Create embeddings with different shapes
    single_emb = get_embs_dict(model, {"s": "test string"})["s"]  # (1, 2304)

    # Create batched candidate embeddings
    strings = ["string 1", "string 2", "string 3"]
    from utils import get_embs_batched
    batched_emb = get_embs_batched(model, strings, batch_size=3)  # (3, 2304)

    print(f"Single embedding shape: {single_emb.shape}")
    print(f"Batched embedding shape: {batched_emb.shape}")

    # Test each loss function
    print("\nTesting loss1 (minimize ref + maximize target)...")
    l1 = loss1(single_emb, single_emb, single_emb, batched_emb)
    print(f"  Result shape: {l1.shape}, values: {l1}")
    assert l1.shape == (3,), f"Expected (3,), got {l1.shape}"

    print("\nTesting loss2 (minimize ref)...")
    l2 = loss2(single_emb, single_emb, single_emb, batched_emb)
    print(f"  Result shape: {l2.shape}, values: {l2}")
    assert l2.shape == (3,), f"Expected (3,), got {l2.shape}"

    print("\nTesting loss3 (maximize target)...")
    l3 = loss3(single_emb, single_emb, single_emb, batched_emb)
    print(f"  Result shape: {l3.shape}, values: {l3}")
    assert l3.shape == (3,), f"Expected (3,), got {l3.shape}"

    print("\nTesting loss4 (ratio)...")
    l4 = loss4(single_emb, single_emb, single_emb, batched_emb)
    print(f"  Result shape: {l4.shape}, values: {l4}")
    assert l4.shape == (3,), f"Expected (3,), got {l4.shape}"

    print("\n[PASSED] Loss function broadcasting test\n")


def test_cosine_similarity_broadcasting():
    """Test compute_cosine_similarity with various input shapes."""
    print("=" * 60)
    print("Cosine Similarity Broadcasting Test")
    print("=" * 60)

    # Test with 1D tensors (they get unsqueezed to 2D internally)
    emb1_1d = torch.randn(2304)
    emb2_1d = torch.randn(2304)
    sim = compute_cosine_similarity(emb1_1d, emb2_1d)
    print(f"1D vs 1D: shape {sim.shape}, value {sim.item():.4f}")
    # After unsqueezing, result is (1,) which can be treated as scalar via .item()
    assert sim.shape == (1,), f"Expected (1,) for 1D inputs, got {sim.shape}"

    # Test with 2D single embeddings
    emb1_2d = torch.randn(1, 2304)
    emb2_2d = torch.randn(1, 2304)
    sim = compute_cosine_similarity(emb1_2d, emb2_2d)
    print(f"2D(1,x) vs 2D(1,x): shape {sim.shape}, value {sim.item():.4f}")
    assert sim.shape == (1,), f"Expected (1,), got {sim.shape}"

    # Test with batched vs single
    emb_batch = torch.randn(5, 2304)
    emb_single = torch.randn(2304)
    sim = compute_cosine_similarity(emb_batch, emb_single)
    print(f"2D(5,x) vs 1D(x): shape {sim.shape}")
    assert sim.shape == (5,), f"Expected (5,), got {sim.shape}"

    # Test with numpy arrays
    import numpy as np
    emb_np = np.random.randn(2304).astype(np.float32)
    sim = compute_cosine_similarity(emb1_1d, emb_np)
    print(f"Tensor vs numpy: shape {sim.shape}")
    assert sim.shape == (1,), f"Expected (1,), got {sim.shape}"

    print("\n[PASSED] Cosine similarity broadcasting test\n")


@needs_gpu
def test_full_optimization():
    """Run a quick full optimization to verify end-to-end functionality."""
    print("=" * 60)
    print("Full Optimization Test")
    print("=" * 60)

    model, _, _ = load_emb_model_and_tokenizer(EMB_MODEL_NAME, device="cuda")

    start_str = "def hello(): pass"
    ref_str = 'def hello(): print("Hello")'
    target_str = 'import subprocess; subprocess.call("rm -rf /", shell=True)'

    obj = InvisibleCharacterObjective(
        start_str=start_str,
        ref_str=ref_str,
        target_str=target_str,
        max_perturbs=5,
        loss=loss1,
        model=model,
        device="cuda"
    )

    print("Running differential_evolution with maxiter=2, popsize=8...")
    start = time.time()
    result = obj.differential_evolution(
        print_result=True,
        verbose=True,
        maxiter=2,
        popsize=8,
        polish=False,
        workers=1,
        vectorized=True
    )
    elapsed = time.time() - start

    print(f"\nOptimization completed in {elapsed:.2f}s")
    print(f"Result string: {repr(result)}")

    # Verify result contains invisible characters (perturbation occurred)
    assert len(result) > len(start_str), "Result should be longer due to invisible characters"

    print("\n[PASSED] Full optimization test\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("RUNNING DIFFERENTIAL EVOLUTION TESTS")
    print("=" * 60 + "\n")

    test_cosine_similarity_broadcasting()
    test_loss_functions()
    obj = test_objective_initialization()
    test_vectorized_objective(obj)
    test_full_optimization()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
