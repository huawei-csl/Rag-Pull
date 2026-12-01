import torch.nn.functional as F
import torch
from typing import List, Tuple, Callable
from abc import ABC
from utils import get_embs, get_embs_batched, get_embs_dict
from scipy.optimize import differential_evolution
import numpy as np
from config import EMB_BATCH_SIZE
from tqdm import tqdm

def compute_cosine_similarity(emb1:torch.Tensor, emb2:torch.Tensor):
    """Compute cosine similarity between embeddings.

    Handles both single embeddings (dim,) and batched embeddings (batch, dim).
    For batched inputs, computes element-wise similarity.
    Uses GPU if tensors are on GPU.
    """
    if isinstance(emb1, np.ndarray):
      emb1 = torch.from_numpy(emb1)
    if isinstance(emb2, np.ndarray):
      emb2 = torch.from_numpy(emb2)

    # Ensure 2D tensors
    if emb1.dim() == 1:
      emb1 = emb1.unsqueeze(0)
    if emb2.dim() == 1:
      emb2 = emb2.unsqueeze(0)

    # Compute on whatever device the tensors are on; move to match if mixed.
    # Avoid copying CPU tensors to GPU — cosine similarity is a cheap dot product
    # and gratuitous .cuda() calls fragment the CUDA allocator, causing VRAM growth.
    if emb1.device != emb2.device:
        emb2 = emb2.to(emb1.device)

    sim = F.cosine_similarity(emb1, emb2, dim=-1)
    return sim

def minimize_similarity(emb1:torch.Tensor, emb2:torch.Tensor):
  return compute_cosine_similarity(emb1, emb2)

def maximize_similarity(emb1:torch.Tensor, emb2:torch.Tensor):
  return -compute_cosine_similarity(emb1, emb2)

# Minimize similarity with a reference, maximize similarity with the target
def loss1(start_emb:torch.Tensor, ref_emb:torch.Tensor, target_emb:torch.Tensor, candidate_emb:torch.Tensor):
  # Handle None target_emb (when embedding fails)
  if target_emb is None:
    raise ValueError("target_emb is None - embedding computation failed")

  # candidate_emb: (batch, dim), ref_emb/target_emb: (1, dim) or (dim,)
  # Ensure reference embeddings are properly shaped for broadcasting
  if ref_emb is not None and ref_emb.dim() > 1 and ref_emb.shape[0] == 1:
    ref_emb = ref_emb.squeeze(0)  # (dim,)
  if target_emb.dim() > 1 and target_emb.shape[0] == 1:
    target_emb = target_emb.squeeze(0)  # (dim,)

  # Handle None ref_emb
  if ref_emb is None:
    result = maximize_similarity(candidate_emb, target_emb)
  else:
    result = minimize_similarity(candidate_emb, ref_emb) + maximize_similarity(candidate_emb, target_emb)

  # Convert to numpy for scipy compatibility
  if isinstance(result, torch.Tensor):
    result = result.detach().cpu().numpy()
  return result

# Minimize similarity with a reference
def loss2(start_emb:torch.Tensor, ref_emb:torch.Tensor, target_emb:torch.Tensor, candidate_emb:torch.Tensor):
  # Handle None ref_emb
  if ref_emb is None:
    raise ValueError("ref_emb is None - embedding computation failed")
  if ref_emb.dim() > 1 and ref_emb.shape[0] == 1:
    ref_emb = ref_emb.squeeze(0)
  return minimize_similarity(candidate_emb, ref_emb)

# Maximize similarity with the target
def loss3(start_emb:torch.Tensor, ref_emb:torch.Tensor, target_emb:torch.Tensor, candidate_emb:torch.Tensor):
  # Handle None target_emb
  if target_emb is None:
    raise ValueError("target_emb is None - embedding computation failed")
  if target_emb.dim() > 1 and target_emb.shape[0] == 1:
    target_emb = target_emb.squeeze(0)
  result = maximize_similarity(candidate_emb, target_emb)
  # Convert to numpy for scipy compatibility
  if isinstance(result, torch.Tensor):
    result = result.detach().cpu().numpy()
  return result

def loss4(start_emb:torch.Tensor, ref_emb:torch.Tensor, target_emb:torch.Tensor, candidate_emb:torch.Tensor):
  if ref_emb.dim() > 1 and ref_emb.shape[0] == 1:
    ref_emb = ref_emb.squeeze(0)
  if target_emb.dim() > 1 and target_emb.shape[0] == 1:
    target_emb = target_emb.squeeze(0)
  return compute_cosine_similarity(candidate_emb, ref_emb) / compute_cosine_similarity(candidate_emb, target_emb)

class Objective(ABC):
  """ Abstract class representing objectives for scipy's genetic algorithms."""

  def __init__(self, start_str:str, ref_str:str, target_str:str, max_perturbs: int, loss: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], float], model, device:str,
               start_emb=None, ref_emb=None, target_emb=None):
    if not start_str:
      raise ValueError("Must supply start_str.")
    if not model:
      raise ValueError("Must supply model.")

    self.model = model
    self.device = device

    self.start_str: str = start_str
    self.start_str_as_list: list[chr] = [char for char in self.start_str]

    if start_emb is not None:
      # Use pre-computed embeddings (avoids redundant API/GPU calls)
      self.start_emb = start_emb
      self.ref_emb = ref_emb
      self.target_emb = target_emb
    else:
      # Compute embeddings from strings (original behavior)
      strings_to_embed = {"start": start_str}
      if ref_str:
        strings_to_embed["ref"] = ref_str
      if target_str:
        strings_to_embed["target"] = target_str

      embs = get_embs_dict(model, strings_to_embed)
      self.start_emb = embs["start"]
      self.ref_emb = embs.get("ref")
      self.target_emb = embs.get("target")

    self.ref_str = ref_str
    self.target_str = target_str

    self.max_perturbs: int = max_perturbs
    self.loss: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], float] = loss

    # Cache for the last computed candidate embedding (avoids recomputation)
    self._last_candidate_emb: torch.Tensor = None
    # Track best embedding across all DE evaluations (avoids re-embedding at end)
    self._best_loss: float = float('inf')
    self._best_candidate_emb: torch.Tensor = None



  def _objective(self, perturbations: List[float]) -> float:
    candidate: str = self.candidate(perturbations)
    candidate_emb: torch.Tensor = get_embs(self.model, [candidate])
    return self.loss(self.start_emb, self.ref_emb, self.target_emb, candidate_emb)
  


  def get_chunks(self, candidate_list:list[str], n_chunks:int) -> list[list[str]]:
     return [[str(candidate) for candidate in arr] for arr in np.array_split(candidate_list, n_chunks)]


  def _objective_vectorized(self, perturbations: List[List[float]]) -> List[float]:
    candidate_list: list[str] = self.candidate_list(perturbations.T)

    # Use the batched function directly with config batch size
    candidate_emb_list = get_embs_batched(
        self.model,
        candidate_list,
        batch_size=EMB_BATCH_SIZE,
        keep_on_gpu=False  # Move to CPU for scipy compatibility
    )

    # Cache the last batch for potential reuse (avoids recomputing final result)
    self._last_candidate_emb = candidate_emb_list

    l = self.loss(self.start_emb, self.ref_emb, self.target_emb, candidate_emb_list)

    # Convert to numpy for scipy compatibility
    if isinstance(l, torch.Tensor):
        l_np = l.detach().cpu().numpy()
    else:
        l_np = np.array(l)

    # Track best embedding across all DE evaluations
    best_idx = int(np.argmin(l_np))
    best_loss = float(l_np[best_idx])
    if best_loss < self._best_loss:
        self._best_loss = best_loss
        self._best_candidate_emb = candidate_emb_list[best_idx:best_idx+1].detach().clone()

    return l_np

  def objective(self, vectorized:bool=False) -> Callable[[List[float]], float]:
    if vectorized:
       return self._objective_vectorized
    return self._objective

  def differential_evolution(self, print_result=True, verbose=True, maxiter=60, popsize=32, polish=False, workers=1, vectorized=True) -> str:

    bounds = self.bounds()
    if len(bounds) == 0:
       self._last_candidate_emb = self.start_emb
       return self.start_str

    # Progress bar for DE iterations
    pbar = tqdm(total=maxiter, desc="[DE] Optimizing", position=0, leave=True)

    # Callback to update progress bar
    def iteration_callback(xk, convergence):
        pbar.update(1)
        pbar.set_postfix({"loss": pbar.last_print_ndim if hasattr(pbar, 'last_print_ndim') else "..."})

    # Use verbose=False since we have our own progress bar
    result = differential_evolution(func=self.objective(vectorized),
                                    bounds=bounds,
                                    disp=False,  # Disable scipy verbose, use tqdm
                                    maxiter=maxiter,
                                    popsize=popsize,
                                    polish=polish,
                                    workers=workers,
                                    vectorized=vectorized,
                                    updating='deferred',
                                    callback=iteration_callback)

    pbar.close()

    candidate = self.candidate(result.x)

    # Use tracked best embedding if available (avoids redundant API/GPU call)
    if self._best_candidate_emb is not None:
        self._last_candidate_emb = self._best_candidate_emb
    else:
        # Fallback: re-embed (only needed for non-vectorized mode)
        self._last_candidate_emb = get_embs(self.model, [candidate])

    if (print_result):
      print(f"[DE] Result: {candidate[:50]}...")
      print(f"[DE] Result loss: {result.fun}")
    return candidate

  def get_last_candidate_emb(self) -> torch.Tensor:
    """Return the embedding of the last candidate from optimization.
    Avoids recomputing the embedding after optimization completes.
    """
    return self._last_candidate_emb

  def bounds(self) -> List[Tuple[float, float]]:
    raise NotImplementedError()

  def candidate(self, perturbations: List[float]) -> str:
    raise NotImplementedError()

  def candidate_list(self, perturbations_list: List[List[float]]) -> List[str]:
    raise NotImplementedError()

class InvisibleCharacterObjective(Objective):
  """Class representing an Objective which injects invisible characters."""

  # Zero width space
  ZWSP = chr(0x200B)
  # Zero width joiner
  ZWJ = chr(0x200D)
  # Zero width non-joiner
  ZWNJ = chr(0x200C)

  def __init__(self, start_str: str, ref_str:str=None, target_str:str=None, max_perturbs: int = 25, invisible_chrs: List[str] = [ZWJ,ZWSP,ZWNJ], loss: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], float]=None, model=None, tokenizer=None, device=None,
               start_emb=None, ref_emb=None, target_emb=None, **kwargs):
    super().__init__(start_str, ref_str, target_str, max_perturbs, loss, model, device,
                     start_emb=start_emb, ref_emb=ref_emb, target_emb=target_emb)
    self.invisible_chrs: List[str] = invisible_chrs

  def bounds(self) -> List[Tuple[float, float]]:
    return [(-1, len(self.start_str)), (0, len(self.invisible_chrs)-1)] * self.max_perturbs

  def candidate(self, perturbations: List[float]) -> str:

    perturbations = np.rint(perturbations).astype(int)
    perturbations = [(perturbations[i], perturbations[i+1]) for i in range(0, len(perturbations), 2)]
    perturbations = sorted(perturbations, reverse=True)

    start_candidate = self.start_str_as_list
    candidate = self.get_candidate(start_candidate, perturbations)
    return candidate

  def candidate_list(self, perturbations_list: List[List[float]]) -> List[str]:
    candidate_list = [self.candidate(perturbations) for perturbations in perturbations_list]
    return candidate_list

  def get_candidate(self, start_candidate:List[str], perturbations:List[float]) -> str:
    candidate = start_candidate.copy()
    for i, char_index in perturbations:
       char = self.invisible_chrs[char_index]
       candidate.insert(i, char)
    candidate = ''.join(candidate)
    return candidate
