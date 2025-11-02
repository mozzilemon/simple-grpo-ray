"""GRPO (Group Relative Policy Optimization) training script.

This implementation uses Ray for asynchronous, distributed training:
- Multiple RolloutActor instances can run in parallel to collect rollouts concurrently
- All actor methods (.remote()) return Ray ObjectRefs (futures) for async execution
- Rollouts, reference model forward passes, and policy updates execute asynchronously

Based on simple_GRPO (https://github.com/lsdefine/simple_GRPO) by lsdefine.
Modified to use Ray for distributed asynchronous training.

# GRPO model & dataset
- Policy & Reference Models: Qwen2.5
- Dataset: openai/gsm8k (main, train)
- Reward: Rule-based (DeepSeek-R1 like): format adherence + reasoning markers + final answer extraction + correctness
"""
from __future__ import annotations

import argparse
import os
import random
import re
from dataclasses import dataclass, fields, replace
from typing import Any, Dict, List, Optional, Sequence
try:
    from bitsandbytes.optim import AdamW8bit
    HAS_BITSANDBYTES = True
except ImportError:
    HAS_BITSANDBYTES = False
    from torch.optim import AdamW

import ray
import torch
import yaml
from datasets import load_dataset
try:
    from math_verify import ExprExtractionConfig, parse, verify
    HAS_MATH_VERIFY = True
except ImportError:
    HAS_MATH_VERIFY = False
    ExprExtractionConfig = None
    
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from utils import debug_print_rollout

# --------------------------------------------------------------------------------------
# configuration and constants
# --------------------------------------------------------------------------------------
system_prompt = (
    "You are a helpful assistant. A conversation between User and Assistant. "
    "The user asks a question, and the Assistant solves it. The Assistant first "
    "thinks about the reasoning process in the mind and then provides the user "
    "with the answer. The reasoning process and answer are enclosed within <think> "
    "</think> and<answer> </answer> tags, respectively, i.e., <think> reasoning process "
    "here </think><answer> answer here </answer>."
)

GT_RE = re.compile(r"####\s*(-?\d+(?:\.\d+)?)")
FORMAT_RE = re.compile(r"^<think>.*?</think><answer>.*?</answer>$", re.DOTALL)



@dataclass
class GRPOConfig:
    MODEL_NAME: str = "Qwen/Qwen2.5-0.5B"
    MAX_NEW_TOKENS: int = 512
    MAX_INPUT_TOKENS: int = 400
    TEMPERATURE: float = 0.7
    DO_SAMPLE: bool = True

    BATCH_SIZE: int = 10
    GROUP_SIZE: int = 8
    RAY_NUM_ROLLOUT_ACTORS: int = 1

    LR: float = 1e-6
    WD: float = 0.0
    MAX_STEPS: int = 200
    LOG_EVERY: int = 10
    SAVE_EVERY: int = 100

    CLIP_EPS: float = 0.2
    KL_BETA: float = 0.04

    NUM_GPUS_ROLLOUT: float = 0.3
    NUM_GPUS_LEARNER: float = 1
    NUM_GPUS_REF: float = 0.3

    BF16: bool = True

    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    DEBUG: bool = True


def load_config_from_yaml(config_path: str, base_cfg: GRPOConfig) -> GRPOConfig:
    """Read overrides from YAML while keeping the dataclass structure safe."""
    with open(config_path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)

    if payload is None:
        return base_cfg
    if not isinstance(payload, dict):
        raise ValueError("yaml file must contain an object at the top level.")

    valid_fields = {field.name for field in fields(GRPOConfig)}
    unknown_fields = set(payload) - valid_fields
    if unknown_fields:
        raise ValueError(f"unknown configuration keys: {sorted(unknown_fields)}")

    return replace(base_cfg, **payload)


def build_generation_config(cfg: GRPOConfig, tokenizer: AutoTokenizer) -> GenerationConfig:
    """Create a sampling recipe that matches the GRPO rollout setting."""
    return GenerationConfig(
        max_new_tokens=cfg.MAX_NEW_TOKENS,
        do_sample=cfg.DO_SAMPLE,
        temperature=cfg.TEMPERATURE,
        num_return_sequences=cfg.GROUP_SIZE,
        pad_token_id=tokenizer.pad_token_id,
    )


def apply_chat_template(tokenizer: AutoTokenizer, prompt: str) -> str:
    """Format a math question into the model's chat template."""
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )



# --------------------------------------------------------------------------------------
# reward and tokenization helpers 
# --------------------------------------------------------------------------------------
def extract_ground_truth(answer_field: str) -> Optional[str]:
    """Pull the numeric ground-truth answer from GSM8K annotations."""
    match = GT_RE.search(answer_field)
    return match.group(1).strip() if match else None


def extract_final_number(answer_text: str) -> Optional[str]:
    """Grab the final numeric token emitted by the policy."""
    matches = re.findall(r"-?\d+\.\d+|-?\d+/-?\d+|-?\d+", answer_text)
    return matches[-1] if matches else None


def format_score(answer_text: str) -> float:
    """Reward the model for respecting <think>/<answer> scaffolding."""
    return 1.25 if FORMAT_RE.match(answer_text) else -1.0


def correctness_score(gt_str: Optional[str], answer_text: str) -> float:
    """Reward the model when the final numeric answer matches the ground truth."""
    if gt_str is None:
        return 0.0

    pred_str = extract_final_number(answer_text)
    if pred_str is None:
        return -1.0

    if HAS_MATH_VERIFY:
        try:
            ans = parse(pred_str, extraction_config=[ExprExtractionConfig()])
            gt = parse(gt_str, extraction_config=[ExprExtractionConfig()])
            return 1.0 if verify(ans, gt) else -1.0
        except Exception:
            pass

    try:
        return 1.0 if float(pred_str) == float(gt_str) else -1.0
    except Exception:
        return -1.0


def normalize_rewards(reward_values: torch.Tensor) -> torch.Tensor:
    """Standardize rewards to create group-relative advantages."""
    if reward_values.numel() == 0:
        return reward_values

    centered = reward_values - reward_values.mean()
    scaled = centered / (reward_values.std(unbiased=False) + 1e-4)
    return scaled


def compute_rewards(
    answers: Sequence[str], ground_truth: str
) -> tuple[torch.Tensor, List[bool], List[bool]]:
    """Score each sample in the group, mirroring the GRPO reward design."""

    reward_terms: List[float] = []
    correct_flags: List[bool] = []
    format_flags: List[bool] = []

    for answer_text in answers:
        correctness = correctness_score(ground_truth, answer_text)
        formatting = format_score(answer_text)

        reward_terms.append(correctness + formatting)
        correct_flags.append(correctness > 0)
        format_flags.append(formatting > 0)

    reward_tensor = torch.tensor(reward_terms, dtype=torch.float32)
    return reward_tensor, correct_flags, format_flags



def build_prompt_inputs(
    tokenizer: AutoTokenizer, prompt: str, device: str, max_tokens: int
) -> Optional[tuple[Dict[str, torch.Tensor], int]]:
    """Tokenize a chat prompt and guard against overly long inputs."""
    prompts_text = apply_chat_template(tokenizer, prompt)
    prompt_inputs = tokenizer(
        prompts_text,
        return_tensors="pt",
        padding=True,
        padding_side="left",
        add_special_tokens=False,
    )

    prompt_length = prompt_inputs["input_ids"].shape[-1]
    if prompt_length > max_tokens:
        return None

    prompt_inputs = {k: v.to(device) for k, v in prompt_inputs.items()}
    return prompt_inputs, prompt_length


def tokenize_texts(tokenizer: AutoTokenizer, texts: Sequence[str]) -> torch.Tensor:
    """Right-pad completions so we can concatenate with the prompt."""
    return tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        padding_side="right",
        add_special_tokens=False,
    )["input_ids"]


# --------------------------------------------------------------------------------------
# loss and log-prob helpers 
# --------------------------------------------------------------------------------------
def get_per_token_logps_from_logits(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Map logits to log-probabilities for each observed token."""
    log_probs = logits.log_softmax(dim=-1)
    gathered = torch.gather(log_probs, dim=2, index=input_ids.unsqueeze(-1))
    return gathered.squeeze(-1)


def compute_per_token_logps(
    model: AutoModelForCausalLM, inputs: torch.Tensor, prompt_length: int
) -> torch.Tensor:
    """Run the policy/reference model and slice off the prompt tokens."""

    device = next(model.parameters()).device
    token_ids = inputs.to(device)

    logits = model(token_ids).logits
    logits = logits[:, :-1, :]
    target_ids = token_ids[:, 1:]

    token_logps = get_per_token_logps_from_logits(logits, target_ids)
    return token_logps[:, prompt_length - 1 :]


def grpo_loss(
    per_token_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    old_logps: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    cfg: GRPOConfig,
) -> torch.Tensor:
    """Token-wise PPO loss with the GRPO KL penalty."""

    device = per_token_logps.device

    ref_logps = ref_logps.to(device)
    old_logps = old_logps.to(device)
    advantages = advantages.to(device).unsqueeze(1)
    completion_mask = completion_mask.to(device)

    # KL term
    delta = ref_logps - per_token_logps
    per_token_kl = torch.exp(delta) - delta - 1.0

    likelihood_ratio = torch.exp(per_token_logps - old_logps)
    clipped_ratio = torch.clamp(likelihood_ratio, 1.0 - cfg.CLIP_EPS, 1.0 + cfg.CLIP_EPS)
    policy_objective = torch.minimum(
        likelihood_ratio * advantages, clipped_ratio * advantages
    )

    token_loss = -(policy_objective - cfg.KL_BETA * per_token_kl)
    sequence_loss = (
        (token_loss * completion_mask).sum(dim=1)
        / completion_mask.sum(dim=1).clamp_min(1)
    )
    return sequence_loss.mean()


# --------------------------------------------------------------------------------------
# ray actor definitions
# --------------------------------------------------------------------------------------
@ray.remote
class RolloutActor:
    """Collect group rollouts and compute outcome-based advantages."""

    def __init__(self, cfg: GRPOConfig):
        self.cfg = cfg
        dtype = torch.bfloat16 if cfg.BF16 else torch.float32
        self.device = cfg.DEVICE
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.MODEL_NAME,
            dtype=dtype,
            _attn_implementation="sdpa",
        ).to(self.device)
        self.gen_cfg = build_generation_config(cfg, self.tokenizer)

    def load_weight(self, weight_dict: Dict[str, torch.Tensor]) -> bool:
        self.model.load_state_dict(weight_dict, strict=False)
        return True

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.model.state_dict().items()}

    def rollout(self, qa: Dict[str, str]) -> Dict[str, Any]:
        """Run one GRPO rollout batch: prompts -> answers -> per-sample stats."""

        query, answer = qa["Q"], qa["A"]

        prompt_bundle = build_prompt_inputs(
            self.tokenizer, query, self.device, self.cfg.MAX_INPUT_TOKENS
        )
        if prompt_bundle is None:
            return {"empty": True}

        prompt_inputs, prompt_length = prompt_bundle

        with torch.inference_mode():
            completion_ids = self.model.generate(
                **prompt_inputs,
                generation_config=self.gen_cfg,
            )

        output_ids = completion_ids[:, prompt_length:]
        answers = [
            self.tokenizer.decode(x).replace("<|endoftext|>", "").strip()
            for x in output_ids
        ]

        # compute advantages
        rewards, correct_flags, format_flags = compute_rewards(answers, answer)
        advantages = normalize_rewards(rewards)

        output_token_ids = tokenize_texts(self.tokenizer, answers).to(self.device)
        prompt_ids = prompt_inputs["input_ids"]
        group_size = output_token_ids.shape[0] // prompt_ids.shape[0]
        prompt_ids_rep = prompt_ids.repeat(group_size, 1)
        merged_ids = torch.cat([prompt_ids_rep, output_token_ids], dim=1)

        completion_mask = (
            merged_ids[:, prompt_length:] != self.tokenizer.pad_token_id
        ).int()

        # compute old logps for PPO ratio
        old_logps = compute_per_token_logps(self.model, merged_ids, prompt_length)

        if self.cfg.DEBUG:
            debug_print_rollout(query, answer, answers, rewards.tolist())

        return {
            "empty": False,
            "plen": int(prompt_length),
            "merged_ids": merged_ids.cpu(),
            "completion_mask": completion_mask.cpu(),
            "advantages": advantages.cpu(),
            "old_logps": old_logps.detach().cpu(),
            # The following are for debugging purpose
            "answers": answers,
            "query": query,
            "ground_truth": answer,
            "correct_pass": sum(correct_flags),
            "format_pass": sum(format_flags),
            "num_samples": len(answers),
        }


class RefActor:
    def __init__(self, cfg: GRPOConfig):
        self.cfg = cfg
        dtype = torch.bfloat16 if cfg.BF16 else torch.float32
        self.device = cfg.DEVICE
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.MODEL_NAME,
            dtype=dtype,
            _attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval() # initial mode

    def load_weight(self, weight_dict: Dict[str, torch.Tensor], _dep=None) -> bool:
        """Keep reference weights in sync with the policy when requested."""
        self.model.load_state_dict(weight_dict, strict=False)
        return True

    def state_dict(self, _dep=None) -> Dict[str, torch.Tensor]:
        """Expose a CPU copy of the weights for broadcasting."""
        return {k: v.detach().cpu() for k, v in self.model.state_dict().items()}

    def save_checkpoint(self, save_dir: str) -> bool:
        """Persist the reference model and tokenizer."""
        state_dict = self.state_dict()
        os.makedirs(save_dir, exist_ok=True)
        self.model.save_pretrained(save_dir, state_dict=state_dict)
        self.tokenizer.save_pretrained(save_dir)
        return True

    @torch.inference_mode()
    def forward(self, rollout_result: Dict[str, Any]) -> torch.Tensor:
        """Return reference log-probabilities for the sampled continuations."""
        merged_ids = rollout_result["merged_ids"]
        prompt_length = rollout_result["plen"]
        per_token_logps = compute_per_token_logps(self.model, merged_ids, prompt_length)
        return per_token_logps


@ray.remote
class LearnerActor(RefActor):
    """Policy model that receives gradients and optimizer steps."""

    def __init__(self, cfg: GRPOConfig):
        super().__init__(cfg)
        self.model.train()
        if HAS_BITSANDBYTES:
            self.optimizer = AdamW8bit(
                self.model.parameters(),
                lr=self.cfg.LR, weight_decay=self.cfg.WD
            )
        else:
            self.optimizer = AdamW(
                self.model.parameters(),
                lr=self.cfg.LR, weight_decay=self.cfg.WD
            )
        self.fwd_cache = {}

    def forward(self, rollout_result: Dict[str, Any]) -> torch.Tensor:
        """Cache forward pass outputs so backward() can re-use them."""
        merged_ids = rollout_result["merged_ids"]
        prompt_length = rollout_result["plen"]
        per_token_logps = compute_per_token_logps(self.model, merged_ids, prompt_length)

        self.fwd_cache = {
            "per_token_logps": per_token_logps, # need to be cached for backward pass
            "old_logps": rollout_result["old_logps"],
            "advantages": rollout_result["advantages"],
            "completion_mask": rollout_result["completion_mask"],
        }
        return per_token_logps

    def backward(self, ref_logps: torch.Tensor, _dep=None) -> None:
        """Complete the GRPO update by contrasting policy vs. reference logps."""
        per_token_logps = self.fwd_cache.pop("per_token_logps")
        advantages = self.fwd_cache.pop("advantages")
        old_logps = self.fwd_cache.pop("old_logps")
        completion_mask = self.fwd_cache.pop("completion_mask")

        loss = grpo_loss(per_token_logps, ref_logps, old_logps, advantages, completion_mask, self.cfg)
        loss.backward()

        self.fwd_cache.clear()

    def step(self, _dep=None) -> None:
        """Apply the optimizer step and clear gradients."""
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

RefActor = ray.remote(RefActor)


# --------------------------------------------------------------------------------------
# GRPOTrainer class
# --------------------------------------------------------------------------------------
class GRPOTrainer:
    """GRPO trainer that orchestrates the entire training pipeline."""

    def __init__(self, cfg: GRPOConfig):
        """Initialize the trainer with configuration and setup actors."""
        self.cfg = cfg
        self.rollout_actors: List[ray.actor.ActorHandle] = []
        self.learner_actor: Optional[ray.actor.ActorHandle] = None
        self.ref_actor: Optional[ray.actor.ActorHandle] = None
        self.train_data: List[Dict[str, str]] = []

    def _load_policy_model(self) -> Dict[str, torch.Tensor]:
        """Load the base policy once and return a CPU state dict copy."""
        dtype = torch.bfloat16 if self.cfg.BF16 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            self.cfg.MODEL_NAME,
            dtype=dtype,
            _attn_implementation="sdpa",
        )
        model.train()
        initial_state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        del model
        return initial_state_cpu

    def _prepare_dataset(self) -> List[Dict[str, str]]:
        """Fetch GSM8K question-answer pairs with numeric ground truth."""
        dataset = load_dataset("openai/gsm8k", "main", split="train")

        qas: List[Dict[str, str]] = []
        for question, answer in zip(dataset["question"], dataset["answer"]):
            ground_truth = extract_ground_truth(answer)
            if ground_truth is None:
                ground_truth = answer.split("####")[-1].strip()
            qas.append({"Q": question, "A": ground_truth})

        return qas

    def _create_actors(
        self,
    ) -> tuple[List[ray.actor.ActorHandle], ray.actor.ActorHandle, ray.actor.ActorHandle]:
        """Instantiate rollout, learner, and reference actors with GPU placements."""
        
        # Override GPU allocation to 0 if running on CPU
        num_gpus_rollout = 0.0 if self.cfg.DEVICE == "cpu" else self.cfg.NUM_GPUS_ROLLOUT
        num_gpus_learner = 0.0 if self.cfg.DEVICE == "cpu" else self.cfg.NUM_GPUS_LEARNER
        num_gpus_ref = 0.0 if self.cfg.DEVICE == "cpu" else self.cfg.NUM_GPUS_REF
        
        rollout_actors = [
            RolloutActor.options(name=f"rollout_actor_{idx}", num_gpus=num_gpus_rollout).remote(self.cfg)
            for idx in range(self.cfg.RAY_NUM_ROLLOUT_ACTORS)
        ]
        ref_actor = RefActor.options(name="ref_actor", num_gpus=num_gpus_ref).remote(self.cfg)
        learner_actor = LearnerActor.options(name="learner_actor", num_gpus=num_gpus_learner).remote(self.cfg)
        return rollout_actors, learner_actor, ref_actor

    def _load_initial_weights(
        self,
        initial_state_cpu: Dict[str, torch.Tensor],
        rollout_actors: Sequence[ray.actor.ActorHandle],
        learner_actor: ray.actor.ActorHandle,
        ref_actor: ray.actor.ActorHandle,
    ) -> None:
        """Broadcast identical weights to policy, reference, and rollout workers."""
        load_ops = [actor.load_weight.remote(initial_state_cpu) for actor in rollout_actors]
        load_ops.append(ref_actor.load_weight.remote(initial_state_cpu))
        load_ops.append(learner_actor.load_weight.remote(initial_state_cpu))
        ray.get(load_ops)
        print("Initial model weight loaded")

    def _sample_queries(self, train_data: List[Dict[str, str]], batch_size: int) -> List[Dict[str, str]]:
        """Uniformly sample questions without replacement for the current step."""
        if not train_data:
            return []

        sample_count = min(batch_size, len(train_data))
        queries: List[Dict[str, str]] = []
        for _ in range(sample_count):
            idx = random.randrange(len(train_data))
            queries.append(train_data.pop(idx))
        return queries

    def train(self) -> None:
        """Run the GRPO training loop."""
        ray.init(ignore_reinit_error=True, namespace="async_grpo")

        initial_state_cpu = self._load_policy_model()
        self.train_data = self._prepare_dataset()

        self.rollout_actors, self.learner_actor, self.ref_actor = self._create_actors()
        self._load_initial_weights(initial_state_cpu, self.rollout_actors, self.learner_actor, self.ref_actor)

        step = 0

        while step < self.cfg.MAX_STEPS:
            queries = self._sample_queries(self.train_data, self.cfg.BATCH_SIZE)
            sample_futures = []
            for idx, query in enumerate(queries):
                actor = self.rollout_actors[idx % len(self.rollout_actors)]
                sample_futures.append(actor.rollout.remote(query))

            for sample in sample_futures:
                ref_per_token_logps_future = self.ref_actor.forward.remote(sample)
                self.learner_actor.forward.remote(sample)

                self.learner_actor.backward.remote(ref_per_token_logps_future)
                self.learner_actor.step.remote()

            state_dict_future = self.learner_actor.state_dict.remote()

            for actor in self.rollout_actors:
                actor.load_weight.remote(state_dict_future)

            step += 1

            if step % self.cfg.LOG_EVERY == 0:
                sample_results = ray.get(sample_futures)
                total_samples = sum([result["num_samples"] for result in sample_results])
                correct_ratio = sum([result["correct_pass"] for result in sample_results]) / total_samples
                format_ratio = sum([result["format_pass"] for result in sample_results]) / total_samples
                print(f"[LOG] step: {step} | correct_ratio: {correct_ratio:.3f} | format_ratio: {format_ratio:.3f} | num_samples: {total_samples}")

            if step % self.cfg.SAVE_EVERY == 0 and step > 0:
                save_dir = f"./step_{step}"
                print(f"[LOG] saving model... -> {save_dir}")
                self.learner_actor.save_checkpoint.remote(save_dir)



# ----------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Expose config overrides via CLI."""
    parser = argparse.ArgumentParser(description="GRPO training entry point")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="yaml file path to override GRPOConfig default values.",
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """End-to-end GRPO training orchestration (see top-level docstring)."""
    cfg = GRPOConfig()
    if args.config:
        print(f"[LOG] Config overrides from YAML -> {args.config}")
        cfg = load_config_from_yaml(args.config, cfg)

    trainer = GRPOTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main(parse_args())
