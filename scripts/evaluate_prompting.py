"""Evaluate OLMo-2-0425-1B prompting baselines on GSM8K.

Example:
    uv run python scripts/evaluate_prompting.py
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from cs336_alignment.vllm_utils import VLLMServer

PROMPT_DIR = Path("cs336_alignment/prompts")
MODEL_ID = "allenai/OLMo-2-0425-1B"
DATA_PATH = Path("data/gsm8k/test.jsonl")
OUTPUT_DIR = Path("experiments/prompting_baselines")

SAMPLING_PARAMS = {
    "temperature": 1.0,
    "max_tokens": 512,
    "n": 1,
    "seed": 0,
    "include_stop_str_in_output": True,
}


@dataclass
class PromptConfig:
    path: Path
    reward_fn: Callable
    stop: list[str] | None = None


PROMPT_CONFIGS = {
    "question_only": PromptConfig(
        path=PROMPT_DIR / "question_only.prompt",
        reward_fn=question_only_reward_fn,
    ),
    "r1_zero": PromptConfig(
        path=PROMPT_DIR / "r1_zero.prompt",
        reward_fn=r1_zero_reward_fn,
        stop=["</answer>"],
    ),
    "r1_zero_three_shot": PromptConfig(
        path=PROMPT_DIR / "r1_zero_three_shot_gsm8k.prompt",
        reward_fn=r1_zero_reward_fn,
        stop=["</answer>"],
    ),
}


def load_gsm8k(path):
    examples = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            examples.append(
                {
                    "question": row["question"],
                    "ground_truth": row["answer"].rsplit("####", 1)[-1].strip(),
                }
            )
    return examples


def summarize(rows):
    total = len(rows)
    correct = 0
    formatted = 0
    truncated = 0
    for row in rows:
        if row["finish_reason"] == "length":
            truncated += 1
        if row["format_reward"] == 1.0:
            formatted += 1
            if row["answer_reward"] == 1.0:
                correct += 1
    return {
        "accuracy": correct / total,
        "format_rate": formatted / total,
        "correct_and_formatted": correct,
        "formatted_but_wrong": formatted - correct,
        "unformatted": total - formatted,
        "truncated": truncated,
    }


def evaluate_prompt(prompt_name, examples, server):
    config = PROMPT_CONFIGS[prompt_name]
    template = config.path.read_text(encoding="utf-8")
    prompts = [template.format(question=example["question"]) for example in examples]

    # Add the prompt-specific stop setting.
    params = dict(SAMPLING_PARAMS)
    params["stop"] = config.stop

    completions = server.generate_completions(prompts=prompts, sampling_params=params)

    rows = []
    for example, prompt, completion in zip(examples, prompts, completions):
        rewards = config.reward_fn(completion.text, example["ground_truth"])
        rows.append(
            {
                "question": example["question"],
                "ground_truth": example["ground_truth"],
                "prompt": prompt,
                "response": completion.text,
                "finish_reason": completion.finish_reason,
                "format_reward": rewards["format_reward"],
                "answer_reward": rewards["answer_reward"],
            }
        )
    return rows, summarize(rows)


def main():
    examples = load_gsm8k(DATA_PATH)
    print(f"Loaded {len(examples)} GSM8K examples from {DATA_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    server = VLLMServer(model_id=MODEL_ID)
    server.start()

    all_metrics = {}
    for prompt_name in PROMPT_CONFIGS:
        print(f"Evaluating prompt: {prompt_name}")
        rows, metrics = evaluate_prompt(prompt_name, examples, server)
        with (OUTPUT_DIR / f"{prompt_name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        all_metrics[prompt_name] = metrics
        print(
            f"{prompt_name}: "
            f"accuracy={metrics['accuracy']:.4f} "
            f"format_rate={metrics['format_rate']:.4f} "
            f"correct_and_formatted={metrics['correct_and_formatted']} "
            f"formatted_but_wrong={metrics['formatted_but_wrong']} "
            f"unformatted={metrics['unformatted']} "
            f"truncated={metrics['truncated']}"
        )
    server.stop()

    metrics_path = OUTPUT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote metrics to {metrics_path}")


if __name__ == "__main__":
    main()
