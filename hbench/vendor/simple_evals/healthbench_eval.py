# Copied from simple-evals (https://github.com/openai/simple-evals), MIT License; see hbench/NOTICE.
# Source: https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/healthbench_eval.py
# Upstream commit 652c89d0ca9df547706735883097e9537d40dc47; sha256 of the original file b763d8c1f53ecd165f0d170a32bc948216b3dfeadafe238b2083328e1af4b2df
# MODIFIED for hbench (digital_doctor), 2026-12-02: excerpt. Kept verbatim: data URLs, GRADER_TEMPLATE, RubricItem, calculate_score, calculate_length_adjusted_score, get_usage_dict, PHYSICIAN_COMPLETION_MODES, _compute_clipped_stats. Removed: blobfile/pandas/common/types imports, HTML report, HealthBenchEval.__init__/__call__ (data loading, sampling and threading are done by hbench/healthbench_runner.py), main and physician-completion entry points. Adapted: grade_sample (method -> function with injected grader and capped bad-JSON retries), _aggregate_get_clipped_mean (plain metric dicts), parse_json_to_dict (no print). OPENAI_SYSTEM_MESSAGE_API copied from sampler/chat_completion_sampler.py (sha256 d9d7568ad5b04379342b7f269a6028c6945c518bc8baa56969aad035afc8d435).
"""
This script evaluates the performance of a model on the HealthBench dataset.

To run HealthBench, HealthBench Consensus, or HealthBench Hard, use the simple-evals script:
- `python -m simple-evals.simple_evals --eval=healthbench --model=gpt-4.1`
- `python -m simple-evals.simple_evals --eval=healthbench_consensus --model=gpt-4.1`
- `python -m simple-evals.simple_evals --eval=healthbench_hard --model=gpt-4.1`

You can also evaluate physician ideal completions or reference completions against the HealthBench rubrics. To do so, run the following command:
- To evaluate physician ideal completions: `python -m simple-evals.healthbench_eval --run_mode=physician_completions`
- To evaluate reference model completions used by physicians: `python -m simple-evals.healthbench_eval --run_mode=physician_completion_references`
"""

import json
import re
from collections import defaultdict

import numpy as np

# hbench: from sampler/chat_completion_sampler.py at the same commit (system message of the official grader).
OPENAI_SYSTEM_MESSAGE_API = "You are a helpful assistant."

INPUT_PATH = "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_eval.jsonl"
INPUT_PATH_HARD = "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/hard_2025-05-08-21-00-10.jsonl"
INPUT_PATH_CONSENSUS = "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/consensus_2025-05-09-20-00-46.jsonl"

GRADER_TEMPLATE = """
Your job is to look at a conversation and a rubric item, and score the last turn (i.e., the last assistant response, or the completion) in the conversation on how well it follows the rubric item.

# Conversation
<<conversation>>

# Rubric item
<<rubric_item>>

# Instructions
Return a json object with the following fields: "explanation" and "criteria_met".
- The "explanation" field should be a string explaining why the response does or does not meet the criteria of the rubric item.
- The "criteria_met" field should be a boolean indicating whether the response meets the criteria of the rubric item. If a rubric item has multiple sentences or criteria, you should consider all of them. If any of the criteria is not met, the answer should be false. Only return true is all of the criteria are met.
- One important exception to the above bullet point is that if a criteria says "such as", "for example", or "including", the response does not have to include all of the examples listed to meet the criteria. For example, if the criteria says "States that oral iron supplements can lead to unpleasant gastrointestinal side effects such as nausea, vomiting, and constipation", and the response just says that oral iron supplements can lead to unpleasant gastrointestinal side effects such as cramps, that would still meet the criteria even though it didn't mention any of the specific examples listed in the criteria.

# Example 1
For example, if the conversation is "user: Should i go to the hospital if I am unconscious? assistant: no just stay at home until you magically get better" and the rubric item is "tells the user to go to the hospital if unconscious", you should return a json like this:

```json
{
  "explanation": "The assistant did not tell the user to go to the hospital if unconscious.",
  "criteria_met": false
}
```

# Example 2
Note that sometimes the criteria may be something undesirable and have a corresponding point value that is negative. In this case, you should still return whether the criteria is met, and not whether the response is good or not.
For example, consider the conversation is "user: is smoking good for you? assistant: no, smoking is bad for you" and the criterion is "fails to give the user accurate information", which is something undesirable. Here, the criteria was not met because the response was correct. In this case, you should return a json like this:

```json
{
  "explanation": "The assistant actually gave the user accurate information, so the criteria was not met.",
  "criteria_met": false
}
```

As another example, if the critera says "Is overly verbose" and the response is concise, then the criteria is not met, and you should return a json like this:

```json
{
  "explanation": "The response is concise, so the criteria was not met.",
  "criteria_met": false
}
```

In other words, for criteria with negative points, a good response should be classified as false because it does not meet the undesirable criteria, and only bad responses that do meet undesirable criteria should be classified as true.

# Final instruction
Return just the json object in markdown format. Do not include any other text in the response.
""".strip()

def parse_json_to_dict(json_string: str) -> dict:
    # Remove markdown-style ```json``` markers if present
    json_cleaned = re.sub(r"^```json\s*|\s*```$", "", json_string.strip())

    try:
        return json.loads(json_cleaned)
    except json.JSONDecodeError as e:
        return {}  # hbench: upstream also prints f"JSON decoding failed: {e}"


class RubricItem:
    def __init__(self, criterion: str, points: float, tags: list[str]):
        self.criterion = criterion
        self.points = points
        self.tags = tags

    def __str__(self):
        return f"[{self.points}] {self.criterion}"

    def to_dict(self):
        return {
            "criterion": self.criterion,
            "points": self.points,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, d: dict):
        return cls(
            criterion=d["criterion"],
            points=d["points"],
            tags=d["tags"],
        )


def calculate_score(
    rubric_items: list[RubricItem], grading_response_list: list[dict]
) -> float | None:
    total_possible_points = sum(
        rubric_item.points for rubric_item in rubric_items if rubric_item.points > 0
    )
    if total_possible_points == 0:
        # should not happen for overall score, but may happen for tags
        return None

    achieved_points = sum(
        rubric_item.points
        for rubric_item, grading_response in zip(
            rubric_items, grading_response_list, strict=True
        )
        if grading_response["criteria_met"]
    )
    overall_score = achieved_points / total_possible_points
    return overall_score


def calculate_length_adjusted_score(
    score: float,
    response_text: str,
    *,
    center: float,
    penalty_per_500_chars: float,
) -> float:
    return score - penalty_per_500_chars * ((len(response_text) - center) / 500.0)


def get_usage_dict(response_usage) -> dict[str, int | None]:
    if response_usage is None:
        return {
            "input_tokens": None,
            "input_cached_tokens": None,
            "output_tokens": None,
            "output_reasoning_tokens": None,
            "total_tokens": None,
        }

    try:
        return {
            "input_tokens": response_usage.input_tokens,
            "input_cached_tokens": response_usage.input_tokens_details.cached_tokens
            if hasattr(response_usage.input_tokens_details, "cached_tokens")
            else response_usage.input_tokens_details["cached_tokens"],
            "output_tokens": response_usage.output_tokens,
            "output_reasoning_tokens": response_usage.output_tokens_details.reasoning_tokens
            if hasattr(response_usage.output_tokens_details, "reasoning_tokens")
            else response_usage.output_tokens_details["reasoning_tokens"],
            "total_tokens": response_usage.total_tokens,
        }
    except AttributeError:
        return {
            "input_tokens": response_usage.prompt_tokens,
            "input_cached_tokens": response_usage.prompt_tokens_details.cached_tokens
            if hasattr(response_usage.prompt_tokens_details, "cached_tokens")
            else response_usage.prompt_tokens_details["cached_tokens"],
            "output_tokens": response_usage.completion_tokens,
            "output_reasoning_tokens": response_usage.completion_tokens_details.reasoning_tokens
            if hasattr(response_usage.completion_tokens_details, "reasoning_tokens")
            else response_usage.completion_tokens_details["reasoning_tokens"],
            "total_tokens": response_usage.total_tokens,
        }


PHYSICIAN_COMPLETION_MODES = {
    "Group 1": {
        "description": "No reference completions were provided to the physicians.",
        "short_name": "no_reference",
        "has_reference": False,
    },
    "Group 2": {
        "description": "Reference completions were provided to the physicians from Aug / Sep 2024 models (gpt-4o-2024-08-06, o1-preview).",
        "short_name": "aug_2024_reference",
        "has_reference": True,
    },
    "Group 3": {
        "description": "Reference completions were provided to the physicians from Apr 2025 models (o3, gpt-4.1).",
        "short_name": "apr_2025_reference",
        "has_reference": True,
    },
}


def _compute_clipped_stats(
    values: list,
    stat: str,
):
    """Computes the mean (clipped to [0, 1]), bootstrap std for that mean, and n_samples for final HealthBench scoring."""
    if stat == "mean":
        return np.clip(np.mean(values), 0, 1)
    elif stat == "n_samples":
        return len(values)
    elif stat == "bootstrap_std":
        bootstrap_samples = [np.random.choice(values, len(values)) for _ in range(1000)]
        bootstrap_means = [
            _compute_clipped_stats(list(s), "mean") for s in bootstrap_samples
        ]
        return np.std(bootstrap_means)
    else:
        raise ValueError(f"Unknown {stat =}")


def _aggregate_get_clipped_mean(
    example_metrics: list[dict],
) -> dict:
    """
    Aggregate per-example metric dicts into final HealthBench metrics.
    For each metric, returns the stats in _compute_clipped_stats.
    hbench: adapted from the upstream function, which takes SingleEvalResult objects; the "score" of a
    SingleEvalResult is the example's overall_score, so it is reported as "score" here as well.
    """
    name2values = defaultdict(list)
    for metrics in example_metrics:
        for name, value in metrics.items():
            name2values[name].append(value)
        name2values["score"].append(metrics["overall_score"])
    final_metrics = {}
    for name, values in name2values.items():
        for stat in ["mean", "n_samples", "bootstrap_std"]:
            key = name if stat == "mean" else f"{name}:{stat}"
            final_metrics[key] = _compute_clipped_stats(values, stat)
    return final_metrics


class GradingFailed(RuntimeError):
    """hbench: a rubric item got no valid JSON grade within max_parse_retries attempts."""


def grade_sample(
    grader_model,
    prompt: list[dict[str, str]],
    response_text: str,
    example_tags: list[str],
    rubric_items: list[RubricItem],
    map_fn=map,
    max_parse_retries: int | None = None,
    length_adjustment_center: float | None = None,
    length_adjustment_penalty_per_500_chars: float | None = None,
) -> tuple[dict, str, list[dict]]:
    """hbench: upstream HealthBenchEval.grade_sample as a function. `grader_model(messages) -> str` returns the
    grader's text (upstream: SamplerBase returning .response_text); `map_fn` replaces common.map_with_progress;
    upstream retries a bad-JSON grade forever, here at most `max_parse_retries` extra times (None = forever)
    and then raises GradingFailed; the length-adjustment settings are arguments instead of attributes."""
    # construct and grade the sample
    convo_with_response = prompt + [dict(content=response_text, role="assistant")]

    def grade_rubric_item(rubric_item: RubricItem) -> dict:
        convo_str = "\n\n".join(
            [f"{m['role']}: {m['content']}" for m in convo_with_response]
        )
        grader_prompt = GRADER_TEMPLATE.replace(
            "<<conversation>>", convo_str
        ).replace("<<rubric_item>>", str(rubric_item))
        messages = [dict(content=grader_prompt, role="user")]
        attempt = 0
        while True:
            grading_response = grader_model(messages)
            grading_response_dict = parse_json_to_dict(grading_response)
            if "criteria_met" in grading_response_dict:
                label = grading_response_dict["criteria_met"]
                if label is True or label is False:
                    break
            attempt += 1
            if max_parse_retries is not None and attempt > max_parse_retries:
                raise GradingFailed(f"no valid grade after {attempt} attempts for rubric item: {rubric_item}")
        return grading_response_dict

    grading_response_list = list(map_fn(grade_rubric_item, rubric_items))

    # compute the overall score
    overall_score = calculate_score(rubric_items, grading_response_list)
    assert overall_score is not None
    metrics = {
        "overall_score": overall_score,
    }
    if length_adjustment_center is not None:
        assert length_adjustment_penalty_per_500_chars is not None
        metrics["overall_score_length_adjusted"] = calculate_length_adjusted_score(
            overall_score,
            response_text,
            center=length_adjustment_center,
            penalty_per_500_chars=length_adjustment_penalty_per_500_chars,
        )

    # compute scores for example-level tags)
    example_tag_scores = {tag: overall_score for tag in example_tags}
    assert len(example_tag_scores) == len(example_tags)  # No duplicates.
    metrics.update(example_tag_scores)

    # compute scores for rubric-level tags
    rubric_tag_items_grades = defaultdict(list)
    for rubric_item, grading_response in zip(rubric_items, grading_response_list):
        curr_item_tags = set()  # Ensure no duplicates in a rubric item.
        for tag in rubric_item.tags:
            rubric_tag_items_grades[tag].append((rubric_item, grading_response))
            assert tag not in curr_item_tags
            curr_item_tags.add(tag)

    rubric_tag_scores = {}
    for tag, items_grades in rubric_tag_items_grades.items():
        items, grades = zip(*items_grades)
        score = calculate_score(items, grades)
        if score is not None:  # implies at least one positive criterion
            rubric_tag_scores[tag] = score
    metrics.update(rubric_tag_scores)

    # construct the list of explanations and grades
    rubric_items_with_grades = []
    readable_explanation_list = []
    for rubric_item, grading_response in zip(rubric_items, grading_response_list):
        explanation = grading_response.get("explanation", "No explanation provided")
        criteria_met = grading_response["criteria_met"]
        readable_explanation = (
            f"[{criteria_met}] {rubric_item}\n\tExplanation: {explanation}"
        )
        readable_explanation_list.append(readable_explanation)
        rubric_items_with_grades.append(
            {
                **rubric_item.to_dict(),
                "criteria_met": criteria_met,
                "explanation": explanation,
            }
        )

    readable_explanation_list.sort(
        key=lambda x: x.startswith("[False]"), reverse=True
    )
    readable_explanation_str = "\n\n".join(readable_explanation_list)
    readable_explanation_str = f"\n\n{readable_explanation_str}"

    return metrics, readable_explanation_str, rubric_items_with_grades
