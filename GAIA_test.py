from openai import AsyncOpenAI
import asyncio
from tqdm.asyncio import tqdm_asyncio
from datasets import load_dataset
import os
from pydantic import BaseModel


class ResponseFormat(BaseModel):
    is_solvable: bool
    unsolvable_reason: str
    final_answer: str


YOUR_OPENAI_KEY = os.environ["ai_key"]

client = AsyncOpenAI(api_key=YOUR_OPENAI_KEY)
YOUR_HUGGING_FACE_TOKEN = os.getenv("HF_TOKEN")

level1_problems = load_dataset(
    "gaia-benchmark/GAIA",
    "2023_level1",
    split="validation",
    token=YOUR_HUGGING_FACE_TOKEN,
)

print("dataset download done")

system_prompt = """You are a general AI assistant. I will ask you a question.

First, determine if you can solve this problem with your current capabilities and set "is_solvable" accordingly.

If you can solve it, set "is_solvable" to true and provide your answer in "final_answer".

If you cannot solve it, set "is_solvable" to false and explain why in "unsolvable_reason".

Your final answer should be a number OR as few words as possible OR a comma-separated list of numbers and/or strings.

If you are asked for a number, don't use a comma to write your number neither use units such as $ or percent sign unless specified otherwise.

If you are asked for a string, don't use articles, neither abbreviations (e.g., for cities), and write the digits in plain text unless specified otherwise.

If you are asked for a comma-separated list, apply the above rules depending on whether the element is a number or a string.

Return ONLY valid JSON.

The JSON must have exactly these fields:

{
    "is_solvable": true,
    "unsolvable_reason": "",
    "final_answer": ""
}

Always return JSON format.
"""


semaphore = asyncio.Semaphore(1000)


async def answer_problem(question: str) -> ResponseFormat:
    async with semaphore:
        response = await client.chat.completions.create(
            model="deepseek-v4-pro",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
        )

        finish_reason = response.choices[0].finish_reason
        content = response.choices[0].message.content

        if finish_reason == "refusal" or content is None:
            return ResponseFormat(
                is_solvable=False,
                unsolvable_reason=f"model refused to answer. (Finish_reason: {finish_reason})",
                final_answer="",
            )

        return ResponseFormat.model_validate_json(content)


def is_correct(prediction: str | None, answer: str) -> bool:
    if prediction is None:
        return False
    return prediction.strip().lower() == answer.strip().lower()


async def evaluate_gaia_single(problem: dict) -> dict:
    "evalute assistant on a single problem"
    try:
        output = await answer_problem(problem["Question"])
        return {
            "task_id": problem["task_id"],
            "correct": is_correct(output.final_answer, problem["Final answer"]),
            "is_solvable": output.is_solvable,
            "predication": output.final_answer,
            "answer": problem["Final answer"],
            "unsolvable_reason": output.unsolvable_reason,
        }
    except Exception as e:
        return {
            "task_id": problem["task_id"],
            "correct": False,
            "is_solvable": None,
            "predication": None,
            "answer": problem["Final answer"],
            "error": str(e),
        }


async def run_experiment(problems):

    tasks = [evaluate_gaia_single(problem) for problem in problems]

    results = await tqdm_asyncio.gather(*tasks)

    return results


problems_subset = level1_problems.select(range(30))

results = asyncio.run(run_experiment(problems_subset))
for result in results:
    print("\n")
    print(result)
