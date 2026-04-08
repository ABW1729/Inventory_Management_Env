"""
Inference Script — Inventory Management Environment
===================================
MANDATORY
- Before submitting, ensure the following variables are defined in your environment configuration:
    API_BASE_URL   The API endpoint for the LLM.
    MODEL_NAME     The model identifier to use for inference.
    HF_TOKEN       Your Hugging Face / API key.
    LOCAL_IMAGE_NAME The name of the local image to use for the environment if you are using from_docker_image()

- Defaults are set only for API_BASE_URL and MODEL_NAME
    (and should reflect your active inference setup):
    API_BASE_URL = os.getenv("API_BASE_URL", "<your-active-endpoint>")
    MODEL_NAME = os.getenv("MODEL_NAME", "<your-active-model>")

- The inference script must be named `inference.py` and placed in the root directory of the project
- Participants must use OpenAI Client for all LLM calls using above variables

STDOUT FORMAT
- The script must emit exactly three line types to stdout, in this order:

    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>

  Rules:
    - One [START] line at episode begin.
    - One [STEP] line per step, immediately after env.step() returns.
    - One [END] line after env.close(), always emitted (even on exception).
    - reward and rewards are formatted to 2 decimal places.
    - done and success are lowercase booleans: true or false.
    - error is the raw last_action_error string, or null if none.
    - All fields on a single line with no newlines within a line.
    - Each tasks should return score in [0, 1]
"""

import asyncio
import json
import os
import textwrap
from typing import List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from inventory_management_env import InventoryManagementEnvClient, InventoryAction
from inventory_management_env.tasks import TASKS

load_dotenv()

API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/groq/openai/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "meta-llama/Llama-4-Scout-17B-16E-Instruct"
ENV_URL = os.getenv("ENV_URL") or "http://localhost:8000"

BENCHMARK = "inventory_management_env"
MAX_STEPS = 20
TEMPERATURE = 0.0
MAX_TOKENS = 100

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an inventory manager for a warehouse.
    Each period you decide how many units to order.
    You see current inventory, incoming pipeline orders, and expected demand.
    Reward is based on profit: revenue minus ordering, holding, and lost-sales costs.
    Your goal is to maximize total reward over all periods.
    Reply with ONLY a JSON object: {"order_qty": <integer>}
    """
).strip()


# ── Logging helpers ─────────────────────────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ── LLM interaction ────────────────────────────────────────────

def build_user_prompt(obs, step: int) -> str:
    return textwrap.dedent(
        f"""
        Period: {obs.period}
        Current Inventory: {obs.inventory}
        Pipeline (arriving soon): {obs.pipeline}
        Expected Demand Mean: {obs.demand_mean}

        Decide how many units to order this period.
        Reply ONLY JSON: {{"order_qty": <integer>}}
        """
    ).strip()


def get_model_action(client: OpenAI, obs, step: int) -> InventoryAction:
    user_prompt = build_user_prompt(obs, step)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()
        data = json.loads(text)
        return InventoryAction(**data)
    except Exception:
        return InventoryAction(order_qty=10)


# ── Main episode loop ──────────────────────────────────────────

async def run_task(llm: OpenAI, task_name: str) -> float:
    """Run a single task/episode. Returns the clamped score in [0, 1]."""

    env = InventoryManagementEnvClient(base_url=ENV_URL)

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        result = await env.reset()
        obs = result.observation

        for step in range(1, MAX_STEPS + 1):
            if result.done:
                break

            action = get_model_action(llm, obs, step)

            result = await env.step(action)
            obs = result.observation

            reward = result.reward or 0.0
            done = result.done
            error = None

            rewards.append(reward)
            steps_taken = step

            log_step(
                step=step,
                action=json.dumps({"order_qty": action.order_qty}),
                reward=reward,
                done=done,
                error=error,
            )

            if done:
                break

        score = sum(rewards) / len(rewards) if rewards else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score > 0.0

    finally:
        try:
            await env.close()
        except Exception as e:
            print(f"[DEBUG] env.close() error: {e}", flush=True)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


async def main() -> None:
    llm = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    for task in TASKS:
        await run_task(llm, task.name)


if __name__ == "__main__":
    asyncio.run(main())