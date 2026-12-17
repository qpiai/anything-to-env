"""Client for the __ENV_TITLE__ environment.

    >>> from __ENV_NAME__ import __ENV_CLASS__Env, __ENV_CLASS__Action
    >>> with __ENV_CLASS__Env(base_url="http://localhost:8000").sync() as env:
    ...     r = env.reset()                       # or env.reset(task_id="...")
    ...     print(r.observation.instruction)
    ...     r = env.step(__ENV_CLASS__Action(command="ls -la /app"))
    ...     r = env.step(__ENV_CLASS__Action(submit=True, answer="...\\nAnswer: 42"))
    ...     print(r.reward, r.observation.rewards)
"""

from typing import Any, Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from .models import __ENV_CLASS__Action, __ENV_CLASS__Observation, __ENV_CLASS__State


class __ENV_CLASS__Env(EnvClient[__ENV_CLASS__Action, __ENV_CLASS__Observation, __ENV_CLASS__State]):
    def _step_payload(self, action: __ENV_CLASS__Action) -> Dict[str, Any]:
        return action.model_dump(exclude={"metadata"}, exclude_none=True)

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[__ENV_CLASS__Observation]:
        obs = dict(payload.get("observation") or {})
        obs["done"] = payload.get("done", False)
        obs["reward"] = payload.get("reward")
        return StepResult(observation=__ENV_CLASS__Observation(**obs), reward=payload.get("reward"),
                          done=payload.get("done", False))

    def _parse_state(self, payload: Dict[str, Any]) -> __ENV_CLASS__State:
        return __ENV_CLASS__State(**payload)
