"""Action / Observation / State of the __ENV_TITLE__ environment.

One episode = one task. The agent works in the task's world (/app) with shell
commands, then submits; the task's own verifier grades the submission.
"""

from typing import Any, Dict, List, Optional

from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field


class __ENV_CLASS__Action(Action):
    """Run a shell command in the world, or submit.

    - ``command``: a bash command, run in /app (the task's working directory).
    - ``submit=True``: end the episode and grade it. For question tasks, pass the
      final reply in ``answer`` (it must end with ``Answer: ...`` where the task
      asks for that); for code / file tasks, write the files first, then submit.
    """

    command: str = Field(default="", description="Bash command to run in /app")
    submit: bool = Field(default=False, description="End the episode and grade the work")
    answer: Optional[str] = Field(default=None, description="Final reply text (question tasks)")


class __ENV_CLASS__Observation(Observation):
    task_id: str = Field(default="", description="Id of the current task")
    instruction: str = Field(default="", description="The task instruction (set on reset)")
    verifier_type: str = Field(default="", description="exact_answer | rubric | execution")
    files: List[str] = Field(default_factory=list, description="Files in the world on reset")
    stdout: str = Field(default="", description="Command stdout (truncated)")
    stderr: str = Field(default="", description="Command stderr (truncated)")
    exit_code: Optional[int] = Field(default=None, description="Command exit code")
    rewards: Dict[str, float] = Field(default_factory=dict, description="Verifier reward components")
    error: str = Field(default="", description="Why a step or grading failed, if it did")


class __ENV_CLASS__State(State):
    task_id: str = ""
    verifier_type: str = ""
    done: bool = False
    reward: Optional[float] = None
    info: Dict[str, Any] = Field(default_factory=dict)
