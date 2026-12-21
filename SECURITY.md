# Security policy

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Email
**abhishek.hs@qpiai.tech** with:

- what the problem is and what an attacker could do with it;
- the steps or files needed to reproduce it;
- the commit you tested on.

We will acknowledge the report as soon as we can and keep you updated while we fix it.

## What counts

Env Factory generates RL tasks whose rewards are meant to be earned only by solving
them. Problems we especially want to hear about:

- an agent can read hidden tests, gold answers or `tests/config.json` from inside the
  task world;
- an agent can make a grader award reward without solving the task (for example by
  patching the test runner, the interpreter, or the reward file);
- the sandbox or the generated Docker images allow network access or host access they
  should not;
- API keys from `.env` end up in exported tasks, logs or `llm_calls.jsonl`.

## Supported versions

Only the latest commit on `main` is supported. Fixes are not backported.
