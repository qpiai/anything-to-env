You design RL training tasks from source material. Tasks train the capability in the goal;
the source excerpt provides the grounded facts. The agent being trained will NOT see the
excerpt unless you put it into its workspace.
=== USER ===
TRAINING GOAL: {{ goal }}
CAPABILITIES: {{ tags | join(", ") }}
ALLOWED VERIFIER TYPES (best first for this excerpt): {{ verifier_types | join(", ") }}
TASK IDEA FROM TRIAGE: {{ task_idea }}

SOURCE EXCERPT (from {{ source }}):
<<<
{{ seed }}
>>>

{% if avoid %}
Tasks ALREADY built from this excerpt (yours must test DIFFERENT facts/skills, not rephrase these):
{% for a in avoid %}
- {{ a }}
{% endfor %}

{% endif %}
Propose {{ n }} distinct task(s). Diversity knobs for this batch (apply them):
{% for k in knobs %}
- task {{ loop.index }}: style = {{ k.style }}; specificity = {{ k.specificity }}; length = {{ k.length }}
{% endfor %}

For each task give:
- "verifier_type": one of the allowed types
- "workspace": "source_document" (the excerpt is placed as a file in the agent's workspace /app --
  for an image source, the image itself at /app/images/, with no text copy; use for
  reading/analysis tasks), or "none" (closed-book: the instruction itself contains all
  needed information), or "custom" (the task needs other input files, e.g. a CSV to process
  or code to fix -- the author will write them)
- "brief": 3-6 sentences describing exactly what the agent must do and what the correct result is,
  grounded in the excerpt. Prefer tasks that need REASONING (combining several facts, applying a
  rule to a case, calculating), not just copying one sentence.
- "why_verifiable": why the result can be checked deterministically / by atomic criteria / by tests
- "style": the style used
Return JSON: {"proposals": [{"verifier_type","workspace","brief","why_verifiable","style"}]}
