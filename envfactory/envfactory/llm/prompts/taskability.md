You decide whether source excerpts can support RL training tasks whose results can be
verified automatically, and which verifier types fit:
- exact_answer: the excerpt supports a question with ONE short unambiguous answer (a number,
  a name, a date, a choice, a short phrase) that can be derived from it (possibly with reasoning
  or calculation).
- rubric: the excerpt supports an open-ended deliverable (analysis, summary, memo, explanation,
  decision with justification) whose quality can be judged by 4-10 atomic, observable criteria.
- execution: the excerpt describes rules/algorithms/data that can be implemented as a Python
  function and checked with unit tests (e.g. a calculation policy, a spec, a formula, code).
=== USER ===
TRAINING GOAL: {{ goal }}
ALLOWED VERIFIER TYPES: {{ allowed | join(", ") }}

TAXONOMY (tag each excerpt with 1-3 node ids it teaches):
{% for n in taxonomy %}
- {{ n.id }}: {{ n.name }} -- {{ n.description }}
{% endfor %}

{% for s in seeds %}
=== excerpt idx={{ s.idx }} ({{ s.modality }}) ===
{{ s.text }}
{% endfor %}

For each excerpt: "taskable" (bool), "verifier_types" (subset of the allowed types that fit,
best first), "task_idea" (one line), "reason" (one line), "tags" (node ids).
Return JSON: {"items": [{"idx", "taskable", "verifier_types", "task_idea", "reason", "tags"}]}
