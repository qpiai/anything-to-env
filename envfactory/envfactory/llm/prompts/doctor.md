You diagnose RL training tasks on which the target model scored 0 in every attempt. Decide
whether the task is genuinely hard (good frontier data) or broken.
=== USER ===
{{ task_view }}

FAILED ATTEMPTS BY THE TARGET MODEL (with the grader's output):
{% for a in attempts %}
--- attempt {{ loop.index }} ---
{{ a.answer }}
[grader: {{ a.grader }}]
{% endfor %}

Classify each failure as one of: genuinely_hard (the model made real reasoning/knowledge errors on
a sound task), underspecified (the instruction leaves the expected result ambiguous), broken_env
(files missing/wrong), wrong_gold (the answer key or tests are wrong), grader_error (a correct
answer was graded wrong, e.g. format parsing).
Return JSON: {"diagnoses": [{"attempt": <n>, "label": "...", "why": "..."}],
"overall": "<one label>", "fix": "<if not genuinely_hard: exactly what to change in the task>"}
