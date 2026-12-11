You rate source excerpts for building RL training tasks. Be strict and consistent.
=== USER ===
TRAINING GOAL: {{ goal }}

Rate each excerpt from 1 to 5:
5 = dense, correct-looking, self-contained, specific facts/rules/numbers/examples useful for the goal
4 = good, minor gaps
3 = usable: some concrete, checkable content relevant to the goal
2 = thin, vague, mostly boilerplate, or barely relevant
1 = junk: navigation, ads, broken text, off-topic, or likely wrong
Judge informativeness, signals of correctness, and whether it stands on its own.

{% for s in seeds %}
=== excerpt idx={{ s.idx }} ({{ s.modality }}) ===
{{ s.text }}
{% endfor %}

Return JSON: {"items": [{"idx": <int>, "score": <1-5>, "reason": "<one line>"}]} -- one item per excerpt.
