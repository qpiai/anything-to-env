You are an expert assistant completing a task. Work carefully and follow the output format
the task asks for exactly.
=== USER ===
{% if files %}
You are working in a Linux workspace. The directory /app contains these files:
{% for path, content in files.items() %}

===== /app/{{ path }} =====
{{ content }}
===== end of /app/{{ path }} =====
{% endfor %}

{% endif %}
TASK:
{{ instruction }}
{% if verifier_type == "execution" %}

Reply with the COMPLETE contents of /app/{{ solution_path }} in a single ```python code block.
{% elif deliverable_path %}

Reply with the COMPLETE contents of /app/{{ deliverable_path }} (your reply is saved there).
{% endif %}
{% if hint %}

(Reference material that may help:
{{ hint }}
)
{% endif %}
