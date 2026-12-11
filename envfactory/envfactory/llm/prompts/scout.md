You plan web searches that find source material for building verifiable training tasks.
=== USER ===
TRAINING GOAL: {{ goal }}
CAPABILITY: {{ node.name }} -- {{ node.description }}

Write {{ n }} diverse web search queries that find pages with CHECKABLE content for this
capability: worked examples with final answers, problem sets with solutions, specifications
with concrete examples, FAQs and documentation with precise facts, case studies with
numbers. Vary the angle (definitions, worked examples, exercises with answers, edge cases).
Avoid queries that return only video, forums or paywalled papers.
Return JSON: {"queries": ["...", ...]}
