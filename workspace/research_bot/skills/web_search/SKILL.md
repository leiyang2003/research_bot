---
name: Web Search
description: Perform quick web research for technology, product, market, and investment topics with source citations.
script: "web_search.py"
scriptArgs: ["{query}", "--output", "{output_dir}", "--max-items", "{max_items}"]
---

## Use this when

Use this when the user explicitly asks for a web-based research task on technology, product, market, or investment topics and needs fresh public information.

For any research query use this 3-step process:

1. Problem Disaggregation:
   - Break the request into key research angles and define what evidence is needed.
2. Search:
   - Conduct a seperate search for each of the key research angles at a time
   - Use parallel sources (web_search / browse_page / x_keyword_search pattern).
   - Collect from at least 2+ credible sources.
   - Compile all the informaiton by section into one
3. Analysis:
   - Cross-check facts and conflicts, keep a 50/50 balance of data and VC interpretation.
   - Flag one contrarian angle and missing data.

## Output requirements

- Keep all output factual and concise.
- Use tables for comparisons.
- Bold key metrics.
- Cite inline with `[web:ID]` (and/or `[post:ID]` when available).
- Save and send the report as markdown under `reports/web_search`.

## Trigger

Typical user wording:

- `web search: ...`
- `please do a web search on ...`
- `research from web: ...`

Query parameter: `{query}`
