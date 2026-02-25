---
name: Report Review
description: Read existing local reports in the bot's reports folder and answer questions from those materials.
---

## Use this when

Use this when the user asks questions that should be answered from generated reports, for example:
- “summarize the news summary from today into a podcast format”
- “what is the similarity of company research A vs B?”
- “compare the latest public analysis of A and B”

### Arguments

- `query` (optional): full question to answer.

The skill does not run new web/LLM research jobs; it only reads cached report files and summarizes with evidence.
