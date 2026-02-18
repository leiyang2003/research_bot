---
name: News Summary
description: Collect and summarize target-date news across Finance, AI, US-China Relations, and Japan Politics, then output structured JSON.
script: "news_summary.py"
scriptArgs: ["--timezone", "{timezone}", "--date", "{date}", "--topics", "{topics}", "--query", "{query}", "--output", "{output}"]
---

## Use this when

Use this when the user asks for a daily news summary, roundup, or major-news digest.

The skill uses the user-specified date/timezone (or defaults to yesterday in the target timezone) and writes a `.md` report under `reports/news_summary`.

- Collect `{timezone_label}` news for `{date}` in that timezone's 00:00-24:00 window.
- Prioritize trusted sources and target at least 8 items in total.
- Each item must include `title`, original `url`, and a 2-4 sentence English summary.
- `category` must be one of: `Finance`, `AI`, `US-China Relations`, `Japan Politics`.
- Append a pure JSON object at the end of the report:

```json
{
  "report_date":"YYYY-MM-DD",
  "items":[
    {"title":"Title","url":"https://...","summary":"English summary","category":"Finance"}
  ]
}
```
