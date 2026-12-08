# Agent evaluation, streamed as in the app (live qwen2.5:7b on Ollama)

- Right tools: 17/17
- Right arguments: 17/17
- Answer contains the fact from the tool: 17/17
- Every number traceable to a tool result: 16/17
- Median time per question: 8.3s

| # | Question | Tools called | Tools | Args | Answer | Grounded | Time |
|---|---|---|---|---|---|---|---|
| 1 | What were total sales last month? | sales_summary | ok | ok | ok | ok | 6.2s |
| 1 | How does that compare with the same month last year? | (none) | ok | ok | ok | ok | 5.8s |
| 2 | Show me the monthly revenue trend for 2011. Which month was best? | sales_trend | ok | ok | ok | ok | 9.3s |
| 3 | What are the top 5 countries by revenue this year? | top_performers | ok | ok | ok | ok | 9.3s |
| 4 | Which products sold the most units in November 2011? | top_performers | ok | ok | ok | ok | 8.8s |
| 5 | What customer segments do we have, and what should I do with each? | customer_segments | ok | ok | ok | ok | 8.3s |
| 6 | Who were our top 3 customers this year, and are any of them likely to stop buying? | top_performers, churn_risk | ok | ok | ok | ok | 11.7s |
| 7 | Which of our Champions are most at risk of leaving? | churn_risk | ok | ok | ok | ok | 20.2s |
| 8 | How much revenue will we make in December, and is that better than last year? | revenue_forecast | ok | ok | ok | ok | 5.5s |
| 9 | Hi, I'm Lan and I manage the UK market. | (none) | ok | ok | ok | ok | 1.5s |
| 9 | What were sales in my market last quarter? | sales_summary | ok | ok | ok | ok | 10.6s |
| 9 | What's my name? | (none) | ok | ok | ok | ok | 0.9s |
| 10 | How did Germny do in 2011? | sales_summary | ok | ok | ok | **fail** | 8.1s |
| 11 | In one sentence, what does customer churn mean? | (none) | ok | ok | ok | ok | 1.1s |
| 12 | Good morning! I'm Minh, the new sales director. * | (none) | ok | ok | ok | ok | 1.7s |
| 12 | Which 5 customers spent the most in 2010, and which segment is each of them in? * | top_performers | ok | ok | ok | ok | 14.7s |
| 13 | Are any of our top 5 UK customers this year likely to stop buying? * | churn_risk, top_performers | ok | ok | ok | ok | 14.1s |

\* Written after the first run, to check the fixes on new wording.

## Failed checks

- [10] How did Germny do in 2011? (grounded)
  - numbers not in any tool result: £460.50
