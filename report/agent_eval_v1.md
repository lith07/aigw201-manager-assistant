# Agent evaluation, first run (before the prompt fix)

- Right tools: 13/14
- Right arguments: 13/14
- Answer contains the fact from the tool: 14/14
- Every number traceable to a tool result: 10/14
- Median time per question: 8.9s

| # | Question | Tools called | Tools | Args | Answer | Grounded | Time |
|---|---|---|---|---|---|---|---|
| 1 | What were total sales last month? | sales_summary | ok | ok | ok | ok | 8.7s |
| 1 | How does that compare with the same month last year? | (none) | ok | ok | ok | **fail** | 8.3s |
| 2 | Show me the monthly revenue trend for 2011. Which month was best? | sales_trend | ok | ok | ok | ok | 9.2s |
| 3 | What are the top 5 countries by revenue this year? | top_performers | ok | ok | ok | ok | 8.0s |
| 4 | Which products sold the most units in November 2011? | top_performers | ok | ok | ok | **fail** | 10.8s |
| 5 | What customer segments do we have, and what should I do with each? | customer_segments | ok | ok | ok | ok | 12.6s |
| 6 | Who were our top 3 customers this year, and are any of them likely to stop buying? | top_performers | **fail** | **fail** | ok | **fail** | 11.8s |
| 7 | Which of our Champions are most at risk of leaving? | churn_risk | ok | ok | ok | ok | 26.2s |
| 8 | How much revenue will we make in December, and is that better than last year? | revenue_forecast | ok | ok | ok | ok | 6.7s |
| 9 | Hi, I'm Lan and I manage the UK market. | (none) | ok | ok | ok | **fail** | 27.7s |
| 9 | What were sales in my market last quarter? | sales_summary | ok | ok | ok | ok | 11.3s |
| 9 | What's my name? | (none) | ok | ok | ok | ok | 1.0s |
| 10 | How did Germny do in 2011? | sales_summary | ok | ok | ok | ok | 8.3s |
| 11 | In one sentence, what does customer churn mean? | (none) | ok | ok | ok | ok | 1.7s |

## Failed checks

- [1] How does that compare with the same month last year? (grounded)
  - numbers not in any tool result: £517.11
- [4] Which products sold the most units in November 2011? (grounded)
  - numbers not in any tool result: 11.4%
- [6] Who were our top 3 customers this year, and are any of them likely to stop buying? (tools, args, grounded)
  - numbers not in any tool result: 22%
- [9] Hi, I'm Lan and I manage the UK market. (grounded)
  - numbers not in any tool result: £1.2M, £1.15M, 4.3%, 1,500, 1,450, 3.4%, 500, 480, 4.2%, 10,000, 9,800, 2.0%, £800, £770, 4.5%, £1.3M, £900K, £200K, £180K, £160K, £140K, £120K, 12345, £150K, 67890, £130K, 54321, £120K, 98765, £110K, 45678, £100K
