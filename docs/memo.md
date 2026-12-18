# Memo: how many applicants should we approve?

**Recommendation:** start by approving the safest 70% of applicants, and review the choice with
interest income included.

## What the model does
It gives each applicant a probability of not repaying a 36-month loan, a grade from A to G, a points
score, and up to four plain-English reasons. It was built on 2012-2014 loans and tested on 282,787
loans from 2015 that it had never seen.

## Does it work?
- **Grades separate risk.** In 2015, 3.3% of grade A loans defaulted and 33.7% of grade G loans. The
  rate rises at every step in between.
- **Probabilities are close, but a little low.** It predicted 14.0% overall; 14.9% defaulted.
- **It ranks borrowers moderately well,** not perfectly. Many defaults cannot be foreseen from an
  application.

## The trade-off
Applied to the 2015 loans ($3.6 billion):

| Approve | Expected loss | Loss per $100 lent | Actual default rate |
|---|---|---|---|
| 50% | $75M | $3.87 | 8.1% |
| 60% | $98M | $4.32 | 9.3% |
| **70%** | **$125M** | **$4.79** | **10.4%** |
| 80% | $156M | $5.29 | 11.6% |
| 90% | $193M | $5.89 | 13.1% |
| 100% | $246M | $6.80 | 14.9% |

Declining the riskiest 30% removes about half of the expected loss. Each extra 10% of approvals costs
more than the last: going from 70% to 80% adds about $31M, and from 90% to 100% adds about $53M.

Expected loss assumes a default costs 51% of the loan, the average on past defaults. It is a model
estimate and, because predictions ran a little low in 2015, probably an understatement.

## Risks
- The model only knows applicants LendingClub accepted.
- Approval rates differ a lot by income (38% under $35k, 90% over $100k) and by area. This needs a
  proper fair-lending review before any real use.
- Applicants change. Monthly checks found clear shifts in card usage from late 2017, and a retrained
  model did slightly better. A person must approve any replacement.
- Interest income is not included, so this table shows cost, not profit.
