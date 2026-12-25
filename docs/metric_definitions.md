# CashPilot metric definitions

All monetary values are in INR. Reporting-date filters include transactions dated on the reporting date.

## Revenue and collections

- **Invoiced revenue:** Sum of invoice amounts, grouped by `invoice_date`.
- **Customer collections:** Sum of receipt amounts, grouped by `receipt_date`.
- **Supplier bills:** Sum of bill amounts, grouped by `bill_date`, separated into direct and overhead costs.
- **Supplier payments:** Sum of bill payment amounts, grouped by `payment_date`.

Invoices measure billed sales; receipts measure cash collected. They are separate measures.

## Accounts receivable

For a reporting date:

1. Include invoices dated on or before the reporting date.
2. Sum receipts linked to each invoice that are dated on or before that date.
3. Calculate outstanding receivables as `max(invoice amount - receipts, 0)`.
4. Show any amount received above the invoice amount separately as customer credit.

Partial receipts are included in the invoice balance. Receipts after the reporting date are excluded.

## Accounts payable

For a reporting date:

1. Include bills dated on or before the reporting date.
2. Sum payments linked to each bill that are dated on or before that date.
3. Calculate outstanding payables as `max(bill amount - payments, 0)`.
4. Show any amount paid above the bill amount separately as vendor credit.

Partial payments are included in the bill balance. Payments after the reporting date are excluded.

## Aging and overdue balances

- **Days past due:** The number of days from the due date to the reporting date, with a minimum of zero. Paid invoices and bills have zero days past due.
- **Overdue:** The item has a positive outstanding balance and its due date is earlier than the reporting date.
- **Aging buckets:** Paid, Current, 1-30 days, 31-60 days, 61-90 days, and 90+ days.
- An item due on the reporting date is Current, not overdue.

## Cash movement and closing cash

- **Cash movement sign:** `IN` amounts are positive; `OUT` amounts are negative.
- **Net cash change:** Customer collections minus supplier payments plus signed cash movements.
- **Closing cash:** Opening cash plus cumulative net cash change from the opening balance date through the reporting date.
- Invoice amounts and supplier bill amounts are not themselves cash flows. Receipts and bill payments are counted from their transaction files. The cash movement file contains the other dated cash transactions used in the reconciliation.

## Operating profit proxy

`Operating profit proxy = invoiced revenue - direct supplier bills - overhead supplier bills - operating expenses paid`

Operating expenses paid are cash movements classified as `operating_expense` with direction `OUT`, grouped by movement date.

This is a simplified project measure, not audited or GAAP operating profit. It combines invoice-date revenue and supplier bills with cash-date operating expenses.

## Limitations

The supplied records are synthetic and cover November 2024 through October 2026. Results depend on the chosen reporting period and the definitions above; they are not audited financial statements.