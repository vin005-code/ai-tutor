# Sample queries and outputs

Request:
```json
{
  "query": "What is our refund policy?"
}
```
Response:
```json
{
  "answer": "Based on the provided documents, the refund policy is as follows:\n* Customers can request a full refund within 30 days of purchase.\n* After 30 days, refunds are not available, but account credit may be offered.\n* To request a refund, email the support team with your order number.\n* Approved refunds are paid to the original payment method within 7 business days.",
  "sources": [
    "refund-policy.txt"
  ]
}
```

Request:
```json
{
  "query": "What are our company policies on compliance?"
}
```
Response:
```json
{
  "answer": "Based on the provided documents, the company's compliance policies are:\n\n* **Training:** All employees must complete compliance training within their first two weeks and repeat it every year.\n* **Reporting concerns:** Suspected violations must be reported to the Compliance Officer within 24 hours, and these reports may be made anonymously.",
  "sources": [
    "compliance-sop.txt"
  ]
}
```

Request:
```json
{
  "query": "How quickly must violations be reported?",
  "filters": {
    "file_names": [
      "compliance-sop.txt"
    ]
  }
}
```
Response:
```json
{
  "answer": "Suspected violations must be reported to the Compliance Officer within 24 hours.",
  "sources": [
    "compliance-sop.txt"
  ]
}
```

Request:
```json
{
  "query": "What is the office dog policy?"
}
```
Response:
```json
{
  "answer": "I couldn't find that in the documents.",
  "sources": []
}
```
