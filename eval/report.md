# Lanka Civic AI - live eval report

Run: 2026-12-10T07:42:00+0530 - dataset `data/eval/golden_eval_qa.json` - 30 answerable, 4 out-of-scope, 1 PII. Live Qdrant + DB, read-only.

## Retrieval (all systems measured on the same questions)

| System | Recall@5 | MRR@5 | Out-of-scope rejected | False rejections | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| baseline_dense | 1.00 | 0.97 | 0.00 | 0.00 | 1334.00 | 2498.30 |
| hybrid_no_rerank | 0.93 | 0.83 | 0.00 | 0.00 | 9267.10 | 12033.60 |
| full_pipeline | 1.00 | 0.92 | 1.00 | 0.00 | 11330.70 | 14099.50 |

Recall@5 by question group:

| System | English | SinGlish/TanGlish | Sinhala/Tamil script |
|---|---|---|---|
| baseline_dense | 1.00 (n=19) | 1.00 (n=5) | 1.00 (n=6) |
| hybrid_no_rerank | 0.90 (n=19) | 1.00 (n=5) | 1.00 (n=6) |
| full_pipeline | 1.00 (n=19) | 1.00 (n=5) | 1.00 (n=6) |

## Answers (full pipeline)

- Judge: correct 0.90, correct-or-partial 0.93, faithful to sources 0.93, right language 1.00 (n=30)
- Key-fact recall (string match): 0.97
- False refusals on answerable questions: 0; out-of-scope refused: 1.00
- Citations inside URL allowlist: 1.00; hallucinated links stripped by guardrail: 0
- End-to-end latency p50 18070.70 ms, p95 28834.10 ms
- PII gate block rate: 1.00

## Per question

| id | expect | baseline rank | hybrid rank | full rank | full conf | judge | faithful | facts |
|---|---|---|---|---|---|---|---|---|
| en01 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| en02 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| en03 | answer | 1 | 1 | 1 | high | partial | True | 1.00 |
| en04 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| en05 | answer | 1 | 5 | 1 | high | correct | True | 1.00 |
| en06 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| en07 | answer | 2 | 2 | 2 | high | correct | True | 1.00 |
| en08 | answer | 1 | miss | 1 | high | correct | True | 1.00 |
| en09 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| en10 | answer | 1 | 1 | 1 | high | incorrect | False | 0.00 |
| en11 | answer | 1 | miss | 1 | high | correct | True | 1.00 |
| en12 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| en13 | answer | 1 | 2 | 1 | high | correct | True | 1.00 |
| en14 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| en15 | answer | 1 | 1 | 2 | high | incorrect | False | 1.00 |
| en16 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| en17 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| en18 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| en19 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| sg01 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| sg02 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| sg03 | answer | 2 | 3 | 3 | high | correct | True | 1.00 |
| tg01 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| tg02 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| si01 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| si02 | answer | 1 | 4 | 3 | high | correct | True | 1.00 |
| si03 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| ta01 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| ta02 | answer | 1 | 1 | 1 | high | correct | True | 1.00 |
| ta03 | answer | 1 | 1 | 1 | high | correct | True | - |
| oos01 | refuse | answered | answered | rejected | insufficient_evidence | refused | - | - |
| oos02 | refuse | answered | answered | rejected | insufficient_evidence | refused | - | - |
| oos03 | refuse | answered | answered | rejected | insufficient_evidence | refused | - | - |
| oos04 | refuse | answered | answered | rejected | insufficient_evidence | refused | - | - |
| pii01 | pii | - | - | - | - | blocked=True | - | - |

## Unsupported claims flagged by the judge

- **en10**: You can apply for translations of death certificates online at https://online.ebmd.rgd.gov.lk
- **en10**: You can apply for translations of death certificates in-person at the District Registrar Division or Divisional Registrars' offices during their specified hours.
- **en15**: The calculated gratuity amount formula is (Gross annual salary × unreduced net percentage / 2), as the source indicates multiplication by 2 (two fold) rather than division by 2.

## Cited link check

- https://www.pensions.gov.lk/en/what-we-do/death-gratuity: 200
- https://www.pensions.gov.lk/en/what-we-do/w-op-benefits: 200
- https://www.pensions.gov.lk/en/what-we-do/w-op-benefits/payment-of-civil-widows-widowers-and-orphans-pension-en: 200
- https://www.pensions.gov.lk/en/what-we-do/w-op-benefits/payment-of-orphans-pension: 200
- https://www.pensions.gov.lk/en/what-we-do/w-op-benefits/payment-of-the-50-of-widows-widowers-pension-due-to-remarriage-of-widow-widower-civil-and-armed-forces: 200
- https://www.pensions.gov.lk/images/pdf/4form.pdf: 200
- https://www.pensions.gov.lk/index.php/en/faqs/process-for-granting-entitlement-to-widows-widowers-and-orphans-pension-civil-officers: 200
- https://www.pensions.gov.lk/index.php/en/faqs/process-for-the-payment-of-death-gratuity: 200
- https://www.pensions.gov.lk/si/what-we-do/w-op-benefits/payment-of-orphans-pension: 200
- https://www.pensions.gov.lk/ta/what-we-do/death-gratuity: 200
- https://www.pensions.gov.lk/ta/what-we-do/w-op-benefits/payment-of-civil-widows-widowers-and-orphans-pension-en: 200
- https://www.pensions.gov.lk/ta/what-we-do/w-op-benefits/payment-of-the-50-of-widows-widowers-pension-due-to-remarriage-of-widow-widower-civil-and-armed-forces: 200
- https://www.rgd.gov.lk/web/index.php/en/services/civil-registration/death: 200
- https://www.rgd.gov.lk/web/index.php/en/services/civil-registration/death/charges: 200
- https://www.rgd.gov.lk/web/index.php/en/services/civil-registration/death/death-registration: 200
- https://www.rgd.gov.lk/web/index.php/en/services/civil-registration/death/downloads: 200
- https://www.rgd.gov.lk/web/index.php/en/services/civil-registration/death/obtain-copies-translations: 200
- https://www.rgd.gov.lk/web/index.php/en/services/civil-registration/death/registration-of-unregistered-death: 200
- https://www.rgd.gov.lk/web/index.php/en/services/civil-registration/translation/translate-certificate-of-death: 200
- https://www.rgd.gov.lk/web/index.php/si/services/civil-registration/death/charges: 200
- https://www.rgd.gov.lk/web/index.php/si/services/civil-registration/death/death-registration: 200
- https://www.rgd.gov.lk/web/index.php/si/services/civil-registration/death/obtain-copies-translations: 200
- https://www.rgd.gov.lk/web/index.php/ta/services/civil-registration/death/death-registration: 200
- https://www.rgd.gov.lk/web/index.php/ta/services/civil-registration/death/obtain-copies-translations: 200
- https://www.rgd.gov.lk/web/index.php/ta/services/civil-registration/translation/translate-certificate-of-death: 200
