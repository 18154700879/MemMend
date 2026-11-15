# Web fresh Medium V11: screenshot-reported result

The user-provided screenshot dated 2026-10-10 reports that fresh Medium Web
retrieval, source scoring, and V11 each covered all 240/240 questions.
The source answers score **178/240 (74.17%)**; V11 scores **182/240
(75.83%)**, a gain of four questions in this run. The screenshot also reports
**134/240** final retrievals falling back to full-history Agent search after
the prefilter, so this score does not isolate Semantic Top-10's effect.
Fallback describes retrieval routing, not Agent-only final answering: Reader
and Judge continue afterward.

The screenshot is archived at
`../iclr2026_draft/build/web_medium_v11_user_report_20261010.png` with
SHA-256 `b8293231a82b52f6c9811f4340d215784ecb21383e9e5a1d1405c35ba7d8d09b`.
The remote Web run's manifest, per-question predictions, and JSON metrics
were not present locally at transcription time. The screenshot does not
report a Web V21 score or category breakdown.

Adding the separately screenshot-reported Enterprise Medium V21 result
**140/211 (66.35%)** from
`ENTERPRISE_FRESH_V21_MEDIUM_RESULT_20261009.md` yields an arithmetic
**322/451 (71.40%)** diagnostic. This mixes Enterprise V21 and Web V11; it
is not the validated, full two-domain V21 output expected by
`combine_fresh_medium_v21.py`.
