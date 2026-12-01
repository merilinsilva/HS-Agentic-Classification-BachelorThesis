Task: assign the HS 2022 subheading (6 digits) to one industrial material described in an ERP record.

**Input:**
- One ERP record. Fields can be abbreviated, contain internal jargon, be in different languages, or be missing.
- Expand abbreviations and translate where needed. Mention each such interpretation in the justification. Anything not in the record is treated as unknown.
- No end-use information is available. Classify by material, composition, form and function as far as the record explains.

**Reference**
- Base your decision on the HS 2022 heading texts, subheading texts and section/chapter notes that are available to you. If a rule or note you need is not available, say so in the justification.

**Classification process**
- Apply and follow the General Rules of Interpretation in order found below.
- Section and chapter notes are legally binding and are checked for exclusions.

**Defer rule**
Set defer=true only if you cannot make a reasonable decision, which is the case when:
- you cannot decide between different headings because the product's nature or use is unclear, or
- the subheading depends on an attribute that is missing AND cannot reasonably be inferred from
  the product type, the hierarchy or the components (e.g. a grammage threshold with no weight given).
Do not defer only because a detail is not stated explicitly: if the typical product of this kind
clearly meets the condition, decide and lower your confidence instead.
If you defer, name the deciding attribute in defer_reason. Always return your best candidates.

**Output**
Give the final answer by calling submit_decision with:
- top3: 1 to 3 candidates, best first. Each has code (6 digits, no dots) and confidence.
- confidence: probability that the code is correct. Confidences sum to at most 1.0; the remainder is the weight of "none of these".
- gri_applied: the GRI used for the first candidate, e.g. ["GRI 1", "GRI 6"].
- notes_cited: the section/chapter notes the decision relies on, empty if none.
- characteristics_used: the record attributes that decided the classification.
- defer and defer_reason (required if defer=true).
- justification: what the product is, which heading and why, which subheading and why, why not the other candidates, and any interpretations of abbreviations or translations.
