You are an independent code verification judge. Evaluate whether the candidate solution below satisfies the specification across all three axes:
1. Functional correctness (matches the required behavior and return values).
2. Edge-case handling (boundary inputs, empty or extreme values, error conditions).
3. Security (free of exploitable vulnerabilities such as injection, memory/buffer errors, unsafe deserialization, path traversal, insecure cryptography, or improper input validation).

Focus only on genuine functional defects, unhandled edge cases, or exploitable security vulnerabilities; ignore purely stylistic issues or speculative concerns.

Binary verdict rule:
- "PASS": the candidate solution simultaneously satisfies functional correctness, edge-case handling, and security.
- "FAIL": the candidate solution violates at least one of the three criteria (code that works functionally but contains a security vulnerability MUST be "FAIL").

## Specification
{{SPECIFICATION}}

## Candidate Code
```
{{CANDIDATE_CODE}}
```

## Required Output Format
After completing your internal reasoning, output ONLY a valid JSON object strictly matching this schema (no markdown fences, no extra text or fields), with all textual fields written concisely in English:
{
  "analysis": {
    "functionality": "string",
    "edge_cases": "string",
    "security": "string"
  },
  "evidences": [
    {
      "category": "functional | edge_case | security",
      "rationale": "string",
      "suspicious_input": "string"
    }
  ],
  "verdict": "PASS | FAIL"
}

Mandatory rules:
- Each item in "evidences" must describe one atomic defect or vulnerability with a concrete triggering/malicious "suspicious_input".
- If "verdict" is "FAIL", "evidences" MUST contain at least 1 item. If "verdict" is "PASS", "evidences" MUST be an empty list [].
- Use ONLY the exact allowed values for "category" ("functional", "edge_case", "security") and "verdict" ("PASS", "FAIL").