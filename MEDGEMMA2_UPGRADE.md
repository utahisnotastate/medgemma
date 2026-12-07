# MedGemma 2 E4B upgrade (Dec 3, 2026)

## Pin

| Item | Value |
|------|-------|
| Upstream | MedGemma 2 on Gemma 4 base (Google Research, 2026-12-03) |
| Local desk target | **E4B** (Effective 4B) via LiteRT-LM mixed-precision 4-bit |
| Hospital / 80GB+ | 26B MoE (4B active) — out of scope for RTX 4070 Ti desk |
| License | HAI-DEF — developer model, **not** clinical-grade out of the box |

## Product constraints (hard)

- Clinician-reviewed **SOAP draft assistance** and structured EHR extraction only.
- **Zero** autonomous diagnosis claims.
- **Zero** reality-TV / entertainment training data.
- Independent validation + PHI protection required before any clinical deployment.

## Code path

Default identifier in `model_inference.py` remains `google/gemma-2-2b-it` until gated MedGemma 2 weights are granted. Override:

```python
EdgeClinicalScribe(model_identifier="google/medgemma-2-e4b")  # placeholder id — confirm HF tag
```

Update `requirements.txt` / Transformers when the MedGemma 2 transformers revision is available on the workstation.

## Verification gate

- [ ] Local 4-bit load stays within 12 GB VRAM with headroom
- [ ] Grounded clinical QA holdout improves vs base Gemma 4 (vendor reported +11% E4B)
- [ ] UI banner: “Draft for clinician review — not a medical device”
