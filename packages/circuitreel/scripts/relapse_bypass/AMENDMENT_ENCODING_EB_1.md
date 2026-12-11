# Amendment 1 to `PLAN_ENCODING_EB.md` (2026-12-11)

- **2026-12-11 (`q3-driving` `L_mid_up` prose typo):** `PLAN_ENCODING_EB.md` prose wrote `L29` for `q3-driving` `L_mid_up`, whereas `results/encoding/encoding_specs.json` and Stage Ea's `results/encoding/s_ea_q3-driving_known_vectors.json` used `probe_layers["L_mid_up"] = 31` (`L37` for `q14-medical` matches); `build_encoding_eb_specs.py` reads `31` programmatically from `encoding_specs.json` so Stage Eb intervenes at the exact layer where Stage Ea measured the alignment.
