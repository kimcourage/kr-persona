#!/bin/bash
# 07. Validation against held-out real data, consistency rules, renderer checks. Results in artifacts/validation.
source "$(dirname "$0")/_env.sh"
V="$ART/validation"; mkdir -p "$V"; SV="$ART/samples/val_on"; SO="$ART/samples/out_on"
KR_HOLDOUT=1 run validate        $PY -m krpersona.validate.validate "$SV/personas.parquet" "$SV/internal.parquet" "$V/val_results.pkl"
KR_HOLDOUT=1 run pmse_subset     $PY -m krpersona.validate.pmse_subset "$SV/personas.parquet" "$V/pmse_matraix_subset.pkl"
KR_HOLDOUT=1 run value_links     $PY -m krpersona.validate.value_link_check "$SV/internal.parquet" "$ART/samples/val_novl/internal.parquet" "$V/value_link_check.pkl"
KR_HOLDOUT=1 run english_check   $PY -m krpersona.validate.english_check "$SV/personas.parquet" "$SV/internal.parquet" "$V/english_check.pkl"
KR_HOLDOUT=1 run eaps_decomp     $PY -m krpersona.validate.eaps_decomp "$SV/personas.parquet" "$V/eaps_decomp.pkl"
KR_HOLDOUT=1 run subscale_check  $PY -m krpersona.validate.subscale_check "$SV/personas.parquet" "$SV/internal.parquet" "$V/subscale_check.pkl"
run render_check_val  $PY -m krpersona.validate.render_check "$SV/personas.parquet" "$V/render_check_val.pkl"
run render_check_full $PY -m krpersona.validate.render_check "$SO/personas.parquet" "$V/render_check_full.pkl"
run compare           $PY -m krpersona.validate.compare "$SO/internal.parquet" "$SO/personas.parquet" "$V/compare_out_on.pkl"
run sampler_check     $PY tests/test_sampler.py
run audit             $PY -m krpersona.validate.audit "$SO/personas.parquet" "$V/audit_out_on.pkl"
run language_check    $PY -m krpersona.validate.language_check "$V/language_check.pkl" "Validation=$SV/personas.parquet" "Final=$SO/personas.parquet"
# consistency rate with each rule set (validation sample, final sample and MatrAIx Korean-culture-Native adults)
T=("Validation (80% models)=$SV/personas.parquet" "Final (100% models)=$SO/personas.parquet")
for k in 4 3 2 1; do run rules_set$k $PY -m krpersona.validate.rules_summary $k "$V/rules_set$k.pkl" "${T[@]}"; done
run rules_groups_set4 $PY -m krpersona.validate.rules_groups 4 "$V/rules4_groups.pkl" "${T[@]}"
