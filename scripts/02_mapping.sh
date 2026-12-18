#!/bin/bash
# 02. KGSS block structure from the mapping workbook (mapping/variable_mapping.xlsx is maintained by hand and tracked in git).
source "$(dirname "$0")/_env.sh"
run kgss_analysis $PY -m krpersona.mapping.kgss_analysis
