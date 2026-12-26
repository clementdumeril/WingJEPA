#!/bin/bash
# Builds compare_advanced against the Fixed-Wing headers, runs it on states.csv and compares with AdvancedPlane.
# Usage, from the repository root, on a machine with g++ and the Python environment active:
#   bash tools/compare_advanced_cpp/run.sh /path/to/Fixed-Wing
set -euo pipefail
FW=${1:?usage: bash tools/compare_advanced_cpp/run.sh /path/to/Fixed-Wing}
HERE=tools/compare_advanced_cpp
test -f "$FW/cpp/include/fixed_wing/dynamics.h" || { echo "no $FW/cpp/include/fixed_wing/dynamics.h"; exit 1; }
g++ -O2 -std=c++17 -DFW_AIRPLANE=1 -I "$FW/cpp/include" -I "$HERE/stub" "$HERE/compare_advanced.cpp" -o "$HERE/compare_advanced"
test -f "$HERE/states.csv" || python "$HERE/compare.py" make --out "$HERE/states.csv"
"$HERE/compare_advanced" "$HERE/states.csv" "$HERE/cpp_out.csv"
python "$HERE/compare.py" check --states "$HERE/states.csv" --cpp "$HERE/cpp_out.csv"
