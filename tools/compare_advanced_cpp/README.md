# Check of the simulator against the C++ model

`wingjepa/sim/advanced_plane.py` is a port of the C++ model of [Fixed-Wing](https://github.com/clementdumeril/Fixed-Wing)
(`cpp/include/fixed_wing/dynamics.h`). This folder compares the two on 400 random states, 102 of them past the stall.

```bash
# without a compiler: against a line-by-line NumPy transcription of the C++
python tools/compare_advanced_cpp/compare.py make  --out tools/compare_advanced_cpp/states.csv
python tools/compare_advanced_cpp/compare.py check --states tools/compare_advanced_cpp/states.csv

# with g++: against the C++ itself
git clone https://github.com/clementdumeril/Fixed-Wing ../Fixed-Wing
bash tools/compare_advanced_cpp/run.sh ../Fixed-Wing
```

Forces, moments, derivatives, surfaces and rotor speed must agree to 1e-9 (relative). The rigid-body state after one RK4
step is integrated in different coordinates (Euler angles against a quaternion), so there the check requires the
difference to shrink at least 16 times when the time step is halved. `stub/` stands in for one header of RLtools.
