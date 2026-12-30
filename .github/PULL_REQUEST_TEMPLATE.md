## Summary

<!-- What problem does this solve, and what changed? Keep it brief. -->

## Checklist

- [ ] Tests pass locally (`ctest --test-dir build --output-on-failure`, adding `-C Release` for Visual Studio generators).
- [ ] Code is formatted with clang-format 18.1.3.
- [ ] Documentation is updated and its checks pass (`python3 tools/check_documentation.py`).
- [ ] The version is raised and `python3 tools/check_version.py origin/main` passes.
- [ ] If arithmetic or a table changed, `python3 tools/function_table.py --check`, `python3 tools/device_tables.py --check`, `python3 tools/fits.py --check` and `python3 tools/published_bounds.py` pass.
- [ ] If device code or a table changed, `cuda_0` to `cuda_2` ran on a CUDA device and the result is stated here.
- [ ] If speed changed, before/after `boys_probe` times are stated here.
- [ ] I agree this contribution is licensed under the repository's BSD-3-Clause terms.

Closes #N (delete this line if there is no issue).
