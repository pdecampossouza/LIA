"""Run the installed Kaike benchmark from its original example entry point."""

from lia.benchmarks.kaike_audit import (
    GAUSSIAN_COHORT, factories, main, make_data, run, run_one, write_paired_table,
)


if __name__ == '__main__':
    raise SystemExit(main())
