"""Helpers for the Claude Code OTEL baseline notebook. All non-chart code lives here, and the notebook
calls it phase by phase.

baseline   Phases 1 to 5 (profiling, summary statistics, frequency, distribution, grouping, leads)
           and the Phase 7 hook health table
rules      Phase 6 signals, rules r1 to r15, and the backtests against the label files
stats      robust scale, shrinkage, tail fits, change detection, outlier scans
views      DuckDB views over the normalized tables (events, sessions, approval gaps)
cohorts    behavioral cohorts built from telemetry
report     the distribution summary table
"""
