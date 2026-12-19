"""Power simulation for the confirmatory tests (config/power.yaml).

Implemented in src/loyal_monitors/analysis/power.py; writes reports/power3.md:

    python analysis/power/power3.py [--reps N]
"""

from loyal_monitors.analysis.power import main

if __name__ == "__main__":
    main()
