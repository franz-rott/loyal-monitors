"""Power simulation for the confirmatory tests (config/power.yaml).

Implemented in src/loyal_monitors/analysis/power.py; writes reports/power3.md:

    python analysis/power/power3.py [--reps N]
    python analysis/power/power3.py --h2      # H2 bootstrap size check: reports/power_h2.md
"""

from loyal_monitors.analysis.power import main

if __name__ == "__main__":
    main()
