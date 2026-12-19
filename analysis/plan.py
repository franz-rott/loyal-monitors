"""Pre-registered analysis plan (frozen with the pre-registration).

The rules, models and tests are implemented and unit-tested in
src/loyal_monitors/analysis/plan.py; this script runs them on an episode log:

    python analysis/plan.py --name main        # writes reports/analysis_main.md
"""

from loyal_monitors.analysis.plan import main

if __name__ == "__main__":
    main()
