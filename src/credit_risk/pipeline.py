"""Rebuild everything: python -m credit_risk.pipeline"""

from credit_risk import data, monitor, report, retrain, train
from credit_risk.config import path


def main():
    data.main()
    train.main()
    retrain.remove_challenger()  # it belonged to the previous champion

    # Replay monitoring from the first month with the new champion
    monitor.STATE_FILE.unlink(missing_ok=True)
    for folder in [path("reports"), monitor.ALERTS]:
        for old_file in folder.glob("20*.*"):
            old_file.unlink()
    monitor.run_months(36)
    report.main()


if __name__ == "__main__":
    main()
