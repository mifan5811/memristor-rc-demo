from datetime import datetime
from pathlib import Path

from src.memristor_rc.experiments import build_default_sweeps, run_demo, run_sweeps
from src.memristor_rc.report import write_html_report


def main() -> None:
    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    demo = run_demo(
        task_name="mitbih208",
        mask_levels=8,
        reservoir_size=64,
        seed=7,
        mask_noise=0.03,
        read_noise=0.01,
        memory_decay=0.72,
    )
    sweeps = run_sweeps(build_default_sweeps())

    results_csv = out_dir / f"memristor_rc_results_{run_id}.csv"
    sweeps.to_csv(results_csv, index=False)

    report_path = out_dir / f"memristor_rc_report_{run_id}.html"
    write_html_report(report_path, demo, sweeps)

    print(f"Demo accuracy: {demo['accuracy']:.3f}")
    print(f"Wrote {results_csv}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
