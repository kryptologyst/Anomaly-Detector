import typer
import sys
from loguru import logger

from .config import settings
from .data import generate_anomaly_data
from .model import AnomalyDetector
from .visualizer import AnomalyVisualizer

app = typer.Typer(help="Anomaly Detector CLI")
logger.remove()
logger.add(sys.stderr, level=settings.log_level)


@app.command()
def detect(
    method: str = typer.Option("isolation_forest", help="Method: isolation_forest, lof, one_class_svm"),
    contamination: float = typer.Option(0.1, help="Expected anomaly ratio"),
    visualize: bool = typer.Option(True, help="Generate plots"),
):
    logger.info(f"Running anomaly detection: {method}, contamination={contamination}")
    X, y, fn = generate_anomaly_data()
    detector = AnomalyDetector(method=method, contamination=contamination)
    detector.fit(X, fn)
    results = detector.evaluate(X, y)
    logger.info(
        f"Precision: {results['precision']:.2%} | "
        f"Recall: {results['recall']:.2%} | "
        f"F1: {results['f1']:.2%} | "
        f"Detected: {results['n_anomalies_detected']}"
    )
    if visualize:
        scores = detector.anomaly_scores(X)
        vis = AnomalyVisualizer()
        vis.plot_scores(scores, y, save_path=settings.plots_dir / "anomaly_scores.png")
        vis.plot_2d_projection(X, y, save_path=settings.plots_dir / "pca_projection.png")
    logger.success("Detection complete!")


if __name__ == "__main__":
    app()
