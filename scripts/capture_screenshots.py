"""Capture reproducible evidence screenshots with Playwright and Microsoft Edge.

Run after the full pipeline and notebook build:

    uv run python scripts/capture_screenshots.py

The script starts Streamlit and MLflow if they are not already running, captures the dashboard pages,
the MLflow experiment, the data-quality report, two executed notebooks, the pytest report, and a
rendered model card. GitHub screenshots are added after the repository is published.
"""

from __future__ import annotations

import argparse
import html
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots"
SHOTS.mkdir(parents=True, exist_ok=True)
REPORTS = ROOT / "reports"

STREAMLIT_PORT = 8501
MLFLOW_PORT = 5000
VIEWPORT = {"width": 1600, "height": 1000}
DEVICE_SCALE = 1.0


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def wait_http(url: str, timeout: int = 90) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:  # noqa: S310 - local server
                if response.status < 500:
                    return
        except Exception:  # noqa: BLE001 - startup polling
            time.sleep(1)
    raise TimeoutError(f"Timed out waiting for {url}")


def start_server(command: list[str], port: int, log_path: Path) -> subprocess.Popen | None:
    if port_open(port):
        print(f"Reusing server on port {port}")
        return None
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    print(f"Started {' '.join(command)} (pid {process.pid})")
    return process


def stop_server(process: subprocess.Popen | None) -> None:
    if process is None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()


def save(page: Page, name: str, caption: str, *, full_page: bool = False) -> Path:
    path = SHOTS / name
    page.screenshot(path=str(path), full_page=full_page)
    print(f"Captured {path.relative_to(ROOT)}")
    return path


def hide_streamlit_chrome(page: Page) -> None:
    page.add_style_tag(
        content="""
        header[data-testid="stHeader"] { display: none !important; }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        div.block-container { padding-top: 1.2rem !important; }
        """
    )


def wait_for_plotly(page: Page, minimum: int = 1, timeout: int = 60000) -> None:
    """Wait until Streamlit has mounted the expected Plotly charts.

    Streamlit renders charts after the script run finishes, so a fixed sleep is racy on a cold
    start. Poll the DOM until the chart containers exist and have non-trivial size.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        charts = page.locator('[data-testid="stPlotlyChart"]')
        count = charts.count()
        if count >= minimum:
            try:
                box = charts.first.bounding_box()
                if box and box["height"] > 80:
                    page.wait_for_timeout(1500)
                    return
            except Exception:  # noqa: BLE001 - element may be re-rendering
                pass
        page.wait_for_timeout(500)
    raise TimeoutError(f"Plotly charts did not render (wanted {minimum})")


def goto_streamlit_page(page: Page, label: str, expected_text: str, charts: int = 1) -> None:
    page.get_by_text(label, exact=True).click()
    try:
        page.get_by_text(expected_text, exact=False).first.wait_for(timeout=30000)
    except Exception:  # noqa: BLE001 - text may be inside HTML
        pass
    if charts:
        wait_for_plotly(page, minimum=charts)
    page.wait_for_timeout(2000)


def capture_dashboard(browser) -> None:
    page = browser.new_page(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE)
    page.goto(f"http://127.0.0.1:{STREAMLIT_PORT}", wait_until="networkidle", timeout=90000)
    page.get_by_text("Revenue is healthy", exact=False).first.wait_for(timeout=90000)
    wait_for_plotly(page, minimum=3)
    page.wait_for_timeout(2500)
    hide_streamlit_chrome(page)
    save(page, "08_dashboard_executive.png", "Executive Overview")
    goto_streamlit_page(page, "Revenue & Products", "Product, country and seasonality")
    save(page, "09_dashboard_revenue.png", "Revenue & Products")
    goto_streamlit_page(page, "Customer Intelligence", "Champions and Loyal")
    save(page, "10_dashboard_customers.png", "Customer Intelligence")
    goto_streamlit_page(page, "Churn Lab", "The model finds churners")
    save(page, "11_dashboard_churn_lab.png", "Churn Lab")
    goto_streamlit_page(page, "Data Quality & Lineage", "Trust the data", charts=0)
    save(page, "12_dashboard_data_quality.png", "Data Quality & Lineage")
    page.close()


def capture_mlflow(browser, run_id: str) -> None:
    page = browser.new_page(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE)
    page.goto(f"http://127.0.0.1:{MLFLOW_PORT}", wait_until="networkidle", timeout=90000)
    page.wait_for_timeout(2500)
    save(page, "06_mlflow_experiments.png", "MLflow experiment runs")
    # Direct run detail URL; MLflow's SPA accepts the run id in the hash route.
    page.goto(
        f"http://127.0.0.1:{MLFLOW_PORT}/#/experiments/1/runs/{run_id}",
        wait_until="networkidle",
        timeout=90000,
    )
    page.wait_for_timeout(2500)
    save(page, "07_mlflow_run_detail.png", "MLflow run metrics")
    try:
        page.get_by_text("Artifacts", exact=True).first.click()
        page.wait_for_timeout(1800)
        save(page, "07b_mlflow_artifacts.png", "MLflow artifacts")
    except Exception:  # noqa: BLE001 - optional tab
        print("Artifacts tab not available; run-detail screenshot retained")
    page.close()


def capture_html(browser, url: str, name: str, caption: str, *, scroll: int = 0) -> None:
    page = browser.new_page(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE)
    page.goto(url, wait_until="networkidle", timeout=90000)
    page.wait_for_timeout(1200)
    if scroll:
        page.evaluate(f"window.scrollTo(0, {scroll})")
        page.wait_for_timeout(600)
    save(page, name, caption)
    page.close()


def capture_notebook(browser, notebook: str, name: str, caption: str) -> None:
    html_path = REPORTS / "notebook_html" / f"{notebook}.html"
    if not html_path.exists():
        print(f"Notebook HTML missing: {html_path}")
        return
    page = browser.new_page(viewport=VIEWPORT, device_scale_factor=DEVICE_SCALE)
    page.goto(html_path.as_uri(), wait_until="networkidle", timeout=90000)
    page.wait_for_timeout(1000)
    try:
        image = page.locator("div.output_png img, img").first
        image.scroll_into_view_if_needed(timeout=15000)
        page.wait_for_timeout(800)
    except Exception:  # noqa: BLE001 - fall back to top of page
        page.evaluate("window.scrollTo(0, 1200)")
    save(page, name, caption)
    page.close()


def capture_model_card(browser) -> None:
    card = (ROOT / "models" / "model_card.md").read_text(encoding="utf-8")
    document = f"""<!doctype html><html><head><meta charset="utf-8"><style>
    body {{ background:#f6f8fb; margin:0; font-family:Segoe UI,Arial,sans-serif; color:#12263a; }}
    .wrap {{ max-width:1100px; margin:36px auto; background:white; padding:34px 40px; border:1px solid #dce4ee; border-radius:14px; }}
    h1 {{ border-bottom:4px solid #0f766e; padding-bottom:10px; }} pre {{ white-space:pre-wrap; font-family:Consolas,monospace; font-size:13px; line-height:1.55; }}
    .tag {{ display:inline-block; background:#0f766e; color:white; padding:4px 9px; border-radius:999px; font-size:12px; }}
    </style></head><body><div class="wrap"><span class="tag">EXPORTED ARTIFACT</span><pre>{html.escape(card)}</pre></div></body></html>"""
    path = REPORTS / "model_card.html"
    path.write_text(document, encoding="utf-8")
    capture_html(browser, path.as_uri(), "14_model_card.png", "Model card")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-servers", action="store_true", help="Only capture static HTML evidence")
    args = parser.parse_args()

    (REPORTS / "notebook_html").mkdir(parents=True, exist_ok=True)
    streamlit = mlflow_process = None
    if not args.skip_servers:
        streamlit = start_server(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "dashboard/app.py",
                "--server.headless",
                "true",
                "--server.port",
                str(STREAMLIT_PORT),
                "--browser.gatherUsageStats",
                "false",
            ],
            STREAMLIT_PORT,
            REPORTS / "streamlit.log",
        )
        mlflow_process = start_server(
            [
                sys.executable,
                "-m",
                "mlflow",
                "ui",
                "--backend-store-uri",
                "sqlite:///mlflow.db",
                "--host",
                "127.0.0.1",
                "--port",
                str(MLFLOW_PORT),
            ],
            MLFLOW_PORT,
            REPORTS / "mlflow.log",
        )
        wait_http(f"http://127.0.0.1:{STREAMLIT_PORT}")
        wait_http(f"http://127.0.0.1:{MLFLOW_PORT}")

    metadata = json.loads((ROOT / "models/model_metadata.json").read_text(encoding="utf-8"))
    run_id = metadata["mlflow_run_id"]

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="msedge", headless=True)
            if not args.skip_servers:
                capture_dashboard(browser)
                capture_mlflow(browser, run_id)
            capture_html(
                browser,
                (REPORTS / "data_quality.html").as_uri(),
                "03_data_quality_report.png",
                "Data quality report",
            )
            capture_html(
                browser,
                (REPORTS / "pytest.html").as_uri(),
                "13_pytest_report.png",
                "Pytest report",
            )
            capture_notebook(browser, "03_eda_insights", "04_notebook_eda.png", "EDA notebook")
            capture_notebook(browser, "06_explainability", "05_notebook_shap.png", "Explainability notebook")
            capture_model_card(browser)
            browser.close()
    finally:
        stop_server(streamlit)
        stop_server(mlflow_process)

    manifest = [
        {"file": "03_data_quality_report.png", "caption": "Blocking data-quality report (HTML evidence)."},
        {"file": "04_notebook_eda.png", "caption": "Executed EDA notebook with revenue figure."},
        {"file": "05_notebook_shap.png", "caption": "Executed explainability notebook with SHAP summary."},
        {"file": "06_mlflow_experiments.png", "caption": "MLflow experiment comparison across seven runs."},
        {"file": "07_mlflow_run_detail.png", "caption": "MLflow run metrics for the selected model."},
        {"file": "08_dashboard_executive.png", "caption": "Dashboard: Executive Overview."},
        {"file": "09_dashboard_revenue.png", "caption": "Dashboard: Revenue & Products."},
        {"file": "10_dashboard_customers.png", "caption": "Dashboard: Customer Intelligence."},
        {"file": "11_dashboard_churn_lab.png", "caption": "Dashboard: Churn Lab."},
        {"file": "12_dashboard_data_quality.png", "caption": "Dashboard: Data Quality & Lineage."},
        {"file": "13_pytest_report.png", "caption": "Pytest evidence report."},
        {"file": "14_model_card.png", "caption": "Exported model card."},
    ]
    (SHOTS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {SHOTS / 'manifest.json'}")


if __name__ == "__main__":
    main()
