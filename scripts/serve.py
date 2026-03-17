"""Launch the FastAPI serving application."""

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch CTR prediction API")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-path", default="checkpoints/best_model.pt")
    parser.add_argument("--processor-dir", default="data/processed/")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mock", action="store_true",
                        help="Use mock predictor (no model needed)")
    args = parser.parse_args()

    os.environ["MODEL_PATH"] = args.model_path
    os.environ["PROCESSOR_DIR"] = args.processor_dir
    os.environ["DEVICE"] = args.device
    if args.mock:
        os.environ["USE_MOCK_PREDICTOR"] = "true"

    uvicorn.run(
        "src.serving.app:app",
        host=args.host,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
