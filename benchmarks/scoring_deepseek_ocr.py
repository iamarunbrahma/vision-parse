"""Run the benchmark from scoring.py with DeepSeek-OCR, a local model in Ollama."""

from pathlib import Path

from markitdown import MarkItDown
from scoring import benchmark_parser, save_benchmark_results
from vision_parse import VisionParser


def main():
    folder = Path(__file__).parent
    pdf_path = folder / "quantum_computing.pdf"
    results_path = folder / "benchmark_results_deepseek_ocr.md"
    ground_truth = (folder / "ground_truth.md").read_text(encoding="utf-8")

    # The same settings as in scoring.py
    vision_parser = VisionParser(
        model_name="deepseek-ocr:3b",
        temperature=0.7,
        top_p=0.5,
        enable_concurrency=True,
    )
    parsers = {
        "Vision Parse (deepseek-ocr:3b)": vision_parser.convert_pdf,
        "MarkItDown": MarkItDown().convert,
    }

    results = [
        benchmark_parser(name, parse, pdf_path, ground_truth)
        for name, parse in parsers.items()
    ]
    save_benchmark_results(results, results_path)
    print(results_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
