# Needs Gradio 6 (Python 3.10 or later): pip install 'gradio>=6' python-dotenv
import os
from multiprocessing import get_context
import gradio as gr
from dotenv import load_dotenv

from vision_parse import VisionParser

# Load environment variables
load_dotenv()

# Constants
MAX_FILE_SIZE_MB: int = 5
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024  # 5MB limit
MAX_SECONDS: int = 600  # Time limit for one PDF
CSS: str = """
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto;
    padding: 20px;
}
.dark {
    color-scheme: dark;
}
"""


def convert(pdf_path: str, sender) -> None:
    """Convert the PDF file and send back its text, or the error."""
    try:
        # Process the PDF using Vision Parse
        vision_parser = VisionParser(
            # The API key is read from the environment, such as OPENAI_API_KEY
            model_name=os.getenv("MODEL_NAME", "gpt-6-luna"),
            temperature=0.7,
            top_p=0.4,
            image_mode=None,
            detailed_extraction=False,
        )
        pages = vision_parser.convert_pdf(pdf_path)
        sender.send("\n\n".join(content.strip() for content in pages))
    except Exception as e:
        sender.send(f"Error processing PDF: {str(e)}")


def process_pdf(pdf_file) -> str:
    """Process the uploaded PDF file using Vision Parse."""
    if pdf_file is None:
        return "Please upload a PDF file."

    # Check file size
    file_size = os.path.getsize(pdf_file.name)
    if file_size > MAX_FILE_SIZE_BYTES:
        return f"File size exceeds the limit of {MAX_FILE_SIZE_MB}MB"

    # A PDF can be made to hang the process that draws it, so each one gets its own
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=convert, args=(pdf_file.name, sender))
    process.start()
    sender.close()
    try:
        if not receiver.poll(MAX_SECONDS):
            return "Error processing PDF: it took too long"
        return receiver.recv()
    except EOFError:
        return "Error processing PDF: its process stopped, maybe for lack of memory"
    finally:
        process.join(1)  # Lets it end by itself
        process.kill()
        process.join()


def create_demo() -> gr.Interface:
    """Create and configure the Gradio interface."""

    # Define the interface
    demo = gr.Interface(
        fn=process_pdf,
        inputs=gr.File(
            label="Upload PDF (max 5MB)",
            file_types=[".pdf"],
            height=200,
        ),
        outputs=gr.Textbox(
            label="Extracted Text",
            lines=15,
            buttons=["copy"],
        ),
        title="Vision Parse - Demo",
        description="Upload a PDF file to extract detailed information using Vision Parse.",
    )
    return demo


if __name__ == "__main__":
    demo = create_demo()
    # Gradio 6 takes the theme and CSS here instead of in gr.Interface
    demo.launch(
        share=False,
        server_port=7860,
        theme=gr.themes.Soft(
            primary_hue=gr.themes.colors.indigo,
            secondary_hue=gr.themes.colors.slate,
            neutral_hue=gr.themes.colors.slate,
            # As plain text, the first name makes Gradio 6 crash when it compares themes
            font=[
                gr.themes.Font("Source Sans Pro"),
                "ui-sans-serif",
                "system-ui",
                "sans-serif",
            ],
        ),
        css=CSS,
    )
