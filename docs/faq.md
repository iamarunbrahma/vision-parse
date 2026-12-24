# Frequently Asked Questions (FAQ)

1. **Does it work for scanned PDF documents?**

    Yes, Vision Parse is specifically designed to handle scanned PDF documents effectively. It uses advanced Vision LLMs to extract text, tables, images, and LaTeX equations from both regular and scanned PDF documents with high precision.

2. **I am facing latency issues while running Ollama models locally. How can I improve the performance of locally hosted vision models?**

    This is a known limitation with locally hosted Ollama models. Here are some solutions:

    - **Use the Default Model**: `indra-tiny` runs on the CPU without Ollama and takes about a second per page, for printed text and tables without equations.
    - **Use API-based Models**: For better performance, consider using API-based models like OpenAI or Gemini, which are significantly faster and more accurate.
    - **Enable Concurrency**: Set `enable_concurrency` to `True` so that multiple pages are processed in parallel, thereby reducing latency. Ollama usually answers one request at a time, so also start it with `OLLAMA_NUM_PARALLEL=4 ollama serve` (each extra request needs more memory).
    - **Disable Detailed Extraction**: Disable the `detailed_extraction` parameter for simpler PDF documents, which can improve latency.

3. **The local model was hallucinating and unable to extract content accurately from the PDF document. How can I improve the extraction accuracy of locally hosted vision models?**

    To improve extraction accuracy with a local model:
    
    - **Adjust Model Parameters**: Lower the `temperature` and `top_p` to reduce hallucinations. Do not go down to 0 with Qwen 3.5, as it then repeats itself on pages with charts and tables until Ollama stops it.
    - **Define Custom Prompts**: By defining custom prompts according to your document structure, you can guide the model to extract content more accurately.
    - **Enable Detailed Extraction**: Enabling `detailed_extraction` will help the Vision LLM detect the presence of images, LaTeX equations, structured, and semi-structured tables, and then extract them with high accuracy.
    - **Consider Using Alternative Models**: Try `paddleocr-vl` for research papers with equations, `indra-tiny` for documents with many tables, or API-based models like gemini-3.5-flash-lite or gpt-6-luna for better accuracy and performance.

4. **What are the recommended values for model parameters such as temperature, top_p, etc., to improve extraction accuracy?**

    Here are the recommended values for model parameters to improve extraction accuracy:
    - Set `temperature` to 0.7 and `top_p` to 0.5.
    - For Ollama models, increase `num_ctx` to 16384 and `num_predict` to 8092 (depending on the model size). Do not raise `repeat_penalty`, as it makes the model drop repeated words and table cells.
    - For OpenAI models, increase `max_completion_tokens` to 8192 (depending on the model size).

    Note: The recommended values are generic and may need to be adjusted based on your document structure and the model's capabilities.
