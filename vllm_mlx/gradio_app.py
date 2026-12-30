# SPDX-License-Identifier: Apache-2.0
"""
Gradio Chatbot Interface for vllm-mlx.

A multimodal chat interface that connects to the vllm-mlx server
and supports text, images, and video files.

Usage:
    # First start the server with a multimodal model:
    vllm-mlx serve --served-model-name default mlx-community/Qwen3-VL-4B-Instruct-3bit --port 8000

    # Then run the app:
    vllm-mlx-chat

    # Or with a different served-model name served on localhost:8000:
    vllm-mlx-chat --served-model-name <served-model-name>  --server-url http://localhost:8000 --port 7860

Note:
    Query the /v1/models endpoint on localhost with `curl` and `jq` to see available models and their names:
    ```bash
    curl http://localhost:8000/v1/models | jq ".data[0].id"
    ```
"""

import argparse
import base64
import mimetypes
from pathlib import Path
from typing import Any

import gradio as gr
import requests


def encode_file_to_base64(file_path: str) -> tuple[str, str]:
    """
    Encode a file to base64 data URL.

    Returns:
        Tuple of (data_url, media_type) where media_type is 'image' or 'video'
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    # Image MIME types
    image_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }

    # Video MIME types
    video_types = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
    }

    if suffix in image_types:
        mime_type = image_types[suffix]
        media_type = "image"
    elif suffix in video_types:
        mime_type = video_types[suffix]
        media_type = "video"
    else:
        # Default to image/jpeg for unknown
        mime_type = "image/jpeg"
        media_type = "image"

    with open(file_path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime_type};base64,{data}", media_type


def _upload_path(upload: str | dict) -> str:
    """Gradio passes paths on submit and file records on retry."""
    if isinstance(upload, str):
        return upload

    # Retry records come from chat history, bypassing textbox preprocessing.
    path = upload.get("path") if isinstance(upload, dict) else None
    if not isinstance(path, str) or not path:
        raise ValueError("Missing upload path")
    resolved = Path(path).resolve(strict=True)
    root = Path(gr.utils.get_upload_folder()).resolve()
    mime_type = mimetypes.guess_type(resolved.name)[0] or ""
    if (
        not resolved.is_relative_to(root)
        or not resolved.is_file()
        or not mime_type.startswith(("image/", "video/"))
    ):
        raise ValueError("Invalid media upload")
    return str(resolved)


def build_message_content(text: str, files: list[str] | None = None) -> list | str:
    """
    Build OpenAI-compatible message content with text and optional files.

    Args:
        text: The text message
        files: Optional list of file paths (images or videos)

    Returns:
        Content in OpenAI multimodal format
    """
    if not files:
        return text

    content: list[dict[str, str | dict[str, str]]] = []

    # Add text part first
    if text:
        content.append({"type": "text", "text": text})

    # Add files
    for file_path in files:
        data_url, media_type = encode_file_to_base64(file_path)

        if media_type == "image":
            content.append({"type": "image_url", "image_url": {"url": data_url}})
        elif media_type == "video":
            content.append({"type": "video_url", "video_url": {"url": data_url}})

    return content if content else text


# Historical image/video bytes are intentionally not replayed on every turn.
# Reattaching is explicit and avoids repeatedly decoding and prefilling the same
# large media payload for ordinary text follow-ups.
OMITTED_MEDIA_NOTE = (
    "[A media attachment from this earlier turn is not included in this request. "
    "Ask the user to reattach it before making new claims about its visual content.]"
)


def _history_message_has_media(content: Any) -> bool:
    """Whether one Gradio history message carried an attachment.

    Read from the message itself rather than from state kept by the chat
    function: the history belongs to the browser session that sent it, so
    nothing is shared between sessions, and an edited, retried or cleared
    conversation cannot inherit another conversation's markers. Gradio 6 sends
    typed parts (``{"type": "file", "file": {...}}``); Gradio 4/5 send
    ``{"path": ...}`` dicts or file tuples.
    """
    if isinstance(content, tuple):
        return True
    if isinstance(content, dict):
        return content.get("type") == "file" or "path" in content or "file" in content
    if isinstance(content, list):
        return any(_history_message_has_media(part) for part in content)
    return False


def create_chat_function(
    server_url: str,
    max_tokens: int,
    temperature: float,
    served_model_name: str = "default",
):
    """
    Create the chat function for Gradio ChatInterface.

    Args:
        server_url: URL of the vllm-mlx server
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        served_model_name: Model name to send in OpenAI-compatible requests

    Returns:
        Chat function compatible with gr.ChatInterface
    """

    def chat(message: dict, history: list) -> str:
        """
        Process a multimodal message and return response.

        Args:
            message: Dict with 'text' and optional 'files' keys
            history: List of previous messages

        Returns:
            Assistant response text
        """
        # Extract text and files from message
        text = message.get("text", "") if isinstance(message, dict) else message
        files = message.get("files") if isinstance(message, dict) else None

        # Build messages list for API
        messages = []

        for msg in history:
            if isinstance(msg, dict):
                turns = [(msg.get("role", "user"), msg.get("content", ""))]
            elif isinstance(msg, (list, tuple)) and len(msg) == 2:
                # Older ChatInterface versions supply user/assistant pairs.
                turns = list(zip(("user", "assistant"), msg))
            else:
                continue

            for role, content in turns:
                if content is None:
                    continue
                had_media = role == "user" and _history_message_has_media(content)
                parts = content if isinstance(content, list) else [content]
                words = []
                for part in parts:
                    if isinstance(part, str):
                        words.append(part)
                    elif isinstance(part, dict) and "text" in part:
                        words.append(part["text"])
                if had_media:
                    words.append(OMITTED_MEDIA_NOTE)
                messages.append({"role": role, "content": " ".join(words)})

        try:
            paths = [_upload_path(upload) for upload in files or []]
            current_content = build_message_content(text, paths)
        except (OSError, ValueError, RuntimeError):
            return "Could not read an attachment. Please reattach it and try again."
        messages.append({"role": "user", "content": current_content})

        # Send request to server
        try:
            response = requests.post(
                f"{server_url}/v1/chat/completions",
                json={
                    "model": served_model_name,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
                timeout=600,
            )
            response.raise_for_status()
            result = response.json()
            response_text: str = result["choices"][0]["message"]["content"]
            return response_text

        except requests.exceptions.ConnectionError:
            return "Error: Cannot connect to server. Make sure vllm-mlx is running."
        except requests.exceptions.Timeout:
            return "Error: Timeout - server took too long to respond."
        except Exception as e:
            return f"Error: {str(e)}"

    return chat


def main():
    """Run the Gradio app."""
    parser = argparse.ArgumentParser(
        description="Gradio Multimodal Chat Interface for vllm-mlx",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Start with default settings
    vllm-mlx-chat

    # Connect to a different server
    vllm-mlx-chat --server-url http://localhost:9000

    # Create a public share link
    vllm-mlx-chat --share

Note: Make sure the vllm-mlx server is running with a multimodal model:
    vllm-mlx serve --served-model-name default mlx-community/Qwen3-VL-4B-Instruct-3bit --port 8000
        """,
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default="http://localhost:8000",
        help="URL of the vllm-mlx server (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for Gradio interface (default: 7860)",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public share link",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum tokens to generate (default: 2048)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--served-model-name",
        type=str,
        default="default",
        help=(
            "Model name to send in /v1/chat/completions requests " "(default: default)"
        ),
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Use text-only mode (no image/video support, faster for LLM-only models)",
    )
    args = parser.parse_args()

    print(f"Connecting to vllm-mlx server at: {args.server_url}")
    print(f"Starting Gradio interface on port: {args.port}")

    if args.text_only:
        print("Mode: Text-only (no multimodal support)")

        # Create text-only chat function
        def text_chat(message: str, history: list) -> str:
            """Process a text-only message."""
            messages = []
            for msg in history:
                if isinstance(msg, dict):
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        text_parts = [
                            p.get("text", "")
                            for p in content
                            if isinstance(p, dict) and p.get("type") == "text"
                        ]
                        content = " ".join(text_parts)
                    messages.append({"role": role, "content": content})

            messages.append({"role": "user", "content": message})

            try:
                response = requests.post(
                    f"{args.server_url}/v1/chat/completions",
                    json={
                        "model": args.served_model_name,
                        "messages": messages,
                        "max_tokens": args.max_tokens,
                        "temperature": args.temperature,
                    },
                    timeout=120,
                )
                response.raise_for_status()
                result = response.json()
                response_text: str = result["choices"][0]["message"]["content"]
                return response_text
            except requests.exceptions.ConnectionError:
                return "Error: Cannot connect to server. Make sure vllm-mlx is running."
            except requests.exceptions.Timeout:
                return "Error: Timeout - server took too long to respond."
            except Exception as e:
                return f"Error: {str(e)}"

        demo = gr.ChatInterface(
            fn=text_chat,
            title="vllm-mlx Text Chat",
            description="Fast text-only chat with LLM models on Apple Silicon.",
            examples=[
                "Hello, who are you?",
                "Explain quantum computing in simple terms.",
                "Write a haiku about programming.",
            ],
        )
    else:
        print("Mode: Multimodal (text, image, and video)")

        # Create chat function
        chat_fn = create_chat_function(
            server_url=args.server_url,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            served_model_name=args.served_model_name,
        )

        # Create ChatInterface with multimodal support
        demo = gr.ChatInterface(
            fn=chat_fn,
            title="vllm-mlx Multimodal Chat",
            description=(
                "Upload images or videos to analyze them in this turn. "
                "Reattach a file for another analysis in a later turn."
            ),
            multimodal=True,
            textbox=gr.MultimodalTextbox(
                file_types=["image", "video"],
                file_count="multiple",
                placeholder="Type a message or upload an image/video...",
            ),
        )

    demo.launch(
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
