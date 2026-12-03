from client_security import client_identity
import os
import base64
import time
import ipaddress
import socket
from urllib.parse import urlparse

import httpx

from pydantic import BaseModel, ConfigDict
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

API_URL = "http://127.0.0.1:8002/api/internal/mcp/search"
MAX_IMAGE_BYTES = 30 * 1024 * 1024


mcp = MCPServer(
    name="FindMyFlag",
    description="Visual flag identification using the FindMyFlag index.",
    instructions=(
        "Use FindMyFlag when the user wants to identify, verify, or distinguish "
        "a flag visible in an image. Do not use it for unrelated general questions."
    ),
)



def validate_remote_image_url(url: str) -> None:
    parsed = urlparse(url)

    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Only HTTPS image URLs are allowed.")

    if parsed.username or parsed.password:
        raise ValueError("Credentials in image URLs are not allowed.")

    try:
        addresses = socket.getaddrinfo(
            parsed.hostname,
            parsed.port or 443,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ValueError("Image hostname could not be resolved.") from exc

    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])

        if not ip.is_global:
            raise ValueError("Private or non-public image addresses are not allowed.")


def normalize_result(item: dict) -> dict:
    return {
        "rank": item.get("rank"),
        "score": item.get("score"),
        "title": item.get("title"),
        "subtitle": item.get("subtitle"),
        "country": item.get("country"),
        "organization": item.get("organization"),
        "city": item.get("city"),
        "flag_type": item.get("flag_type"),
        "collection": item.get("collection"),
        "source": item.get("source"),
        "source_label": item.get("source_label"),
        "caption_original": item.get("caption_original"),
        "caption_english": item.get("caption_english"),
        "image_url": item.get("thumbnail_url") or item.get("image_url"),
        "source_url": item.get("source_url"),
    }


from secure_images import fetch_image, validate_image

import asyncio
from functools import wraps

MCP_SEARCH_LIMIT = int(
    os.environ.get("FMF_MCP_MAX_CONCURRENT", "16")
)

MCP_SEARCH_SLOTS = asyncio.Semaphore(MCP_SEARCH_LIMIT)


def limit_search_concurrency(func):
    @wraps(func)
    async def wrapped(*args, **kwargs):
        try:
            await asyncio.wait_for(
                MCP_SEARCH_SLOTS.acquire(), timeout=2
            )
        except asyncio.TimeoutError:
            return tool_error(
                "FindMyFlag is busy. Please retry shortly."
            )

        try:
            return await func(*args, **kwargs)
        finally:
            MCP_SEARCH_SLOTS.release()

    return wrapped

from urllib.parse import urljoin


def tool_error(message):
    return CallToolResult(
        content=[TextContent(type="text", text=message)],
        isError=True,
    )


class ChatGPTFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    download_url: str
    file_id: str
    mime_type: str | None = None
    file_name: str | None = None


@mcp.tool(
    name="identify_flag_from_image",
    description=(
        "Use this when the user wants to identify, verify, or distinguish a flag "
        "visible in an uploaded photo, image, or screenshot. "
        "FindMyFlag specializes in obscure, historical, military, naval, regional, "
        "political, organizational, company, and visually similar flag variants."
    ),
    annotations=ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        openWorldHint=True,
    ),
    meta={"openai/fileParams": ["file"]},
)
@limit_search_concurrency
async def identify_flag_from_image(
    file: ChatGPTFile | None = None,
    top_k: int = 10,
    image_url: str | None = None,
) -> CallToolResult:
    top_k = max(1, min(int(top_k), 20))

    token = os.environ.get("FMF_INTERNAL_TOKEN")
    if not token:
        return tool_error("FindMyFlag is temporarily unavailable.")

    if (file is None) == (image_url is None):
        return tool_error("Provide exactly one image file or HTTPS image URL.")

    try:
        source_url = file.download_url if file else image_url

        content, _ = await fetch_image(
            source_url, MAX_IMAGE_BYTES, timeout=30
        )
        content_type = validate_image(content)

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=3.0),
            follow_redirects=False,
            trust_env=False,
        ) as client:

            response = await client.post(
                API_URL,
                params={"top_k": top_k},
                headers={
                    "X-FMF-Internal-Token": token,
                    "X-FMF-Platform": client_identity.get()[0],
                    "X-FMF-Identity-Status": client_identity.get()[1],
                    "X-FMF-Input-Source": "file" if file else "url",
                },
                files={
                    "file": (
                        "image",
                        content,
                        content_type,
                    )
                },
            )

            response.raise_for_status()
            payload = response.json()

    except ValueError:
        return tool_error("Unable to process the supplied image.")
    except httpx.HTTPError:
        return tool_error("FindMyFlag search service is temporarily unavailable.")

    results = [
        normalize_result(item)
        for item in payload.get("results", [])
    ]

    for result in results:
        url = result.get("image_url")
        if url and url.startswith("/") and not url.startswith("//"):
            result["image_url"] = urljoin("https://findmyflag.com", url)

    structured = {
        "result_count": len(results),
        "results": results,
    }

    output_content = [
        TextContent(
            type="text",
            text=f"FindMyFlag found {len(results)} candidate matches.",
        )
    ]

    # Best-effort visual previews for the top matches.
    # Preview failures must never fail the identification itself.
    preview_limit = min(4, len(results))

    for rank, result in enumerate(results[:preview_limit], start=1):
        preview_url = result.get("image_url")
        if not preview_url:
            continue

        try:
            preview, _ = await fetch_image(
                preview_url, 2 * 1024 * 1024, timeout=8
            )
            preview_type = validate_image(preview)

            output_content.append(
                ImageContent(
                    type="image",
                    data=base64.b64encode(preview).decode("ascii"),
                    mimeType=preview_type,
                )
            )
            print(f"FMF_PREVIEW rank={rank} appended", flush=True)

        except Exception as exc:
            print(
                f"FMF_PREVIEW rank={rank} error={type(exc).__name__}",
                flush=True,
            )

    return CallToolResult(
        content=output_content,
        structuredContent=structured,
        isError=False,
    )


if __name__ == "__main__":
    import uvicorn
    from client_security import ClientSecurityMiddleware

    app = mcp.streamable_http_app(
        host="127.0.0.1",
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        max_request_body_size=4 * 1024 * 1024,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[
                "mcp.findmyflag.com",
                "127.0.0.1:*",
                "localhost:*",
                "[::1]:*",
            ],
            allowed_origins=[
                "https://mcp.findmyflag.com",
                "http://127.0.0.1:*",
                "http://localhost:*",
                "http://[::1]:*",
            ],
        ),
    )

    app.add_middleware(ClientSecurityMiddleware)

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8010,
        proxy_headers=False,
    )
