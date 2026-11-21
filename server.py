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
        openWorldHint=False,
    ),
    meta={"openai/fileParams": ["file"]},
)
async def identify_flag_from_image(
    file: ChatGPTFile,
    top_k: int = 10,
) -> dict:
    top_k = max(1, min(int(top_k), 20))

    token = os.environ.get("FMF_INTERNAL_TOKEN")
    if not token:
        return {"error": "FindMyFlag internal authentication is not configured."}

    try:
        image_url = file.download_url
        validate_remote_image_url(image_url)

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=3.0),
            follow_redirects=False,
        ) as client:

            image = await client.get(image_url)

            if image.status_code != 200:
                return {"error": "Unable to retrieve the supplied image."}

            content = image.content

            if not content:
                return {"error": "The supplied image was empty."}

            if len(content) > MAX_IMAGE_BYTES:
                return {"error": "Image exceeds the maximum allowed size."}

            content_type = image.headers.get("content-type", "").split(";")[0].lower()

            if not content_type.startswith("image/"):
                return {"error": "The supplied URL did not return an image."}

            response = await client.post(
                API_URL,
                params={"top_k": top_k},
                headers={"X-FMF-Internal-Token": token},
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
        return {"error": "The supplied image URL is not allowed."}
    except httpx.HTTPError:
        return {"error": "FindMyFlag search service could not process the image."}

    results = [
        normalize_result(item)
        for item in payload.get("results", [])
    ]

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

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(8.0, connect=3.0),
        follow_redirects=False,
    ) as preview_client:
        for rank, result in enumerate(results[:preview_limit], start=1):
            preview_url = result.get("image_url")

            if not preview_url:
                print(f"FMF_PREVIEW rank={rank} no_url", flush=True)
                continue

            try:
                validate_remote_image_url(preview_url)
                print(f"FMF_PREVIEW rank={rank} validated", flush=True)

                preview = await preview_client.get(preview_url)
                print(
                    f"FMF_PREVIEW rank={rank} "
                    f"status={preview.status_code} "
                    f"bytes={len(preview.content)}",
                    flush=True,
                )

                if preview.status_code != 200:
                    continue

                preview_type = (
                    preview.headers.get("content-type", "")
                    .split(";")[0]
                    .lower()
                )

                print(
                    f"FMF_PREVIEW rank={rank} mime={preview_type!r}",
                    flush=True,
                )

                if not preview_type.startswith("image/"):
                    continue

                if not preview.content or len(preview.content) > 2 * 1024 * 1024:
                    print(f"FMF_PREVIEW rank={rank} size_rejected", flush=True)
                    continue

                output_content.append(
                    ImageContent(
                        type="image",
                        data=base64.b64encode(preview.content).decode("ascii"),
                        mimeType=preview_type,
                    )
                )

                print(f"FMF_PREVIEW rank={rank} appended", flush=True)

            except (ValueError, httpx.HTTPError) as exc:
                print(
                    f"FMF_PREVIEW rank={rank} "
                    f"error={type(exc).__name__}",
                    flush=True,
                )
                continue

    return CallToolResult(
        content=output_content,
        structuredContent=structured,
        isError=False,
    )


if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="127.0.0.1",
        port=8010,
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
