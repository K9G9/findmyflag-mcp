from contextvars import ContextVar
from urllib.parse import unquote
from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID

OPENAI_SAN = "mtls.prod.connectors.openai.com"


def verified_openai_client(headers):
    if headers.get("x-fmf-mtls-verify") != "SUCCESS":
        return False

    certificate = headers.get("x-fmf-mtls-cert", "")

    if not certificate or len(certificate) > 32768:
        return False

    try:
        cert = x509.load_pem_x509_certificate(
            unquote(certificate).encode("ascii")
        )

        san = cert.extensions.get_extension_for_class(
            x509.SubjectAlternativeName
        ).value

        eku = cert.extensions.get_extension_for_class(
            x509.ExtendedKeyUsage
        ).value

        return (
            OPENAI_SAN in san.get_values_for_type(x509.DNSName)
            and ExtendedKeyUsageOID.CLIENT_AUTH in eku
        )

    except Exception:
        return False


from pathlib import Path
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

PUBLIC_DISABLED = Path(
    "/etc/nginx/findmyflag/mcp-public.disabled"
)


def classify_client(headers, verified):
    if verified:
        return "chatgpt", "verified"

    ua = headers.get("user-agent", "").lower()

    for marker, platform in (
        ("chatgpt", "chatgpt"),
        ("claude", "claude"),
        ("copilot", "copilot"),
        ("gemini", "gemini"),
        ("perplexity", "perplexity"),
    ):
        if marker in ua:
            return platform, "self_reported"

    for marker, client in (
        ("inspector", "inspector"),
        ("curl/", "curl"),
        ("python", "python"),
        ("httpx", "httpx"),
        ("mozilla/", "browser"),
    ):
        if marker in ua:
            return client, "detected"

    return "unknown", "unknown"


client_identity = ContextVar(
    "client_identity", default=("unknown", "unknown")
)


class ClientSecurityMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            verified = verified_openai_client(headers)

            platform, identity = classify_client(headers, verified)
            print(
                f"FMF_MCP_REQUEST platform={platform} identity={identity}",
                flush=True,
            )

            if PUBLIC_DISABLED.exists() and not verified:
                response = JSONResponse(
                    {"error": "Public access temporarily unavailable"},
                    status_code=503,
                )
                await response(scope, receive, send)
                return

            scope.setdefault("state", {})
            scope["state"]["verified_openai"] = verified

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        token = client_identity.set(
            classify_client(headers, verified)
        )
        try:
            await self.app(scope, receive, send)
        finally:
            client_identity.reset(token)
