import asyncio
from concurrent.futures import ThreadPoolExecutor

DOWNLOAD_EXECUTOR = ThreadPoolExecutor(
    max_workers=16,
    thread_name_prefix="fmf-download",
)
DOWNLOAD_SLOTS = asyncio.Semaphore(16)
import http.client
import ipaddress
import socket
import threading
import ssl
import time
from urllib.parse import urlsplit

TLS_CONTEXT = ssl.create_default_context()


class ImageDownloadError(ValueError):
    pass


def resolve_public_host(host):
    addresses = socket.getaddrinfo(
        host, 443, type=socket.SOCK_STREAM
    )
    ips = list(dict.fromkeys(a[4][0] for a in addresses))

    if not ips:
        raise ImageDownloadError("Hostname resolution failed.")

    for address in ips:
        ip = ipaddress.ip_address(address)
        if (
            not ip.is_global
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_loopback
            or ip.is_link_local
            or getattr(ip, "ipv4_mapped", None) is not None
        ):
            print("FMF_SECURITY category=non_public_address", flush=True)
            raise ImageDownloadError("Non-public address rejected.")

    return ips


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, ip, timeout):
        super().__init__(
            host, port=443,
            timeout=timeout,
            context=TLS_CONTEXT,
        )
        self.pinned_ip = ip

    def connect(self):
        raw = socket.create_connection(
            (self.pinned_ip, 443),
            timeout=self.timeout,
        )
        try:
            self.sock = self._context.wrap_socket(
                raw, server_hostname=self.host
            )
        except BaseException:
            raw.close()
            raise


def download_image(url, max_bytes, timeout=30):
    deadline = time.monotonic() + timeout

    if len(url) > 16384 or any(ord(c) < 33 for c in url):
        print("FMF_SECURITY category=invalid_url", flush=True)
        raise ImageDownloadError("Invalid image URL.")

    parsed = urlsplit(url)

    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or parsed.fragment
    ):
        print("FMF_SECURITY category=url_rejected", flush=True)
        raise ImageDownloadError("Image URL rejected.")

    host = parsed.hostname.encode("idna").decode("ascii")
    ips = resolve_public_host(host)

    target = parsed.path or "/"
    if parsed.query:
        target += "?" + parsed.query

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ImageDownloadError("Download timed out.")

    connection = PinnedHTTPSConnection(
        host, ips[0], min(5, remaining)
    )

    def abort_connection():
        sock = connection.sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    watchdog = threading.Timer(
        max(0, deadline - time.monotonic()),
        abort_connection,
    )
    watchdog.daemon = True
    watchdog.start()

    try:
        connection.request("GET", target, headers={
            "User-Agent": "FindMyFlag-MCP",
            "Accept": "image/*",
            "Accept-Encoding": "identity",
            "Connection": "close",
        })

        response = connection.getresponse()

        if response.status != 200:
            raise ImageDownloadError("Image retrieval failed.")

        if response.getheader(
            "Content-Encoding", "identity"
        ).lower() != "identity":
            raise ImageDownloadError("Unsupported encoding.")

        length = response.getheader("Content-Length")
        if length is not None:
            if int(length) < 0 or int(length) > max_bytes:
                print("FMF_SECURITY category=image_too_large", flush=True)
                raise ImageDownloadError("Image too large.")

        mime = response.getheader(
            "Content-Type", ""
        ).split(";")[0].strip().lower()

        if not mime.startswith("image/"):
            print("FMF_SECURITY category=invalid_content_type", flush=True)
            raise ImageDownloadError("Invalid content type.")

        content = bytearray()

        while True:
            if time.monotonic() >= deadline:
                raise ImageDownloadError("Download timed out.")

            chunk = response.read1(
                min(65536, max_bytes - len(content) + 1)
            )
            if not chunk:
                break

            content.extend(chunk)

            if len(content) > max_bytes:
                print("FMF_SECURITY category=image_too_large", flush=True)
                raise ImageDownloadError("Image too large.")

        if not content:
            raise ImageDownloadError("Empty image.")

        return bytes(content), mime

    finally:
        watchdog.cancel()
        connection.close()


async def fetch_image(url, max_bytes, timeout=30):
    try:
        await asyncio.wait_for(
            DOWNLOAD_SLOTS.acquire(), timeout=2
        )
    except asyncio.TimeoutError:
        raise ImageDownloadError(
            "Image download capacity reached. Please retry."
        ) from None

    loop = asyncio.get_running_loop()

    try:
        future = loop.run_in_executor(
            DOWNLOAD_EXECUTOR,
            download_image,
            url,
            max_bytes,
            timeout,
        )
    except BaseException:
        DOWNLOAD_SLOTS.release()
        raise

    def finished(task):
        DOWNLOAD_SLOTS.release()
        if not task.cancelled():
            task.exception()

    future.add_done_callback(finished)

    try:
        return await asyncio.wait_for(
            asyncio.shield(future),
            timeout=timeout + 1,
        )
    except Exception:
        raise ImageDownloadError(
            "Unable to retrieve a valid public image."
        ) from None



def validate_image(content):
    import io
    import warnings
    from PIL import Image

    allowed_formats = {
        "JPEG": "image/jpeg",
        "PNG": "image/png",
        "GIF": "image/gif",
        "WEBP": "image/webp",
        "BMP": "image/bmp",
        "TIFF": "image/tiff",
    }

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error", Image.DecompressionBombWarning
            )

            with Image.open(io.BytesIO(content)) as image:
                width, height = image.size
                image_format = image.format

                if image_format not in allowed_formats:
                    raise ValueError("Unsupported image format.")

                if (
                    width < 1 or height < 1
                    or width > 16384 or height > 16384
                    or width * height > 40_000_000
                ):
                    raise ValueError("Image dimensions rejected.")

                image.verify()

            with Image.open(io.BytesIO(content)) as image:
                image.load()

        return allowed_formats[image_format]

    except Exception:
        raise ImageDownloadError(
            "Invalid or unsupported image."
        ) from None
