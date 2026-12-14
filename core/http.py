"""Shared outbound policy for discovery, generation and model lifecycle requests."""

from ipaddress import ip_address, ip_network
import os
from urllib.parse import urlsplit
from urllib.request import getproxies_environment, proxy_bypass_environment


class NetworkPolicyError(ValueError):
    """Safe to display on the canvas without echoing the configured URL."""


def offline():
    from comfy.cli_args import args

    return bool(getattr(args, "offline", False) or getattr(args, "disable_api_nodes", False))


PRIVATE_NETWORKS = tuple(map(ip_network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")))


def local_host(host):
    if host == "localhost":
        return True
    try:
        address = ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or any(address in network for network in PRIVATE_NETWORKS)


def check_destination(url, allow_external=False):
    """Classify literal addresses before DNS, credential lookup or proxy selection."""
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        raise ValueError("Base URL must contain a valid hostname and port.") from None
    if not host or parsed.scheme not in ("http", "https") or "\\" in url or "%" in host:
        raise ValueError("Base URL must be an HTTP(S) URL with a plain hostname or IP address.")
    authority = f"[{host}]" if ":" in host else host
    if port is not None:
        authority += f":{port}"
    if authority != parsed.netloc.lower() or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError("Base URL must not contain credentials, spaces or an ambiguous host.")
    if local_host(host):
        if host == "localhost":
            return parsed._replace(netloc="127.0.0.1" + authority[len(host):]).geturl()
        return url
    if offline():
        raise NetworkPolicyError("ComfyUI offline policy blocks external requests and DNS names. Use localhost or a private IP address.")
    if allow_external is not True:
        raise NetworkPolicyError("External requests are blocked. Check the server URL and explicitly enable external access on the connection.")
    return url


def environment_proxy(url):
    parsed = urlsplit(url)
    if local_host(parsed.hostname):
        return None
    proxies = getproxies_environment()
    return None if proxy_bypass_environment(parsed.hostname, proxies) else proxies.get(parsed.scheme)


def bearer_headers(environment_variable):
    """Read one explicit server-side credential without echoing its value."""
    key = os.environ.get(environment_variable, "")
    if "\n" in key or "\r" in key:
        raise ValueError(f"The credential in {environment_variable} contains a newline. Correct the server environment variable.")
    if any(ord(character) < 32 or ord(character) == 127 for character in key):
        raise ValueError(f"The credential in {environment_variable} contains a control character. Correct the server environment variable.")
    if not key.isascii():
        raise ValueError(f"The credential in {environment_variable} must contain only ASCII characters. Correct the server environment variable.")
    return {"Authorization": f"Bearer {key}"} if key else {}
