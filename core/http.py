"""Explicit credential and environment-proxy selection for both HTTP transports."""

import os
from urllib.parse import urlsplit
from urllib.request import getproxies_environment, proxy_bypass_environment


def environment_proxy(url):
    """Honor HTTP(S)_PROXY/NO_PROXY without inheriting any netrc credentials."""
    parsed = urlsplit(url)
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
