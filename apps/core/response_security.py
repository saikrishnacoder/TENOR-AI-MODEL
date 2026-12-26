from django.utils.cache import add_never_cache_headers


_HTML_POLICY = "base-uri 'self'; object-src 'none'; frame-ancestors 'none'; form-action 'self'"


def dynamic_response_security(get_response):
    """Keep Django responses private while WhiteNoise serves cacheable assets."""

    def middleware(request):
        response = get_response(request)
        add_never_cache_headers(response)
        if response.headers.get("Content-Type", "").startswith("text/html"):
            response.headers.setdefault("Content-Security-Policy", _HTML_POLICY)
            response.headers.setdefault(
                "Content-Security-Policy-Report-Only",
                f"{_HTML_POLICY}; default-src 'self'; script-src 'self'; "
                "style-src 'self' 'unsafe-inline'; img-src 'self' data:",
            )
        return response

    return middleware
