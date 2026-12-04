"""Trace the gateway without capturing request data or exception messages."""
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from ..config import get_settings

SPAN_OPTIONS = {"record_exception": False, "set_status_on_exception": False}


def make_trace_provider() -> TracerProvider:
    settings = get_settings()
    provider = TracerProvider(
        resource=Resource({"service.name": "llm-access-gateway"}), shutdown_on_exit=False,
    )
    if settings.otel_console:
        # ponytail: export to console for the local demo; add OTLP when a collector is required.
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    return provider


class ProxyTracingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        route = "/llm/proxy"
        root_path = scope.get("root_path", "")
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in (route, root_path + route):
            await self.app(scope, receive, send)
            return

        with scope["app"].state.tracer.start_as_current_span(
            "POST /llm/proxy", context=Context(), kind=SpanKind.SERVER, **SPAN_OPTIONS,
        ) as span:
            async def send_with_status(message):
                if message["type"] == "http.response.start":
                    status = message["status"]
                    span.set_attribute("http.response.status_code", status)
                    if status >= 500:
                        span.set_status(StatusCode.ERROR)
                await send(message)

            try:
                await self.app(scope, receive, send_with_status)
            except Exception:
                span.set_status(StatusCode.ERROR)
                raise
