"""Observability: metrics, tracing, and logging configuration."""

import time
from contextvars import ContextVar
from typing import Any, Callable, Optional

from fastapi import Request, Response
from loguru import logger
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import Counter, Histogram, make_asgi_app
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import settings

# Context variable for request ID
request_id_ctx_var: ContextVar[str] = ContextVar("request_id", default="")


class PrometheusMetrics:
    """Prometheus metrics for RAG service."""

    def __init__(self) -> None:
        # Request metrics
        self.requests_total = Counter(
            "rag_requests_total",
            "Total number of requests",
            ["method", "endpoint", "status"],
        )

        self.request_duration = Histogram(
            "rag_request_duration_seconds",
            "Request duration in seconds",
            ["method", "endpoint"],
        )

        # Cache metrics
        self.cache_hits = Counter(
            "rag_cache_hits_total",
            "Total cache hits",
            ["cache_type"],
        )

        self.cache_misses = Counter(
            "rag_cache_misses_total",
            "Total cache misses",
            ["cache_type"],
        )

        # Embedding metrics
        self.embedding_generation_duration = Histogram(
            "rag_embedding_generation_duration_seconds",
            "Embedding generation duration",
            ["model"],
        )

        self.embeddings_generated = Counter(
            "rag_embeddings_generated_total",
            "Total embeddings generated",
            ["model"],
        )

        # Retrieval metrics
        self.retrieval_duration = Histogram(
            "rag_retrieval_duration_seconds",
            "Retrieval duration in seconds",
            ["search_type"],
        )

        self.documents_retrieved = Histogram(
            "rag_documents_retrieved",
            "Number of documents retrieved",
            ["search_type"],
        )

        # Generation metrics
        self.generation_duration = Histogram(
            "rag_generation_duration_seconds",
            "LLM generation duration",
            ["model"],
        )

        self.tokens_generated = Counter(
            "rag_tokens_generated_total",
            "Total tokens generated",
            ["model"],
        )

        # Error metrics
        self.errors_total = Counter(
            "rag_errors_total",
            "Total errors",
            ["error_type"],
        )


# Global metrics instance
prom_metrics = PrometheusMetrics()


class MetricsMiddleware(BaseHTTPMiddleware):
    """Middleware to collect request metrics."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request and collect metrics."""
        start_time = time.time()
        
        try:
            response = await call_next(request)
            duration = time.time() - start_time
            
            # Record metrics
            prom_metrics.requests_total.labels(
                method=request.method,
                endpoint=request.url.path,
                status=response.status_code,
            ).inc()
            
            prom_metrics.request_duration.labels(
                method=request.method,
                endpoint=request.url.path,
            ).observe(duration)
            
            return response
            
        except Exception as e:
            duration = time.time() - start_time
            prom_metrics.errors_total.labels(error_type=type(e).__name__).inc()
            raise


def setup_observability(app: Any) -> None:
    """Configure observability stack."""
    # Setup logging
    setup_logging()
    
    # Setup OpenTelemetry
    if settings.enable_tracing:
        setup_tracing()
        FastAPIInstrumentor.instrument_app(app)
    
    if settings.enable_metrics:
        setup_metrics()
        # Mount Prometheus metrics endpoint
        metrics_app = make_asgi_app()
        app.mount("/metrics", metrics_app)
        # Add metrics middleware
        app.add_middleware(MetricsMiddleware)
    
    logger.info("Observability setup complete")


def setup_logging() -> None:
    """Configure structured logging."""
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )
    
    if settings.structured_logging:
        logger.remove()
        logger.add(
            sink=lambda msg: print(msg, end=""),
            format=log_format,
            level=settings.log_level,
            serialize=False,
        )
    
    logger.info(f"Logging configured at {settings.log_level} level")


def setup_tracing() -> None:
    """Configure OpenTelemetry tracing."""
    resource = Resource(attributes={SERVICE_NAME: settings.service_name})
    
    tracer_provider = TracerProvider(resource=resource)
    
    # Configure OTLP exporter
    otlp_exporter = OTLPSpanExporter(
        endpoint=settings.otel_exporter_otlp_endpoint,
        insecure=True,
    )
    
    tracer_provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
    trace.set_tracer_provider(tracer_provider)
    
    logger.info(f"Tracing configured: {settings.otel_exporter_otlp_endpoint}")


def setup_metrics() -> None:
    """Configure OpenTelemetry metrics."""
    resource = Resource(attributes={SERVICE_NAME: settings.service_name})
    
    # Configure OTLP metric exporter
    metric_exporter = OTLPMetricExporter(
        endpoint=settings.otel_exporter_otlp_endpoint,
        insecure=True,
    )
    
    metric_reader = PeriodicExportingMetricReader(metric_exporter)
    meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
    metrics.set_meter_provider(meter_provider)
    
    logger.info("Metrics configured")


def get_tracer(name: str) -> trace.Tracer:
    """Get tracer instance."""
    return trace.get_tracer(name)


def get_meter(name: str) -> metrics.Meter:
    """Get meter instance."""
    return metrics.get_meter(name)


class ObservabilityContext:
    """Context manager for observability."""

    def __init__(self, operation: str, attributes: Optional[dict[str, Any]] = None):
        self.operation = operation
        self.attributes = attributes or {}
        self.tracer = get_tracer(__name__)
        self.span: Optional[trace.Span] = None
        self.start_time: float = 0

    def __enter__(self) -> "ObservabilityContext":
        """Enter context."""
        self.span = self.tracer.start_span(self.operation)
        if self.attributes:
            self.span.set_attributes(self.attributes)
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit context."""
        duration = time.time() - self.start_time
        
        if self.span:
            self.span.set_attribute("duration_seconds", duration)
            if exc_type:
                self.span.set_attribute("error", True)
                self.span.set_attribute("error_type", exc_type.__name__)
                self.span.set_attribute("error_message", str(exc_val))
            self.span.end()
        
        logger.debug(f"{self.operation} completed in {duration:.3f}s")

    def add_event(self, name: str, attributes: Optional[dict[str, Any]] = None) -> None:
        """Add event to span."""
        if self.span:
            self.span.add_event(name, attributes or {})
