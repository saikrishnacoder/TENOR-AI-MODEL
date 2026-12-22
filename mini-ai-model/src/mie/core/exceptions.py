"""Typed package exceptions.

Every error raised by MIE carries a stable ``code`` for clients and logs, a
human-readable message, structured details, and the HTTP status the API should
use when the error crosses the network boundary.
"""

from __future__ import annotations

from typing import Any


class MieError(Exception):
    """Base class for all MIE errors."""

    code = "mie_error"
    http_status = 500

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details

    def to_dict(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message, "details": self.details}}

    def __str__(self) -> str:
        return self.message


class ConfigurationError(MieError):
    """Invalid or unusable configuration."""

    code = "configuration_error"
    http_status = 500


class ConfigurationFileError(ConfigurationError):
    """A configuration file is missing, unreadable or malformed."""

    code = "configuration_file_error"
    http_status = 500


class HardwareDetectionError(MieError):
    """Hardware could not be probed."""

    code = "hardware_detection_error"
    http_status = 503


class PathSecurityError(MieError):
    """A path escaped its allowed root directory."""

    code = "path_security_error"
    http_status = 403


class ModelNotFoundError(MieError):
    """No registered model matches the requested id."""

    code = "model_not_found"
    http_status = 404


class ModelIntegrityError(MieError):
    """A model file failed size or checksum verification."""

    code = "model_integrity_error"
    http_status = 409


class LicenceNotAcceptedError(MieError):
    """A model may not be used until its licence is acknowledged."""

    code = "licence_not_accepted"
    http_status = 403


class ModelDownloadUnavailableError(MieError):
    """The catalog entry has no verified download source."""

    code = "model_download_unavailable"
    http_status = 409


class ModelDownloadError(MieError):
    """A model download failed (network, server or disk)."""

    code = "model_download_failed"
    http_status = 502


class ModelDownloadCancelledError(MieError):
    """The download was cancelled by the operator."""

    code = "model_download_cancelled"
    http_status = 409


class ModelLifecycleError(MieError):
    """A lifecycle transition is not allowed from the current state."""

    code = "model_lifecycle_error"
    http_status = 409


class ModelBusyError(MieError):
    """The model is in a state that blocks the requested operation."""

    code = "model_busy"
    http_status = 409


class ModelStorageError(MieError):
    """There is not enough disk space, or the storage quota is exceeded."""

    code = "model_storage_error"
    http_status = 409


class BackendUnavailableError(MieError):
    """The requested inference backend cannot run on this machine."""

    code = "backend_unavailable"
    http_status = 503


class InferenceError(MieError):
    """Inference failed while running."""

    code = "inference_error"
    http_status = 500


class InferenceCancelledError(MieError):
    """A generation was cancelled before the first token."""

    code = "inference_cancelled"
    http_status = 409


class ModelNotLoadedError(MieError):
    """No model is ready for inference."""

    code = "model_not_loaded"
    http_status = 409


class InsufficientMemoryError(MieError):
    """A model would not fit in the available RAM or VRAM."""

    code = "insufficient_memory"
    http_status = 507


class BackendOutOfMemoryError(InferenceError):
    """The runtime failed because the device ran out of memory."""

    code = "model_out_of_memory"
    http_status = 507


class RuntimeStateError(MieError):
    """The runtime is in the wrong state for the requested operation."""

    code = "runtime_state_error"
    http_status = 409


class AuthenticationError(MieError):
    """A request lacked a valid local API token."""

    code = "authentication_required"
    http_status = 401


class RequestTooLargeError(MieError):
    """A request body exceeded the configured limit."""

    code = "request_too_large"
    http_status = 413


class SessionNotFoundError(MieError):
    """A session does not exist for this owner (missing or another owner's)."""

    code = "session_not_found"
    http_status = 404


class ContextOverflowError(MieError):
    """The context cannot fit the token budget and the strategy forbids dropping."""

    code = "context_overflow"
    http_status = 409


class ContextStoreError(MieError):
    """The conversation store failed to read or write."""

    code = "context_store_error"
    http_status = 500


class ConversationGenerationError(MieError):
    """No text generator is configured for conversation turns."""

    code = "conversation_generation_unavailable"
    http_status = 409


class MemoryStoreError(MieError):
    """The persistent memory store failed to read or write."""

    code = "memory_store_error"
    http_status = 500


class MemoryNotFoundError(MieError):
    """A memory does not exist for this owner (missing or another owner's)."""

    code = "memory_not_found"
    http_status = 404


class MemoryDisabledError(MieError):
    """The owner's memory settings refuse this category or all memory use."""

    code = "memory_disabled"
    http_status = 409


class MemoryLimitError(MieError):
    """The owner's maximum number of stored memories has been reached."""

    code = "memory_limit_reached"
    http_status = 409


class KnowledgeError(MieError):
    """Base class for knowledge ingestion, storage and retrieval errors."""

    code = "knowledge_error"
    http_status = 500


class KnowledgeStoreError(KnowledgeError):
    """The knowledge store or document file store failed."""

    code = "knowledge_store_error"
    http_status = 500


class DocumentNotFoundError(KnowledgeError):
    """A document does not exist for this owner (missing or another owner's)."""

    code = "document_not_found"
    http_status = 404


class UnsupportedDocumentFormatError(KnowledgeError):
    """The uploaded file type is not one of the supported document formats."""

    code = "unsupported_document_format"
    http_status = 415


class DocumentCorruptedError(KnowledgeError):
    """The uploaded file is malformed, encrypted or cannot be parsed."""

    code = "document_corrupted"
    http_status = 422


class DocumentEmptyError(KnowledgeError):
    """The document contains no extractable text."""

    code = "document_empty"
    http_status = 422


class DocumentTooLargeError(KnowledgeError):
    """The uploaded document exceeds the configured byte limit."""

    code = "document_too_large"
    http_status = 413


class EmbeddingError(KnowledgeError):
    """The local embedding model failed to produce vectors."""

    code = "embedding_error"
    http_status = 500


class ToolError(MieError):
    """Base class for tool registry, execution and permission errors."""

    code = "tool_error"
    http_status = 500


class ToolNotFoundError(ToolError):
    """No registered tool matches the requested name."""

    code = "tool_not_found"
    http_status = 404


class ToolValidationError(ToolError):
    """Tool arguments or parameters failed validation."""

    code = "tool_validation_error"
    http_status = 422


class ToolPermissionDeniedError(ToolError):
    """The owner's permission policy denies this tool or approval was refused."""

    code = "tool_permission_denied"
    http_status = 403


class ToolApprovalRequiredError(ToolError):
    """A sensitive tool call needs explicit owner approval first."""

    code = "tool_approval_required"
    http_status = 428


class ToolTimeoutError(ToolError):
    """A tool call exceeded its execution timeout."""

    code = "tool_timeout"
    http_status = 504


class ToolExecutionError(ToolError):
    """A tool failed while running."""

    code = "tool_execution_error"
    http_status = 500


class ToolOutputValidationError(ToolError):
    """A tool returned output that violates its schema or size limit."""

    code = "tool_output_invalid"
    http_status = 500


class ToolStoreError(MieError):
    """The tool audit, permission or approval store failed."""

    code = "tool_store_error"
    http_status = 500


class TrainingError(MieError):
    """Base class for training laboratory errors."""

    code = "training_error"
    http_status = 400


class TrainingConfigError(TrainingError):
    """A training run configuration is invalid."""

    code = "training_config_invalid"
    http_status = 422


class TrainingDatasetError(TrainingError):
    """A dataset could not be registered or processed."""

    code = "training_dataset_error"
    http_status = 422


class TrainingDatasetNotFoundError(TrainingError):
    """No registered dataset matches the requested id for this owner."""

    code = "training_dataset_not_found"
    http_status = 404


class TrainingRunNotFoundError(TrainingError):
    """No training run matches the requested id for this owner."""

    code = "training_run_not_found"
    http_status = 404


class TrainingCheckpointNotFoundError(TrainingError):
    """No checkpoint matches the requested run and step for this owner."""

    code = "training_checkpoint_not_found"
    http_status = 404


class TrainingBaseModelNotFoundError(TrainingError):
    """No trainable base model matches the requested id."""

    code = "training_base_model_not_found"
    http_status = 404


class TrainingCompatibilityError(TrainingError):
    """The requested technique is not supported by the local hardware or runtime."""

    code = "training_incompatible"
    http_status = 409


class TrainingStateError(TrainingError):
    """A run cannot perform the requested lifecycle transition."""

    code = "training_invalid_state"
    http_status = 409


class TrainingExecutionError(TrainingError):
    """A training run failed while executing."""

    code = "training_execution_failed"
    http_status = 500


class TrainingExportError(TrainingError):
    """A fine-tuned adapter could not be exported."""

    code = "training_export_failed"
    http_status = 500


class TrainingStoreError(MieError):
    """The training lab SQLite store failed."""

    code = "training_store_error"
    http_status = 500


class EvaluationError(MieError):
    """Base class for evaluation and benchmarking errors."""

    code = "evaluation_error"
    http_status = 400


class EvaluationDatasetNotFoundError(EvaluationError):
    """No evaluation dataset matches the requested id for this owner."""

    code = "evaluation_dataset_not_found"
    http_status = 404


class EvaluationDatasetError(EvaluationError):
    """An evaluation dataset is invalid or cannot be registered."""

    code = "evaluation_dataset_invalid"
    http_status = 422


class EvaluationRunNotFoundError(EvaluationError):
    """No evaluation run matches the requested id for this owner."""

    code = "evaluation_run_not_found"
    http_status = 404


class EvaluationStateError(EvaluationError):
    """An evaluation run cannot perform the requested lifecycle transition."""

    code = "evaluation_invalid_state"
    http_status = 409


class EvaluationModelUnavailableError(EvaluationError):
    """The requested model or inference backend is not available for evaluation."""

    code = "evaluation_model_unavailable"
    http_status = 409


class EvaluationItemNotFoundError(EvaluationError):
    """No item result matches the requested run and item id for this owner."""

    code = "evaluation_item_not_found"
    http_status = 404


class EvaluationExportError(EvaluationError):
    """Evaluation results could not be exported."""

    code = "evaluation_export_failed"
    http_status = 500


class EvaluationStoreError(MieError):
    """The evaluation SQLite store failed."""

    code = "evaluation_store_error"
    http_status = 500


class RequestTimeoutError(MieError):
    """A request exceeded the configured server-side time limit."""

    code = "request_timeout"
    http_status = 504


class TaskNotFoundError(MieError):
    """No planned task matches the requested id for this owner."""

    code = "task_not_found"
    http_status = 404


class TaskPlanError(MieError):
    """The model output could not be turned into a valid task plan."""

    code = "task_plan_failed"
    http_status = 502


class TaskStoreError(MieError):
    """The task planner SQLite store failed."""

    code = "task_store_error"
    http_status = 500
