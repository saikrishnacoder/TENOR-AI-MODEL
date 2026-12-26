from __future__ import annotations

from django.contrib.auth.models import User
from rest_framework import serializers

from apps.agents.models import Agent, Approval, Artifact, Run, RunEvent, Step, ToolCall
from apps.core.model_policy import MODEL_ERROR, model_allowed, policy_enabled, selection_errors
from apps.evaluation.models import EvalCase, EvalResult, EvalRun, EvalSuite, Feedback
from apps.knowledge.models import Chunk, Document
from apps.memory.models import MemoryItem
from apps.registry.models import ModelArtifact, ModelVersion
from apps.training.models import Dataset, DatasetRecord, TrainingJob


class UserSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = ("id", "username", "email")


class AgentSerializer(serializers.ModelSerializer):
    allowed_tools = serializers.ListField(source="available_tools", read_only=True)

    class Meta:
        model = Agent
        fields = ("id", "slug", "name", "role", "allowed_tools", "is_active")


class ToolCallSerializer(serializers.ModelSerializer):
    class Meta:
        model = ToolCall
        fields = ("id", "tool", "args", "result", "status", "error", "duration_ms", "created_at")


class StepSerializer(serializers.ModelSerializer):
    tool_calls = ToolCallSerializer(many=True, read_only=True)

    class Meta:
        model = Step
        fields = (
            "id", "index", "title", "agent_slug", "tool", "status", "input", "output",
            "acceptance", "retries", "started_at", "finished_at", "tool_calls",
        )


class ApprovalSerializer(serializers.ModelSerializer):
    tool = serializers.CharField(source="tool_call.tool", read_only=True, default="")

    class Meta:
        model = Approval
        fields = ("id", "run", "tool_call", "tool", "reason", "status", "note", "decided_at", "created_at")


class ArtifactSerializer(serializers.ModelSerializer):
    class Meta:
        model = Artifact
        fields = ("id", "name", "relative_path", "sha256", "size", "created_at")


class RunEventSerializer(serializers.ModelSerializer):
    class Meta:
        model = RunEvent
        fields = ("id", "event_type", "payload", "created_at")


class RunSerializer(serializers.ModelSerializer):
    steps = StepSerializer(many=True, read_only=True)
    approvals = ApprovalSerializer(many=True, read_only=True)
    artifacts = ArtifactSerializer(many=True, read_only=True)
    created_by = UserSerializer(read_only=True)
    total_tokens = serializers.SerializerMethodField()

    class Meta:
        model = Run
        fields = (
            "id", "objective", "status", "backend", "model", "plan", "result", "error",
            "attempts", "max_attempts", "prompt_tokens", "completion_tokens", "total_tokens",
            "started_at", "finished_at", "created_at", "created_by", "steps", "approvals", "artifacts",
        )
        read_only_fields = (
            "status", "plan", "result", "error", "attempts", "started_at", "finished_at",
            "prompt_tokens", "completion_tokens",
        )

    def get_total_tokens(self, obj: Run) -> int:
        return obj.prompt_tokens + obj.completion_tokens


class RunCreateSerializer(serializers.Serializer):
    def validate(self, attrs):
        errors = selection_errors(attrs.get("backend"), attrs.get("model"))
        if errors:
            raise serializers.ValidationError(errors)
        return attrs

    objective = serializers.CharField(min_length=8, max_length=8000)
    backend = serializers.CharField(required=False, allow_blank=True, max_length=32)
    model = serializers.CharField(required=False, allow_blank=True, max_length=200)
    max_steps = serializers.IntegerField(required=False, min_value=1, max_value=20)


class DecisionSerializer(serializers.Serializer):
    approve = serializers.BooleanField()
    note = serializers.CharField(required=False, allow_blank=True, max_length=2000)


class DocumentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Document
        fields = ("id", "title", "source", "content", "metadata", "chunk_count", "created_at")
        read_only_fields = ("chunk_count",)


class ChunkSerializer(serializers.ModelSerializer):
    document_title = serializers.CharField(source="document.title", read_only=True)

    class Meta:
        model = Chunk
        fields = ("id", "document", "document_title", "index", "content", "tokens")


class MemorySerializer(serializers.ModelSerializer):
    class Meta:
        model = MemoryItem
        fields = ("id", "scope", "kind", "content", "importance", "metadata", "created_at", "expires_at")


class MemoryCreateSerializer(serializers.Serializer):
    scope = serializers.ChoiceField(choices=MemoryItem.Scope.choices)
    kind = serializers.ChoiceField(choices=MemoryItem.Kind.choices)
    content = serializers.CharField(min_length=3, max_length=8000)
    importance = serializers.FloatField(required=False, min_value=0.0, max_value=1.0, default=0.5)


class ModelSerializer(serializers.ModelSerializer):
    def validate(self, attrs):
        default = attrs.get("is_default", getattr(self.instance, "is_default", False))
        repo = attrs.get("hf_repo", getattr(self.instance, "hf_repo", ""))
        if policy_enabled() and default and not model_allowed(repo):
            raise serializers.ValidationError({"hf_repo": MODEL_ERROR})
        return attrs

    class Meta:
        model = ModelArtifact
        fields = (
            "id", "name", "slug", "hf_repo", "family", "parameter_count", "license", "license_url",
            "commercial_use", "requires_license_review", "backend", "quantization", "context_window", "ram_gb", "notes",
            "is_default", "is_active",
        )


class ModelVersionSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelVersion
        fields = ("id", "artifact", "version", "status", "checkpoint_path", "metrics", "notes", "created_at")


class DatasetRecordSerializer(serializers.ModelSerializer):
    class Meta:
        model = DatasetRecord
        fields = ("id", "split", "instruction", "input", "output", "tokens")


class DatasetSerializer(serializers.ModelSerializer):
    record_count = serializers.SerializerMethodField()

    class Meta:
        model = Dataset
        fields = (
            "id", "name", "description", "status", "stats", "record_count", "created_at",
            "source", "license", "rights_confirmed_at", "rights_confirmed_by", "content_sha256",
        )
        read_only_fields = (
            "source", "license", "rights_confirmed_at", "rights_confirmed_by", "content_sha256",
        )

    def get_record_count(self, obj: Dataset) -> int:
        return obj.records.count()


class DatasetRightsSerializer(serializers.Serializer):
    confirmed = serializers.BooleanField()
    content_sha256 = serializers.CharField(max_length=64, required=False, default="")
    source = serializers.CharField(max_length=500, required=False, allow_blank=True)
    license = serializers.CharField(max_length=160, required=False, allow_blank=True)


class DatasetImportSerializer(serializers.Serializer):
    jsonl = serializers.CharField(required=False, allow_blank=True)
    validation_ratio = serializers.FloatField(required=False, min_value=0.0, max_value=0.5, default=0.1)


class TrainingJobSerializer(serializers.ModelSerializer):
    dataset_name = serializers.CharField(source="dataset.name", read_only=True)

    class Meta:
        model = TrainingJob
        fields = (
            "id", "name", "base_model", "base_model_name", "dataset", "dataset_name", "method",
            "hyperparameters", "status", "metrics", "output_dir", "log", "error",
            "started_at", "finished_at", "created_at",
        )
        read_only_fields = ("status", "metrics", "output_dir", "log", "error", "started_at", "finished_at")


class TrainingJobCreateSerializer(serializers.Serializer):
    launch = serializers.BooleanField(default=True)
    name = serializers.CharField(max_length=150)
    dataset = serializers.IntegerField()
    method = serializers.ChoiceField(choices=TrainingJob.Method.choices, default=TrainingJob.Method.DRY_RUN)
    base_model_name = serializers.CharField(required=False, allow_blank=True, default="Qwen/Qwen2.5-0.5B-Instruct")
    hyperparameters = serializers.DictField(required=False, default=dict)


class EvalCaseSerializer(serializers.ModelSerializer):
    class Meta:
        model = EvalCase
        fields = ("id", "suite", "name", "prompt", "expected_contains", "expect_citation", "max_latency_ms")


class EvalSuiteSerializer(serializers.ModelSerializer):
    cases = EvalCaseSerializer(many=True, read_only=True)

    class Meta:
        model = EvalSuite
        fields = ("id", "name", "description", "is_regression_gate", "cases")


class EvalResultSerializer(serializers.ModelSerializer):
    case_name = serializers.CharField(source="case.name", read_only=True)

    class Meta:
        model = EvalResult
        fields = ("id", "case", "case_name", "passed", "output", "latency_ms", "tokens", "notes")


class EvalRunSerializer(serializers.ModelSerializer):
    results = EvalResultSerializer(many=True, read_only=True)
    suite_name = serializers.CharField(source="suite.name", read_only=True)

    class Meta:
        model = EvalRun
        fields = ("id", "suite", "suite_name", "status", "backend", "model", "metrics", "started_at", "finished_at", "results")


class FeedbackSerializer(serializers.ModelSerializer):
    class Meta:
        model = Feedback
        fields = ("id", "run", "rating", "comment", "approved_for_training", "consent_note", "created_at")
