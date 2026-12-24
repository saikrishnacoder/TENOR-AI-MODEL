"""Fail closed when the hosted dashboard cannot serve authenticated model requests."""
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand, CommandError
from django.db import connection
from django.db.migrations.executor import MigrationExecutor

from apps.core.inference import backend_for
from apps.core.model_policy import policy_enabled, selection_errors, service_errors
from inference.base import ChatMessage


class Command(BaseCommand):
    help = "Check launch settings and the account database. Optionally run a short inference probe."

    def add_arguments(self, parser):
        parser.add_argument("--probe-inference", action="store_true")

    def handle(self, *args, **options):
        issues = list(selection_errors().values())
        if not settings.AI_LOCAL_ONLY or options["probe_inference"]:
            issues.extend(service_errors())
        else:
            self.stdout.write("Local-only mode. This dashboard will not send model requests.")
        if settings.DEBUG or settings.SECRET_KEY == "dev-only-insecure-key-change-me":
            issues.append("Disable debug mode and configure a private signing key.")
        if not policy_enabled():
            issues.append("Enable the reviewed-model policy.")
        if not settings.ALLOWED_HOSTS or "*" in settings.ALLOWED_HOSTS:
            issues.append("Configure exact application hostnames.")
        if not settings.DATABASE_URL:
            issues.append("Configure persistent PostgreSQL storage.")
        else:
            try:
                executor = MigrationExecutor(connection)
                if executor.migration_plan(executor.loader.graph.leaf_nodes()):
                    issues.append("Apply all database migrations.")
                elif not get_user_model().objects.filter(is_active=True).exists():
                    issues.append("Create an active operator account.")
            except Exception:
                issues.append("Unable to verify the database schema and operator account.")
        if options["probe_inference"] and policy_enabled() and not selection_errors() and not service_errors():
            try:
                reply = backend_for().generate(
                    [ChatMessage(role="user", content="Reply only with OK.")],
                    max_tokens=8, temperature=0,
                )
                if not reply.text.strip() or (
                    settings.AI_DEFAULT_BACKEND == "openai_compatible" and reply.model != settings.AI_DEFAULT_MODEL
                ):
                    issues.append("The inference response was empty or used another model.")
                else:
                    self.stdout.write("Live inference passed.")
            except Exception:
                issues.append("Live inference failed. Check the endpoint, key and loaded model.")
        if issues:
            raise CommandError("Launch checks failed\n- " + "\n- ".join(issues))
        self.stdout.write(self.style.SUCCESS("Configuration and database checks passed."))
