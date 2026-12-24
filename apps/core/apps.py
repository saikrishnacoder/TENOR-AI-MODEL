from __future__ import annotations

from django.apps import AppConfig
from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from django.db.backends.signals import connection_created


def verify_database_schema(sender, connection, **kwargs):
    """Never run dashboard queries or migrations in a different application's schema."""
    if not settings.DATABASE_SCHEMA or connection.vendor != "postgresql":
        return
    with connection.cursor() as cursor:
        cursor.execute("SELECT current_schema(), current_schemas(false)")
        schema, search_path = cursor.fetchone()
    if schema != settings.DATABASE_SCHEMA or search_path != [settings.DATABASE_SCHEMA]:
        raise ImproperlyConfigured("Configure the database role to use only DATABASE_SCHEMA.")


class CoreConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "apps.core"
    verbose_name = "Core"

    def ready(self):
        connection_created.connect(verify_database_schema, dispatch_uid="core.verify_database_schema")
